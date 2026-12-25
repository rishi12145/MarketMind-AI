"""FastAPI server for MarketMind AI V2 Competitive Intelligence Platform + preserved legacy/oil demos."""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import statistics
from collections import Counter
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from backend import catalog, kg, rag, research, runtime
from backend.agents import run_autonomous_investigation
from backend.engine import ROOT, investigate as legacy_investigate
from backend.evaluation_runner import run_full_evaluation_suite
from backend.llm import LLMClient
from backend.market_ml import (
    analyze_temporal_trends,
    aspect_sentiments,
    cluster_complaints,
    compute_correlations,
    detect_price_anomalies,
    discover_topics,
    extract_aspect_clauses,
    match_entities,
    resolve_entities,
    resolve_model_path,
    sentiment,
    warm_sentiment_cache,
)
from backend.monitoring import monitoring_worker, run_monitoring_sweep, trigger_controlled_test_event
from backend.security import (
    create_session_token,
    decode_session_token,
    decrypt_secret,
    encrypt_secret,
    expiry_iso,
    hash_password,
    mask_secret,
    now_iso,
    sanitize_untrusted_text,
    validate_safe_url,
    verify_password,
)
from backend.store import (
    connect,
    init_db,
    load_workspace_records,
    upsert_records,
    workspace_row_to_dict,
)

DATA = Path(os.getenv("MARKET_DATA", ROOT / "datasets"))
LEGACY_DB = Path(os.getenv("MARKET_DB", ROOT / "marketmind.sqlite3"))
COOKIE_NAME = "marketmind_session"

# Legacy protein sample graph (kept distinct from V2 research workspaces)
from typing import TypedDict


class LegacyState(TypedDict, total=False):
    result: dict


def _legacy_analyze(state):
    return {"result": legacy_investigate(DATA)}


def _legacy_archive(state):
    with closing(sqlite3.connect(LEGACY_DB)) as conn, conn:
        conn.execute("INSERT INTO runs(payload) VALUES (?)", (json.dumps(state["result"]),))
    return {}


_legacy_builder = StateGraph(LegacyState)
_legacy_builder.add_node("investigate", _legacy_analyze)
_legacy_builder.add_node("archive", _legacy_archive)
_legacy_builder.add_edge(START, "investigate")
_legacy_builder.add_edge("investigate", "archive")
_legacy_builder.add_edge("archive", END)
legacy_workflow = _legacy_builder.compile()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    research.seed()
    with closing(sqlite3.connect(LEGACY_DB)) as conn, conn:
        conn.executescript(
            "CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, payload TEXT); "
            "CREATE TABLE IF NOT EXISTS settings(id INTEGER PRIMARY KEY, threshold REAL); "
            "INSERT OR IGNORE INTO settings VALUES(1,10);"
        )
        has_run = conn.execute("SELECT 1 FROM runs LIMIT 1").fetchone()
    if not has_run:
        legacy_workflow.invoke({})
    monitor_task = asyncio.create_task(monitoring_worker(interval_seconds=900))
    try:
        yield
    finally:
        monitor_task.cancel()
        await asyncio.gather(monitor_task, return_exceptions=True)
        rag.close_client()


app = FastAPI(title="MarketMind AI V2", lifespan=lifespan)
app.include_router(research.router)


# ---------- Auth & Isolation Helpers ----------

def _extract_token(request: Request, authorization: str | None) -> str | None:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return request.cookies.get(COOKIE_NAME)


def get_current_user(request: Request, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    token = _extract_token(request, authorization)
    payload = decode_session_token(token or "")
    if not payload:
        raise HTTPException(status_code=401, detail="Authentication required")
    with closing(connect()) as conn:
        sess = conn.execute(
            "SELECT * FROM sessions WHERE id=? AND user_id=? AND revoked=0",
            (payload["sid"], payload["uid"]),
        ).fetchone()
        if not sess or sess["expires_at"] < now_iso():
            raise HTTPException(status_code=401, detail="Session expired or revoked")
        user = conn.execute("SELECT id, email, name, role, created_at FROM users WHERE id=?", (payload["uid"],)).fetchone()
        if not user:
            raise HTTPException(status_code=401, detail="Unknown user")
    return dict(user)


def require_workspace(ws_id: int, user: dict[str, Any]) -> dict[str, Any]:
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM workspaces WHERE id=?", (ws_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Workspace not found")
    if row["owner_id"] != user["id"] and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="Workspace access denied")
    return workspace_row_to_dict(row)


def _user_credentials(user_id: int) -> dict[str, str]:
    creds: dict[str, str] = {}
    with closing(connect()) as conn:
        rows = conn.execute("SELECT provider, encrypted_value FROM credentials WHERE user_id=?", (user_id,)).fetchall()
    for row in rows:
        try:
            creds[row["provider"]] = decrypt_secret(row["encrypted_value"])
        except ValueError:
            continue
    return creds


# ---------- Frontend Pages & Preserved Legacy/Oil Routes ----------

@app.get("/")
def main_app():
    return FileResponse(ROOT / "frontend" / "index.html")


@app.get("/sample")
def sample_dashboard():
    return FileResponse(ROOT / "frontend" / "sample.html")


@app.get("/oil")
def oil_demo():
    return FileResponse(ROOT / "frontend" / "research.html")


@app.post("/api/run")
def legacy_run():
    legacy_workflow.invoke({})
    return legacy_snapshot()


@app.get("/api/snapshot")
def legacy_snapshot():
    with closing(sqlite3.connect(LEGACY_DB)) as conn:
        records = conn.execute("SELECT id,payload FROM runs ORDER BY id DESC LIMIT 20").fetchall()
        threshold = conn.execute("SELECT threshold FROM settings").fetchone()[0]
    result = json.loads(records[0][1])
    result.update(
        threshold=threshold,
        alerts=[s for s in result["signals"] if abs(s["change"]) >= threshold],
        history=[{"id": i, "time": json.loads(p)["run"]} for i, p in records],
    )
    return result


class LegacyRule(BaseModel):
    threshold: float = Field(ge=5, le=100)


@app.put("/api/rule")
def legacy_rule(body: LegacyRule):
    with closing(sqlite3.connect(LEGACY_DB)) as conn, conn:
        conn.execute("UPDATE settings SET threshold=? WHERE id=1", (body.threshold,))
    return legacy_snapshot()


@app.get("/api/report/{run_id}")
def legacy_report(run_id: int):
    with closing(sqlite3.connect(LEGACY_DB)) as conn:
        row = conn.execute("SELECT payload FROM runs WHERE id=?", (run_id,)).fetchone()
    if not row:
        return PlainTextResponse("Unknown investigation", status_code=404)
    data = json.loads(row[0])
    lines = ["# MarketMind intelligence report (Sample Workspace)", data["run"], "Price movements against prior median"]
    for s in data["signals"]:
        lines.extend([f"{s['title']} ({s['change']:+}%)", s["recommendation"], ", ".join(s["evidence"])])
    for item in data["opportunities"]:
        lines.extend([item["recommendation"], ", ".join(item["evidence"])])
    return PlainTextResponse("\n\n".join(lines), headers={"Content-Disposition": f'attachment; filename="marketmind-{run_id}.md"'})


# ---------- V2 Auth Endpoints ----------

class RegisterBody(BaseModel):
    email: str = Field(min_length=4, max_length=160)
    name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class LoginBody(BaseModel):
    email: str = Field(min_length=4, max_length=160)
    password: str = Field(min_length=1, max_length=128)


def _issue_session(response: Response, user_id: int) -> str:
    sid = secrets.token_urlsafe(24)
    ts = now_iso()
    exp = expiry_iso()
    with closing(connect()) as conn, conn:
        conn.execute(
            "INSERT INTO sessions(id, user_id, created_at, expires_at, revoked) VALUES (?,?,?,?,0)",
            (sid, user_id, ts, exp),
        )
    token = create_session_token(user_id, sid)
    response.set_cookie(COOKIE_NAME, token, httponly=True, samesite="lax", max_age=60 * 60 * 24 * 7)
    return token


@app.get("/api/v2/health")
def v2_health():
    llm = LLMClient()
    return {
        "status": "ok",
        "profile": runtime.get_active_profile_name(),
        "llm_provider": llm.provider_name,
        "llm_model": llm.model_name,
        "provider_status": llm.provider_status_summary(),
        "embedding_model": bool(resolve_model_path("MARKET_EMBEDDING_MODEL")),
        "sentiment_model": bool(resolve_model_path("MARKET_SENTIMENT_MODEL")),
        "memory": runtime.get_memory_stats(),
    }


@app.post("/api/v2/auth/register")
def register(body: RegisterBody, response: Response):
    email = body.email.strip().lower()
    if "@" not in email:
        raise HTTPException(400, "Valid email required")
    pw_hash = hash_password(body.password)
    ts = now_iso()
    try:
        with closing(connect()) as conn, conn:
            uid = conn.execute(
                "INSERT INTO users(email, name, password_hash, role, created_at) VALUES (?,?,?,?,?)",
                (email, body.name.strip(), pw_hash, "analyst", ts),
            ).lastrowid
    except sqlite3.IntegrityError:
        raise HTTPException(409, "Account with this email already exists")
    token = _issue_session(response, uid)
    return {"user": {"id": uid, "email": email, "name": body.name.strip(), "role": "analyst"}, "token": token}


@app.post("/api/v2/auth/login")
def login(body: LoginBody, response: Response):
    email = body.email.strip().lower()
    with closing(connect()) as conn:
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if not user or not verify_password(body.password, user["password_hash"]):
        raise HTTPException(401, "Invalid email or password")
    token = _issue_session(response, user["id"])
    return {
        "user": {"id": user["id"], "email": user["email"], "name": user["name"], "role": user["role"]},
        "token": token,
    }


@app.post("/api/v2/auth/logout")
def logout(request: Request, response: Response, authorization: str | None = Header(default=None)):
    token = _extract_token(request, authorization)
    payload = decode_session_token(token or "")
    if payload:
        with closing(connect()) as conn, conn:
            conn.execute("UPDATE sessions SET revoked=1 WHERE id=?", (payload["sid"],))
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


@app.get("/api/v2/auth/me")
def me(user: dict[str, Any] = Depends(get_current_user)):
    return {"user": user}


# ---------- Workspace Endpoints ----------

class WorkspaceBody(BaseModel):
    name: str = Field(min_length=1, max_length=140)
    company_name: str = Field(default="", max_length=140)
    website: str = Field(default="", max_length=300)
    product_category: str = Field(default="Wireless Earbuds & Headphones", max_length=140)
    competitors: list[Any] = Field(default_factory=list)
    target_market: str = Field(default="India", max_length=120)
    business_objectives: str = Field(default="", max_length=2000)
    monitored_features: list[str] = Field(default_factory=list)


@app.get("/api/v2/workspaces")
def list_workspaces(user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM workspaces WHERE owner_id=? ORDER BY id DESC", (user["id"],)).fetchall()
    return {"workspaces": [workspace_row_to_dict(r) for r in rows]}


@app.post("/api/v2/workspaces")
def create_workspace(body: WorkspaceBody, user: dict[str, Any] = Depends(get_current_user)):
    if body.website.strip():
        try:
            validate_safe_url(body.website.strip(), resolve_dns=False)
        except ValueError as exc:
            raise HTTPException(400, f"Invalid website URL: {exc}")
    ts = now_iso()
    with closing(connect()) as conn, conn:
        ws_id = conn.execute(
            """
            INSERT INTO workspaces(
                owner_id, name, company_name, website, product_category,
                competitors_json, target_market, business_objectives,
                monitored_features_json, created_at, updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                user["id"],
                body.name.strip(),
                body.company_name.strip(),
                body.website.strip(),
                body.product_category.strip(),
                json.dumps(body.competitors, ensure_ascii=False),
                body.target_market.strip(),
                body.business_objectives.strip(),
                json.dumps(body.monitored_features, ensure_ascii=False),
                ts,
                ts,
            ),
        ).lastrowid
        row = conn.execute("SELECT * FROM workspaces WHERE id=?", (ws_id,)).fetchone()
    return {"workspace": workspace_row_to_dict(row)}


@app.put("/api/v2/workspaces/{ws_id}")
def update_workspace(ws_id: int, body: WorkspaceBody, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    if body.website.strip():
        try:
            validate_safe_url(body.website.strip(), resolve_dns=False)
        except ValueError as exc:
            raise HTTPException(400, f"Invalid website URL: {exc}")
    with closing(connect()) as conn, conn:
        conn.execute(
            """
            UPDATE workspaces
            SET name=?, company_name=?, website=?, product_category=?, competitors_json=?,
                target_market=?, business_objectives=?, monitored_features_json=?, updated_at=?
            WHERE id=?
            """,
            (
                body.name.strip(),
                body.company_name.strip(),
                body.website.strip(),
                body.product_category.strip(),
                json.dumps(body.competitors, ensure_ascii=False),
                body.target_market.strip(),
                body.business_objectives.strip(),
                json.dumps(body.monitored_features, ensure_ascii=False),
                now_iso(),
                ws_id,
            ),
        )
        row = conn.execute("SELECT * FROM workspaces WHERE id=?", (ws_id,)).fetchone()
    return {"workspace": workspace_row_to_dict(row)}


@app.get("/api/v2/workspaces/{ws_id}/overview")
def workspace_overview(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)
    by_kind = Counter(r.get("kind") for r in records)
    by_source = Counter(r.get("source") or r.get("source_name") for r in records)
    with closing(connect()) as conn:
        inv_count = conn.execute("SELECT COUNT(*) FROM investigations WHERE workspace_id=?", (ws_id,)).fetchone()[0]
        alert_count = conn.execute("SELECT COUNT(*) FROM alerts WHERE workspace_id=? AND acknowledged=0", (ws_id,)).fetchone()[0]
        recent_alerts = [
            dict(r)
            for r in conn.execute("SELECT * FROM alerts WHERE workspace_id=? ORDER BY id DESC LIMIT 5", (ws_id,)).fetchall()
        ]
        recent_invs = [
            {
                "id": r["id"],
                "objective": r["objective"],
                "status": r["status"],
                "elapsed_ms": r["elapsed_ms"],
                "trigger_type": r["trigger_type"],
                "created_at": r["created_at"],
            }
            for r in conn.execute("SELECT * FROM investigations WHERE workspace_id=? ORDER BY id DESC LIMIT 5", (ws_id,)).fetchall()
        ]
        completed_recs_rows = conn.execute(
            "SELECT id, objective, recommendations_json FROM investigations WHERE workspace_id=? AND status='completed' ORDER BY id DESC LIMIT 3",
            (ws_id,),
        ).fetchall()
        kg_node_count = conn.execute("SELECT COUNT(*) FROM kg_nodes WHERE workspace_id=?", (ws_id,)).fetchone()[0]
        kg_edge_count = conn.execute("SELECT COUNT(*) FROM kg_edges WHERE workspace_id=?", (ws_id,)).fetchone()[0]

    brand_stats: dict[str, dict[str, Any]] = {}
    top_products_raw: list[dict[str, Any]] = []
    recent_news: list[dict[str, Any]] = []
    recent_discussions: list[dict[str, Any]] = []
    for r in records:
        brand = r.get("brand") or r.get("competitor")
        kind = r.get("kind")
        if brand:
            b = brand_stats.setdefault(
                brand,
                {"brand": brand, "products": 0, "reviews": 0, "announcements": 0, "prices_inr": [], "ratings": []},
            )
            if kind == "product":
                b["products"] += 1
                if isinstance(r.get("price"), (int, float)) and r.get("currency") == "INR":
                    b["prices_inr"].append(float(r["price"]))
                if isinstance(r.get("rating"), (int, float)):
                    b["ratings"].append(float(r["rating"]))
            elif kind in ("review", "discussion", "comment"):
                b["reviews"] += 1
            elif kind in ("announcement", "news"):
                b["announcements"] += 1

        if kind == "product" and len(top_products_raw) < 40:
            top_products_raw.append(r)
        elif kind in ("announcement", "news") and len(recent_news) < 6:
            recent_news.append({
                "id": r["id"],
                "title": r["title"],
                "source": r.get("source"),
                "date": r.get("date"),
                "url": r.get("url"),
                "snippet": str(r.get("text") or "")[:180],
            })
        elif kind in ("review", "discussion", "comment") and len(recent_discussions) < 6:
            recent_discussions.append({
                "id": r["id"],
                "title": r["title"],
                "source": r.get("source"),
                "date": r.get("date"),
                "historical": bool(r.get("historical")),
                "url": r.get("url"),
                "snippet": str(r.get("text") or "")[:200],
            })

    top_brands = [
        {
            "brand": b["brand"],
            "products": b["products"],
            "reviews": b["reviews"],
            "announcements": b["announcements"],
            "median_historical_inr": round(statistics.median(b["prices_inr"]), 2) if b["prices_inr"] else None,
            "avg_rating": round(statistics.mean(b["ratings"]), 2) if b["ratings"] else None,
        }
        for b in sorted(brand_stats.values(), key=lambda x: -(x["products"] + x["announcements"] + x["reviews"]))[:8]
    ]
    top_products_raw.sort(key=lambda r: (r.get("rating") is not None, float(r.get("rating") or 0)), reverse=True)
    top_products = [
        {
            "id": r["id"],
            "title": r["title"],
            "brand": r.get("brand"),
            "price": r.get("price"),
            "currency": r.get("currency"),
            "historical": bool(r.get("historical")),
            "rating": r.get("rating"),
            "source": r.get("source"),
            "url": r.get("url"),
            "snippet": str(r.get("text") or "")[:150],
        }
        for r in top_products_raw[:8]
    ]
    top_recommendations = []
    for row in completed_recs_rows:
        for rec in json.loads(row["recommendations_json"] or "[]"):
            top_recommendations.append({
                "investigation_id": row["id"],
                "role": rec.get("role"),
                "action": rec.get("action"),
                "evidence_count": len(rec.get("evidence_ids") or []),
            })

    llm = LLMClient(user_credentials=_user_credentials(user["id"]))
    return {
        "workspace": ws,
        "kpis": {
            "total_records": len(records),
            "products": by_kind.get("product", 0),
            "reviews_and_discussions": by_kind.get("review", 0) + by_kind.get("discussion", 0) + by_kind.get("comment", 0),
            "news_and_announcements": by_kind.get("news", 0) + by_kind.get("announcement", 0),
            "investigations": inv_count,
            "open_alerts": alert_count,
            "kg_nodes": kg_node_count,
            "kg_edges": kg_edge_count,
        },
        "sources": dict(by_source),
        "recent_alerts": recent_alerts,
        "recent_investigations": recent_invs,
        "market_snapshot": {
            "top_brands": top_brands,
            "top_products": top_products,
            "recent_news": recent_news,
            "recent_discussions": recent_discussions,
            "top_recommendations": top_recommendations[:6],
        },
        "ai_runtime": {
            "profile": runtime.get_active_profile_name(),
            "llm_provider": llm.provider_name,
            "llm_model": llm.model_name,
            "provider_status": llm.provider_status_summary(),
            "embedding_loaded": bool(resolve_model_path("MARKET_EMBEDDING_MODEL")),
            "sentiment_loaded": bool(resolve_model_path("MARKET_SENTIMENT_MODEL")),
            "memory": runtime.get_memory_stats(),
        },
    }


# ---------- Data Source Management & Ingestion ----------

@app.get("/api/v2/connectors")
def get_connectors(user: dict[str, Any] = Depends(get_current_user)):
    return {"connectors": catalog.connector_status()}


class SyncBody(BaseModel):
    sources: list[str] = Field(default_factory=list)
    dynamic_query: str = Field(default="", max_length=120)
    use_cached_local: bool = True


def _sync_workspace_impl(ws_id: int, ws: dict[str, Any], body: SyncBody) -> dict[str, Any]:
    results = []
    loaded: list[dict[str, Any]] = []
    chosen = body.sources or list(catalog.CONNECTORS.keys())
    cat_low = (ws.get("product_category") or "").lower()
    is_audio = any(k in cat_low for k in ("earbud", "headphone", "audio", "electronics", "wearable", "tws"))
    run_static = is_audio and not (body.dynamic_query.strip() and len(body.sources) == 0)

    if run_static:
        for name in chosen:
            if name not in catalog.CONNECTORS:
                continue
            cached_file = catalog.ROOT / f"{name}.records.json"
            if body.use_cached_local and cached_file.exists():
                recs = catalog.read_json(cached_file, [])
                st = catalog.read_json(catalog.ROOT / f"{name}.status.json", {"source": name, "ok": True, "count": len(recs)})
                raw_archive = catalog.load_connector_archive(name)
                if recs:
                    upsert_records(
                        ws_id,
                        recs,
                        archive_bytes=raw_archive,
                        source_name=name,
                        source_url=st.get("url", ""),
                    )
                    loaded.extend(recs)
                results.append(st)
            else:
                st = catalog.refresh(name)
                results.append(st)
                if st.get("ok"):
                    recs = catalog.read_json(catalog.ROOT / f"{name}.records.json", [])
                    raw_archive = catalog.load_connector_archive(name)
                    upsert_records(ws_id, recs, archive_bytes=raw_archive, source_name=name, source_url=st.get("url", ""))
                    loaded.extend(recs)

            with closing(connect()) as conn, conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO connector_runs(
                        workspace_id, source_name, source_url, ok, record_count,
                        attempted_at, last_success, sha256, error, restrictions
                    ) VALUES (?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        ws_id,
                        name,
                        st.get("url", ""),
                        1 if st.get("ok") else 0,
                        int(st.get("count", 0)),
                        st.get("attempted_at") or now_iso(),
                        st.get("last_success"),
                        st.get("sha256"),
                        st.get("error"),
                        st.get("restrictions", ""),
                    ),
                )

    dyn_query = body.dynamic_query.strip() or (ws.get("product_category") if not is_audio else "")
    if dyn_query:
        dyn = catalog.query_dynamic_sources(dyn_query, max_per_source=10)
        if dyn["records"]:
            upsert_records(ws_id, dyn["records"])
            loaded.extend(dyn["records"])
        results.extend(dyn["statuses"])

    all_records = load_workspace_records(ws_id)
    to_index = loaded if loaded else all_records
    rag_stats = rag.index_records(ws_id, to_index)
    kg_stats = kg.build_workspace_graph(ws_id, ws, all_records)
    if runtime.get_profile_config().get("unload_models_after_use"):
        runtime.unload_all_models()
    return {"synced_records": len(loaded), "total_workspace_records": len(all_records), "rag": rag_stats, "kg": kg_stats, "connectors": results}


@app.post("/api/v2/workspaces/{ws_id}/sync")
async def sync_workspace(ws_id: int, body: SyncBody, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    return await asyncio.to_thread(_sync_workspace_impl, ws_id, ws, body)


class IngestUrlBody(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    source_name: str = Field(default="", max_length=120)


@app.post("/api/v2/workspaces/{ws_id}/ingest-url")
async def ingest_url_endpoint(ws_id: int, body: IngestUrlBody, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    try:
        ingested = await asyncio.to_thread(catalog.ingest_safe_url, body.url, source_name=body.source_name.strip() or None)
    except PermissionError as exc:
        raise HTTPException(403, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except OSError as exc:
        raise HTTPException(502, f"Upstream fetch failed: {exc}")

    recs = ingested["records"]
    upsert_records(
        ws_id,
        recs,
        archive_bytes=ingested["raw"],
        source_name=body.source_name.strip() or ingested["url"],
        source_url=ingested["url"],
    )
    all_records = load_workspace_records(ws_id)
    rag_stats = await asyncio.to_thread(rag.index_records, ws_id, recs)
    kg_stats = await asyncio.to_thread(kg.build_workspace_graph, ws_id, ws, all_records)
    return {"ingested": len(recs), "sha256": ingested["sha256"], "url": ingested["url"], "rag": rag_stats, "kg": kg_stats}


@app.get("/api/v2/workspaces/{ws_id}/records")
def list_records(
    ws_id: int,
    kind: str | None = None,
    source: str | None = None,
    q: str | None = None,
    historical: str | None = None,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=100),
    user: dict[str, Any] = Depends(get_current_user),
):
    require_workspace(ws_id, user)
    all_records = load_workspace_records(ws_id)
    available_sources = sorted({str(r.get("source") or r.get("source_name") or "") for r in all_records if r.get("source") or r.get("source_name")})
    available_kinds = sorted({str(r.get("kind") or "") for r in all_records if r.get("kind")})

    records = all_records
    if kind:
        records = [r for r in records if r.get("kind") == kind]
    if source:
        records = [r for r in records if (r.get("source") or r.get("source_name")) == source]
    if historical in ("true", "false"):
        want = historical == "true"
        records = [r for r in records if bool(r.get("historical")) is want]
    if q and q.strip():
        needle = q.strip().lower()
        records = [
            r for r in records
            if needle in str(r.get("title", "")).lower()
            or needle in str(r.get("text", "")).lower()
            or needle in str(r.get("brand") or "").lower()
            or needle in str(r.get("source") or "").lower()
        ]
    total = len(records)
    start = (page - 1) * page_size
    return {
        "total": total,
        "page": page,
        "page_size": page_size,
        "available_sources": available_sources,
        "available_kinds": available_kinds,
        "records": records[start : start + page_size],
    }


@app.get("/api/v2/workspaces/{ws_id}/records/{record_id:path}")
def get_record_detail(ws_id: int, record_id: str, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    all_records = load_workspace_records(ws_id)
    rec = next((r for r in all_records if str(r.get("id")) == record_id), None)
    if not rec:
        raise HTTPException(404, "Record not found")
    brand = str(rec.get("brand") or rec.get("competitor") or "").strip()
    related: list[dict[str, Any]] = []
    if brand:
        b_low = brand.lower()
        for other in all_records:
            if str(other.get("id")) == record_id:
                continue
            if str(other.get("brand") or other.get("competitor") or "").lower() == b_low or b_low in str(other.get("title", "")).lower():
                related.append({
                    "id": other["id"],
                    "kind": other.get("kind"),
                    "title": other.get("title"),
                    "source": other.get("source"),
                    "date": other.get("date"),
                    "historical": bool(other.get("historical")),
                    "price": other.get("price"),
                    "currency": other.get("currency"),
                    "rating": other.get("rating"),
                    "snippet": str(other.get("text") or "")[:160],
                })
                if len(related) >= 12:
                    break
    kg_links = kg.query_neighbors(ws_id, rec.get("brand") or rec.get("title", "")[:40], limit=12)
    return {"record": rec, "kg_relations": kg_links, "related_records": related}


# ---------- Intelligence Views ----------

@app.get("/api/v2/workspaces/{ws_id}/competitors")
def competitor_intelligence(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)
    by_brand: dict[str, dict[str, Any]] = {}
    for r in records:
        brand = r.get("brand") or r.get("competitor")
        if not brand:
            continue
        entry = by_brand.setdefault(
            brand,
            {
                "brand": brand,
                "products": 0,
                "announcements": 0,
                "reviews": 0,
                "prices_inr": [],
                "ratings": [],
                "items": [],
                "products_list": [],
                "reviews_list": [],
                "announcements_list": [],
            },
        )
        compact = {
            "id": r["id"],
            "kind": r["kind"],
            "title": r["title"],
            "url": r["url"],
            "source": r.get("source"),
            "date": r.get("date"),
            "price": r.get("price"),
            "currency": r.get("currency"),
            "rating": r.get("rating"),
            "historical": bool(r.get("historical")),
            "snippet": str(r.get("text") or "")[:200],
        }
        if r.get("kind") == "product":
            entry["products"] += 1
            if isinstance(r.get("price"), (int, float)) and r.get("currency") == "INR":
                entry["prices_inr"].append(float(r["price"]))
            if isinstance(r.get("rating"), (int, float)):
                entry["ratings"].append(float(r["rating"]))
            if len(entry["products_list"]) < 40:
                entry["products_list"].append(compact)
        elif r.get("kind") in ("announcement", "news"):
            entry["announcements"] += 1
            if len(entry["announcements_list"]) < 20:
                entry["announcements_list"].append(compact)
        elif r.get("kind") in ("review", "discussion", "comment"):
            entry["reviews"] += 1
            if len(entry["reviews_list"]) < 25:
                entry["reviews_list"].append(compact)
        if len(entry["items"]) < 6:
            entry["items"].append(compact)

    summary = []
    for b, d in sorted(by_brand.items(), key=lambda x: -(x[1]["products"] + x[1]["announcements"] + x[1]["reviews"])):
        summary.append({
            "brand": b,
            "products": d["products"],
            "announcements": d["announcements"],
            "reviews": d["reviews"],
            "median_historical_inr": round(statistics.median(d["prices_inr"]), 2) if d["prices_inr"] else None,
            "avg_rating": round(statistics.mean(d["ratings"]), 2) if d["ratings"] else None,
            "sample_evidence": d["items"],
            "products_list": d["products_list"],
            "reviews_list": d["reviews_list"],
            "announcements_list": d["announcements_list"],
            "kg_relations": kg.query_neighbors(ws_id, b, limit=12),
        })
    announcements = [
        {"id": r["id"], "title": r["title"], "brand": r.get("brand"), "source": r.get("source"), "date": r.get("date"), "url": r.get("url"), "text": r.get("text", "")[:280]}
        for r in records if r.get("kind") in ("announcement", "news")
    ][:40]
    return {"workspace_competitors": ws.get("competitors", []), "brands": summary, "announcements": announcements}


@app.get("/api/v2/workspaces/{ws_id}/products")
def product_intelligence(
    ws_id: int,
    q: str = "",
    brand: str = "",
    sort: str = "default",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=30, ge=1, le=100),
    user: dict[str, Any] = Depends(get_current_user),
):
    require_workspace(ws_id, user)
    all_products = load_workspace_records(ws_id, kind="product")
    records = list(all_products)
    if brand.strip():
        b_low = brand.strip().lower()
        records = [r for r in records if str(r.get("brand") or "").lower() == b_low]
    if q.strip():
        needle = q.strip().lower()
        records = [
            r for r in records
            if needle in r.get("title", "").lower()
            or needle in r.get("text", "").lower()
            or needle in str(r.get("brand") or "").lower()
        ]
    if sort == "rating_desc":
        records.sort(key=lambda r: (r.get("rating") is not None, float(r.get("rating") or 0)), reverse=True)
    elif sort == "price_asc":
        records.sort(key=lambda r: (r.get("price") is None, float(r.get("price") or 0)))
    elif sort == "price_desc":
        records.sort(key=lambda r: (r.get("price") is not None, float(r.get("price") or 0)), reverse=True)
    elif sort == "title_asc":
        records.sort(key=lambda r: str(r.get("title") or "").lower())

    clusters = resolve_entities([r["title"] for r in records[:80]], threshold=0.82)
    brands = sorted({str(r.get("brand")) for r in all_products if r.get("brand")})
    start = (page - 1) * page_size
    return {
        "total_products": len(records),
        "page": page,
        "page_size": page_size,
        "available_brands": brands,
        "entity_clusters": [c for c in clusters if c["alias_count"] >= 2][:20],
        "all_clusters_count": len(clusters),
        "products": records[start : start + page_size],
    }


class EntityMatchBody(BaseModel):
    left: str = Field(min_length=1, max_length=300)
    right: str = Field(min_length=1, max_length=300)


@app.post("/api/v2/entity-match")
def check_entity_match(body: EntityMatchBody, user: dict[str, Any] = Depends(get_current_user)):
    return match_entities(body.left, body.right)


@app.get("/api/v2/workspaces/{ws_id}/customers")
async def customer_intelligence(
    ws_id: int,
    q: str = "",
    sentiment_filter: str = "",
    aspect: str = "",
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=50),
    user: dict[str, Any] = Depends(get_current_user),
):
    require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)
    cust = [r for r in records if r.get("kind") in ("review", "discussion", "comment")]
    if q.strip():
        needle = q.strip().lower()
        cust = [
            r for r in cust
            if needle in str(r.get("title", "")).lower()
            or needle in str(r.get("text", "")).lower()
            or needle in str(r.get("brand") or "").lower()
        ]

    def _compute():
        scan_pool = cust if (sentiment_filter or aspect) else cust[(page - 1) * page_size : page * page_size]
        warm_pool = list(cust[:40]) + list(scan_pool[: (120 if (sentiment_filter or aspect) else page_size)])
        batch_texts = [str(r.get("text") or "")[:400] for r in warm_pool]
        batch_texts.extend(
            cl for r in warm_pool for _, cl in extract_aspect_clauses(str(r.get("text") or "")[:450])
        )
        if batch_texts:
            warm_sentiment_cache(batch_texts)

        sent_dist = Counter()
        aspect_dist: dict[str, Counter[str]] = {}
        # Summary statistics from up to 40 sampled customer voices (cached fast)
        for r in cust[:40]:
            text = str(r.get("text") or "")
            s = sentiment(text[:400])
            sent_dist[s["label"]] += 1
            for a in aspect_sentiments(text[:450]):
                aspect_dist.setdefault(a["aspect"], Counter())[a["label"]] += 1

        # Paginate matching customer items so users can browse beyond the first 15 reviews
        enriched = []
        match_idx = 0
        start_idx = (page - 1) * page_size
        end_idx = page * page_size
        for r in scan_pool[: (120 if (sentiment_filter or aspect) else page_size)]:
            text = str(r.get("text") or "")
            s = sentiment(text[:400])
            asps = aspect_sentiments(text[:450])
            if sentiment_filter and s["label"] != sentiment_filter.lower():
                continue
            if aspect and not any(a["aspect"] == aspect.lower() for a in asps):
                continue
            if sentiment_filter or aspect:
                if match_idx < start_idx:
                    match_idx += 1
                    continue
                if match_idx >= end_idx:
                    break
                match_idx += 1
            enriched.append({
                "id": r["id"],
                "title": r["title"],
                "brand": r.get("brand"),
                "source": r.get("source"),
                "date": r.get("date"),
                "historical": bool(r.get("historical")),
                "url": r.get("url"),
                "text": text[:420],
                "sentiment": s,
                "aspects": asps[:5],
            })
        clusters = cluster_complaints(cust[:45], max_clusters=4)
        return {
            "total_customer_records": len(cust),
            "page": page,
            "page_size": page_size,
            "sampled": min(40, len(cust)),
            "sentiment_distribution": dict(sent_dist),
            "aspect_breakdown": {k: dict(v) for k, v in sorted(aspect_dist.items(), key=lambda kv: -sum(kv[1].values()))},
            "complaint_clusters": clusters,
            "items": enriched,
        }

    return await asyncio.to_thread(_compute)


@app.get("/api/v2/workspaces/{ws_id}/trends")
async def market_trends(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)

    def _compute():
        temporal = analyze_temporal_trends(records)
        dated_news = [r for r in records if r.get("kind") in ("news", "announcement", "discussion", "technology")]
        topics = discover_topics(dated_news[:120], max_topics=6)
        tech_repos = [
            {"id": r["id"], "title": r["title"], "date": r.get("date"), "url": r.get("url"), "text": r.get("text", "")[:220], "stars": r.get("stars")}
            for r in records if r.get("kind") == "technology"
        ][:15]
        return {"temporal_trends": temporal, "topics": topics, "technology_signals": tech_repos}

    return await asyncio.to_thread(_compute)


@app.get("/api/v2/workspaces/{ws_id}/opportunities")
async def market_opportunities(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)

    def _compute():
        kg_gaps = kg.find_market_gaps(ws_id)
        clusters = cluster_complaints(records[:60], max_clusters=4)
        feature_matrix = kg.compute_competitor_feature_matrix(
            ws.get("monitored_features") or [],
            records,
            competitors=ws.get("competitors") or [],
        )
        with closing(connect()) as conn:
            invs = conn.execute(
                "SELECT id, objective, recommendations_json, created_at FROM investigations WHERE workspace_id=? AND status='completed' ORDER BY id DESC LIMIT 5",
                (ws_id,),
            ).fetchall()
        inv_recs = []
        for row in invs:
            for rec in json.loads(row["recommendations_json"] or "[]"):
                inv_recs.append({"investigation_id": row["id"], "objective": row["objective"], **rec})
        return {
            "kg_gaps": kg_gaps,
            "complaint_clusters": clusters,
            "feature_matrix": feature_matrix,
            "investigation_recommendations": inv_recs[:15],
        }

    return await asyncio.to_thread(_compute)


@app.get("/api/v2/workspaces/{ws_id}/lab")
async def decision_lab(
    ws_id: int,
    q: str = "",
    kind: str | None = None,
    after: str | None = None,
    user: dict[str, Any] = Depends(get_current_user),
):
    require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)

    def _compute():
        anomalies = detect_price_anomalies(records)
        correlations = compute_correlations(records)
        rag_result = None
        if q.strip():
            rag_result = rag.hybrid_search(
                ws_id,
                q.strip(),
                records,
                kinds={kind} if kind else None,
                after=after or None,
                limit=8,
                decompose=True,
            )
        return {"price_anomalies": anomalies[:20], "correlations": correlations, "rag_search": rag_result}

    return await asyncio.to_thread(_compute)


@app.get("/api/v2/workspaces/{ws_id}/graph")
def get_knowledge_graph(
    ws_id: int,
    node_type: str | None = None,
    q: str | None = None,
    limit: int = Query(default=100, ge=10, le=300),
    user: dict[str, Any] = Depends(get_current_user),
):
    require_workspace(ws_id, user)
    return kg.export_graph(ws_id, node_type=node_type or None, query=q or None, limit=limit)


@app.post("/api/v2/workspaces/{ws_id}/graph/rebuild")
async def rebuild_knowledge_graph(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    records = load_workspace_records(ws_id)
    return await asyncio.to_thread(kg.build_workspace_graph, ws_id, ws, records)


# ---------- Autonomous Investigations & Agent Operations Centre ----------

class InvestigationBody(BaseModel):
    objective: str = Field(min_length=5, max_length=2000)
    max_rounds: int = Field(default=2, ge=1, le=3)
    enable_live_acquisition: bool = True
    async_run: bool = True


def _serialize_investigation(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "workspace_id": row["workspace_id"],
        "objective": row["objective"],
        "status": row["status"],
        "mode": row["mode"],
        "provider": json.loads(row["provider_json"] or "{}"),
        "plan": json.loads(row["plan_json"] or "[]"),
        "trace": json.loads(row["trace_json"] or "[]"),
        "findings": json.loads(row["findings_json"] or "[]"),
        "gaps": json.loads(row["gaps_json"] or "[]"),
        "conflicts": json.loads(row["conflicts_json"] or "[]"),
        "analysis": json.loads(row["analysis_json"] or "[]"),
        "recommendations": json.loads(row["recommendations_json"] or "[]"),
        "checkpoint": json.loads(row["checkpoint_json"] or "{}"),
        "report_markdown": row["report_markdown"],
        "trigger_type": row["trigger_type"],
        "trigger_event_id": row["trigger_event_id"],
        "elapsed_ms": row["elapsed_ms"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


@app.post("/api/v2/workspaces/{ws_id}/investigations")
async def start_investigation(ws_id: int, body: InvestigationBody, user: dict[str, Any] = Depends(get_current_user)):
    ws = require_workspace(ws_id, user)
    safe_obj = sanitize_untrusted_text(body.objective, 1800)["text"]
    ts = now_iso()
    with closing(connect()) as conn, conn:
        inv_id = conn.execute(
            """
            INSERT INTO investigations(workspace_id, user_id, objective, status, mode, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?)
            """,
            (ws_id, user["id"], safe_obj, "queued", "autonomous", ts, ts),
        ).lastrowid
    creds = _user_credentials(user["id"])
    queue_pos = runtime.enqueue_investigation(inv_id)

    def _run():
        try:
            run_autonomous_investigation(
                ws_id,
                safe_obj,
                ws,
                investigation_id=inv_id,
                user_credentials=creds,
                max_rounds=body.max_rounds,
                enable_live_acquisition=body.enable_live_acquisition,
                enable_verification_loop=True,
                use_llm=True,
            )
        except Exception as exc:
            with closing(connect()) as conn, conn:
                conn.execute(
                    "UPDATE investigations SET status='failed', report_markdown=?, updated_at=? WHERE id=?",
                    (f"Investigation failed: {type(exc).__name__}: {exc}", now_iso(), inv_id),
                )

    if body.async_run:
        asyncio.create_task(asyncio.to_thread(_run))
        return {"investigation_id": inv_id, "status": "queued", "queue_position": queue_pos}
    await asyncio.to_thread(_run)
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM investigations WHERE id=?", (inv_id,)).fetchone()
    return _serialize_investigation(row)


@app.get("/api/v2/workspaces/{ws_id}/investigations")
def list_investigations(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM investigations WHERE workspace_id=? ORDER BY id DESC LIMIT 30", (ws_id,)).fetchall()
    return {"investigations": [_serialize_investigation(r) for r in rows]}


@app.get("/api/v2/investigations/{inv_id}")
def get_investigation(inv_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM investigations WHERE id=?", (inv_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Investigation not found")
    require_workspace(row["workspace_id"], user)
    return _serialize_investigation(row)


@app.get("/api/v2/investigations/{inv_id}/stream")
async def stream_investigation(inv_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT workspace_id FROM investigations WHERE id=?", (inv_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Investigation not found")
    require_workspace(row["workspace_id"], user)

    async def event_gen():
        last_key = ""
        for _ in range(300):
            with closing(connect()) as conn:
                cur = conn.execute("SELECT * FROM investigations WHERE id=?", (inv_id,)).fetchone()
            if not cur:
                break
            payload = _serialize_investigation(cur)
            key = f"{payload['status']}:{len(payload['trace'])}:{len(payload['findings'])}"
            if key != last_key:
                last_key = key
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            if payload["status"] not in ("running", "queued"):
                break
            await asyncio.sleep(0.8)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.post("/api/v2/investigations/{inv_id}/cancel")
def cancel_investigation(inv_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT workspace_id FROM investigations WHERE id=?", (inv_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Investigation not found")
    require_workspace(row["workspace_id"], user)
    with closing(connect()) as conn, conn:
        conn.execute("UPDATE investigations SET cancel_requested=1, updated_at=? WHERE id=?", (now_iso(), inv_id))
    return {"ok": True, "investigation_id": inv_id}


@app.get("/api/v2/investigations/{inv_id}/report")
def download_investigation_report(inv_id: int, format: str = "markdown", user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT * FROM investigations WHERE id=?", (inv_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Investigation not found")
    require_workspace(row["workspace_id"], user)
    data = _serialize_investigation(row)
    if format == "json":
        return PlainTextResponse(
            json.dumps(data, indent=2, ensure_ascii=False),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="marketmind-investigation-{inv_id}.json"'},
        )
    return PlainTextResponse(
        data["report_markdown"] or "# Empty Report",
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="marketmind-investigation-{inv_id}.md"'},
    )


# ---------- Monitoring & Alerts ----------

class MonitoringRuleBody(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    rule_type: str = Field(pattern="^(emerging_complaint|sentiment_shift|price_change|new_announcement|topic_spike|availability_change)$")
    threshold: float = Field(default=3, ge=1, le=1000)
    aspect: str = Field(default="", max_length=60)
    keyword: str = Field(default="", max_length=80)
    cooldown_minutes: int = Field(default=60, ge=1, le=10080)


@app.get("/api/v2/workspaces/{ws_id}/monitoring/rules")
def list_monitoring_rules(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM monitoring_rules WHERE workspace_id=? ORDER BY id DESC", (ws_id,)).fetchall()
    return {
        "rules": [
            {
                "id": r["id"],
                "workspace_id": r["workspace_id"],
                "name": r["name"],
                "rule_type": r["rule_type"],
                "config": json.loads(r["config_json"] or "{}"),
                "enabled": bool(r["enabled"]),
                "cooldown_minutes": r["cooldown_minutes"],
                "last_triggered_at": r["last_triggered_at"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    }


@app.post("/api/v2/workspaces/{ws_id}/monitoring/rules")
def create_monitoring_rule(ws_id: int, body: MonitoringRuleBody, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    cfg = {"threshold": body.threshold, "min_count": int(body.threshold), "aspect": body.aspect, "keyword": body.keyword}
    with closing(connect()) as conn, conn:
        rid = conn.execute(
            "INSERT INTO monitoring_rules(workspace_id, name, rule_type, config_json, enabled, cooldown_minutes, created_at) VALUES (?,?,?,?,1,?,?)",
            (ws_id, body.name.strip(), body.rule_type, json.dumps(cfg), body.cooldown_minutes, now_iso()),
        ).lastrowid
    return {"id": rid, "name": body.name.strip(), "rule_type": body.rule_type, "config": cfg}


class RuleToggleBody(BaseModel):
    enabled: bool


@app.patch("/api/v2/monitoring/rules/{rule_id}")
def toggle_rule(rule_id: int, body: RuleToggleBody, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT workspace_id FROM monitoring_rules WHERE id=?", (rule_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Rule not found")
    require_workspace(row["workspace_id"], user)
    with closing(connect()) as conn, conn:
        conn.execute("UPDATE monitoring_rules SET enabled=? WHERE id=?", (1 if body.enabled else 0, rule_id))
    return {"ok": True, "enabled": body.enabled}


@app.delete("/api/v2/monitoring/rules/{rule_id}")
def delete_rule(rule_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT workspace_id FROM monitoring_rules WHERE id=?", (rule_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Rule not found")
    require_workspace(row["workspace_id"], user)
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM monitoring_rules WHERE id=?", (rule_id,))
    return {"ok": True}


@app.post("/api/v2/workspaces/{ws_id}/monitoring/sweep")
async def manual_monitoring_sweep(ws_id: int, sync_sources: bool = False, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    return await asyncio.to_thread(run_monitoring_sweep, sync_sources=sync_sources)


class ControlledTestEventBody(BaseModel):
    rule_id: int | None = None
    event_type: str = "emerging_complaint"
    title: str = "Controlled Test Event: Battery & ANC Complaint Surge"
    objective: str | None = None


@app.post("/api/v2/workspaces/{ws_id}/monitoring/test-event")
async def trigger_test_event(ws_id: int, body: ControlledTestEventBody, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    return await asyncio.to_thread(
        trigger_controlled_test_event,
        ws_id,
        user["id"],
        rule_id=body.rule_id,
        event_type=body.event_type,
        title=body.title,
        objective=body.objective,
    )


@app.get("/api/v2/workspaces/{ws_id}/alerts")
def list_alerts(ws_id: int, user: dict[str, Any] = Depends(get_current_user)):
    require_workspace(ws_id, user)
    with closing(connect()) as conn:
        alerts = [
            {**dict(r), "evidence_ids": json.loads(r["evidence_ids_json"] or "[]"), "is_test_event": bool(r["is_test_event"]), "acknowledged": bool(r["acknowledged"])}
            for r in conn.execute("SELECT * FROM alerts WHERE workspace_id=? ORDER BY id DESC LIMIT 50", (ws_id,)).fetchall()
        ]
        events = [
            {**dict(r), "payload": json.loads(r["payload_json"] or "{}"), "is_test_event": bool(r["is_test_event"])}
            for r in conn.execute("SELECT * FROM monitoring_events WHERE workspace_id=? ORDER BY id DESC LIMIT 50", (ws_id,)).fetchall()
        ]
    return {"alerts": alerts, "events": events}


@app.post("/api/v2/alerts/{alert_id}/ack")
def acknowledge_alert(alert_id: int, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        row = conn.execute("SELECT workspace_id FROM alerts WHERE id=?", (alert_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Alert not found")
    require_workspace(row["workspace_id"], user)
    with closing(connect()) as conn, conn:
        conn.execute("UPDATE alerts SET acknowledged=1 WHERE id=?", (alert_id,))
    return {"ok": True}


# ---------- Evaluation Centre ----------

@app.get("/api/v2/evaluations")
def list_evaluations(user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        rows = conn.execute("SELECT * FROM evaluation_runs ORDER BY id DESC LIMIT 10").fetchall()
    return {
        "runs": [
            {"id": r["id"], "suite_name": r["suite_name"], "status": r["status"], "metrics": json.loads(r["metrics_json"]), "created_at": r["created_at"]}
            for r in rows
        ]
    }


class EvaluationRunBody(BaseModel):
    async_run: bool = False


@app.post("/api/v2/workspaces/{ws_id}/evaluations/run")
async def run_evaluations(
    ws_id: int,
    body: EvaluationRunBody | None = None,
    user: dict[str, Any] = Depends(get_current_user),
):
    ws = require_workspace(ws_id, user)
    creds = _user_credentials(user["id"])
    if body and body.async_run:
        with closing(connect()) as conn, conn:
            eval_id = conn.execute(
                "INSERT INTO evaluation_runs(suite_name, status, metrics_json, created_at) VALUES (?,?,?,?)",
                ("full_benchmark_v2", "running", "{}", now_iso()),
            ).lastrowid

        def _run_eval():
            try:
                run_full_evaluation_suite(ws_id, ws, user_credentials=creds, evaluation_id=eval_id)
            except Exception as exc:
                with closing(connect()) as conn, conn:
                    conn.execute(
                        "UPDATE evaluation_runs SET status='failed', metrics_json=? WHERE id=?",
                        (json.dumps({"error": f"{type(exc).__name__}: {exc}"}), eval_id),
                    )

        asyncio.create_task(asyncio.to_thread(_run_eval))
        return {"evaluation_id": eval_id, "status": "running"}
    return await asyncio.to_thread(run_full_evaluation_suite, ws_id, ws, user_credentials=creds)


# ---------- Settings & Encrypted Credential Vault ----------

class CredentialBody(BaseModel):
    provider: str = Field(pattern="^(gemini|openai|openai_base_url|youtube)$")
    label: str = Field(default="Default Key", max_length=80)
    api_key: str = Field(min_length=6, max_length=512)


class ProfileBody(BaseModel):
    profile: str = Field(pattern="^(lightweight|advanced)$")


@app.get("/api/v2/runtime/metrics")
def runtime_metrics(user: dict[str, Any] = Depends(get_current_user)):
    return runtime.get_runtime_snapshot()


@app.post("/api/v2/runtime/unload-models")
def runtime_unload_models(user: dict[str, Any] = Depends(get_current_user)):
    unloaded = runtime.unload_all_models()
    return {"unloaded": unloaded, "memory": runtime.get_memory_stats()}


@app.put("/api/v2/settings/profile")
def update_profile(body: ProfileBody, user: dict[str, Any] = Depends(get_current_user)):
    cfg = runtime.set_active_profile_name(body.profile)
    return {"profile": cfg, "memory": runtime.get_memory_stats()}


@app.get("/api/v2/settings/credentials")
def list_credentials(user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn:
        rows = conn.execute(
            "SELECT provider, label, masked_value, updated_at FROM credentials WHERE user_id=? ORDER BY provider",
            (user["id"],),
        ).fetchall()
    return {"credentials": [dict(r) for r in rows]}


@app.put("/api/v2/settings/credentials")
def save_credential(body: CredentialBody, user: dict[str, Any] = Depends(get_current_user)):
    enc = encrypt_secret(body.api_key.strip())
    masked = mask_secret(body.api_key.strip())
    with closing(connect()) as conn, conn:
        conn.execute(
            """
            INSERT INTO credentials(user_id, provider, label, encrypted_value, masked_value, updated_at)
            VALUES (?,?,?,?,?,?)
            ON CONFLICT(user_id, provider) DO UPDATE SET
                label=excluded.label, encrypted_value=excluded.encrypted_value,
                masked_value=excluded.masked_value, updated_at=excluded.updated_at
            """,
            (user["id"], body.provider, body.label.strip(), enc, masked, now_iso()),
        )
    return {"ok": True, "provider": body.provider, "masked_value": masked}


@app.delete("/api/v2/settings/credentials/{provider}")
def delete_credential(provider: str, user: dict[str, Any] = Depends(get_current_user)):
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM credentials WHERE user_id=? AND provider=?", (user["id"], provider))
    return {"ok": True}


@app.get("/api/v2/settings/system")
def system_settings(user: dict[str, Any] = Depends(get_current_user)):
    llm = LLMClient(user_credentials=_user_credentials(user["id"]))
    return {
        "profile": runtime.get_profile_config(),
        "provider_status": llm.provider_status_summary(),
        "runtime_metrics": runtime.get_runtime_snapshot(),
        "embedding_model_path": resolve_model_path("MARKET_EMBEDDING_MODEL"),
        "sentiment_model_path": resolve_model_path("MARKET_SENTIMENT_MODEL"),
        "planner_model_path": resolve_model_path("MARKET_PLANNER_MODEL"),
        "qdrant_dir": str(rag._qdrant_dir()),
        "db_path": str(connect().execute("PRAGMA database_list").fetchone()[2]),
    }
