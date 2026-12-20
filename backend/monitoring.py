"""Event-driven autonomous monitoring service with deduplication, rule evaluation, and triggered LangGraph investigations."""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta, timezone
from typing import Any

from backend import catalog, kg, rag
from backend.agents import run_autonomous_investigation
from backend.market_ml import aspect_sentiments, discover_topics, sentiment
from backend.security import now_iso
from backend.store import connect, load_workspace_records, upsert_records, workspace_row_to_dict


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _is_in_cooldown(rule_id: int, dedup_key: str, cooldown_minutes: int) -> bool:
    cutoff = (datetime.now(timezone.utc) - timedelta(minutes=max(1, cooldown_minutes))).isoformat()
    with closing(connect()) as conn:
        row = conn.execute(
            "SELECT id FROM monitoring_events WHERE rule_id=? AND dedup_key=? AND created_at>=? LIMIT 1",
            (rule_id, dedup_key, cutoff),
        ).fetchone()
    return row is not None


def evaluate_rule(rule: dict[str, Any], workspace: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Evaluate a monitoring rule against current workspace records. Returns event spec if triggered."""
    rule_type = rule["rule_type"]
    cfg = rule.get("config") or {}
    threshold = float(cfg.get("threshold", 15))

    if rule_type == "emerging_complaint":
        target_aspect = str(cfg.get("aspect") or "").lower().strip()
        min_count = int(cfg.get("min_count", max(2, int(threshold) if threshold < 20 else 2)))
        counts: Counter[str] = Counter()
        ev_ids: dict[str, list[str]] = {}
        for r in records:
            if r.get("kind") not in ("review", "discussion", "comment"):
                continue
            for asp in aspect_sentiments(str(r.get("text") or "")[:600]):
                if asp.get("label") == "negative":
                    a = asp["aspect"]
                    if not target_aspect or a == target_aspect:
                        counts[a] += 1
                        ev_ids.setdefault(a, []).append(str(r["id"]))
        if not counts:
            return None
        top_aspect, count = counts.most_common(1)[0]
        if count >= min_count:
            dedup = hashlib.sha256(f"{rule['id']}:complaint:{top_aspect}:{count // max(min_count,1)}".encode()).hexdigest()[:24]
            return {
                "event_type": "emerging_complaint",
                "dedup_key": dedup,
                "severity": "high" if count >= min_count * 2 else "medium",
                "title": f"Emerging complaint spike: {top_aspect}",
                "summary": f"Detected {count} negative evidence records mentioning '{top_aspect}' (threshold={min_count}).",
                "objective": f"Investigate recurring customer complaints about {top_aspect} in {workspace.get('product_category', 'target market')} and identify engineering or positioning fixes.",
                "evidence_ids": ev_ids[top_aspect][:10],
                "payload": {"aspect": top_aspect, "count": count, "threshold": min_count},
            }

    elif rule_type == "sentiment_shift":
        reviews = [r for r in records if r.get("kind") in ("review", "discussion", "comment")][:80]
        if len(reviews) < 3:
            return None
        neg = sum(1 for r in reviews if sentiment(str(r.get("text") or "")[:400]).get("label") == "negative")
        neg_pct = round(100.0 * neg / len(reviews), 1)
        if neg_pct >= threshold:
            dedup = hashlib.sha256(f"{rule['id']}:sentiment:{int(neg_pct // 5)}".encode()).hexdigest()[:24]
            return {
                "event_type": "sentiment_shift",
                "dedup_key": dedup,
                "severity": "high" if neg_pct >= 50 else "medium",
                "title": f"Negative sentiment ratio at {neg_pct}%",
                "summary": f"Negative sentiment across {len(reviews)} sampled customer records reached {neg_pct}% (threshold={threshold}%).",
                "objective": f"Diagnose drivers of {neg_pct}% negative customer sentiment in {workspace.get('product_category', '')}.",
                "evidence_ids": [str(r["id"]) for r in reviews[:8]],
                "payload": {"negative_pct": neg_pct, "sample_size": len(reviews), "threshold": threshold},
            }

    elif rule_type == "price_change":
        dated_prices = [r for r in records if isinstance(r.get("price"), (int, float)) and r.get("price") > 0 and not r.get("historical")]
        if len(dated_prices) >= 2:
            vals = [float(r["price"]) for r in dated_prices]
            med = sorted(vals)[len(vals) // 2]
            latest = vals[0]
            pct = abs((latest - med) / med * 100.0) if med else 0.0
            if pct >= threshold:
                dedup = hashlib.sha256(f"{rule['id']}:price:{round(latest,2)}".encode()).hexdigest()[:24]
                return {
                    "event_type": "price_change",
                    "dedup_key": dedup,
                    "severity": "high",
                    "title": f"Observed price shift of {round(pct, 1)}%",
                    "summary": f"Observed non-historical price {latest} deviates {round(pct, 1)}% from median {med}.",
                    "objective": f"Investigate recent pricing movements and competitor positioning in {workspace.get('product_category', '')}.",
                    "evidence_ids": [str(r["id"]) for r in dated_prices[:6]],
                    "payload": {"latest": latest, "median": med, "pct_change": round(pct, 2)},
                }

    elif rule_type == "new_announcement":
        competitor_kw = str(cfg.get("keyword") or "").lower().strip()
        days_window = int(cfg.get("days", 45))
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days_window)).date().isoformat()
        recent = [
            r for r in records
            if r.get("kind") in ("announcement", "news")
            and r.get("date")
            and str(r.get("date"))[:10] >= cutoff
            and (not competitor_kw or competitor_kw in (str(r.get("title", "")) + " " + str(r.get("text", ""))).lower())
        ]
        if recent:
            top = recent[0]
            dedup = hashlib.sha256(f"{rule['id']}:announce:{top['id']}".encode()).hexdigest()[:24]
            return {
                "event_type": "new_announcement",
                "dedup_key": dedup,
                "severity": "medium",
                "title": f"New market announcement: {str(top.get('title', ''))[:80]}",
                "summary": f"Detected {len(recent)} recent announcements since {cutoff}.",
                "objective": f"Analyze recent competitor announcements including '{str(top.get('title', ''))[:100]}' and competitive impact.",
                "evidence_ids": [str(r["id"]) for r in recent[:6]],
                "payload": {"count": len(recent), "latest_date": top.get("date"), "since": cutoff},
            }

    elif rule_type == "topic_spike":
        topics = discover_topics(records[:120], max_topics=4)
        min_mentions = int(cfg.get("min_count", max(5, int(threshold))))
        if topics and topics[0]["count"] >= min_mentions:
            top = topics[0]
            dedup = hashlib.sha256(f"{rule['id']}:topic:{','.join(top['terms'][:3])}".encode()).hexdigest()[:24]
            return {
                "event_type": "topic_spike",
                "dedup_key": dedup,
                "severity": "medium",
                "title": f"Topic frequency surge: {', '.join(top['terms'][:3])}",
                "summary": f"Topic cluster ({', '.join(top['terms'][:4])}) reached {top['count']} records.",
                "objective": f"Investigate emerging market topic '{', '.join(top['terms'][:3])}' in {workspace.get('product_category', '')}.",
                "evidence_ids": top["evidence"][:8],
                "payload": {"terms": top["terms"], "count": top["count"]},
            }

    elif rule_type == "availability_change":
        avail_records = [
            r for r in records
            if re_avail_match(r)
        ]
        if avail_records:
            dedup = hashlib.sha256(f"{rule['id']}:avail:{avail_records[0]['id']}".encode()).hexdigest()[:24]
            return {
                "event_type": "availability_change",
                "dedup_key": dedup,
                "severity": "medium",
                "title": f"Availability notice in {len(avail_records)} records",
                "summary": f"Detected availability/stock mentions across {len(avail_records)} tracked records.",
                "objective": "Verify product stock availability signals and supply chain implications.",
                "evidence_ids": [str(r["id"]) for r in avail_records[:6]],
                "payload": {"count": len(avail_records)},
            }
    return None


def re_avail_match(r: dict[str, Any]) -> bool:
    txt = (str(r.get("title") or "") + " " + str(r.get("text") or "")).lower()
    return any(p in txt for p in ("out of stock", "currently unavailable", "discontinued", "backorder"))


def record_event_and_investigate(
    workspace_id: int,
    user_id: int,
    rule_id: int | None,
    event_spec: dict[str, Any],
    *,
    is_test_event: bool = False,
    origin: str = "market_sync",
    enable_live_acquisition: bool = False,
) -> dict[str, Any]:
    """Persist monitoring event, execute autonomous LangGraph investigation, verify evidence, and emit alert."""
    ts = now_iso()
    with closing(connect()) as conn, conn:
        ws_row = conn.execute("SELECT * FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
        if not ws_row:
            raise ValueError("Unknown workspace")
        workspace = workspace_row_to_dict(ws_row)
        inv_id = conn.execute(
            """
            INSERT INTO investigations(workspace_id, user_id, objective, status, mode, trigger_type, created_at, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (
                workspace_id,
                user_id,
                event_spec["objective"],
                "running",
                "autonomous_monitoring",
                "controlled_test_event" if is_test_event else "monitoring_event",
                ts,
                ts,
            ),
        ).lastrowid
        ev_id = conn.execute(
            """
            INSERT INTO monitoring_events(
                workspace_id, rule_id, event_type, origin, is_test_event, dedup_key,
                summary, payload_json, investigation_id, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                workspace_id,
                rule_id,
                event_spec["event_type"],
                origin,
                1 if is_test_event else 0,
                event_spec["dedup_key"],
                event_spec["summary"],
                json.dumps(event_spec.get("payload") or {}, ensure_ascii=False),
                inv_id,
                ts,
            ),
        ).lastrowid
        conn.execute("UPDATE investigations SET trigger_event_id=? WHERE id=?", (ev_id, inv_id))

    result = run_autonomous_investigation(
        workspace_id,
        event_spec["objective"],
        workspace,
        investigation_id=inv_id,
        max_rounds=2,
        max_tool_calls=30,
        max_seconds=300.0,
        enable_live_acquisition=enable_live_acquisition,
        enable_verification_loop=True,
    )

    verified_ids = [f["id"] for f in result.get("findings", [])][:12] or event_spec.get("evidence_ids", [])
    with closing(connect()) as conn, conn:
        alert_id = conn.execute(
            """
            INSERT INTO alerts(
                workspace_id, rule_id, event_id, investigation_id, severity,
                title, message, evidence_ids_json, is_test_event, created_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?)
            """,
            (
                workspace_id,
                rule_id,
                ev_id,
                inv_id,
                event_spec.get("severity", "medium"),
                ("[CONTROLLED TEST] " if is_test_event else "") + event_spec["title"],
                event_spec["summary"] + (f" Verified {len(result.get('findings', []))} citations." if result.get("findings") else ""),
                json.dumps(verified_ids),
                1 if is_test_event else 0,
                now_iso(),
            ),
        ).lastrowid
        if rule_id:
            conn.execute("UPDATE monitoring_rules SET last_triggered_at=? WHERE id=?", (now_iso(), rule_id))

    return {
        "event_id": ev_id,
        "alert_id": alert_id,
        "investigation_id": inv_id,
        "is_test_event": is_test_event,
        "origin": origin,
        "verified_findings": len(result.get("findings", [])),
        "status": result.get("status"),
    }


def run_monitoring_sweep(*, sync_sources: bool = False) -> dict[str, Any]:
    """Evaluate all enabled monitoring rules across workspaces with deduplication."""
    triggered = []
    checked = 0
    with closing(connect()) as conn:
        rules = conn.execute("SELECT * FROM monitoring_rules WHERE enabled=1").fetchall()
        ws_cache = {
            r["id"]: workspace_row_to_dict(r)
            for r in conn.execute("SELECT * FROM workspaces").fetchall()
        }

    for row in rules:
        checked += 1
        ws_id = row["workspace_id"]
        ws = ws_cache.get(ws_id)
        if not ws:
            continue
        if sync_sources:
            try:
                dyn = catalog.query_dynamic_sources(ws.get("product_category") or "wireless earbuds", max_per_source=5)
                if dyn["records"]:
                    upsert_records(ws_id, dyn["records"])
                    rag.index_records(ws_id, dyn["records"])
                    kg.build_workspace_graph(ws_id, ws, load_workspace_records(ws_id))
            except Exception:
                pass
        records = load_workspace_records(ws_id)
        rule = {
            "id": row["id"],
            "workspace_id": ws_id,
            "name": row["name"],
            "rule_type": row["rule_type"],
            "config": json.loads(row["config_json"] or "{}"),
            "cooldown_minutes": row["cooldown_minutes"],
        }
        event_spec = evaluate_rule(rule, ws, records)
        if not event_spec:
            continue
        if _is_in_cooldown(rule["id"], event_spec["dedup_key"], rule["cooldown_minutes"]):
            continue
        outcome = record_event_and_investigate(
            ws_id,
            ws["owner_id"],
            rule["id"],
            event_spec,
            is_test_event=False,
            origin="market_sync",
            enable_live_acquisition=False,
        )
        triggered.append(outcome)
    return {"checked_rules": checked, "triggered": triggered, "timestamp": now_iso()}


def trigger_controlled_test_event(
    workspace_id: int,
    user_id: int,
    *,
    rule_id: int | None = None,
    event_type: str = "emerging_complaint",
    title: str = "Controlled Test Event: Battery & ANC Complaint Surge",
    summary: str = "Controlled test signal injected to verify autonomous monitoring, LangGraph investigation, verification, and alerting.",
    objective: str | None = None,
) -> dict[str, Any]:
    """Execute a clearly labeled controlled test event through the real monitoring & investigation pipeline."""
    with closing(connect()) as conn:
        ws_row = conn.execute("SELECT * FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
        if not ws_row:
            raise ValueError("Unknown workspace")
        ws = workspace_row_to_dict(ws_row)
    dedup_key = f"test:{workspace_id}:{rule_id or 0}:{now_iso()}"
    spec = {
        "event_type": event_type,
        "dedup_key": dedup_key,
        "severity": "medium",
        "title": title,
        "summary": summary,
        "objective": objective or f"Investigate emerging battery and noise cancellation complaints in {ws.get('product_category', 'wireless earbuds')} and verify supporting evidence.",
        "evidence_ids": [],
        "payload": {"controlled_test": True, "injected_at": now_iso()},
    }
    return record_event_and_investigate(
        workspace_id,
        user_id,
        rule_id,
        spec,
        is_test_event=True,
        origin="controlled_test",
        enable_live_acquisition=False,
    )


async def monitoring_worker(interval_seconds: int = 900) -> None:
    """Persistent asyncio background scheduler for autonomous market monitoring."""
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await asyncio.to_thread(run_monitoring_sweep, sync_sources=True)
        except Exception:
            pass
