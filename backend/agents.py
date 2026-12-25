"""Genuine LangGraph multi-agent orchestration and open-ended autonomous deep research engine."""
from __future__ import annotations

import json
import math
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict
from urllib.parse import urlsplit

from langgraph.graph import END, START, StateGraph

from backend import catalog, kg, rag, runtime
from backend.llm import LLMClient, SUPPORTED_ROLES, fallback_deterministic_plan
from backend.market_ml import (
    analyze_temporal_trends,
    aspect_sentiments,
    cluster_complaints,
    compute_correlations,
    detect_price_anomalies,
    discover_topics,
    resolve_entities,
    sentiment,
)
from backend.security import check_tool_permission, now_iso, sanitize_untrusted_text
from backend.store import connect, load_workspace_records, upsert_records


class InvestigationCancelled(Exception):
    pass


class BudgetExhausted(Exception):
    pass


class AgentState(TypedDict, total=False):
    investigation_id: int
    workspace_id: int
    objective: str
    profile: dict[str, Any]
    round: int
    max_rounds: int
    provider: dict[str, Any]
    plan: list[dict[str, str]]
    tasks: list[dict[str, str]]
    discovery: dict[str, Any]
    acquisition_log: list[dict[str, Any]]
    candidates: list[dict[str, Any]]
    specialist_outputs: dict[str, Any]
    findings: list[dict[str, Any]]
    gaps: list[str]
    conflicts: list[dict[str, Any]]
    numeric_checks: list[dict[str, Any]]
    analysis: list[dict[str, Any]]
    opportunities: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    executive_summary: str
    trace: list[dict[str, Any]]
    completed_stage: str
    tool_calls: int
    started_monotonic: float


STOP_WORDS = set("the and for with this that are from market research investigate compare identify customer product features about have more which what into than evidence".split())


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", str(text or "").lower()) if w not in STOP_WORDS}


def _excerpt(question: str, record: dict[str, Any]) -> str:
    text = f"{record.get('title', '')}. {record.get('text', '')}".strip()
    if not text:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    q_words = _keywords(question)
    best = max(sentences, key=lambda s: len(_keywords(s) & q_words), default="")
    if not best:
        best = sentences[0] if sentences else text
    return best[:480].strip()


def _role_kinds(role: str) -> set[str] | None:
    return {
        "customer_sentiment": {"review", "discussion", "comment"},
        "pricing_intelligence": {"product", "offer"},
        "product_intelligence": {"product", "review", "announcement"},
        "competitor_intelligence": {"product", "announcement", "news", "discussion"},
        "trend_discovery": {"news", "announcement", "discussion", "technology"},
        "market_gap": {"review", "discussion", "product", "news"},
        "market_discovery": None,
    }.get(role)


def _verify_candidate(candidate: dict[str, Any], original: dict[str, Any] | None) -> bool:
    if not original or not candidate.get("quote"):
        return False
    url = str(original.get("url") or "")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    if candidate.get("url") != url:
        return False
    full_text = f"{original.get('title', '')}. {original.get('text', '')}".strip()
    if candidate["quote"] not in full_text:
        return False
    if original.get("source_sha256") and original.get("source_url"):
        return catalog.verify_record(original)
    return True


def _persist_checkpoint(investigation_id: int | None, state: dict[str, Any], status: str = "running") -> None:
    if not investigation_id:
        return
    compact_state = {
        "completed_stage": state.get("completed_stage"),
        "round": state.get("round", 1),
        "plan": state.get("plan", []),
        "provider": state.get("provider", {}),
        "gaps": state.get("gaps", []),
        "tool_calls": state.get("tool_calls", 0),
    }
    with closing(connect()) as conn, conn:
        conn.execute(
            """
            UPDATE investigations
            SET status=?, provider_json=?, plan_json=?, trace_json=?, findings_json=?,
                gaps_json=?, conflicts_json=?, analysis_json=?, recommendations_json=?,
                checkpoint_json=?, updated_at=?
            WHERE id=?
            """,
            (
                status,
                json.dumps(state.get("provider", {}), ensure_ascii=False),
                json.dumps(state.get("plan", []), ensure_ascii=False),
                json.dumps(state.get("trace", []), ensure_ascii=False),
                json.dumps(state.get("findings", []), ensure_ascii=False),
                json.dumps(state.get("gaps", []), ensure_ascii=False),
                json.dumps(state.get("conflicts", []), ensure_ascii=False),
                json.dumps(state.get("analysis", []), ensure_ascii=False),
                json.dumps(state.get("recommendations", []), ensure_ascii=False),
                json.dumps(compact_state, ensure_ascii=False),
                now_iso(),
                investigation_id,
            ),
        )


def _is_cancelled(investigation_id: int | None, cancel_fn: Callable[[], bool] | None) -> bool:
    if cancel_fn and cancel_fn():
        return True
    if investigation_id:
        with closing(connect()) as conn:
            row = conn.execute("SELECT cancel_requested FROM investigations WHERE id=?", (investigation_id,)).fetchone()
            if row and row["cancel_requested"]:
                return True
    return False


def _render_markdown_report(result: dict[str, Any], workspace: dict[str, Any]) -> str:
    lines = [
        f"# MarketMind AI Competitive Intelligence Report",
        f"**Workspace:** {workspace.get('name', 'Workspace')} ({workspace.get('product_category', '')})",
        f"**Company:** {workspace.get('company_name') or 'N/A'} | **Target Market:** {workspace.get('target_market') or 'Global'}",
        f"**Objective:** {result.get('objective', '')}",
        f"**Generated:** {now_iso()}",
        f"**Orchestration Mode:** {(result.get('provider') or {}).get('mode', 'unknown')} | **Model:** {(result.get('provider') or {}).get('model') or 'None (deterministic fallback)'}",
        "",
    ]
    if result.get("executive_summary"):
        lines.extend(["## Executive Synthesis", result["executive_summary"], ""])
    lines.append("## Strategic Recommendations")
    for rec in result.get("recommendations", []):
        ev = ", ".join(rec.get("evidence_ids", [])[:8])
        lines.append(f"- **[{rec.get('role', 'strategy')}]** {rec.get('action', '')} _(Evidence: {ev})_")
    lines.append("")
    lines.append("## Market Opportunities")
    for opp in result.get("opportunities", []):
        lines.append(f"- **{opp.get('title', opp.get('opportunity', ''))}** — {opp.get('rationale', '')} (Evidence IDs: {', '.join(opp.get('evidence_ids', [])[:6])})")
    lines.append("")
    lines.append("## Quantified Analysis & ML Signals")
    for item in result.get("analysis", []):
        lines.append(f"- `{item.get('measure', 'metric')}`: {json.dumps(item, ensure_ascii=False)}")
    lines.append("")
    if result.get("conflicts"):
        lines.append("## Detected Contradictions & Data Conflicts")
        for c in result["conflicts"]:
            lines.append(f"- {json.dumps(c, ensure_ascii=False)}")
        lines.append("")
    lines.append("## Verified Evidence Citations")
    for f in result.get("findings", []):
        hist = " [HISTORICAL]" if (f.get("provenance") or {}).get("historical") else ""
        lines.append(
            f"- **{f['id']}** ({f.get('source', 'source')}, date={f.get('date') or 'undated'}{hist}): "
            f"\"{f.get('quote', '')[:240]}\" — {f.get('url', '')}"
        )
    return "\n".join(lines)


def run_autonomous_investigation(
    workspace_id: int,
    objective: str,
    workspace: dict[str, Any],
    *,
    investigation_id: int | None = None,
    user_credentials: dict[str, str] | None = None,
    max_rounds: int = 2,
    max_tool_calls: int = 40,
    max_seconds: float = 360.0,
    enable_live_acquisition: bool = True,
    enable_verification_loop: bool = True,
    use_llm: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    cancel_fn: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Execute full LangGraph multi-agent competitive intelligence investigation with queue gating & model lifecycle."""
    slot_id = int(investigation_id or id(objective))
    runtime.acquire_investigation_slot(slot_id)
    if investigation_id:
        with closing(connect()) as conn, conn:
            conn.execute("UPDATE investigations SET status='running', updated_at=? WHERE id=? AND status='queued'", (now_iso(), investigation_id))
    started_total = time.perf_counter()
    max_rounds = max(1, min(3, int(max_rounds)))
    llm = LLMClient(user_credentials=user_credentials) if use_llm else None
    records = load_workspace_records(workspace_id)
    catalog_map: dict[str, dict[str, Any]] = {str(r["id"]): r for r in records}
    trace: list[dict[str, Any]] = []
    tool_counter = {"count": 0}

    def check_budget_and_cancel() -> None:
        if _is_cancelled(investigation_id, cancel_fn):
            raise InvestigationCancelled("Investigation cancelled by user")
        if (time.perf_counter() - started_total) > max_seconds:
            raise BudgetExhausted(f"Exceeded time budget ({max_seconds}s)")
        if tool_counter["count"] >= max_tool_calls:
            raise BudgetExhausted(f"Exceeded tool call budget ({max_tool_calls})")

    def emit(agent: str, tool: str, started: float, **details: Any) -> None:
        tool_counter["count"] += 1
        item = {
            "agent": agent,
            "tool": tool,
            "time": now_iso(),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            **details,
        }
        trace.append(item)
        if investigation_id:
            with closing(connect()) as conn, conn:
                conn.execute(
                    "UPDATE investigations SET trace_json=?, updated_at=? WHERE id=?",
                    (json.dumps(trace, ensure_ascii=False), now_iso(), investigation_id),
                )
        if on_event:
            on_event(item)

    def wrap_node(name: str, fn: Callable[[AgentState], dict[str, Any]]):
        def _call(state: AgentState) -> dict[str, Any]:
            check_budget_and_cancel()
            out = fn(state)
            out["trace"] = list(trace)
            out["completed_stage"] = name
            out["tool_calls"] = tool_counter["count"]
            _persist_checkpoint(investigation_id, {**state, **out}, status="running")
            return out
        return _call

    # 1. Supervisor & Planning Agent
    def supervisor_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        check_tool_permission("supervisor", "plan_tasks")
        provider_info: dict[str, Any] = {"mode": "deterministic", "model": None, "tokens": {}, "cost_usd": 0.0}
        tasks: list[dict[str, str]]
        if llm and llm.available:
            try:
                planned = llm.plan_research(objective, workspace)
                tasks = planned["tasks"]
                provider_info = {
                    "mode": llm.provider_name,
                    "model": llm.model_name,
                    "tokens": dict(llm.usage),
                    "cost_usd": round(float(llm.usage.get("cost_usd", 0.0)), 6),
                }
            except Exception as exc:
                tasks = fallback_deterministic_plan(objective, workspace)
                provider_info["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        else:
            tasks = fallback_deterministic_plan(objective, workspace)
            provider_info["fallback_reason"] = "No LLM provider available"
        emit("supervisor", "plan_tasks", started, mode=provider_info["mode"], model=provider_info["model"], task_count=len(tasks))
        return {"plan": tasks, "tasks": tasks, "round": 1, "provider": provider_info, "candidates": [], "findings": [], "specialist_outputs": {}}

    # 2. Market Discovery & Data Acquisition Agent
    def discovery_acquisition_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        check_tool_permission("market_discovery", "discover_sources")
        cat = str(workspace.get("product_category") or "").strip()
        comps = [str(c.get("name") if isinstance(c, dict) else c) for c in (workspace.get("competitors") or [])]
        discovery_info = {
            "existing_records": len(catalog_map),
            "category": cat,
            "competitors": comps,
            "sources_present": sorted({str(r.get("source") or r.get("source_name") or "") for r in catalog_map.values()}),
        }
        emit("market_discovery", "discover_sources", started, existing_records=len(catalog_map), sources=len(discovery_info["sources_present"]))

        acq_logs: list[dict[str, Any]] = []
        # Trigger live acquisition if enabled and either local workspace is empty/small OR objective mentions specific dynamic terms/competitors
        if enable_live_acquisition and (len(catalog_map) < 25 or any(t["role"] in ("trend_discovery", "competitor_intelligence") for t in state["tasks"])):
            acq_started = time.perf_counter()
            check_tool_permission("data_acquisition", "ingest_connector")
            # Build focused search query from objective + workspace category
            query_terms = [t.get("search_query", "") for t in state["tasks"][:2]]
            q = " ".join([cat] + query_terms[:1]).strip() or objective[:80]
            try:
                dyn = catalog.query_dynamic_sources(q, max_per_source=8)
                new_recs = []
                for r in dyn["records"]:
                    rid = str(r["id"])
                    if rid not in catalog_map:
                        catalog_map[rid] = r
                        new_recs.append(r)
                if new_recs:
                    upsert_records(workspace_id, new_recs)
                    rag.index_records(workspace_id, new_recs)
                acq_logs.extend(dyn["statuses"])
                emit("data_acquisition", "ingest_connector", acq_started, query=q, fetched=len(dyn["records"]), added=len(new_recs))
            except Exception as exc:
                emit("data_acquisition", "ingest_connector", acq_started, error=f"{type(exc).__name__}: {exc}")
        return {"discovery": discovery_info, "acquisition_log": acq_logs}

    # 3. Parallel Specialized Agents
    def _retrieve_specialist(task: dict[str, str]) -> dict[str, Any]:
        started = time.perf_counter()
        role = task["role"]
        question = task["question"]
        kinds = _role_kinds(role)
        corpus = list(catalog_map.values())
        geo = workspace.get("target_market")
        geo_filter = geo if (geo and geo.lower() not in ("global", "worldwide", "all") and any(str(r.get("geography") or "").lower() == geo.lower() for r in corpus)) else None

        check_tool_permission(role, "rag_search")
        rag_res = rag.hybrid_search(
            workspace_id,
            question,
            corpus,
            kinds=kinds,
            geography=geo_filter if role == "pricing_intelligence" else None,
            limit=6,
            decompose=True,
        )
        hits = rag_res["results"]
        if len(hits) < 2:
            rag_res = rag.hybrid_search(workspace_id, question, corpus, kinds=kinds, limit=6, decompose=True)
            hits = rag_res["results"]

        cands: list[dict[str, Any]] = []
        for hit in hits:
            quote = _excerpt(question, hit)
            if quote:
                provenance = {
                    k: hit[k]
                    for k in ("source_url", "source_locator", "retrieved_at", "source_sha256", "historical", "price_status", "evidence_type")
                    if k in hit
                }
                cands.append({
                    "role": role,
                    "question": question,
                    "id": str(hit["id"]),
                    "title": str(hit.get("title") or ""),
                    "source": hit.get("source"),
                    "date": hit.get("date"),
                    "url": hit.get("url"),
                    "quote": quote,
                    "score": hit.get("score", 0.0),
                    "retrieval_method": hit.get("retrieval_method"),
                    "provenance": provenance,
                })

        hit_records = [catalog_map[c["id"]] for c in cands if c["id"] in catalog_map]
        extra_analysis: dict[str, Any] = {}
        # Run embedding-based entity resolution during the RAG phase while embedding model is warm
        if role == "product_intelligence" and hit_records:
            check_tool_permission(role, "entity_resolution")
            extra_analysis["entity_clusters"] = resolve_entities([r.get("title", "") for r in hit_records])[:5]

        return {
            "role": role,
            "started": started,
            "cands": cands,
            "hit_records": hit_records,
            "extra_analysis": extra_analysis,
            "ev_meta": {
                "agent": role,
                "tool": "rag_search",
                "subqueries": rag_res.get("subqueries", []),
                "method": rag_res.get("method"),
                "searched": rag_res.get("total_candidates", 0),
                "returned": len(cands),
            },
        }

    def _analyze_specialist(item: dict[str, Any]) -> None:
        role = item["role"]
        hit_records = item["hit_records"]
        extra_analysis = item["extra_analysis"]
        corpus = list(catalog_map.values())
        if role == "competitor_intelligence":
            check_tool_permission(role, "kg_neighbors")
            comps = [str(c.get("name") if isinstance(c, dict) else c) for c in (workspace.get("competitors") or [])]
            nbrs = []
            for comp in comps[:3]:
                nbrs.extend(kg.query_neighbors(workspace_id, comp, limit=5))
            extra_analysis["kg_relations"] = nbrs[:10]
        elif role == "pricing_intelligence":
            check_tool_permission(role, "price_anomaly_detection")
            extra_analysis["price_anomalies"] = detect_price_anomalies(corpus)[:5]
            check_tool_permission(role, "statistical_correlation")
            extra_analysis["correlations"] = compute_correlations(corpus)[:3]
        elif role == "customer_sentiment" and hit_records:
            check_tool_permission(role, "complaint_clustering")
            extra_analysis["complaint_clusters"] = cluster_complaints(hit_records or corpus, max_clusters=4)
        elif role == "trend_discovery":
            check_tool_permission(role, "temporal_trends")
            extra_analysis["temporal_trends"] = analyze_temporal_trends(corpus)
            check_tool_permission(role, "topic_discovery")
            extra_analysis["topics"] = discover_topics(hit_records or corpus, max_topics=4)
        elif role == "market_gap":
            check_tool_permission(role, "kg_find_gaps")
            extra_analysis["kg_gaps"] = kg.find_market_gaps(workspace_id)[:5]

    def specialists_node(state: AgentState) -> dict[str, Any]:
        candidates = list(state.get("candidates", []))
        spec_out = dict(state.get("specialist_outputs", {}))
        workers = 1 if runtime.get_profile_config().get("mutual_exclusion") else 3
        with ThreadPoolExecutor(max_workers=workers) as pool:
            retrieved = list(pool.map(_retrieve_specialist, state["tasks"]))
        for item in retrieved:
            check_budget_and_cancel()
            _analyze_specialist(item)
            ev_meta = item["ev_meta"]
            agent = ev_meta.pop("agent")
            tool = ev_meta.pop("tool")
            emit(agent, tool, item["started"], **ev_meta)
            candidates.extend(item["cands"])
            if item["extra_analysis"]:
                spec_out[agent] = item["extra_analysis"]
        return {"candidates": candidates, "specialist_outputs": spec_out}

    # 4. Evidence Verification Agent
    def verification_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        check_tool_permission("evidence_verification", "verify_archive_record")
        unique: dict[tuple[str, str], dict[str, Any]] = {}
        rejected = 0
        for cand in state.get("candidates", []):
            orig = catalog_map.get(cand["id"])
            if _verify_candidate(cand, orig):
                unique[(cand["role"], cand["id"])] = cand
            else:
                rejected += 1
        findings = list(unique.values())

        counts = Counter(f["role"] for f in findings)
        planned_roles = [t["role"] for t in state.get("plan", [])]
        gaps = sorted({r for r in planned_roles if counts[r] < 2})

        # Detect price contradictions on identical SKU+currency+date+geography
        check_tool_permission("evidence_verification", "detect_conflicts")
        price_buckets: dict[tuple[Any, ...], dict[str, float]] = {}
        sentiment_buckets: dict[str, set[str]] = {}
        for f in findings:
            rec = catalog_map.get(f["id"], {})
            if rec.get("product_id") and rec.get("date") and rec.get("currency") and rec.get("price") is not None:
                key = (rec["product_id"], rec["currency"], rec["date"], rec.get("geography"))
                price_buckets.setdefault(key, {})[f["id"]] = float(rec["price"])
            if rec.get("brand") and f["role"] == "customer_sentiment":
                lbl = sentiment(f["quote"][:300]).get("label")
                if lbl in ("positive", "negative"):
                    sentiment_buckets.setdefault(str(rec["brand"]), set()).add(lbl)

        conflicts = []
        for k, obs in price_buckets.items():
            if len(set(obs.values())) > 1:
                conflicts.append({
                    "type": "price_conflict",
                    "product_id": k[0],
                    "currency": k[1],
                    "date": k[2],
                    "geography": k[3],
                    "observations": obs,
                    "status": "unresolved price discrepancy",
                })
        for brand, labels in sentiment_buckets.items():
            if len(labels) > 1:
                conflicts.append({
                    "type": "mixed_customer_sentiment",
                    "brand": brand,
                    "labels": sorted(labels),
                    "status": "conflicting positive and negative evidence",
                })
        if any(c["type"] == "price_conflict" for c in conflicts) and "pricing_intelligence" not in gaps:
            gaps.append("pricing_intelligence")

        emit(
            "evidence_verification",
            "verify_archive_record",
            started,
            checked=len(state.get("candidates", [])),
            verified_unique=len(findings),
            rejected=rejected,
            gaps=gaps,
            conflicts=len(conflicts),
        )
        return {"findings": findings, "gaps": gaps, "conflicts": conflicts}

    # 5. Deep Research Agent (iterative follow-up loop)
    def deep_research_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        check_tool_permission("deep_research", "query_decompose")
        gaps = state.get("gaps") or []
        new_tasks: list[dict[str, str]] = []
        if llm and llm.available:
            try:
                gen = llm.generate_followup_queries(objective, gaps, len(state.get("findings", [])))
                new_tasks = gen["queries"]
            except Exception:
                new_tasks = []
        if not new_tasks:
            cat = str(workspace.get("product_category") or "")
            for role in gaps:
                new_tasks.append({
                    "role": role,
                    "question": f"{cat} {role.replace('_', ' ')} {objective[:150]}".strip(),
                    "search_query": f"{cat} {role.split('_')[0]}".strip()[:80],
                })

        if enable_live_acquisition:
            check_tool_permission("deep_research", "ingest_connector")
            for t in new_tasks[:2]:
                sq = t.get("search_query") or t["question"][:60]
                try:
                    dyn = catalog.query_dynamic_sources(sq, max_per_source=6)
                    added = [r for r in dyn["records"] if str(r["id"]) not in catalog_map]
                    for r in added:
                        catalog_map[str(r["id"])] = r
                    if added:
                        upsert_records(workspace_id, added)
                        rag.index_records(workspace_id, added)
                    emit("deep_research", "ingest_connector", started, query=sq, added=len(added))
                except Exception as exc:
                    emit("deep_research", "ingest_connector", started, query=sq, error=f"{type(exc).__name__}: {exc}")
        else:
            emit("deep_research", "query_decompose", started, followups=len(new_tasks))

        return {"tasks": new_tasks, "round": state.get("round", 1) + 1}

    # 6. Strategy Agent
    def strategy_node(state: AgentState) -> dict[str, Any]:
        started = time.perf_counter()
        check_tool_permission("strategy", "synthesize_strategy")
        findings = state.get("findings", [])
        spec_out = state.get("specialist_outputs", {})
        corpus = list(catalog_map.values())

        analysis: list[dict[str, Any]] = []
        recommendations: list[dict[str, Any]] = []
        opportunities: list[dict[str, Any]] = []

        # Sentiment & aspect analysis on verified customer findings
        sent_counts: Counter[tuple[str, str]] = Counter()
        sent_ids: dict[tuple[str, str], list[str]] = {}
        aspect_neg_ids: dict[str, set[str]] = {}
        for f in findings:
            if f["role"] in ("customer_sentiment", "market_gap"):
                res = sentiment(f["quote"][:400])
                lbl = res.get("label", "unknown")
                if lbl != "unknown":
                    key = (lbl, res["method"])
                    sent_counts[key] += 1
                    sent_ids.setdefault(key, []).append(f["id"])
                for asp in aspect_sentiments(f["quote"]):
                    if asp.get("label") == "negative":
                        aspect_neg_ids.setdefault(asp["aspect"], set()).add(f["id"])

        for (lbl, method), cnt in sent_counts.items():
            analysis.append({
                "measure": "verified_excerpt_sentiment",
                "label": lbl,
                "method": method,
                "count": cnt,
                "evidence_ids": sent_ids[(lbl, method)],
                "scope": "Retrieved and verified excerpts only.",
            })

        # Price stats separated strictly by (currency, geography, historical)
        price_buckets: dict[tuple[str, str, bool], list[tuple[float, str]]] = {}
        for f in findings:
            rec = catalog_map.get(f["id"], {})
            p = rec.get("price")
            if isinstance(p, (int, float)) and math.isfinite(p) and p > 0 and rec.get("currency"):
                bkey = (str(rec["currency"]), str(rec.get("geography") or "Unknown"), bool(rec.get("historical")))
                price_buckets.setdefault(bkey, []).append((float(p), f["id"]))

        for (currency, geo, hist), items in price_buckets.items():
            vals = [v for v, _ in items]
            analysis.append({
                "measure": "verified_listing_prices",
                "currency": currency,
                "geography": geo,
                "historical": hist,
                "price_status": "undated historical snapshot" if hist else "observed dated/current listing",
                "count": len(vals),
                "minimum": min(vals),
                "median": round(statistics.median(vals), 2),
                "maximum": max(vals),
                "evidence_ids": [i for _, i in items],
            })

        # Incorporate specialist ML outputs (anomalies, trends, correlations, KG gaps)
        for role, block in spec_out.items():
            if block.get("price_anomalies"):
                analysis.append({"measure": "price_anomalies", "count": len(block["price_anomalies"]), "items": block["price_anomalies"]})
            if block.get("correlations"):
                analysis.append({"measure": "statistical_correlations", "items": block["correlations"]})
            if block.get("temporal_trends") and block["temporal_trends"].get("status") == "measured":
                analysis.append({"measure": "temporal_trends", **block["temporal_trends"]})
            if block.get("complaint_clusters"):
                analysis.append({"measure": "complaint_clusters", "clusters": block["complaint_clusters"]})

        # Opportunities from aspect complaints & Knowledge Graph gaps
        for asp, ids in sorted(aspect_neg_ids.items(), key=lambda x: -len(x[1])):
            ev_ids = sorted(ids)
            opportunities.append({
                "title": f"Address recurring {asp} pain points",
                "aspect": asp,
                "mentions": len(ev_ids),
                "rationale": f"{len(ev_ids)} verified evidence passages raised negative {asp} feedback.",
                "evidence_ids": ev_ids,
            })
            recommendations.append({
                "role": "customer_sentiment",
                "action": f"Prioritize engineering and QA improvements for {asp}, validated directly against cited customer issues.",
                "evidence_ids": ev_ids,
                "priority": "high" if len(ev_ids) >= 2 else "medium",
            })

        for g in (spec_out.get("market_gap") or {}).get("kg_gaps", [])[:3]:
            if g.get("evidence_ids"):
                opportunities.append({
                    "title": g["opportunity"],
                    "mentions": g["complaint_count"],
                    "rationale": f"Knowledge Graph linked {g['complaint_count']} complaint records to this product gap.",
                    "evidence_ids": g["evidence_ids"][:10],
                })

        feature_matrix = kg.compute_competitor_feature_matrix(
            workspace.get("monitored_features") or [],
            corpus,
            competitors=workspace.get("competitors") or [],
        )
        if feature_matrix:
            analysis.append({"measure": "competitor_feature_matrix", "brands": feature_matrix[:8]})

        role_actions = {
            "market_discovery": "Expand active source monitoring for newly discovered ecosystems and discussions.",
            "competitor_intelligence": "Benchmark feature roadmap and messaging against cited competitor releases.",
            "product_intelligence": "Verify hardware/firmware specifications for the cited product clusters before positioning.",
            "pricing_intelligence": "Cross-check historical catalog price bands with current live merchant offers before setting MSRP.",
            "trend_discovery": "Track dated news/community velocity around emerging topics before committing R&D budget.",
            "market_gap": "Target the identified underserved requirements as primary differentiation hooks.",
        }
        for role in dict.fromkeys(t["role"] for t in state.get("plan", [])):
            ids = [f["id"] for f in findings if f["role"] == role]
            if ids and role in role_actions:
                recommendations.append({"role": role, "action": role_actions[role], "evidence_ids": ids[:8], "priority": "medium"})

        exec_summary = ""
        if llm and llm.available and findings:
            try:
                syn = llm.synthesize_brief(objective, findings, recommendations, state.get("conflicts", []))
                exec_summary = sanitize_untrusted_text(syn["summary"], 1200)["text"]
            except Exception:
                exec_summary = ""
        if not exec_summary and findings:
            exec_summary = (
                f"Verified {len(findings)} evidence records across {len({f['role'] for f in findings})} analytical dimensions "
                f"for objective '{objective[:120]}'. Identified {len(opportunities)} evidence-backed opportunities and "
                f"{len(state.get('conflicts', []))} data conflicts."
            )

        provider_info = dict(state.get("provider", {}))
        if llm:
            provider_info["tokens"] = dict(llm.usage)
            provider_info["cost_usd"] = round(float(llm.usage.get("cost_usd", 0.0)), 6)

        emit("strategy", "synthesize_strategy", started, recommendations=len(recommendations), opportunities=len(opportunities))
        return {
            "analysis": analysis,
            "opportunities": opportunities,
            "recommendations": recommendations,
            "executive_summary": exec_summary,
            "provider": provider_info,
        }

    # Build LangGraph StateGraph
    graph = StateGraph(AgentState)
    graph.add_node("supervisor", wrap_node("supervisor", supervisor_node))
    graph.add_node("discovery_acquisition", wrap_node("discovery_acquisition", discovery_acquisition_node))
    graph.add_node("specialists", wrap_node("specialists", specialists_node))
    graph.add_node("evidence_verification", wrap_node("evidence_verification", verification_node))
    graph.add_node("deep_research", wrap_node("deep_research", deep_research_node))
    graph.add_node("strategy", wrap_node("strategy", strategy_node))

    def route_after_verify(state: AgentState) -> str:
        if (
            enable_verification_loop
            and state.get("gaps")
            and state.get("round", 1) < state.get("max_rounds", 2)
            and (time.perf_counter() - started_total) < (max_seconds * 0.75)
            and tool_counter["count"] < (max_tool_calls - 6)
        ):
            return "deep_research"
        return "strategy"

    graph.add_edge(START, "supervisor")
    graph.add_edge("supervisor", "discovery_acquisition")
    graph.add_edge("discovery_acquisition", "specialists")
    graph.add_edge("specialists", "evidence_verification")
    graph.add_conditional_edges(
        "evidence_verification",
        route_after_verify,
        {"deep_research": "deep_research", "strategy": "strategy"},
    )
    graph.add_edge("deep_research", "specialists")
    graph.add_edge("strategy", END)

    compiled = graph.compile()
    try:
        try:
            final_state = compiled.invoke(
                {
                    "investigation_id": investigation_id or 0,
                    "workspace_id": workspace_id,
                    "objective": objective,
                    "profile": workspace,
                    "max_rounds": max_rounds,
                    "started_monotonic": started_total,
                },
                config={"recursion_limit": 24},
            )
            status = "completed"
        except InvestigationCancelled:
            status = "cancelled"
            final_state = {
                "objective": objective,
                "findings": [],
                "gaps": [],
                "conflicts": [],
                "analysis": [],
                "opportunities": [],
                "recommendations": [],
                "trace": trace,
                "provider": {"mode": "cancelled"},
            }
        except BudgetExhausted as exc:
            status = "budget_stopped"
            final_state = {
                "objective": objective,
                "findings": [],
                "gaps": ["budget_exhausted"],
                "conflicts": [],
                "analysis": [],
                "opportunities": [],
                "recommendations": [],
                "executive_summary": str(exc),
                "trace": trace,
                "provider": {"mode": "budget_stopped"},
            }

        elapsed_ms = round((time.perf_counter() - started_total) * 1000, 2)
        runtime.record_latency("investigation", elapsed_ms)
        result = {
            "investigation_id": investigation_id,
            "workspace_id": workspace_id,
            "objective": objective,
            "status": status,
            "provider": final_state.get("provider", {}),
            "plan": final_state.get("plan", []),
            "round": final_state.get("round", 1),
            "discovery": final_state.get("discovery", {}),
            "acquisition_log": final_state.get("acquisition_log", []),
            "findings": final_state.get("findings", []),
            "gaps": final_state.get("gaps", []),
            "conflicts": final_state.get("conflicts", []),
            "analysis": final_state.get("analysis", []),
            "opportunities": final_state.get("opportunities", []),
            "recommendations": final_state.get("recommendations", []),
            "executive_summary": final_state.get("executive_summary", ""),
            "trace": final_state.get("trace", trace),
            "elapsed_ms": elapsed_ms,
        }
        report_md = _render_markdown_report(result, workspace)
        result["report_markdown"] = report_md

        if investigation_id:
            with closing(connect()) as conn, conn:
                conn.execute(
                    """
                    UPDATE investigations
                    SET status=?, provider_json=?, plan_json=?, trace_json=?, findings_json=?,
                        gaps_json=?, conflicts_json=?, analysis_json=?, recommendations_json=?,
                        report_markdown=?, elapsed_ms=?, updated_at=?
                    WHERE id=?
                    """,
                    (
                        status,
                        json.dumps(result["provider"], ensure_ascii=False),
                        json.dumps(result["plan"], ensure_ascii=False),
                        json.dumps(result["trace"], ensure_ascii=False),
                        json.dumps(result["findings"], ensure_ascii=False),
                        json.dumps(result["gaps"], ensure_ascii=False),
                        json.dumps(result["conflicts"], ensure_ascii=False),
                        json.dumps(result["analysis"], ensure_ascii=False),
                        json.dumps(result["recommendations"], ensure_ascii=False),
                        report_md,
                        elapsed_ms,
                        now_iso(),
                        investigation_id,
                    ),
                )
        return result
    finally:
        if runtime.get_profile_config().get("unload_models_after_use"):
            runtime.unload_all_models()
        runtime.release_investigation_slot(slot_id)
