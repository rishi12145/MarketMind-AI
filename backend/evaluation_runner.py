"""Research-grade reproducible evaluation suite comparing 6 agent architectures and real ML models."""
from __future__ import annotations

import json
import re
import statistics
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from backend import catalog, rag, runtime
from backend.agents import run_autonomous_investigation
from backend.llm import LLMClient
from backend.market_ml import match_entities, resolve_model_path, sentiment
from backend.security import now_iso
from backend.store import connect, load_workspace_records
from evaluation import retrieval_benchmark, sentiment_benchmark

ROOT = Path(__file__).resolve().parents[1]

ENTITY_BENCHMARK_PAIRS: list[tuple[str, str, int]] = [
    ("Sony WF-1000XM4 Wireless Earbuds", "sony wf 1000xm4 wireless earbuds", 1),
    ("Samsung Galaxy Buds2 Pro", "Samsung Galaxy Buds 2 Pro", 1),
    ("Apple AirPods Pro 2nd Generation", "Apple AirPods Pro (2nd Gen)", 1),
    ("boAt Airdopes 141 Bluetooth TWS", "boAt Airdopes 141 TWS Earbuds", 1),
    ("OnePlus Nord Buds 2 TWS", "OnePlus Nord Buds 2 Wireless", 1),
    ("Jabra Elite 75t Active", "Jabra Elite 75t Active Wireless", 1),
    ("Samsung Galaxy Buds Pro", "Samsung Galaxy Buds 2 Pro", 0),
    ("Sony WF-1000XM4", "Sony WF-1000XM5", 0),
    ("boAt Airdopes 141", "boAt Airdopes 131", 0),
    ("OnePlus Nord Buds 2", "OnePlus Nord Buds 3", 0),
    ("Apple AirPods 2", "Apple AirPods 3", 0),
    ("Noise Buds VS104", "Boult Audio AirBass Z40", 0),
]

BENCHMARK_OBJECTIVE = (
    "Investigate the wireless earbuds market: identify recurring customer complaints, "
    "compare competitor product features, and discover pricing or underserved customer opportunities."
)


def evaluate_entity_resolution() -> dict[str, Any]:
    tp = fp = fn = tn = 0
    latencies = []
    details = []
    for left, right, truth in ENTITY_BENCHMARK_PAIRS:
        t0 = time.perf_counter()
        pred = 1 if match_entities(left, right)["matched"] else 0
        latencies.append((time.perf_counter() - t0) * 1000)
        if pred == 1 and truth == 1:
            tp += 1
        elif pred == 1 and truth == 0:
            fp += 1
        elif pred == 0 and truth == 1:
            fn += 1
        else:
            tn += 1
        details.append({"left": left, "right": right, "truth": truth, "pred": pred})
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-9, precision + recall) if (precision + recall) else 0.0
    return {
        "status": "measured",
        "pairs": len(ENTITY_BENCHMARK_PAIRS),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / len(ENTITY_BENCHMARK_PAIRS), 4),
        "median_latency_ms": round(statistics.median(latencies), 3),
        "method": "RapidFuzz + SentenceTransformer" if resolve_model_path("MARKET_EMBEDDING_MODEL") else "RapidFuzz + Jaccard",
    }


def evaluate_sentiment_models() -> dict[str, Any]:
    archive = ROOT / "evaluation" / "sentiment-labelled.zip"
    if not archive.exists():
        # Reuse already downloaded UCI archive if present in sources/electronics
        uci_bytes = catalog.load_connector_archive("uci-audio")
        if uci_bytes:
            archive.parent.mkdir(parents=True, exist_ok=True)
            archive.write_bytes(uci_bytes)
        else:
            return {"status": "unavailable", "reason": "UCI Sentiment archive not found locally; run uci-audio connector first."}

    samples = sentiment_benchmark.read_samples(archive)
    training, held = sentiment_benchmark.split(samples)
    from backend.market_ml import predict_nb, train_nb
    nb_model = train_nb(training)
    (ROOT / "evaluation" / "sentiment-nb.json").write_text(json.dumps(nb_model, sort_keys=True), encoding="utf-8")

    out: dict[str, Any] = {
        "status": "measured",
        "dataset": "UCI Sentiment Labelled Sentences (Amazon subset)",
        "train_size": len(training),
        "test_size": len(held),
        "majority_baseline": sentiment_benchmark.measure(
            lambda _: {"label": "positive" if sum(y for _, y in training) >= len(training) / 2 else "negative"},
            held,
        ),
        "multinomial_nb": sentiment_benchmark.measure(lambda t: predict_nb(t, nb_model), held),
    }
    if resolve_model_path("MARKET_SENTIMENT_MODEL"):
        out["transformer_distilbert"] = sentiment_benchmark.measure(sentiment, held)
    else:
        out["transformer_distilbert"] = {"status": "unavailable", "reason": "No local MARKET_SENTIMENT_MODEL configured."}
    return out


def evaluate_retrieval(records: list[dict[str, Any]]) -> dict[str, Any]:
    # Limit query sample to 40 for fast repeatable evaluation while keeping authentic paired records
    products = [r for r in records if r.get("kind") == "product" and r.get("product_id")]
    product_ids = {r["product_id"] for r in products}
    reviews = [r for r in records if r.get("kind") == "review" and r.get("product_id") and r.get("text") and r["product_id"] in product_ids]
    if not reviews:
        return {"status": "unavailable", "reason": "No paired product-review records in workspace"}
    subset = products + reviews[:40]
    return retrieval_benchmark.evaluate(subset)


def _measure_single_llm(objective: str, records: list[dict[str, Any]], workspace_id: int, *, with_rag: bool, user_credentials: dict[str, str] | None = None) -> dict[str, Any]:
    name = "single_llm_rag" if with_rag else "single_llm"
    llm = LLMClient(user_credentials=user_credentials)
    if not llm.available:
        return {
            "architecture": name,
            "status": "unavailable",
            "reason": "No real LLM provider available (no Ollama, configured API key, or local HuggingFace CausalLM).",
        }
    t0 = time.perf_counter()
    retrieved_ids: set[str] = set()
    context_str = ""
    if with_rag:
        res = rag.hybrid_search(workspace_id, objective, records, limit=6, decompose=True)
        passages = []
        for r in res["results"]:
            retrieved_ids.add(str(r["id"]))
            passages.append(f"[{r['id']}] ({r.get('source', '')}) {str(r.get('title', ''))}: {str(r.get('text', ''))[:200]}")
        context_str = "\n".join(passages)

    prompt = objective if not with_rag else f"Objective: {objective}\n\nEvidence passages:\n{context_str}\n\nAnswer concisely and cite passage IDs in brackets like [id]."
    try:
        max_toks = 180 if llm.primary_is_cloud else min(180, int(runtime.get_profile_config().get("local_max_tokens", 64)))
        resp = llm.chat(
            "You are a market analyst. Cite only provided IDs if context is given. Do not fabricate citations.",
            prompt,
            max_new_tokens=max_toks,
            temperature=0.0,
        )
    except Exception as exc:
        return {"architecture": name, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    cited = re.findall(r"\[([a-zA-Z0-9_\-]{3,60})\]", resp["text"])
    record_ids = {str(r["id"]) for r in records}
    valid_cited = [c for c in cited if c in record_ids]
    unsupported = len(cited) - len(valid_cited) if cited else (1 if not with_rag else 0)
    citation_correctness = round(len(valid_cited) / len(cited), 4) if cited else 0.0
    evidence_coverage = round(min(1.0, len(set(valid_cited)) / 4.0), 4)
    return {
        "architecture": name,
        "status": "measured",
        "model": resp["model"],
        "provider": resp["provider"],
        "task_completion": 1.0 if resp["text"].strip() else 0.0,
        "citation_correctness": citation_correctness,
        "evidence_coverage": evidence_coverage,
        "unsupported_claims": unsupported,
        "tool_execution_success": 1.0 if with_rag else None,
        "latency_ms": elapsed_ms,
        "prompt_tokens": resp["prompt_tokens"],
        "completion_tokens": resp["completion_tokens"],
        "total_tokens": resp["prompt_tokens"] + resp["completion_tokens"],
        "estimated_cost_usd": resp["estimated_cost_usd"],
    }


def _measure_multi_agent(
    architecture: str,
    workspace_id: int,
    workspace: dict[str, Any],
    *,
    use_llm: bool,
    enable_verification_loop: bool,
    max_rounds: int,
    user_credentials: dict[str, str] | None = None,
) -> dict[str, Any]:
    if use_llm:
        probe = LLMClient(user_credentials=user_credentials)
        if not probe.available:
            return {
                "architecture": architecture,
                "status": "unavailable",
                "reason": "No real LLM provider available for dynamic multi-agent planning.",
            }
    res = run_autonomous_investigation(
        workspace_id,
        BENCHMARK_OBJECTIVE,
        workspace,
        user_credentials=user_credentials,
        max_rounds=max_rounds,
        max_tool_calls=30,
        max_seconds=90.0,
        enable_live_acquisition=False,
        enable_verification_loop=enable_verification_loop,
        use_llm=use_llm,
    )
    trace = res.get("trace", [])
    findings = res.get("findings", [])
    plan = res.get("plan", [])
    tool_errors = sum(1 for t in trace if "error" in t)
    tool_success = round((len(trace) - tool_errors) / max(1, len(trace)), 4)

    # Verify every finding citation independently
    records_by_id = {str(r["id"]): r for r in load_workspace_records(workspace_id)}
    verified_count = 0
    for f in findings:
        orig = records_by_id.get(f["id"])
        if orig and f.get("url") == orig.get("url") and f.get("quote") in f"{orig.get('title', '')}. {orig.get('text', '')}":
            verified_count += 1
    citation_correctness = round(verified_count / len(findings), 4) if findings else 0.0

    planned_roles = {t["role"] for t in plan}
    role_counts = {}
    for f in findings:
        role_counts[f["role"]] = role_counts.get(f["role"], 0) + 1
    covered_roles = sum(1 for r in planned_roles if role_counts.get(r, 0) >= 2)
    evidence_coverage = round(covered_roles / max(1, len(planned_roles)), 4)

    cand_total = next((t.get("checked", 0) for t in reversed(trace) if t.get("tool") == "verify_archive_record"), len(findings))
    unsupported = max(0, cand_total - verified_count)
    tokens = (res.get("provider") or {}).get("tokens") or {}
    return {
        "architecture": architecture,
        "status": "measured",
        "mode": (res.get("provider") or {}).get("mode"),
        "model": (res.get("provider") or {}).get("model"),
        "rounds_executed": res.get("round", 1),
        "task_completion": 1.0 if res.get("status") == "completed" and res.get("recommendations") else 0.0,
        "citation_correctness": citation_correctness,
        "evidence_coverage": evidence_coverage,
        "unsupported_claims": unsupported,
        "verified_findings": len(findings),
        "tool_execution_success": tool_success,
        "latency_ms": res.get("elapsed_ms", 0.0),
        "prompt_tokens": int(tokens.get("prompt_tokens", 0)),
        "completion_tokens": int(tokens.get("completion_tokens", 0)),
        "total_tokens": int(tokens.get("total_tokens", 0)),
        "estimated_cost_usd": float((res.get("provider") or {}).get("cost_usd", 0.0)),
    }


def run_full_evaluation_suite(
    workspace_id: int,
    workspace: dict[str, Any],
    *,
    user_credentials: dict[str, str] | None = None,
    evaluation_id: int | None = None,
) -> dict[str, Any]:
    """Execute all ML benchmarks and all 6 architecture comparisons on real workspace data."""
    records = load_workspace_records(workspace_id)
    sentiment_res = evaluate_sentiment_models()
    entity_res = evaluate_entity_resolution()
    retrieval_res = evaluate_retrieval(records)

    sentiment_f1 = (
        (sentiment_res.get("transformer_distilbert") or {}).get("macro_f1")
        or (sentiment_res.get("multinomial_nb") or {}).get("macro_f1")
    )
    entity_f1 = entity_res.get("f1")

    architectures = [
        _measure_single_llm(BENCHMARK_OBJECTIVE, records, workspace_id, with_rag=False, user_credentials=user_credentials),
        _measure_single_llm(BENCHMARK_OBJECTIVE, records, workspace_id, with_rag=True, user_credentials=user_credentials),
        _measure_multi_agent("fixed_multi_agent", workspace_id, workspace, use_llm=False, enable_verification_loop=False, max_rounds=1),
        _measure_multi_agent("dynamic_multi_agent", workspace_id, workspace, use_llm=True, enable_verification_loop=False, max_rounds=1, user_credentials=user_credentials),
        _measure_multi_agent("dynamic_multi_agent_verification", workspace_id, workspace, use_llm=True, enable_verification_loop=True, max_rounds=1, user_credentials=user_credentials),
        _measure_multi_agent("dynamic_multi_agent_iterative", workspace_id, workspace, use_llm=True, enable_verification_loop=True, max_rounds=2, user_credentials=user_credentials),
    ]

    summary = {
        "run_at": now_iso(),
        "workspace_id": workspace_id,
        "record_count": len(records),
        "objective": BENCHMARK_OBJECTIVE,
        "ml_benchmarks": {
            "sentiment": sentiment_res,
            "entity_resolution": entity_res,
            "retrieval": retrieval_res,
            "summary_f1": {
                "sentiment_macro_f1": sentiment_f1,
                "entity_resolution_f1": entity_f1,
            },
        },
        "architecture_comparison": architectures,
    }
    with closing(connect()) as conn, conn:
        if evaluation_id is not None:
            conn.execute(
                "UPDATE evaluation_runs SET status='completed', metrics_json=? WHERE id=?",
                (json.dumps(summary, ensure_ascii=False), evaluation_id),
            )
        else:
            conn.execute(
                "INSERT INTO evaluation_runs(suite_name, status, metrics_json, created_at) VALUES (?,?,?,?)",
                ("full_benchmark_v2", "completed", json.dumps(summary, ensure_ascii=False), now_iso()),
            )
    out_file = ROOT / "evaluation" / "v2_benchmark_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
