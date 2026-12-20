"""Agentic RAG backed by persistent Qdrant vector storage, BM25 hybrid RRF fusion, metadata/temporal filtering, query decomposition, reranking, and citation tracking."""
from __future__ import annotations

import os
import re
import threading
import uuid
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from backend import runtime
from backend.market_ml import document, encode_texts, rank, resolve_model_path, tokens

ROOT = Path(__file__).resolve().parents[1]


def _qdrant_dir() -> Path:
    return Path(os.getenv("MARKET_QDRANT_DIR", ROOT / ".qdrant"))


_QDRANT_LOCK = threading.RLock()


@lru_cache(maxsize=2)
def _client_for(path_str: str) -> QdrantClient:
    Path(path_str).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=path_str)


def get_client() -> QdrantClient:
    with _QDRANT_LOCK:
        return _client_for(str(_qdrant_dir().resolve()))


def close_client() -> None:
    with _QDRANT_LOCK:
        _client_for.cache_clear()


def _point_id(workspace_id: int, record_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"marketmind:{workspace_id}:{record_id}"))


def _collection_name(workspace_id: int) -> str:
    return f"marketmind_ws_{int(workspace_id)}"


def index_records(workspace_id: int, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Incrementally embed and upsert normalized workspace records into Qdrant."""
    if not records:
        return {"indexed": 0, "skipped_existing": 0, "backend": "qdrant", "collection": _collection_name(workspace_id)}
    emb_path = resolve_model_path("MARKET_EMBEDDING_MODEL")
    if not emb_path:
        return {"indexed": 0, "skipped_existing": 0, "backend": "bm25-only", "reason": "No local embedding model configured"}

    client = get_client()
    cname = _collection_name(workspace_id)
    with _QDRANT_LOCK:
        existing = {c.name for c in client.get_collections().collections}
        candidate_pids = [_point_id(workspace_id, str(r["id"])) for r in records]
        present_pids: set[str] = set()
        if cname in existing:
            for i in range(0, len(candidate_pids), 200):
                found = client.retrieve(collection_name=cname, ids=candidate_pids[i : i + 200], with_payload=False, with_vectors=False)
                present_pids.update(str(pt.id) for pt in found)

    to_index = [r for r, pid in zip(records, candidate_pids) if pid not in present_pids]
    if not to_index:
        return {"indexed": 0, "skipped_existing": len(records), "backend": "qdrant", "collection": cname}

    docs = [document(r)[:2000] for r in to_index]
    vectors = encode_texts(docs, model_path=emb_path)
    if vectors is None or len(vectors) == 0:
        return {"indexed": 0, "skipped_existing": len(present_pids), "backend": "bm25-only", "reason": "Embedding encoding returned empty"}

    dim = int(vectors.shape[1])
    with _QDRANT_LOCK:
        existing = {c.name for c in client.get_collections().collections}
        if cname not in existing:
            client.create_collection(
                collection_name=cname,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )

    points = []
    for rec, vec in zip(to_index, vectors):
        payload = {
            "record_id": str(rec["id"]),
            "workspace_id": int(workspace_id),
            "kind": str(rec.get("kind") or ""),
            "source": str(rec.get("source") or rec.get("source_name") or ""),
            "brand": rec.get("brand") or "",
            "competitor": rec.get("competitor") or "",
            "geography": rec.get("geography") or "",
            "date": rec.get("date") or "",
            "historical": bool(rec.get("historical")),
            "title": str(rec.get("title") or "")[:400],
            "url": str(rec.get("url") or ""),
        }
        points.append(
            PointStruct(
                id=_point_id(workspace_id, str(rec["id"])),
                vector=vec.tolist(),
                payload=payload,
            )
        )
    batch_size = max(16, int(runtime.get_profile_config().get("embedding_batch_size", 16)) * 4)
    with _QDRANT_LOCK:
        for i in range(0, len(points), batch_size):
            client.upsert(collection_name=cname, points=points[i : i + batch_size])
    return {"indexed": len(points), "skipped_existing": len(present_pids), "backend": "qdrant", "collection": cname, "dim": dim}


def decompose_query(query: str) -> list[str]:
    """Decompose multi-clause research questions into focused sub-queries."""
    cleaned = re.sub(r"\s+", " ", str(query or "")).strip()
    if not cleaned:
        return []
    parts = [p.strip(" .?;,") for p in re.split(r"\b(?:and|as well as|plus)\b|[;.?]+", cleaned, flags=re.I)]
    subqueries = [cleaned]
    for p in parts:
        if len(tokens(p)) >= 2 and p.lower() != cleaned.lower() and p not in subqueries:
            subqueries.append(p)
    return subqueries[:4]


def _matches_filters(
    rec: dict[str, Any],
    *,
    kinds: list[str] | set[str] | None = None,
    sources: list[str] | set[str] | None = None,
    geography: str | None = None,
    brand: str | None = None,
    after: str | None = None,
    before: str | None = None,
    exclude_historical: bool = False,
) -> bool:
    if kinds and rec.get("kind") not in kinds:
        return False
    if sources and rec.get("source") not in sources and rec.get("source_name") not in sources:
        return False
    if geography and str(rec.get("geography") or "").lower() != geography.lower():
        return False
    if brand and brand.lower() not in (str(rec.get("brand") or "").lower() + " " + str(rec.get("title") or "").lower()):
        return False
    if exclude_historical and rec.get("historical"):
        return False
    if after or before:
        raw_date = str(rec.get("date") or "")[:10]
        try:
            day = date.fromisoformat(raw_date)
        except ValueError:
            return False
        if after and day < date.fromisoformat(after):
            return False
        if before and day > date.fromisoformat(before):
            return False
    return True


def hybrid_search(
    workspace_id: int,
    query: str,
    records: list[dict[str, Any]],
    *,
    kinds: list[str] | set[str] | None = None,
    sources: list[str] | set[str] | None = None,
    geography: str | None = None,
    brand: str | None = None,
    after: str | None = None,
    before: str | None = None,
    exclude_historical: bool = False,
    limit: int = 8,
    decompose: bool = True,
) -> dict[str, Any]:
    """Hybrid Qdrant vector + BM25 search with RRF fusion, metadata/temporal filtering, deduplication, and reranking."""
    filtered = [
        r for r in records
        if _matches_filters(
            r, kinds=kinds, sources=sources, geography=geography,
            brand=brand, after=after, before=before, exclude_historical=exclude_historical,
        )
    ]
    if not filtered or not tokens(query):
        return {"query": query, "subqueries": [], "results": [], "method": "empty", "total_candidates": len(filtered)}

    by_id = {str(r["id"]): r for r in filtered}
    subqueries = decompose_query(query) if decompose else [query]
    rrf_scores: dict[str, float] = {}
    matched_subquery: dict[str, str] = {}
    used_qdrant = False

    emb_path = resolve_model_path("MARKET_EMBEDDING_MODEL")
    cname = _collection_name(workspace_id)
    with _QDRANT_LOCK:
        client = get_client() if emb_path else None
        has_collection = bool(client and cname in {c.name for c in client.get_collections().collections})

    q_filter = None
    if has_collection and (kinds or geography):
        must = []
        if kinds and len(kinds) == 1:
            must.append(FieldCondition(key="kind", match=MatchValue(value=next(iter(kinds)))))
        if geography:
            must.append(FieldCondition(key="geography", match=MatchValue(value=geography)))
        if must:
            q_filter = Filter(must=must)

    for sq in subqueries:
        # 1. Sparse/BM25 ranking
        bm25_hits = rank(sq, filtered, limit=max(limit * 3, 15))
        for pos, hit in enumerate(bm25_hits, 1):
            rid = str(hit["id"])
            rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.0 / (60.0 + pos)
            matched_subquery.setdefault(rid, sq)

        # 2. Qdrant dense vector retrieval
        if has_collection and emb_path:
            qvec = encode_texts([sq], model_path=emb_path)
            if qvec is not None:
                used_qdrant = True
                with _QDRANT_LOCK:
                    resp = client.query_points(
                        collection_name=cname,
                        query=qvec[0].tolist(),
                        query_filter=q_filter,
                        limit=max(limit * 3, 15),
                    )
                pos = 0
                for pt in resp.points:
                    rid = str((pt.payload or {}).get("record_id") or "")
                    if rid in by_id:
                        pos += 1
                        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.15 / (60.0 + pos)
                        matched_subquery.setdefault(rid, sq)

    # 3. Rerank top candidates using dense cosine similarity + exact query token coverage
    top_ids = sorted(rrf_scores, key=lambda rid: -rrf_scores[rid])[: max(limit * 3, 20)]
    q_terms = set(tokens(query))
    reranked = []
    dense_map: dict[str, float] = {}
    if emb_path and top_ids:
        cand_docs = [document(by_id[rid])[:1500] for rid in top_ids]
        vecs = encode_texts([query] + cand_docs, model_path=emb_path)
        if vecs is not None and len(vecs) == len(top_ids) + 1:
            qv = vecs[0]
            for rid, dv in zip(top_ids, vecs[1:]):
                dense_map[rid] = float(qv @ dv)

    # 4. Deduplicate near-identical URL+title pairs while preserving highest-scoring record
    seen_fingerprints: set[str] = set()
    for rid in top_ids:
        rec = by_id[rid]
        fp = f"{rec.get('url', '')}::{str(rec.get('title', '')).strip().lower()}"
        if fp in seen_fingerprints:
            continue
        seen_fingerprints.add(fp)
        doc_terms = set(tokens(document(rec)))
        overlap = len(q_terms & doc_terms) / max(len(q_terms), 1)
        final_score = rrf_scores[rid] + 0.35 * max(0.0, dense_map.get(rid, 0.0)) + 0.15 * overlap
        reranked.append(
            dict(
                rec,
                score=round(final_score, 6),
                rrf_score=round(rrf_scores[rid], 6),
                semantic_similarity=round(dense_map[rid], 4) if rid in dense_map else None,
                matched_subquery=matched_subquery.get(rid, query),
                retrieval_method="Qdrant + BM25 RRF + Rerank" if used_qdrant else "BM25 + Semantic Rerank",
            )
        )
    reranked.sort(key=lambda r: (-r["score"], str(r["id"])))
    return {
        "query": query,
        "subqueries": subqueries,
        "results": reranked[:limit],
        "method": "Qdrant + BM25 Hybrid RRF" if used_qdrant else "BM25 Hybrid",
        "total_candidates": len(filtered),
    }
