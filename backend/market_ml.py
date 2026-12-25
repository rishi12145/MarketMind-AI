"""Memory-aware ML/NLP inference: lazy loading & unloading, SQLite caches, DistilBERT, SentenceTransformer, RapidFuzz, clustering, anomalies, trends, correlations."""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import threading
import time
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz, utils
from scipy import stats
from sklearn.cluster import KMeans

from backend import runtime

ROOT = Path(__file__).resolve().parents[1]
STOP = set("a an and are as at be by for from how in is it of on or that the their these this to what which with".split())

ASPECTS: dict[str, tuple[str, ...]] = {
    "comfort": ("comfort", "comfortable", "fit", "ear tip", "ear tips", "painful", "heavy", "lightweight"),
    "battery": ("battery", "charging", "charge", "playtime", "case battery", "drain"),
    "sound": ("audio", "bass", "treble", "sound", "clarity", "loud", "volume", "distortion"),
    "connectivity": ("bluetooth", "connection", "pairing", "disconnect", "drop", "latency", "multipoint"),
    "microphone": ("microphone", "mic", "call quality", "voice pickup", "voice"),
    "isolation": ("noise cancellation", "noise cancelling", "isolation", "anc", "transparency"),
    "price": ("price", "cost", "expensive", "cheap", "budget", "value", "overpriced"),
    "durability": ("broken", "broke", "durable", "build quality", "hinge", "waterproof", "ipx", "sweat"),
    "app_software": ("app", "firmware", "update", "equalizer", "eq", "touch controls"),
}

_MODEL_LOCK = threading.RLock()
_EMBEDDING_CACHE: dict[str, Any] = {}
_SENTIMENT_MODEL_CACHE: dict[str, Any] = {}
_EMBED_DB_LOCK = threading.Lock()
_SENTIMENT_MEM_CACHE: dict[tuple[str, str], tuple[str, float]] = {}
_SENTIMENT_LOCK = threading.Lock()


def unload_embedding_model() -> bool:
    with _MODEL_LOCK:
        if not _EMBEDDING_CACHE:
            return False
        _EMBEDDING_CACHE.clear()
        gc.collect()
        runtime.mark_model_unloaded("embedding")
        return True


def unload_sentiment_model() -> bool:
    with _MODEL_LOCK:
        if not _SENTIMENT_MODEL_CACHE:
            return False
        _SENTIMENT_MODEL_CACHE.clear()
        gc.collect()
        runtime.mark_model_unloaded("sentiment")
        return True


runtime.register_model_unloader("embedding", unload_embedding_model)
runtime.register_model_unloader("sentiment", unload_sentiment_model)


def resolve_model_path(env_var: str) -> str | None:
    """Resolve model path from env var (if non-empty) or .models/manifest.json (portable across host & container)."""
    if env_var in os.environ:
        val = os.environ[env_var].strip()
        return val or None
    manifest = ROOT / ".models" / "manifest.json"
    if manifest.exists():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            entry = data.get(env_var) or {}
            path = entry.get("path")
            if path and Path(path).exists():
                return str(path)
            repo = str(entry.get("repo") or "")
            rev = str(entry.get("revision") or "")
            if repo and rev:
                rel = ROOT / ".models" / repo.split("/")[-1] / rev
                if rel.exists():
                    return str(rel)
        except (OSError, json.JSONDecodeError):
            return None
    return None


def tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[^\W_]+", str(text or "").casefold()) if w not in STOP]


def document(record: dict[str, Any]) -> str:
    return str(record.get("title") or "") + "\n" + str(record.get("text") or "")


@lru_cache(maxsize=12)
def corpus_index(docs: tuple[str, ...]):
    bag = [Counter(tokens(d)) for d in docs]
    freq = Counter()
    context = defaultdict(Counter)
    for counts in bag:
        freq.update(counts.keys())
        top = [w for w, _ in counts.most_common(40)]
        for w in top:
            context[w].update(v for v in top if v != w)
    return bag, freq, context


def local_model(path: str, kind: str):
    """Lazy-load a lightweight local model with mutual exclusion in lightweight profile."""
    with _MODEL_LOCK:
        cache = _EMBEDDING_CACHE if kind == "embedding" else _SENTIMENT_MODEL_CACHE
        if path in cache:
            return cache[path]

        runtime.evict_other_models(kind)
        cache.clear()
        import torch
        cfg = runtime.get_profile_config()
        threads = int(cfg.get("torch_num_threads", 2))
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)

        t0 = time.perf_counter()
        if kind == "embedding":
            from sentence_transformers import SentenceTransformer
            loaded = SentenceTransformer(path, local_files_only=True, device="cpu")
        else:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, trust_remote_code=False)
            loaded = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=-1)
        load_ms = (time.perf_counter() - t0) * 1000
        cache[path] = loaded
        runtime.mark_model_loaded(kind, Path(path).parent.name, load_ms)
        return loaded


def encode_texts(texts: list[str], model_path: str | None = None) -> np.ndarray | None:
    """Encode texts with SentenceTransformer using memory-aware batch sizes and persistent SQLite cache."""
    path = model_path if model_path is not None else resolve_model_path("MARKET_EMBEDDING_MODEL")
    if not path or not texts:
        return None
    cache_dir = Path(os.getenv("MARKET_ML_CACHE", ROOT / ".ml-cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256((path + "\0" + d).encode("utf-8")).hexdigest() for d in texts]
    vectors: dict[str, np.ndarray] = {}
    missing: dict[str, str] = {}

    with _EMBED_DB_LOCK:
        with closing(sqlite3.connect(cache_dir / "embeddings.sqlite3", timeout=20)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS embedding(key TEXT PRIMARY KEY, vector BLOB)")
            for key, text in zip(keys, texts):
                if key in vectors or key in missing:
                    continue
                row = db.execute("SELECT vector FROM embedding WHERE key=?", (key,)).fetchone()
                if row:
                    vectors[key] = np.frombuffer(row[0], dtype=np.float32).copy()
                else:
                    missing[key] = text
            if missing:
                t0 = time.perf_counter()
                model = local_model(path, "embedding")
                batch_size = int(runtime.get_profile_config().get("embedding_batch_size", 16))
                items = list(missing.items())
                for idx in range(0, len(items), batch_size):
                    chunk = items[idx : idx + batch_size]
                    matrix = model.encode(
                        [txt for _, txt in chunk],
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    for (k, _), vec in zip(chunk, matrix):
                        arr = np.asarray(vec, dtype=np.float32)
                        vectors[k] = arr
                        db.execute("INSERT OR REPLACE INTO embedding VALUES (?,?)", (k, arr.tobytes()))
                runtime.record_latency("embedding", (time.perf_counter() - t0) * 1000)
    return np.vstack([vectors[k] for k in keys])


def dense_scores(query: str, docs: list[str] | tuple[str, ...], model_path: str) -> list[float]:
    doc_matrix = encode_texts(list(docs), model_path=model_path)
    q_vec = encode_texts([query], model_path=model_path)
    if doc_matrix is None or q_vec is None:
        return [0.0] * len(docs)
    sims = doc_matrix @ q_vec[0]
    return [float(s) for s in sims]


def rank(query: str, records: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    """Hybrid BM25 plus locally cached SentenceTransformer semantic encoding or co-occurrence expansion."""
    if not records or limit <= 0 or not tokens(query):
        return []
    docs = tuple(document(r) for r in records)
    bags, df, neighbors = corpus_index(docs)
    n = len(bags)
    lengths = [sum(b.values()) for b in bags]
    average = max(sum(lengths) / n, 1)
    qterms = set(tokens(query))
    expansion = Counter()
    for term in qterms:
        for word, count in neighbors.get(term, {}).items():
            if word not in qterms and count >= 2:
                expansion[word] += count / (df[term] * df[word]) ** 0.5
    weights = {w: min(v * 0.25, 0.4) for w, v in expansion.most_common(6)}
    weights.update(dict.fromkeys(qterms, 1.0))
    scores = []
    for bag, length in zip(bags, lengths):
        score = 0.0
        for term, weight in weights.items():
            f = bag[term]
            if f:
                idf = math.log1p((n - df[term] + 0.5) / (df[term] + 0.5))
                score += weight * idf * (2.2 * f) / (f + 1.2 * (0.25 + 0.75 * length / average))
        scores.append(score)
    method = "BM25 + corpus co-occurrence"
    path = resolve_model_path("MARKET_EMBEDDING_MODEL")
    if path:
        dense = dense_scores(query, docs, path)
        maximum = max(scores) or 1.0
        scores = [0.45 * (s / maximum) + 0.55 * max(0.0, d) for s, d in zip(scores, dense)]
        method = "BM25 + Sentence Transformer"
    order = sorted(range(n), key=lambda i: (-scores[i], str(records[i]["id"])))
    return [
        dict(records[i], score=round(scores[i], 6), retrieval_method=method)
        for i in order
        if scores[i] > 0
    ][:limit]


def features(text: str) -> set[str]:
    words = tokens(text)
    return set(words + [" ".join(words[i : i + 2]) for i in range(len(words) - 1)])


def train_nb(samples):
    counts = [Counter(), Counter()]
    classes = [0, 0]
    for text, label in samples:
        classes[label] += 1
        counts[label].update(features(text))
    vocab = set(counts[0]) | set(counts[1])
    if not all(classes):
        raise ValueError("Training requires both sentiment labels")
    totals = [sum(c.values()) + len(vocab) for c in counts]
    return {
        "weights": {w: math.log((counts[1][w] + 1) / totals[1]) - math.log((counts[0][w] + 1) / totals[0]) for w in vocab},
        "bias": math.log(classes[1] / classes[0]),
    }


def predict_nb(text: str, model: dict[str, Any]) -> dict[str, Any]:
    present = [model["weights"][w] for w in features(text) if w in model["weights"]]
    if not present:
        return {"label": "unknown", "confidence": None, "method": "multinomial NB"}
    odds = model["bias"] + sum(present)
    return {
        "label": "positive" if odds >= 0 else "negative",
        "confidence": round(1 / (1 + math.exp(-abs(odds))), 4),
        "method": "multinomial NB",
    }


@lru_cache(maxsize=2)
def load_nb(path: str, mtime: int):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sentiment_db_path() -> Path:
    cache_dir = Path(os.getenv("MARKET_ML_CACHE", ROOT / ".ml-cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / "sentiment.sqlite3"


def warm_sentiment_cache(texts: list[str]) -> None:
    """Batch-run DistilBERT over uncached texts using persistent SQLite cache & memory-aware batch sizes."""
    path = resolve_model_path("MARKET_SENTIMENT_MODEL")
    if not path or not texts:
        return
    unique: list[tuple[str, str]] = []
    seen: set[str] = set()
    for t in texts:
        c = str(t or "").strip()[:1200]
        if c and c not in seen and (path, c) not in _SENTIMENT_MEM_CACHE:
            seen.add(c)
            k = hashlib.sha256((path + "\0" + c).encode("utf-8")).hexdigest()
            unique.append((k, c))
    if not unique:
        return

    with _SENTIMENT_LOCK:
        db_path = _sentiment_db_path()
        missing: list[tuple[str, str]] = []
        with closing(sqlite3.connect(db_path, timeout=20)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sentiment_cache(key TEXT PRIMARY KEY, label TEXT, confidence REAL)")
            for k, c in unique:
                if (path, c) in _SENTIMENT_MEM_CACHE:
                    continue
                row = db.execute("SELECT label, confidence FROM sentiment_cache WHERE key=?", (k,)).fetchone()
                if row:
                    _SENTIMENT_MEM_CACHE[(path, c)] = (row[0], float(row[1]))
                else:
                    missing.append((k, c))
            if missing:
                t0 = time.perf_counter()
                pipe = local_model(path, "sentiment")
                bs = int(runtime.get_profile_config().get("sentiment_batch_size", 8))
                outs = pipe([c for _, c in missing], truncation=True, max_length=256, batch_size=bs)
                if len(_SENTIMENT_MEM_CACHE) > 8192:
                    _SENTIMENT_MEM_CACHE.clear()
                rows = []
                for (k, c), out in zip(missing, outs):
                    lbl = out["label"].lower()
                    conf = round(float(out["score"]), 4)
                    _SENTIMENT_MEM_CACHE[(path, c)] = (lbl, conf)
                    rows.append((k, lbl, conf))
                db.executemany("INSERT OR REPLACE INTO sentiment_cache VALUES (?,?,?)", rows)
                runtime.record_latency("sentiment", (time.perf_counter() - t0) * 1000)


def sentiment(text: str) -> dict[str, Any]:
    path = resolve_model_path("MARKET_SENTIMENT_MODEL")
    cleaned = str(text or "").strip()[:1200]
    if path and cleaned:
        cached = _SENTIMENT_MEM_CACHE.get((path, cleaned))
        if cached is None:
            warm_sentiment_cache([cleaned])
            cached = _SENTIMENT_MEM_CACHE.get((path, cleaned))
        if cached is not None:
            return {"label": cached[0], "confidence": cached[1], "method": "transformer"}
    model = ROOT / "evaluation" / "sentiment-nb.json"
    if model.exists():
        return predict_nb(cleaned, load_nb(str(model), model.stat().st_mtime_ns))
    return {"label": "unknown", "confidence": None, "method": "model unavailable"}


def extract_aspect_clauses(text: str) -> list[tuple[str, str]]:
    """Split text into aspect-matched clauses without running model inference."""
    clauses = re.split(r"(?<=[.!?])\s+|[;\n]+|\s+\b(?:but|however|though|although)\b\s+", str(text or ""), flags=re.I)
    matched_clauses: list[tuple[str, str]] = []
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        for aspect, terms in ASPECTS.items():
            if any(re.search(r"\b" + re.escape(term) + r"\b", clause, re.I) for term in terms):
                matched_clauses.append((aspect, clause[:400]))
    return matched_clauses


def aspect_sentiments(text: str) -> list[dict[str, Any]]:
    matched_clauses = extract_aspect_clauses(text)
    if matched_clauses:
        warm_sentiment_cache([c for _, c in matched_clauses])
    return [dict(aspect=asp, excerpt=cl, **sentiment(cl)) for asp, cl in matched_clauses]


def match_entities(left: str, right: str) -> dict[str, Any]:
    """Hybrid entity resolution combining RapidFuzz lexical matching, semantic similarity, and model-number guards."""
    a, b = set(tokens(left)), set(tokens(right))
    models = lambda ws: {w for w in ws if re.search(r"\d", w)}
    if models(a) and models(b) and models(a) != models(b):
        return {"matched": False, "similarity": 0.0, "reason": "conflicting model identifiers", "method": "hybrid"}
    if not a or not b:
        return {"matched": False, "similarity": 0.0, "reason": "empty entity name", "method": "hybrid"}
    rf_sort = fuzz.token_sort_ratio(left, right, processor=utils.default_process) / 100.0
    rf_partial = fuzz.token_set_ratio(left, right, processor=utils.default_process) / 100.0
    jaccard = len(a & b) / max(len(a | b), 1)
    seq_sim = SequenceMatcher(None, " ".join(sorted(a)), " ".join(sorted(b))).ratio()
    lexical = 0.45 * rf_sort + 0.25 * jaccard + 0.15 * rf_partial + 0.15 * seq_sim

    emb_path = resolve_model_path("MARKET_EMBEDDING_MODEL")
    semantic = None
    if emb_path:
        vecs = encode_texts([left, right], model_path=emb_path)
        if vecs is not None:
            semantic = float(vecs[0] @ vecs[1])
            similarity = 0.65 * lexical + 0.35 * max(0.0, semantic)
            method = "RapidFuzz + SentenceTransformer"
        else:
            similarity = lexical
            method = "RapidFuzz + Jaccard"
    else:
        similarity = lexical
        method = "RapidFuzz + Jaccard"

    matched = bool(similarity >= 0.82 and rf_sort >= 0.72)
    return {
        "matched": matched,
        "similarity": round(similarity, 4),
        "lexical_score": round(lexical, 4),
        "semantic_score": round(semantic, 4) if semantic is not None else None,
        "method": method,
        "reason": "hybrid name & semantic similarity" if matched else "below match threshold",
    }


def resolve_entities(titles: list[str], threshold: float = 0.82) -> list[dict[str, Any]]:
    """Cluster product titles into canonical entity groups using hybrid resolution."""
    clusters: list[dict[str, Any]] = []
    for title in titles:
        t = str(title or "").strip()
        if not t:
            continue
        placed = False
        for c in clusters:
            res = match_entities(c["canonical"], t)
            if res["matched"] and res["similarity"] >= threshold:
                if t not in c["aliases"]:
                    c["aliases"].append(t)
                c["scores"].append(res["similarity"])
                placed = True
                break
        if not placed:
            clusters.append({"canonical": t, "aliases": [t], "scores": [1.0]})
    return [
        {"canonical": c["canonical"], "aliases": c["aliases"], "alias_count": len(c["aliases"])}
        for c in clusters
    ]


def discover_topics(records: list[dict[str, Any]], max_topics: int = 5) -> list[dict[str, Any]]:
    """Cluster localized TF-IDF vectors using deterministic spherical k-means."""
    docs = tuple(document(r) for r in records)
    if not docs or max_topics <= 0:
        return []
    bags, df, _ = corpus_index(docs)
    vectors = []
    for bag in bags:
        weights = {
            w: (1 + math.log(f)) * math.log((len(bags) + 1) / (0.5 + df[w]))
            for w, f in bag.items()
            if len(w) > 2
        }
        norm = math.sqrt(sum(v * v for v in weights.values())) or 1.0
        vectors.append({w: x / norm for w, x in weights.items()})

    def similarity(a, b):
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(w, 0) for w, v in a.items())

    active = [i for i, v in enumerate(vectors) if v]
    if not active:
        return []
    centers = [vectors[active[0]]]
    k = min(max_topics, max(1, round(math.sqrt(len(active) / 2))))
    for _ in range(1, k):
        farthest = min(active, key=lambda i: max(similarity(vectors[i], c) for c in centers))
        if any(similarity(vectors[farthest], c) > 0.999 for c in centers):
            break
        centers.append(vectors[farthest])
    previous = []
    assignments = [0] * len(active)
    for _ in range(16):
        assignments = [max(range(len(centers)), key=lambda j: similarity(vectors[i], centers[j])) for i in active]
        if assignments == previous:
            break
        previous = assignments
        accum = [Counter() for _ in centers]
        for i, cluster in zip(active, assignments):
            accum[cluster].update(vectors[i])
        for j, a in enumerate(accum):
            norm = math.sqrt(sum(v * v for v in a.values()))
            if norm:
                centers[j] = {w: x / norm for w, x in a.items()}
    result = []
    for j, center in enumerate(centers):
        ids = [records[i]["id"] for i, cluster in zip(active, assignments) if cluster == j]
        if ids:
            result.append(
                {
                    "terms": sorted(center, key=center.get, reverse=True)[:6],
                    "count": len(ids),
                    "evidence": ids,
                    "method": "spherical k-means on TF-IDF",
                }
            )
    return sorted(result, key=lambda t: -t["count"])


def cluster_complaints(records: list[dict[str, Any]], max_clusters: int = 5) -> list[dict[str, Any]]:
    """Cluster negative customer feedback using SentenceTransformer + KMeans (or TF-IDF fallback)."""
    cust = [r for r in records if r.get("kind") in ("review", "discussion", "comment") and r.get("text")]
    warm_sentiment_cache([str(r.get("text") or "").strip()[:500] for r in cust])
    negative_items: list[dict[str, Any]] = []
    for r in cust:
        text = str(r.get("text") or "").strip()
        aspects = aspect_sentiments(text[:500])
        neg_aspects = [a for a in aspects if a.get("label") == "negative"]
        overall = sentiment(text[:500])
        if neg_aspects or overall.get("label") == "negative":
            negative_items.append({
                "id": r["id"],
                "title": r.get("title", ""),
                "text": text[:600],
                "aspects": sorted({a["aspect"] for a in neg_aspects}),
                "url": r.get("url", ""),
                "source": r.get("source", ""),
            })
    if not negative_items:
        return []
    k = min(max_clusters, len(negative_items), max(1, round(math.sqrt(len(negative_items) / 2))))
    emb_path = resolve_model_path("MARKET_EMBEDDING_MODEL")
    texts = [item["text"] for item in negative_items]
    matrix = encode_texts(texts, model_path=emb_path) if emb_path else None
    method = "SentenceTransformer + KMeans"
    if matrix is None or len(negative_items) < 2:
        topics = discover_topics(negative_items, max_topics=k)
        return [
            {
                "cluster_id": idx,
                "label": ", ".join(t["terms"][:3]) or "general complaint",
                "terms": t["terms"],
                "count": t["count"],
                "evidence_ids": t["evidence"],
                "sample_excerpts": [it["text"][:220] for it in negative_items if it["id"] in t["evidence"]][:3],
                "method": "TF-IDF spherical k-means",
            }
            for idx, t in enumerate(topics, 1)
        ]
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(matrix)
    clusters = []
    for cid in range(k):
        members = [negative_items[i] for i, lbl in enumerate(labels) if lbl == cid]
        if not members:
            continue
        term_counts = Counter()
        aspect_counts = Counter()
        for m in members:
            term_counts.update(w for w in tokens(m["text"]) if len(w) > 3)
            aspect_counts.update(m["aspects"])
        top_terms = [w for w, _ in term_counts.most_common(5)]
        top_aspect = aspect_counts.most_common(1)[0][0] if aspect_counts else (top_terms[0] if top_terms else "complaint")
        clusters.append({
            "cluster_id": cid + 1,
            "label": f"{top_aspect}: {', '.join(top_terms[:3])}" if top_terms else top_aspect,
            "dominant_aspect": top_aspect,
            "terms": top_terms,
            "count": len(members),
            "evidence_ids": [m["id"] for m in members],
            "sample_excerpts": [m["text"][:240] for m in members[:3]],
            "method": method,
        })
    return sorted(clusters, key=lambda c: -c["count"])


def detect_price_anomalies(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect statistical price anomalies within comparable (currency, geography, historical) cohorts."""
    groups: dict[tuple[str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        price = r.get("price")
        currency = r.get("currency")
        if isinstance(price, (int, float)) and math.isfinite(price) and price > 0 and currency:
            key = (str(currency), str(r.get("geography") or "Unknown"), bool(r.get("historical")))
            groups[key].append(r)

    anomalies = []
    for (currency, geo, historical), items in groups.items():
        if len(items) < 5:
            continue
        vals = np.array([float(x["price"]) for x in items], dtype=float)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
        iqr = q3 - q1
        upper_iqr = q3 + 1.5 * iqr
        lower_iqr = max(0.0, q1 - 1.5 * iqr)
        for item, p in zip(items, vals):
            mod_z = (0.6745 * (p - med) / mad) if mad > 0 else 0.0
            if abs(mod_z) >= 3.0 or (iqr > 0 and (p > upper_iqr or p < lower_iqr)):
                anomalies.append({
                    "id": item["id"],
                    "title": item.get("title", ""),
                    "price": float(p),
                    "currency": currency,
                    "geography": geo,
                    "historical": historical,
                    "price_status": item.get("price_status") or ("historical" if historical else "current"),
                    "cohort_median": round(med, 2),
                    "modified_z": round(float(mod_z), 3),
                    "direction": "high_outlier" if p > med else "low_outlier",
                    "url": item.get("url", ""),
                })
    return sorted(anomalies, key=lambda a: -abs(a["modified_z"]))


def analyze_temporal_trends(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Bucket dated records by YYYY-MM to measure volume, sentiment shift, and linear trend slope."""
    dated = []
    for r in records:
        d = r.get("date")
        if not d:
            continue
        try:
            day = date.fromisoformat(str(d)[:10])
        except ValueError:
            continue
        dated.append((day, r))
    if not dated:
        return {"status": "unavailable", "reason": "No dated records available", "buckets": []}

    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for day, r in dated:
        buckets[day.strftime("%Y-%m")].append(r)

    warm_sentiment_cache([(it.get("title", "") + " " + it.get("text", ""))[:400] for _, it in dated])
    series = []
    for period in sorted(buckets):
        items = buckets[period]
        pos = neg = 0
        for it in items:
            lbl = sentiment((it.get("title", "") + " " + it.get("text", ""))[:400]).get("label")
            if lbl == "positive":
                pos += 1
            elif lbl == "negative":
                neg += 1
        series.append({
            "period": period,
            "count": len(items),
            "positive": pos,
            "negative": neg,
            "sources": sorted({str(it.get("source", "")) for it in items if it.get("source")}),
            "evidence_ids": [it["id"] for it in items[:10]],
        })

    slope = 0.0
    p_value = None
    if len(series) >= 3:
        x = np.arange(len(series), dtype=float)
        y = np.array([b["count"] for b in series], dtype=float)
        res = stats.linregress(x, y)
        slope = round(float(res.slope), 4)
        p_value = round(float(res.pvalue), 4) if math.isfinite(res.pvalue) else None

    return {
        "status": "measured",
        "dated_records": len(dated),
        "undated_excluded": len(records) - len(dated),
        "periods": len(series),
        "volume_slope_per_month": slope,
        "slope_p_value": p_value,
        "buckets": series,
    }


def compute_correlations(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Pearson & Spearman correlations across comparable numeric product cohorts."""
    cohorts: dict[tuple[str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("kind") != "product":
            continue
        if isinstance(r.get("price"), (int, float)) and isinstance(r.get("rating"), (int, float)):
            key = (str(r.get("currency") or "Unknown"), str(r.get("geography") or "Unknown"), bool(r.get("historical")))
            cohorts[key].append(r)

    results = []
    for (currency, geo, historical), items in cohorts.items():
        if len(items) < 5:
            continue
        prices = np.array([float(x["price"]) for x in items], dtype=float)
        ratings = np.array([float(x["rating"]) for x in items], dtype=float)
        if np.std(prices) == 0 or np.std(ratings) == 0:
            continue
        pr, pp = stats.pearsonr(prices, ratings)
        sr, sp = stats.spearmanr(prices, ratings)
        results.append({
            "pair": "discounted_price vs rating",
            "currency": currency,
            "geography": geo,
            "historical": historical,
            "sample_size": len(items),
            "pearson_r": round(float(pr), 4),
            "pearson_p": round(float(pp), 4),
            "spearman_rho": round(float(sr), 4),
            "spearman_p": round(float(sp), 4),
            "evidence_ids": [x["id"] for x in items[:15]],
            "caveat": "Correlation in historical/observed catalog listings does not imply causation.",
        })
    return results


def search_evidence(query: str, records: list[dict[str, Any]], *, kinds=None, sources=None, after=None, before=None, limit=8):
    """Metadata-constrained retrieval. Undated evidence cannot pass a date filter."""
    start = date.fromisoformat(after) if after else None
    end = date.fromisoformat(before) if before else None
    if start and end and start > end:
        raise ValueError("Start date exceeds end date")
    filtered = []
    seen = set()
    for record in records:
        if kinds and record.get("kind") not in kinds:
            continue
        if sources and record.get("source") not in sources:
            continue
        if start or end:
            try:
                day = date.fromisoformat(str(record.get("date"))[:10])
            except ValueError:
                continue
            if (start and day < start) or (end and day > end):
                continue
        key = record.get("id")
        if key and key not in seen:
            filtered.append(record)
            seen.add(key)
    return rank(query, filtered, limit=limit)
