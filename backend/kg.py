"""Evidence-backed Market Knowledge Graph using NetworkX and persistent SQLite storage."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from typing import Any

import networkx as nx

from backend.catalog import KNOWN_AUDIO_BRANDS, infer_brand
from backend.market_ml import ASPECTS, aspect_sentiments, discover_topics, extract_aspect_clauses, sentiment, warm_sentiment_cache
from backend.store import connect

FEATURE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Active Noise Cancellation": ("active noise cancellation", "anc", "noise cancelling", "noise cancellation"),
    "Battery Endurance": ("battery", "playtime", "fast charging", "usb-c", "charging case"),
    "Call Quality & Mic": ("microphone", "mic", "call quality", "enc", "voice pickup"),
    "Comfort & Ergonomics": ("comfort", "ergonomic", "ear tip", "lightweight", "fit"),
    "Low Latency Gaming Mode": ("low latency", "gaming mode", "ms latency"),
    "Bluetooth Multipoint": ("multipoint", "bluetooth 5.", "ldac", "aptx", "aac"),
    "Water Resistance (IPX)": ("ipx", "ip5", "water resistant", "sweatproof", "waterproof"),
    "Companion App & EQ": ("equalizer", "companion app", "eq", "firmware update"),
}

DEMAND_PATTERNS = (
    re.compile(r"(?:wish|need|want|looking for|should have|missing|lack(?:ing)?)\s+([a-z0-9\s\-]{4,45})", re.I),
)


def _node_id(node_type: str, label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")[:40]
    digest = hashlib.sha256(f"{node_type}:{label.lower()}".encode("utf-8")).hexdigest()[:8]
    return f"{node_type.lower()}:{slug or 'item'}:{digest}"


def _edge_id(src: str, rel: str, dst: str) -> str:
    return hashlib.sha256(f"{src}|{rel}|{dst}".encode("utf-8")).hexdigest()[:24]


def build_workspace_graph(workspace_id: int, workspace: dict[str, Any], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract strictly evidence-backed nodes and relationships from workspace profile and records."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}

    def add_node(node_type: str, label: str, evidence_id: str | None = None, **props: Any) -> str:
        clean_label = str(label).strip()[:140]
        nid = _node_id(node_type, clean_label)
        if nid not in nodes:
            nodes[nid] = {
                "id": nid,
                "node_type": node_type,
                "label": clean_label,
                "properties": dict(props),
                "evidence_ids": set(),
            }
        else:
            nodes[nid]["properties"].update({k: v for k, v in props.items() if v is not None})
        if evidence_id:
            nodes[nid]["evidence_ids"].add(evidence_id)
        return nid

    def add_edge(src: str, rel: str, dst: str, evidence_id: str, source_url: str,
                 confidence: float = 0.85, extracted_by: str = "evidence_parser") -> None:
        if not evidence_id:
            return
        eid = _edge_id(src, rel, dst)
        if eid not in edges:
            edges[eid] = {
                "id": eid,
                "source_id": src,
                "target_id": dst,
                "relation": rel,
                "evidence_ids": set(),
                "source_urls": set(),
                "confidence": confidence,
                "extracted_by": extracted_by,
            }
        edges[eid]["evidence_ids"].add(evidence_id)
        if source_url:
            edges[eid]["source_urls"].add(source_url)
        edges[eid]["confidence"] = max(edges[eid]["confidence"], confidence)

    company_name = workspace.get("company_name") or workspace.get("name") or "Target Business"
    company_nid = add_node("Company", company_name, website=workspace.get("website") or "",
                           category=workspace.get("product_category") or "")

    competitor_names = list(workspace.get("competitors") or [])
    known_brands_lower = {b.lower(): b for b in KNOWN_AUDIO_BRANDS}
    for cname in competitor_names:
        if isinstance(cname, dict):
            label = cname.get("name") or ""
        else:
            label = str(cname)
        if label.strip():
            comp_nid = add_node("Competitor", label.strip())
            # Only create COMPETES_WITH if workspace explicitly lists competitor (self-declared context)
            add_edge(company_nid, "TRACKS_COMPETITOR", comp_nid, "workspace-profile",
                     workspace.get("website") or "workspace://profile", confidence=1.0, extracted_by="workspace_config")

    aspect_negative_counts: Counter[str] = Counter()
    aspect_evidence: dict[str, list[tuple[str, str]]] = defaultdict(list)

    # Batch-warm all review/discussion aspect clauses once so DistilBERT executes in vectorized batches
    review_clauses = [
        cl
        for rec in records
        if str(rec.get("kind") or "") in ("review", "discussion", "comment")
        for _, cl in extract_aspect_clauses(str(rec.get("text") or "")[:450])
    ]
    if review_clauses:
        warm_sentiment_cache(review_clauses)

    for rec in records:
        rid = str(rec["id"])
        url = str(rec.get("url") or rec.get("source_url") or "")
        kind = str(rec.get("kind") or "")
        title = str(rec.get("title") or "")
        text = str(rec.get("text") or "")
        combined = f"{title} {text}"

        brand = rec.get("brand") or infer_brand(combined)
        brand_nid = None
        if brand:
            brand_nid = add_node("Brand", brand, evidence_id=rid)
            if brand.lower() in {c.lower() if isinstance(c, str) else str(c.get("name", "")).lower() for c in competitor_names}:
                comp_nid = add_node("Competitor", brand, evidence_id=rid)
                add_edge(comp_nid, "OWNS_BRAND", brand_nid, rid, url, confidence=0.95, extracted_by="brand_match")

        product_nid = None
        if kind == "product" and title:
            product_nid = add_node(
                "Product",
                title[:100],
                evidence_id=rid,
                product_id=rec.get("product_id"),
                price=rec.get("price"),
                currency=rec.get("currency"),
                historical=bool(rec.get("historical")),
                geography=rec.get("geography"),
            )
            if brand_nid:
                add_edge(brand_nid, "OFFERS_PRODUCT", product_nid, rid, url, confidence=0.9, extracted_by="catalog_record")

        # Extract evidence-backed features mentioned in product specs or reviews
        low_comb = combined.lower()
        for feat_name, kws in FEATURE_KEYWORDS.items():
            if any(kw in low_comb for kw in kws):
                feat_nid = add_node("Feature", feat_name, evidence_id=rid)
                if product_nid:
                    add_edge(product_nid, "HAS_FEATURE", feat_nid, rid, url, confidence=0.85, extracted_by="feature_extraction")
                elif brand_nid:
                    add_edge(brand_nid, "ASSOCIATED_WITH_FEATURE", feat_nid, rid, url, confidence=0.75, extracted_by="feature_extraction")

        # Extract evidence-backed customer complaints & demands from reviews/discussions
        if kind in ("review", "discussion", "comment"):
            aspects = aspect_sentiments(text[:450])
            for asp in aspects:
                if asp.get("label") == "negative":
                    comp_label = f"Complaint: {asp['aspect']}"
                    comp_nid = add_node("Complaint", comp_label, evidence_id=rid, aspect=asp["aspect"])
                    aspect_negative_counts[asp["aspect"]] += 1
                    aspect_evidence[asp["aspect"]].append((rid, url))
                    if product_nid:
                        add_edge(product_nid, "RECEIVES_COMPLAINT", comp_nid, rid, url, confidence=0.85, extracted_by="aspect_sentiment")
                    elif brand_nid:
                        add_edge(brand_nid, "RECEIVES_COMPLAINT", comp_nid, rid, url, confidence=0.8, extracted_by="aspect_sentiment")
                    # Link complaint to corresponding feature if known
                    for feat_name, kws in FEATURE_KEYWORDS.items():
                        if any(kw in asp.get("excerpt", "").lower() for kw in kws) or asp["aspect"] in feat_name.lower():
                            feat_nid = add_node("Feature", feat_name, evidence_id=rid)
                            add_edge(comp_nid, "IMPACTS_FEATURE", feat_nid, rid, url, confidence=0.85, extracted_by="aspect_feature_link")
                            break

            for pat in DEMAND_PATTERNS:
                for m in pat.finditer(text[:900]):
                    phrase = " ".join(m.group(1).split())
                    if 4 <= len(phrase) <= 45 and any(k in phrase.lower() for k in ("battery", "anc", "mic", "fit", "comfort", "usb", "multipoint", "price", "sound", "app", "case")):
                        dem_nid = add_node("Demand", f"Demand: {phrase[:60]}", evidence_id=rid)
                        if brand_nid:
                            add_edge(dem_nid, "TARGETS_BRAND", brand_nid, rid, url, confidence=0.75, extracted_by="demand_pattern")

        # Extract trends from dated news / announcements
        if kind in ("news", "announcement") and rec.get("date"):
            trend_source = rec.get("source") or "Market News"
            for feat_name, kws in FEATURE_KEYWORDS.items():
                if any(kw in low_comb for kw in kws):
                    tr_nid = add_node("Trend", f"Trend: {feat_name}", evidence_id=rid, latest_date=rec.get("date"))
                    feat_nid = add_node("Feature", feat_name, evidence_id=rid)
                    add_edge(tr_nid, "HIGHLIGHTS_FEATURE", feat_nid, rid, url, confidence=0.8, extracted_by="news_trend_match")
                    if brand_nid:
                        add_edge(brand_nid, "FEATURED_IN_TREND", tr_nid, rid, url, confidence=0.8, extracted_by="news_trend_match")

    # Derive evidence-backed Opportunities ONLY where >=2 negative evidence records exist for an aspect
    for aspect, count in aspect_negative_counts.most_common(6):
        if count >= 2:
            ev_list = aspect_evidence[aspect]
            opp_nid = add_node("Opportunity", f"Improve {aspect} reliability & design", evidence_id=ev_list[0][0], complaint_count=count)
            comp_nid = _node_id("Complaint", f"Complaint: {aspect}")
            for rid, url in ev_list[:15]:
                nodes[opp_nid]["evidence_ids"].add(rid)
                if comp_nid in nodes:
                    add_edge(opp_nid, "ADDRESSES_COMPLAINT", comp_nid, rid, url, confidence=0.88, extracted_by="gap_synthesis")
                add_edge(company_nid, "HAS_OPPORTUNITY", opp_nid, rid, url, confidence=0.85, extracted_by="gap_synthesis")

    # Persist into SQLite
    with closing(connect()) as conn, conn:
        conn.execute("DELETE FROM kg_edges WHERE workspace_id=?", (workspace_id,))
        conn.execute("DELETE FROM kg_nodes WHERE workspace_id=?", (workspace_id,))
        conn.executemany(
            "INSERT INTO kg_nodes(id, workspace_id, node_type, label, properties_json, evidence_ids_json) VALUES (?,?,?,?,?,?)",
            [
                (
                    n["id"],
                    workspace_id,
                    n["node_type"],
                    n["label"],
                    json.dumps(n["properties"], ensure_ascii=False),
                    json.dumps(sorted(n["evidence_ids"])),
                )
                for n in nodes.values()
            ],
        )
        conn.executemany(
            "INSERT INTO kg_edges(id, workspace_id, source_id, target_id, relation, evidence_ids_json, source_urls_json, confidence, extracted_by) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    e["id"],
                    workspace_id,
                    e["source_id"],
                    e["target_id"],
                    e["relation"],
                    json.dumps(sorted(e["evidence_ids"])),
                    json.dumps(sorted(e["source_urls"])),
                    float(e["confidence"]),
                    e["extracted_by"],
                )
                for e in edges.values()
            ],
        )

    return {"nodes": len(nodes), "edges": len(edges), "workspace_id": workspace_id}


def load_nx_graph(workspace_id: int) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    with closing(connect()) as conn:
        for row in conn.execute("SELECT * FROM kg_nodes WHERE workspace_id=?", (workspace_id,)).fetchall():
            g.add_node(
                row["id"],
                node_type=row["node_type"],
                label=row["label"],
                properties=json.loads(row["properties_json"] or "{}"),
                evidence_ids=json.loads(row["evidence_ids_json"] or "[]"),
            )
        for row in conn.execute("SELECT * FROM kg_edges WHERE workspace_id=?", (workspace_id,)).fetchall():
            g.add_edge(
                row["source_id"],
                row["target_id"],
                key=row["id"],
                relation=row["relation"],
                evidence_ids=json.loads(row["evidence_ids_json"] or "[]"),
                source_urls=json.loads(row["source_urls_json"] or "[]"),
                confidence=row["confidence"],
                extracted_by=row["extracted_by"],
            )
    return g


def export_graph(workspace_id: int, *, node_type: str | None = None, query: str | None = None, limit: int = 120) -> dict[str, Any]:
    g = load_nx_graph(workspace_id)
    q = (query or "").strip().lower()
    matched_ids = []
    for nid, attrs in g.nodes(data=True):
        if node_type and attrs.get("node_type") != node_type:
            continue
        if q and q not in attrs.get("label", "").lower() and q not in attrs.get("node_type", "").lower():
            continue
        matched_ids.append(nid)
    # Prioritize higher-degree nodes if truncated
    matched_ids.sort(key=lambda nid: (-g.degree(nid), nid))
    selected = set(matched_ids[:limit])
    # Include immediate neighbors if filtering by query so subgraph is connected
    if q:
        for nid in list(selected):
            for nbr in list(g.successors(nid))[:5] + list(g.predecessors(nid))[:5]:
                if len(selected) < limit:
                    selected.add(nbr)

    out_nodes = [
        {"id": nid, **g.nodes[nid], "degree": g.degree(nid)}
        for nid in selected
        if nid in g.nodes
    ]
    out_edges = []
    for u, v, k, data in g.edges(keys=True, data=True):
        if u in selected and v in selected:
            out_edges.append({"id": k, "source": u, "target": v, **data})

    type_counts = Counter(attrs.get("node_type", "Other") for _, attrs in g.nodes(data=True))
    return {
        "workspace_id": workspace_id,
        "total_nodes": g.number_of_nodes(),
        "total_edges": g.number_of_edges(),
        "type_counts": dict(type_counts),
        "nodes": out_nodes,
        "edges": out_edges,
    }


def query_neighbors(workspace_id: int, entity_query: str, limit: int = 20) -> list[dict[str, Any]]:
    g = load_nx_graph(workspace_id)
    q = entity_query.strip().lower()
    hits = []
    for nid, attrs in g.nodes(data=True):
        if q in attrs.get("label", "").lower():
            for _, target, data in g.out_edges(nid, data=True):
                hits.append({
                    "source": attrs.get("label"),
                    "source_type": attrs.get("node_type"),
                    "relation": data["relation"],
                    "target": g.nodes[target].get("label"),
                    "target_type": g.nodes[target].get("node_type"),
                    "evidence_ids": data.get("evidence_ids", []),
                    "source_urls": data.get("source_urls", []),
                })
            for src, _, data in g.in_edges(nid, data=True):
                hits.append({
                    "source": g.nodes[src].get("label"),
                    "source_type": g.nodes[src].get("node_type"),
                    "relation": data["relation"],
                    "target": attrs.get("label"),
                    "target_type": attrs.get("node_type"),
                    "evidence_ids": data.get("evidence_ids", []),
                    "source_urls": data.get("source_urls", []),
                })
    return hits[:limit]


def find_market_gaps(workspace_id: int) -> list[dict[str, Any]]:
    """Return evidence-backed Complaint -> Feature -> Opportunity chains."""
    g = load_nx_graph(workspace_id)
    gaps = []
    for nid, attrs in g.nodes(data=True):
        if attrs.get("node_type") != "Opportunity":
            continue
        related_complaints = []
        evidence_ids = set(attrs.get("evidence_ids", []))
        source_urls = set()
        for _, target, data in g.out_edges(nid, data=True):
            if data.get("relation") == "ADDRESSES_COMPLAINT":
                related_complaints.append(g.nodes[target].get("label"))
                evidence_ids.update(data.get("evidence_ids", []))
                source_urls.update(data.get("source_urls", []))
        gaps.append({
            "opportunity": attrs.get("label"),
            "complaint_count": (attrs.get("properties") or {}).get("complaint_count", len(evidence_ids)),
            "complaints": related_complaints,
            "evidence_ids": sorted(evidence_ids),
            "source_urls": sorted(source_urls),
        })
    return sorted(gaps, key=lambda x: -x["complaint_count"])


def compute_competitor_feature_matrix(
    monitored_features: list[str],
    records: list[dict[str, Any]],
    competitors: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Build an evidence-backed Competitor x Monitored Feature matrix from actual catalog & review records."""
    feats = [str(f).strip() for f in (monitored_features or []) if str(f).strip()]
    if not feats:
        feats = list(FEATURE_KEYWORDS.keys())[:5]
    target_brands = {
        (c.get("name") if isinstance(c, dict) else str(c)).strip().lower(): (c.get("name") if isinstance(c, dict) else str(c)).strip()
        for c in (competitors or [])
        if str(c.get("name") if isinstance(c, dict) else c).strip()
    }
    matrix: dict[str, dict[str, Any]] = {}
    for rec in records:
        txt = f"{rec.get('title', '')} {rec.get('text', '')}".strip()
        brand = rec.get("brand") or rec.get("competitor") or infer_brand(txt)
        if not brand:
            continue
        if target_brands and brand.lower() in target_brands:
            brand = target_brands[brand.lower()]
        row = matrix.setdefault(brand, {"brand": brand, "total_records": 0, "features": {}})
        row["total_records"] += 1
        low = txt.lower()
        for feat in feats:
            kws = FEATURE_KEYWORDS.get(feat) or tuple(w for w in re.findall(r"[a-z0-9]{2,}", feat.lower()))
            if not kws:
                continue
            if any(kw in low for kw in kws):
                cell = row["features"].setdefault(feat, {"mentions": 0, "positive": 0, "negative": 0, "evidence_ids": []})
                cell["mentions"] += 1
                if len(cell["evidence_ids"]) < 5:
                    cell["evidence_ids"].append(str(rec["id"]))
                if rec.get("kind") in ("review", "discussion", "comment"):
                    lbl = sentiment(txt[:400]).get("label")
                    if lbl == "positive":
                        cell["positive"] += 1
                    elif lbl == "negative":
                        cell["negative"] += 1
    return sorted(matrix.values(), key=lambda x: -x["total_records"])[:12]
