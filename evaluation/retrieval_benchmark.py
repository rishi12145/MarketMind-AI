"""Measure retrieval of known products using review content and catalog ASIN labels.

Records without a matching product are excluded and the count is disclosed.
Product titles are excluded from queries to avoid trivial copy matching.
"""
import json
import statistics
import time
from pathlib import Path

from backend.catalog import load_records
from backend.market_ml import ROOT, rank


def evaluate(records):
    products=[r for r in records if r.get("kind")=="product" and r.get("product_id")]
    product_ids={r["product_id"] for r in products}
    reviews=[r for r in records if r.get("kind")=="review" and r.get("product_id") and r.get("text")]
    queries=[r for r in reviews if r["product_id"] in product_ids]
    if not queries:
        return {"status":"unavailable","reason":"No product-review pairs with shared source-provided SKU",
                "product_count":len(products),"query_count":0,"unpaired":len(reviews)}
    ranks=[]
    elapsed=[]
    for row in queries:
        query=row["text"][:500]
        start=time.perf_counter()
        results=rank(query,products,limit=10)
        elapsed.append((time.perf_counter()-start)*1000)
        ranks.append(next((i for i,c in enumerate(results,1) if c["product_id"]==row["product_id"]),0))
    return {"status":"measured","product_count":len(products),"query_count":len(queries),
            "unpaired":len(reviews)-len(queries),"recall_at_1":sum(r==1 for r in ranks)/len(ranks),
            "recall_at_10":sum(r>0 for r in ranks)/len(ranks),"mrr_at_10":statistics.mean(1/r if r else 0 for r in ranks),
            "median_latency_ms":statistics.median(elapsed),"reference":"shared original ASIN",
            "scope":"Historical catalog. Review text may mention brand or model. Measures known-item retrieval only."}


if __name__=="__main__":
    result=evaluate(load_records())
    print(json.dumps(result,indent=2))
    (ROOT/"evaluation"/"retrieval-results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
