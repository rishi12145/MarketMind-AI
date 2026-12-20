import csv
import json
import math
import statistics
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def investigate(folder):
    prices = defaultdict(list)
    activity = []
    issues = []
    reviews = []
    news = []
    seen = set()
    for path in sorted(folder.glob("*")):
        try:
            if path.suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    for i, row in enumerate(csv.DictReader(stream), 2):
                        try:
                            day = date.fromisoformat(row["date"]).isoformat()
                            value = float(row["price"])
                            if not math.isfinite(value) or value <= 0:
                                raise ValueError("Invalid price")
                            key = (row["product"].strip().casefold(), row["retailer"].strip(), day)
                            if key in seen:
                                continue
                            seen.add(key)
                            prices[key[:2]].append(dict(date=day, price=value, evidence=f"{path.name}#{i}"))
                        except (ValueError, KeyError) as exc:
                            issues.append(f"{path.name} row {i}: {exc}")
            elif path.suffix == ".json":
                for row in json.loads(path.read_text(encoding="utf-8-sig")):
                    if row["id"] in seen:
                        continue
                    seen.add(row["id"])
                    message = row["text"].lower()
                    negative = any(word in message for word in ["broken", "late", "leaked", "expensive"])
                    positive = any(word in message for word in ["great", "love", "excellent"])
                    reviews.append(dict(**row, sentiment="Mixed" if negative and positive else "Negative" if negative else "Positive" if positive else "Neutral"))
            elif path.suffix == ".xml":
                for item in ElementTree.parse(path).findall(".//item"):
                    news.append(item.findtext("title", ""))
        except (ValueError, KeyError, TypeError, ElementTree.ParseError) as exc:
            issues.append(f"{path.name}: {exc}")
    activity.append(f"Quality check: {len(issues)} input issues")
    signals = []
    series = []
    for (product, retailer), rows in prices.items():
        rows.sort(key=lambda r: r["date"])
        series.append(dict(product=product, retailer=retailer, history=rows))
        if len(rows) >= 2:
            baseline = statistics.median(r["price"] for r in rows[:-1])
            change = round(100 * (rows[-1]["price"] / baseline - 1), 1)
            if abs(change) >= 5:
                signals.append(dict(title=f"{retailer}: {product}", change=change, recommendation="Review the offer and its duration before adjusting your price.", evidence=[r["evidence"] for r in rows]))
    activity.append(f"Pricing: compared {len(series)} product and retailer histories")
    opportunities = []
    for topic in ["lactose-free", "sugar-free", "packaging", "delivery"]:
        matches = [r for r in reviews if topic in r["text"].lower()]
        if matches:
            corroboration = [title for title in news if topic in title.lower()]
            opportunities.append(dict(topic=topic, mentions=len(matches), evidence=[r["id"] for r in matches], headlines=corroboration, recommendation=f"Interview customers about {topic}." if len(matches) >= 2 else "Collect additional feedback before acting."))
    opportunities.sort(key=lambda r: -r["mentions"])
    activity.extend([f"Sentiment: classified {len(reviews)} comments", f"Research: searched {len(news)} headlines for corroboration", f"Verification: retained citations for {len(signals)} price signals", f"Strategy: ranked {len(opportunities)} topics by mentions"])
    return dict(run=datetime.now(timezone.utc).isoformat(), series=series, signals=signals, reviews=reviews, opportunities=opportunities, activity=activity, issues=issues, news=news)
