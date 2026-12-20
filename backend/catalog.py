"""Bounded, provenance-tracked connectors for competitive market intelligence."""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import re
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote_plus, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from backend.security import sanitize_untrusted_text, validate_safe_url

ROOT = Path(__file__).resolve().parents[1] / "sources" / "electronics"
MAX_BYTES = 16 * 1024 * 1024
AUDIO = re.compile(r"\b(?:head\s?(?:phone|set)s?|ear\s?(?:bud|phone|piece)s?|airpods?|tws|airdopes|anc|noise\s+cancell\w+)\b", re.I)

DATASET = "https://raw.githubusercontent.com/thanhmaitran/amazon-product-intelligence/main/data/raw/amazon.csv"
UCI = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
NEWS = "https://news.samsung.com/global/tag/galaxy-buds/feed"
SOUNDGUYS = "https://www.soundguys.com/feed/"
APPLE_NEWS = "https://www.apple.com/newsroom/rss-feed.rss"
HN = "https://hn.algolia.com/api/v1/search_by_date?query=earbuds&tags=story&hitsPerPage=60"
HN_COMMENTS = "https://hn.algolia.com/api/v1/search_by_date?query=earbuds&tags=comment&hitsPerPage=60"
GITHUB_AUDIO = "https://api.github.com/search/repositories?q=earbuds+OR+%22bluetooth+audio%22+OR+%22noise+cancellation%22&sort=updated&per_page=30"
GDELT_AUDIO = "https://api.gdeltproject.org/api/v2/doc/doc?query=earbuds&mode=ArtList&maxrecords=25&format=json"
AUTOEQ = "https://raw.githubusercontent.com/jaakkopasanen/AutoEq/master/results/INDEX.md"

KNOWN_AUDIO_BRANDS = (
    "boAt", "Noise", "OnePlus", "Realme", "Sony", "Samsung", "Apple", "JBL",
    "Sennheiser", "Bose", "Skullcandy", "Soundcore", "Anker", "Jabra", "Nothing",
    "Boult", "Zebronics", "Ptron", "Mivi", "Marshall", "Beats", "Redmi", "Xiaomi",
    "Oppo", "Vivo", "Logitech", "HyperX", "Audio-Technica", "Philips", "Panasonic",
)

CONNECTOR_META: dict[str, dict[str, str]] = {
    "autoeq": {
        "label": "AutoEq Headphone Measurement Index",
        "kind": "product",
        "restrictions": "Public GitHub index. Establishes measured model names only; no prices, availability, or market share.",
    },
    "amazon-india": {
        "label": "Amazon India Historical Electronics Catalog",
        "kind": "product_and_review",
        "restrictions": "Historical snapshot via GitHub research mirror. Undated INR prices; review_content concatenates multiple reviews without per-review dates.",
    },
    "uci-audio": {
        "label": "UCI Sentiment Labelled Sentences (Audio Subset)",
        "kind": "review",
        "restrictions": "Historical English review sentences (CC BY 4.0, DOI 10.24432/C57604). Undated; binary sentiment benchmark only.",
    },
    "samsung-news": {
        "label": "Samsung Global Newsroom (Galaxy Buds RSS)",
        "kind": "announcement",
        "restrictions": "Official manufacturer RSS feed. Statements reflect publisher claims; rate-limited to standard RSS polling.",
    },
    "soundguys-news": {
        "label": "SoundGuys Audio Reviews & News (RSS)",
        "kind": "news",
        "restrictions": "Public editorial RSS feed covering headphones, wireless earbuds, ANC, and Bluetooth audio.",
    },
    "apple-news": {
        "label": "Apple Newsroom (Audio / AirPods RSS)",
        "kind": "announcement",
        "restrictions": "Official manufacturer Atom RSS feed filtered for AirPods/Beats/audio releases.",
    },
    "hn-earbuds": {
        "label": "Hacker News Stories (Algolia API)",
        "kind": "discussion",
        "restrictions": "Public community stories via Algolia HN API. English tech community; does not represent verified buyers or all geographies.",
    },
    "hn-comments": {
        "label": "Hacker News Comments (Algolia API)",
        "kind": "discussion",
        "restrictions": "Public community comments via Algolia HN API. Reflects commenter opinions; not verified purchase reviews.",
    },
    "github-audio": {
        "label": "GitHub Audio & Companion App Repositories",
        "kind": "technology",
        "restrictions": "Public GitHub REST search API (unauthenticated 10 req/min limit). Reflects open-source tooling/firmware signals.",
    },
    "gdelt-audio": {
        "label": "GDELT Project Global News (Audio)",
        "kind": "news",
        "restrictions": "Public GDELT Doc 2.0 API. Subject to upstream query timeouts and rate limits; English media coverage only.",
    },
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
    os.replace(file.name, path)


def save_json(path: Path, value: Any) -> None:
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=1).encode("utf-8"))


def read_json(path: Path, fallback: Any) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else fallback


def clean(value: Any) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", str(value or ""))).split())


def infer_brand(title: str) -> str | None:
    low = title.lower()
    for brand in KNOWN_AUDIO_BRANDS:
        if re.search(r"\b" + re.escape(brand.lower()) + r"\b", low):
            return brand
    return None


def fetch(url: str, *, headers: dict[str, str] | None = None, timeout: int = 18) -> bytes:
    validate_safe_url(url, resolve_dns=True)
    req_headers = {"User-Agent": "MarketMind-Research/2.0", "Accept-Encoding": "identity"}
    if headers:
        req_headers.update(headers)
    request = Request(url, headers=req_headers)
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError("Exceeded source byte limit")
            return data
        except HTTPError as exc:
            if exc.code in (401, 403, 451):
                raise PermissionError(f"Access restricted by upstream (HTTP {exc.code})") from exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            wait = exc.headers.get("Retry-After")
            if wait and (not wait.isdigit() or int(wait) > 10):
                raise
            time.sleep(int(wait) if wait else 2 ** attempt)
    raise OSError("Exhausted fetch retries")


def amount(value: Any) -> float | None:
    match = re.fullmatch(r"[₹$£€]?\s*([0-9,]+(?:\.\d+)?)", str(value or "").strip())
    return float(match[1].replace(",", "")) if match else None


def safe_float(value: Any) -> float | None:
    try:
        num = float(str(value or "").replace(",", "").strip())
        return num if num == num and abs(num) < 1e12 else None
    except ValueError:
        return None


def products(raw: bytes):
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    for n, row in enumerate(rows, 2):
        if not AUDIO.search(row.get("product_name", "") + " " + row.get("category", "")):
            continue
        asin = (row.get("product_id") or "").strip()
        if not re.fullmatch(r"[A-Z0-9]{10}", asin):
            continue
        title = clean(row.get("product_name"))
        brand = infer_brand(title)
        link = "https://www.amazon.in/dp/" + asin
        rating = safe_float(row.get("rating"))
        actual_price = amount(row.get("actual_price"))
        discounted_price = amount(row.get("discounted_price"))
        common = dict(
            title=title,
            url=link,
            date=None,
            source="Amazon India historical catalog",
            product_id=asin,
            brand=brand,
            competitor=brand,
            geography="India",
            historical=True,
            source_locator=f"CSV record {n}",
        )
        yield dict(
            **common,
            id="catalog-" + asin,
            kind="product",
            text=clean(row.get("about_product")),
            price=discounted_price,
            actual_price=actual_price,
            rating=rating,
            currency="INR",
            price_status="undated historical snapshot",
        )
        review = clean(row.get("review_content"))
        if review:
            yield dict(
                **common,
                id="review-bundle-" + asin,
                kind="review",
                text=review,
                rating=rating,
                observation_unit="concatenated reviews; individual boundaries unknown",
            )


def reviews(raw: bytes):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        name = "sentiment labelled sentences/amazon_cells_labelled.txt"
        if archive.getinfo(name).file_size > 2_000_000:
            raise ValueError("Unexpected review archive member size")
        lines = archive.read(name).decode("utf-8-sig").splitlines()
    for n, line in enumerate(lines, 1):
        sentence, label = line.rsplit("\t", 1)
        if AUDIO.search(sentence) and label in ("0", "1"):
            yield dict(
                id=f"uci-audio-{n}",
                title="Amazon audio accessory review excerpt",
                text=sentence.strip(),
                url="https://doi.org/10.24432/C57604",
                date=None,
                kind="review",
                source="UCI Sentiment Labelled Sentences",
                historical=True,
                source_locator=f"{name}, line {n}",
                sentiment_label=int(label),
                observation_unit="single review sentence; product identity unavailable",
            )


def news(raw: bytes):
    for item in ElementTree.fromstring(raw).findall(".//item"):
        title = clean(item.findtext("title"))
        link = item.findtext("link", "").strip()
        if urlsplit(link).hostname != "news.samsung.com" or not title:
            continue
        published = parsedate_to_datetime(item.findtext("pubDate")).date().isoformat()
        yield dict(
            id="samsung-" + hashlib.sha256(link.encode()).hexdigest()[:20],
            title=title,
            text=clean(item.findtext("description"))[:1200] or title,
            url=link,
            date=published,
            source="Samsung Global Newsroom",
            kind="announcement",
            source_locator=link,
            evidence_type="manufacturer statement",
            brand="Samsung",
            competitor="Samsung",
            historical=False,
        )


def soundguys_parser(raw: bytes):
    for item in ElementTree.fromstring(raw).findall(".//item"):
        title = clean(item.findtext("title"))
        link = (item.findtext("link") or "").strip()
        if urlsplit(link).hostname not in ("www.soundguys.com", "soundguys.com") or not title:
            continue
        pub = item.findtext("pubDate")
        day = None
        if pub:
            try:
                day = parsedate_to_datetime(pub).date().isoformat()
            except (TypeError, ValueError):
                day = None
        desc = clean(item.findtext("description"))
        brand = infer_brand(title + " " + desc)
        yield dict(
            id="soundguys-" + hashlib.sha256(link.encode()).hexdigest()[:20],
            title=title,
            text=(desc[:1500] or title),
            url=link,
            date=day,
            source="SoundGuys RSS",
            kind="news",
            brand=brand,
            competitor=brand,
            source_locator=link,
            evidence_type="independent audio publication RSS excerpt",
            historical=False,
        )


def apple_news_parser(raw: bytes, *, filter_audio: bool = False):
    root = ElementTree.fromstring(raw)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = root.findall(".//atom:entry", ns) or root.findall(".//entry") or root.findall(".//item")
    for entry in entries:
        title = clean(entry.findtext("atom:title", namespaces=ns) or entry.findtext("title"))
        link_el = entry.find("atom:link", ns)
        link = (link_el.attrib.get("href", "") if link_el is not None else entry.findtext("link") or "").strip()
        summary = clean(
            entry.findtext("atom:summary", namespaces=ns)
            or entry.findtext("atom:content", namespaces=ns)
            or entry.findtext("summary")
            or entry.findtext("description")
        )
        updated = (
            entry.findtext("atom:updated", namespaces=ns)
            or entry.findtext("atom:published", namespaces=ns)
            or entry.findtext("updated")
            or entry.findtext("pubDate")
            or ""
        )
        if not title or not link:
            continue
        if filter_audio and not AUDIO.search(title + " " + summary):
            continue
        day = None
        if updated:
            try:
                day = datetime.fromisoformat(updated.replace("Z", "+00:00")).date().isoformat()
            except ValueError:
                try:
                    day = parsedate_to_datetime(updated).date().isoformat()
                except (ValueError, TypeError):
                    day = None
        yield dict(
            id="apple-" + hashlib.sha256(link.encode()).hexdigest()[:20],
            title=title,
            text=(summary[:1200] or title),
            url=link,
            date=day,
            source="Apple Newsroom",
            kind="announcement",
            source_locator=link,
            evidence_type="manufacturer statement",
            brand="Apple",
            competitor="Apple",
            historical=False,
        )


def discussions(raw: bytes):
    for item in json.loads(raw).get("hits", []):
        key = str(item.get("objectID", ""))
        if not key.isdigit():
            continue
        title = clean(item.get("title"))
        body = clean(item.get("story_text"))
        if not AUDIO.search(title + " " + body):
            continue
        yield dict(
            id="hn-" + key,
            title=title,
            text=body[:2500] or title,
            url="https://news.ycombinator.com/item?id=" + key,
            date=str(item.get("created_at", ""))[:10] or None,
            source="Hacker News via Algolia",
            kind="discussion",
            source_locator=key,
            evidence_type="community discussion; not a verified customer review",
            historical=False,
        )


def hn_comments_parser(raw: bytes, *, require_audio: bool = True):
    for item in json.loads(raw).get("hits", []):
        key = str(item.get("objectID", ""))
        if not key.isdigit():
            continue
        story_title = clean(item.get("story_title"))
        comment_text = clean(item.get("comment_text"))
        if not comment_text:
            continue
        if require_audio and not AUDIO.search(story_title + " " + comment_text):
            continue
        yield dict(
            id="hnc-" + key,
            title=story_title or "Hacker News user comment",
            text=comment_text[:2000],
            url="https://news.ycombinator.com/item?id=" + key,
            date=str(item.get("created_at", ""))[:10] or None,
            source="Hacker News Comments via Algolia",
            kind="discussion",
            source_locator=key,
            evidence_type="community comment; not a verified purchase review",
            historical=False,
        )


def github_repos_parser(raw: bytes, *, source_label: str = "GitHub Public Repositories"):
    for repo in json.loads(raw).get("items", []):
        repo_id = repo.get("id")
        full_name = str(repo.get("full_name") or "")
        html_url = str(repo.get("html_url") or "")
        if not repo_id or not html_url:
            continue
        desc = clean(repo.get("description"))
        topics = ", ".join(repo.get("topics") or [])
        stars = repo.get("stargazers_count", 0)
        text = f"{desc} Topics: {topics}. Stars: {stars}. Language: {repo.get('language') or 'Unknown'}."
        yield dict(
            id=f"gh-{repo_id}",
            title=full_name,
            text=text.strip()[:1500],
            url=html_url,
            date=str(repo.get("updated_at", ""))[:10] or None,
            source=source_label,
            kind="technology",
            source_locator=full_name,
            evidence_type="public open-source repository metadata",
            historical=False,
            stars=stars,
        )


def gdelt_parser(raw: bytes, *, source_label: str = "GDELT Project Global News"):
    payload = json.loads(raw)
    for idx, art in enumerate(payload.get("articles", []), 1):
        url = str(art.get("url") or "").strip()
        title = clean(art.get("title"))
        if not url or not title:
            continue
        seendate = str(art.get("seendate") or "")
        day = None
        if len(seendate) >= 8 and seendate[:8].isdigit():
            day = f"{seendate[:4]}-{seendate[4:6]}-{seendate[6:8]}"
        domain = str(art.get("domain") or "")
        country = str(art.get("sourcecountry") or "")
        yield dict(
            id="gdelt-" + hashlib.sha256(url.encode()).hexdigest()[:20],
            title=title,
            text=f"{title}. Published by {domain} ({country}).",
            url=url,
            date=day,
            source=source_label,
            kind="news",
            geography=country or None,
            source_locator=f"article {idx}",
            evidence_type="global news index article",
            historical=False,
        )


def measured_models(raw: bytes):
    """Retain named wireless products in the published measurement index."""
    for n, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        match = re.search(r"\[([^\]]+)\]\(([^)\s]+)", line)
        if not match:
            continue
        title = clean(match[1])
        if not re.search(r"\b(?:wireless|bluetooth|buds\w*|airpods\w*|tws|trueconnect)\b", title, re.I):
            continue
        model = hashlib.sha256(title.casefold().encode()).hexdigest()[:24]
        yield dict(
            id="autoeq-" + model,
            title=title,
            text=f"{title} appears in the AutoEq headphone measurement index.",
            url=f"https://github.com/jaakkopasanen/AutoEq/blob/master/results/INDEX.md#L{n}",
            date=None,
            source="AutoEq headphone measurement index",
            kind="product",
            brand=infer_brand(title),
            competitor=infer_brand(title),
            historical=True,
            source_locator=f"INDEX.md line {n}",
            evidence_type="indexed model; no price or availability",
        )


CONNECTORS = {
    "autoeq": (AUTOEQ, measured_models),
    "amazon-india": (DATASET, products),
    "uci-audio": (UCI, reviews),
    "samsung-news": (NEWS, news),
    "soundguys-news": (SOUNDGUYS, soundguys_parser),
    "apple-news": (APPLE_NEWS, apple_news_parser),
    "hn-earbuds": (HN, discussions),
    "hn-comments": (HN_COMMENTS, hn_comments_parser),
    "github-audio": (GITHUB_AUDIO, github_repos_parser),
    "gdelt-audio": (GDELT_AUDIO, gdelt_parser),
}


def refresh(name: str, *, allow_empty: bool = False) -> dict[str, Any]:
    """Fetch an allowlisted source, retaining the previous successful batch on failure."""
    url, parser = CONNECTORS[name]
    started = now()
    status_path = ROOT / f"{name}.status.json"
    old = read_json(status_path, {})
    meta = CONNECTOR_META.get(name, {})
    status = dict(
        source=name,
        label=meta.get("label", name),
        url=url,
        attempted_at=started,
        last_success=old.get("last_success"),
        restrictions=meta.get("restrictions", ""),
    )
    try:
        raw = fetch(url, timeout=22 if name == "gdelt-audio" else 18)
        digest = hashlib.sha256(raw).hexdigest()
        unique = {}
        for row in parser(raw):
            row.update(source_url=url, retrieved_at=started, source_sha256=digest)
            unique.setdefault(row["id"], row)
        if not unique and not allow_empty:
            raise ValueError("Source returned no qualifying observations")
        archive = ROOT / "archive" / digest
        if not archive.exists():
            write_atomic(archive, raw)
        save_json(ROOT / f"{name}.records.json", list(unique.values()))
        status.update(ok=True, count=len(unique), last_success=started, sha256=digest, freshness="fresh")
    except (OSError, ValueError, KeyError, TypeError, PermissionError, zipfile.BadZipFile, ElementTree.ParseError, json.JSONDecodeError) as exc:
        status.update(
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            count=old.get("count", 0),
            freshness="stale" if old.get("last_success") else "unavailable",
        )
    save_json(status_path, status)
    return status


def connector_status() -> list[dict[str, Any]]:
    statuses = []
    for name, (url, _) in CONNECTORS.items():
        meta = CONNECTOR_META.get(name, {})
        default = {
            "source": name,
            "label": meta.get("label", name),
            "ok": None,
            "url": url,
            "count": 0,
            "freshness": "never_synced",
            "restrictions": meta.get("restrictions", ""),
        }
        entry = read_json(ROOT / f"{name}.status.json", default)
        entry.setdefault("label", meta.get("label", name))
        entry.setdefault("restrictions", meta.get("restrictions", ""))
        entry.setdefault("freshness", "fresh" if entry.get("ok") else ("stale" if entry.get("last_success") else "never_synced"))
        statuses.append(entry)
    return statuses


def load_records() -> list[dict[str, Any]]:
    return [r for name in CONNECTORS for r in read_json(ROOT / f"{name}.records.json", [])]


def load_connector_archive(name: str) -> bytes | None:
    status = read_json(ROOT / f"{name}.status.json", {})
    digest = status.get("sha256")
    if digest and (ROOT / "archive" / digest).exists():
        return (ROOT / "archive" / digest).read_bytes()
    return None


def _parse_html_or_feed(raw: bytes, url: str, source_name: str, retrieved_at: str, digest: str) -> list[dict[str, Any]]:
    text_body = raw.decode("utf-8", errors="replace")
    stripped = text_body.lstrip()
    records: list[dict[str, Any]] = []
    if stripped.startswith("<?xml") or stripped.startswith("<rss") or stripped.startswith("<feed"):
        root = ElementTree.fromstring(raw)
        items = root.findall(".//item")
        if items:
            for item in items[:25]:
                title = clean(item.findtext("title"))
                link = (item.findtext("link") or url).strip()
                desc = clean(item.findtext("description"))
                pub = item.findtext("pubDate")
                day = None
                if pub:
                    try:
                        day = parsedate_to_datetime(pub).date().isoformat()
                    except (TypeError, ValueError):
                        day = None
                if title:
                    san = sanitize_untrusted_text(desc or title, 1500)
                    records.append({
                        "id": "feed-" + hashlib.sha256((link + title).encode()).hexdigest()[:20],
                        "title": sanitize_untrusted_text(title, 300)["text"],
                        "text": san["text"],
                        "url": link,
                        "source": source_name,
                        "source_url": url,
                        "kind": "announcement",
                        "date": day,
                        "historical": False,
                        "retrieved_at": retrieved_at,
                        "source_sha256": digest,
                        "source_locator": link,
                        "evidence_type": "public RSS feed item",
                    })
            return records
    # JSON-LD extraction + HTML fallback
    for block in re.findall(r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', text_body, re.I | re.S):
        try:
            ld = json.loads(html.unescape(block))
            items = ld if isinstance(ld, list) else [ld]
            for obj in items:
                if not isinstance(obj, dict):
                    continue
                t = str(obj.get("@type") or "")
                if "Product" in t or "NewsArticle" in t or "Article" in t:
                    name = clean(obj.get("name") or obj.get("headline") or "")
                    desc = clean(obj.get("description") or "")
                    offers = obj.get("offers") if isinstance(obj.get("offers"), dict) else {}
                    price = safe_float(offers.get("price")) if offers else None
                    currency = offers.get("priceCurrency") if offers else None
                    if name:
                        records.append({
                            "id": "web-ld-" + hashlib.sha256((url + name).encode()).hexdigest()[:20],
                            "title": sanitize_untrusted_text(name, 300)["text"],
                            "text": sanitize_untrusted_text(desc or name, 1800)["text"],
                            "url": url,
                            "source": source_name,
                            "source_url": url,
                            "kind": "product" if "Product" in t else "announcement",
                            "price": price,
                            "currency": currency,
                            "price_status": "current observed page offer" if price is not None else None,
                            "date": str(obj.get("datePublished") or "")[:10] or retrieved_at[:10],
                            "historical": False,
                            "retrieved_at": retrieved_at,
                            "source_sha256": digest,
                            "source_locator": "application/ld+json",
                            "evidence_type": "public structured web page",
                        })
        except json.JSONDecodeError:
            continue
    if records:
        return records
    title_match = re.search(r"<title[^>]*>(.*?)</title>", text_body, re.I | re.S)
    title = clean(title_match.group(1)) if title_match else urlsplit(url).hostname or url
    no_scripts = re.sub(r"<(script|style|noscript)[^>]*>.*?</\1>", " ", text_body, flags=re.I | re.S)
    body_text = sanitize_untrusted_text(clean(no_scripts), 2500)["text"]
    if body_text:
        records.append({
            "id": "web-" + hashlib.sha256(url.encode()).hexdigest()[:20],
            "title": sanitize_untrusted_text(title, 300)["text"],
            "text": body_text,
            "url": url,
            "source": source_name,
            "source_url": url,
            "kind": "article",
            "date": retrieved_at[:10],
            "historical": False,
            "retrieved_at": retrieved_at,
            "source_sha256": digest,
            "source_locator": "html document",
            "evidence_type": "public web page",
        })
    return records


def ingest_safe_url(url: str, *, source_name: str | None = None) -> dict[str, Any]:
    """Safely fetch and normalize an arbitrary public HTTP(S) feed or page with SSRF defenses."""
    safe_url = validate_safe_url(url, resolve_dns=True)
    host = urlsplit(safe_url).hostname or "web-source"
    label = source_name or host
    started = now()
    raw = fetch(safe_url, timeout=15)
    digest = hashlib.sha256(raw).hexdigest()
    records = _parse_html_or_feed(raw, safe_url, label, started, digest)
    return {"url": safe_url, "sha256": digest, "retrieved_at": started, "raw": raw, "records": records}


def query_dynamic_sources(query: str, *, max_per_source: int = 12) -> dict[str, Any]:
    """Query live open APIs (HN stories, HN comments, GitHub repos, GDELT) for any user market/category."""
    clean_q = re.sub(r"[^\w\s\-]", " ", query).strip()[:120]
    if not clean_q:
        return {"records": [], "statuses": []}
    encoded = quote_plus(clean_q)
    targets = [
        ("hn-dynamic-stories", f"https://hn.algolia.com/api/v1/search?query={encoded}&tags=story&hitsPerPage={max_per_source}",
         lambda raw: _parse_hn_dynamic(raw, "story")),
        ("hn-dynamic-comments", f"https://hn.algolia.com/api/v1/search?query={encoded}&tags=comment&hitsPerPage={max_per_source}",
         lambda raw: _parse_hn_dynamic(raw, "comment")),
        ("github-dynamic", f"https://api.github.com/search/repositories?q={encoded}&sort=stars&per_page={max_per_source}",
         lambda raw: github_repos_parser(raw, source_label="GitHub Public Search")),
        ("gdelt-dynamic", f"https://api.gdeltproject.org/api/v2/doc/doc?query={encoded}%20sourcelang:eng&mode=ArtList&maxrecords={max_per_source}&format=json",
         lambda raw: gdelt_parser(raw, source_label="GDELT Global News Search")),
    ]
    all_records: list[dict[str, Any]] = []
    statuses: list[dict[str, Any]] = []
    for name, url, parser in targets:
        ts = now()
        try:
            raw = fetch(url, timeout=6 if "gdelt" in name else 12)
            digest = hashlib.sha256(raw).hexdigest()
            parsed = []
            for r in parser(raw):
                r.update(source_url=url, retrieved_at=ts, source_sha256=digest)
                parsed.append(r)
            all_records.extend(parsed)
            statuses.append({"source": name, "url": url, "ok": True, "count": len(parsed), "retrieved_at": ts, "sha256": digest})
        except (OSError, ValueError, PermissionError, json.JSONDecodeError) as exc:
            statuses.append({"source": name, "url": url, "ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}", "retrieved_at": ts})
    return {"records": all_records, "statuses": statuses}


def _parse_hn_dynamic(raw: bytes, tag: str):
    for item in json.loads(raw).get("hits", []):
        key = str(item.get("objectID", ""))
        if not key.isdigit():
            continue
        if tag == "comment":
            text = clean(item.get("comment_text"))
            title = clean(item.get("story_title")) or "Hacker News discussion comment"
            prefix = "hnc-"
        else:
            title = clean(item.get("title"))
            text = clean(item.get("story_text")) or title
            prefix = "hn-"
        if not text:
            continue
        yield dict(
            id=prefix + key,
            title=sanitize_untrusted_text(title, 300)["text"],
            text=sanitize_untrusted_text(text, 2000)["text"],
            url="https://news.ycombinator.com/item?id=" + key,
            date=str(item.get("created_at", ""))[:10] or None,
            source="Hacker News Dynamic Search",
            kind="discussion",
            source_locator=key,
            evidence_type="community discussion; not a verified customer review",
            historical=False,
        )


@lru_cache(maxsize=16)
def _reparse_archive(source: str, digest: str, size: int, modification_time: int) -> dict[str, dict[str, Any]]:
    path = ROOT / "archive" / digest
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        return {}
    rows = {}
    for row in CONNECTORS[source][1](raw):
        rows.setdefault(row["id"], row)
    return rows


def verify_record(record: dict[str, Any]) -> bool:
    """Reconstruct the cited normalized fields from a checksum-verified response."""
    digest = str(record.get("source_sha256", ""))
    if not re.fullmatch("[0-9a-f]{64}", digest):
        return False
    for source, (url, _) in CONNECTORS.items():
        if url != record.get("source_url"):
            continue
        try:
            archive_path = ROOT / "archive" / digest
            if archive_path.exists():
                info = archive_path.stat()
                expected = _reparse_archive(source, digest, info.st_size, info.st_mtime_ns).get(record.get("id"))
                return bool(expected) and all(record.get(k) == v for k, v in expected.items())
            from backend.store import get_archive_bytes
            stored = get_archive_bytes(digest)
            if not stored:
                return False
            raw, _ = stored
            if hashlib.sha256(raw).hexdigest() != digest:
                return False
            for row in CONNECTORS[source][1](raw):
                if row.get("id") == record.get("id"):
                    return all(record.get(k) == v for k, v in row.items())
            return False
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, ElementTree.ParseError, json.JSONDecodeError):
            return False
    # For dynamic / safe URL records stored in evidence_archives, verify archive SHA-256 exists & matches
    from backend.store import get_archive_bytes
    stored = get_archive_bytes(digest)
    if stored:
        raw, stored_url = stored
        return hashlib.sha256(raw).hexdigest() == digest and stored_url == record.get("source_url")
    return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*")
    args = parser.parse_args()
    for name in args.sources or CONNECTORS:
        if name not in CONNECTORS:
            parser.error("Unknown source")
        print(json.dumps(refresh(name)), flush=True)
