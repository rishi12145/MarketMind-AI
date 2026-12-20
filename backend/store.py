"""Persistent SQLite data store for MarketMind AI V2 workspaces, evidence, investigations, monitoring, and auth."""
from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from backend.security import now_iso

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "marketmind_v2.sqlite3"


def get_db_path() -> Path:
    return Path(os.getenv("MARKET_V2_DB", DEFAULT_DB))


def connect() -> sqlite3.Connection:
    path = get_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    with closing(connect()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'analyst',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS credentials (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                provider TEXT NOT NULL,
                label TEXT NOT NULL,
                encrypted_value TEXT NOT NULL,
                masked_value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(user_id, provider)
            );

            CREATE TABLE IF NOT EXISTS workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                company_name TEXT NOT NULL DEFAULT '',
                website TEXT NOT NULL DEFAULT '',
                product_category TEXT NOT NULL DEFAULT 'Consumer Electronics',
                competitors_json TEXT NOT NULL DEFAULT '[]',
                target_market TEXT NOT NULL DEFAULT 'Global',
                business_objectives TEXT NOT NULL DEFAULT '',
                monitored_features_json TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evidence_archives (
                sha256 TEXT PRIMARY KEY,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                retrieved_at TEXT NOT NULL,
                content_type TEXT NOT NULL DEFAULT 'application/octet-stream',
                body BLOB NOT NULL
            );

            CREATE TABLE IF NOT EXISTS market_records (
                id TEXT NOT NULL,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                url TEXT NOT NULL,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                brand TEXT,
                competitor TEXT,
                product_id TEXT,
                price REAL,
                currency TEXT,
                price_status TEXT,
                rating REAL,
                geography TEXT,
                date TEXT,
                historical INTEGER NOT NULL DEFAULT 0,
                sentiment_label TEXT,
                evidence_type TEXT,
                source_locator TEXT,
                source_sha256 TEXT,
                retrieved_at TEXT NOT NULL,
                extra_json TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (workspace_id, id)
            );

            CREATE INDEX IF NOT EXISTS idx_records_ws_kind ON market_records(workspace_id, kind);
            CREATE INDEX IF NOT EXISTS idx_records_ws_source ON market_records(workspace_id, source_name);

            CREATE TABLE IF NOT EXISTS connector_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                source_name TEXT NOT NULL,
                source_url TEXT NOT NULL,
                ok INTEGER,
                record_count INTEGER NOT NULL DEFAULT 0,
                attempted_at TEXT NOT NULL,
                last_success TEXT,
                sha256 TEXT,
                error TEXT,
                restrictions TEXT NOT NULL DEFAULT '',
                UNIQUE(workspace_id, source_name)
            );

            CREATE TABLE IF NOT EXISTS investigations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                objective TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'queued',
                mode TEXT NOT NULL DEFAULT 'autonomous',
                provider_json TEXT NOT NULL DEFAULT '{}',
                plan_json TEXT NOT NULL DEFAULT '[]',
                trace_json TEXT NOT NULL DEFAULT '[]',
                findings_json TEXT NOT NULL DEFAULT '[]',
                gaps_json TEXT NOT NULL DEFAULT '[]',
                conflicts_json TEXT NOT NULL DEFAULT '[]',
                analysis_json TEXT NOT NULL DEFAULT '[]',
                recommendations_json TEXT NOT NULL DEFAULT '[]',
                report_markdown TEXT NOT NULL DEFAULT '',
                checkpoint_json TEXT NOT NULL DEFAULT '{}',
                budget_json TEXT NOT NULL DEFAULT '{}',
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                trigger_type TEXT NOT NULL DEFAULT 'manual',
                trigger_event_id INTEGER,
                elapsed_ms REAL NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kg_nodes (
                id TEXT NOT NULL,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                node_type TEXT NOT NULL,
                label TEXT NOT NULL,
                properties_json TEXT NOT NULL DEFAULT '{}',
                evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                PRIMARY KEY (workspace_id, id)
            );

            CREATE TABLE IF NOT EXISTS kg_edges (
                id TEXT NOT NULL,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                source_urls_json TEXT NOT NULL DEFAULT '[]',
                confidence REAL NOT NULL DEFAULT 1.0,
                extracted_by TEXT NOT NULL DEFAULT 'deterministic',
                PRIMARY KEY (workspace_id, id)
            );

            CREATE TABLE IF NOT EXISTS monitoring_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                rule_type TEXT NOT NULL,
                config_json TEXT NOT NULL DEFAULT '{}',
                enabled INTEGER NOT NULL DEFAULT 1,
                cooldown_minutes INTEGER NOT NULL DEFAULT 60,
                last_triggered_at TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS monitoring_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                rule_id INTEGER REFERENCES monitoring_rules(id) ON DELETE SET NULL,
                event_type TEXT NOT NULL,
                origin TEXT NOT NULL DEFAULT 'market_sync',
                is_test_event INTEGER NOT NULL DEFAULT 0,
                dedup_key TEXT NOT NULL,
                summary TEXT NOT NULL,
                payload_json TEXT NOT NULL DEFAULT '{}',
                investigation_id INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
                rule_id INTEGER REFERENCES monitoring_rules(id) ON DELETE SET NULL,
                event_id INTEGER REFERENCES monitoring_events(id) ON DELETE CASCADE,
                investigation_id INTEGER,
                severity TEXT NOT NULL DEFAULT 'medium',
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                evidence_ids_json TEXT NOT NULL DEFAULT '[]',
                is_test_event INTEGER NOT NULL DEFAULT 0,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                suite_name TEXT NOT NULL,
                status TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


def workspace_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "owner_id": row["owner_id"],
        "name": row["name"],
        "company_name": row["company_name"],
        "website": row["website"],
        "product_category": row["product_category"],
        "competitors": json.loads(row["competitors_json"] or "[]"),
        "target_market": row["target_market"],
        "business_objectives": row["business_objectives"],
        "monitored_features": json.loads(row["monitored_features_json"] or "[]"),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def record_row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    extra = json.loads(row["extra_json"] or "{}")
    data = {
        **extra,
        "id": row["id"],
        "workspace_id": row["workspace_id"],
        "source": row["source_name"],
        "source_name": row["source_name"],
        "source_url": row["source_url"],
        "url": row["url"],
        "kind": row["kind"],
        "title": row["title"],
        "text": row["text"],
        "brand": row["brand"],
        "competitor": row["competitor"],
        "product_id": row["product_id"],
        "price": row["price"],
        "currency": row["currency"],
        "price_status": row["price_status"],
        "rating": row["rating"],
        "geography": row["geography"],
        "date": row["date"],
        "historical": bool(row["historical"]),
        "sentiment_label": row["sentiment_label"],
        "evidence_type": row["evidence_type"],
        "source_locator": row["source_locator"],
        "source_sha256": row["source_sha256"],
        "retrieved_at": row["retrieved_at"],
    }
    return data


def upsert_records(workspace_id: int, records: list[dict[str, Any]], archive_bytes: bytes | None = None,
                   source_name: str = "", source_url: str = "", content_type: str = "application/octet-stream") -> int:
    if not records and archive_bytes is None:
        return 0
    ts = now_iso()
    with closing(connect()) as conn, conn:
        if archive_bytes is not None:
            import hashlib
            digest = hashlib.sha256(archive_bytes).hexdigest()
            conn.execute(
                "INSERT OR IGNORE INTO evidence_archives(sha256, source_name, source_url, retrieved_at, content_type, body) VALUES (?,?,?,?,?,?)",
                (digest, source_name, source_url, ts, content_type, archive_bytes),
            )
        known_keys = {
            "id", "workspace_id", "source", "source_name", "source_url", "url", "kind", "title", "text",
            "brand", "competitor", "product_id", "price", "currency", "price_status", "rating",
            "geography", "date", "historical", "sentiment_label", "evidence_type",
            "source_locator", "source_sha256", "retrieved_at",
        }
        rows = []
        for r in records:
            extra = {k: v for k, v in r.items() if k not in known_keys}
            s_name = str(r.get("source") or r.get("source_name") or source_name or "unknown")
            rows.append((
                str(r["id"]),
                workspace_id,
                s_name,
                str(r.get("source_url") or source_url or r.get("url") or ""),
                str(r.get("url") or ""),
                str(r.get("kind") or "article"),
                str(r.get("title") or "")[:500],
                str(r.get("text") or ""),
                r.get("brand"),
                r.get("competitor"),
                r.get("product_id"),
                r.get("price"),
                r.get("currency"),
                r.get("price_status"),
                r.get("rating"),
                r.get("geography"),
                r.get("date"),
                1 if r.get("historical") else 0,
                r.get("sentiment_label") if isinstance(r.get("sentiment_label"), str) or r.get("sentiment_label") is None else str(r.get("sentiment_label")),
                r.get("evidence_type"),
                r.get("source_locator"),
                r.get("source_sha256"),
                str(r.get("retrieved_at") or ts),
                json.dumps(extra, ensure_ascii=False),
            ))
        conn.executemany(
            """
            INSERT OR REPLACE INTO market_records(
                id, workspace_id, source_name, source_url, url, kind, title, text,
                brand, competitor, product_id, price, currency, price_status, rating,
                geography, date, historical, sentiment_label, evidence_type,
                source_locator, source_sha256, retrieved_at, extra_json
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
    return len(rows)


def load_workspace_records(workspace_id: int, kind: str | None = None, source_name: str | None = None,
                           limit: int | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM market_records WHERE workspace_id=?"
    params: list[Any] = [workspace_id]
    if kind:
        sql += " AND kind=?"
        params.append(kind)
    if source_name:
        sql += " AND source_name=?"
        params.append(source_name)
    sql += " ORDER BY retrieved_at DESC, id ASC"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    with closing(connect()) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [record_row_to_dict(r) for r in rows]


def get_archive_bytes(sha256: str) -> tuple[bytes, str] | None:
    with closing(connect()) as conn:
        row = conn.execute("SELECT body, source_url FROM evidence_archives WHERE sha256=?", (sha256,)).fetchone()
    if row:
        return bytes(row["body"]), str(row["source_url"])
    return None
