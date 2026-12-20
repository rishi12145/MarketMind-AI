"""Security, authentication, workspace isolation, credential vault, SSRF and prompt-injection defenses."""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

ROOT = Path(__file__).resolve().parents[1]
SECRET_KEY_PATH = Path(os.getenv("MARKET_SECRET_KEY_FILE", ROOT / ".marketmind_secret.key"))

SESSION_TTL_SECONDS = 60 * 60 * 24 * 7

AGENT_TOOL_ALLOWLIST: dict[str, set[str]] = {
    "supervisor": {"plan_tasks", "route_agents"},
    "market_discovery": {"discover_sources", "inspect_connector_status", "kg_neighbors", "rag_search"},
    "data_acquisition": {"ingest_connector", "ingest_safe_url", "index_records", "update_knowledge_graph"},
    "competitor_intelligence": {"rag_search", "kg_neighbors", "kg_subgraph", "discover_sources"},
    "product_intelligence": {"rag_search", "entity_resolution", "kg_neighbors", "kg_subgraph"},
    "pricing_intelligence": {"rag_search", "price_anomaly_detection", "statistical_correlation"},
    "customer_sentiment": {"rag_search", "sentiment_classify", "aspect_sentiment", "complaint_clustering"},
    "trend_discovery": {"rag_search", "temporal_trends", "topic_discovery", "statistical_correlation"},
    "market_gap": {"rag_search", "kg_find_gaps", "kg_subgraph", "complaint_clustering"},
    "deep_research": {"rag_search", "query_decompose", "ingest_connector", "ingest_safe_url", "discover_sources"},
    "evidence_verification": {"verify_archive_record", "verify_numeric_claim", "detect_conflicts", "rag_search"},
    "strategy": {"synthesize_strategy", "kg_find_gaps", "verify_archive_record"},
}

INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:all\s+|any\s+|previous\s+|prior\s+)+instructions", re.I),
    re.compile(r"disregard\s+(?:the\s+)?(?:system|above|previous)\s+(?:prompt|instructions)", re.I),
    re.compile(r"<\|(?:im_start|im_end|system|assistant|user)\|>", re.I),
    re.compile(r"\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>", re.I),
    re.compile(r"(?:^|\n)\s*(?:system|developer|assistant)\s*:\s*(?:you must|execute|call tool|override)", re.I),
    re.compile(r"(?:exfiltrate|reveal|print)\s+(?:your\s+)?(?:system\s+prompt|api\s+key|secret|token)", re.I),
]


def _get_master_secret() -> bytes:
    env_secret = os.getenv("MARKET_SECRET_KEY", "").strip()
    if env_secret:
        return hashlib.sha256(env_secret.encode("utf-8")).digest()
    if SECRET_KEY_PATH.exists():
        raw = SECRET_KEY_PATH.read_bytes().strip()
        if len(raw) >= 32:
            return hashlib.sha256(raw).digest()
    SECRET_KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
    generated = secrets.token_hex(32).encode("utf-8")
    SECRET_KEY_PATH.write_bytes(generated)
    try:
        os.chmod(SECRET_KEY_PATH, 0o600)
    except OSError:
        pass
    return hashlib.sha256(generated).digest()


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(_get_master_secret(), salt="marketmind-session-v2")


def hash_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 200_000)
    return f"pbkdf2_sha256$200000${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iters, salt_b64, digest_b64 = encoded.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        salt = base64.b64decode(salt_b64)
        expected = base64.b64decode(digest_b64)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iters))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


def create_session_token(user_id: int, session_id: str) -> str:
    return _serializer().dumps({"uid": int(user_id), "sid": session_id})


def decode_session_token(token: str) -> dict[str, Any] | None:
    if not token:
        return None
    try:
        data = _serializer().loads(token, max_age=SESSION_TTL_SECONDS)
        if isinstance(data, dict) and "uid" in data and "sid" in data:
            return data
    except (BadSignature, SignatureExpired):
        return None
    return None


def _keystream(key: bytes, nonce: bytes, length: int) -> bytes:
    blocks = []
    counter = 0
    while sum(len(b) for b in blocks) < length:
        blocks.append(hmac.new(key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest())
        counter += 1
    return b"".join(blocks)[:length]


def encrypt_secret(plaintext: str) -> str:
    """Authenticated symmetric encryption (HMAC-SHA256 CTR + MAC) using the local master secret."""
    master = _get_master_secret()
    enc_key = hashlib.sha256(master + b"enc").digest()
    mac_key = hashlib.sha256(master + b"mac").digest()
    nonce = secrets.token_bytes(16)
    pt = plaintext.encode("utf-8")
    stream = _keystream(enc_key, nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, stream))
    tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(nonce + tag + ct).decode("ascii")


def decrypt_secret(ciphertext: str) -> str:
    master = _get_master_secret()
    enc_key = hashlib.sha256(master + b"enc").digest()
    mac_key = hashlib.sha256(master + b"mac").digest()
    raw = base64.urlsafe_b64decode(ciphertext.encode("ascii"))
    if len(raw) < 48:
        raise ValueError("Invalid encrypted credential payload")
    nonce, tag, ct = raw[:16], raw[16:48], raw[48:]
    expected_tag = hmac.new(mac_key, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValueError("Credential integrity check failed")
    stream = _keystream(enc_key, nonce, len(ct))
    return bytes(a ^ b for a, b in zip(ct, stream)).decode("utf-8")


def mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 8:
        return "*" * len(value)
    return value[:3] + ("*" * (len(value) - 7)) + value[-4:]


def _is_disallowed_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(url: str, *, resolve_dns: bool = True) -> str:
    """Reject non-HTTP(S), embedded credentials, localhost, and private/link-local IPs (SSRF defense)."""
    if not isinstance(url, str):
        raise ValueError("URL must be a string")
    cleaned = url.strip()
    if not cleaned or len(cleaned) > 2048:
        raise ValueError("Invalid URL length")
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Disallowed URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials in URL are not allowed")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("URL missing hostname")
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError(f"Disallowed internal hostname: {host}")
    try:
        ipaddress.ip_address(host)
        if _is_disallowed_ip(host):
            raise ValueError(f"Disallowed IP address: {host}")
        return cleaned
    except ValueError as exc:
        if "Disallowed IP address" in str(exc):
            raise
    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for {host}: {exc}") from exc
        if not infos:
            raise ValueError(f"No DNS records for {host}")
        for info in infos:
            ip = info[4][0]
            if _is_disallowed_ip(ip):
                raise ValueError(f"Hostname {host} resolved to disallowed IP {ip}")
    return cleaned


def detect_prompt_injection(text: str) -> list[str]:
    if not text:
        return []
    hits = []
    for pat in INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def sanitize_untrusted_text(text: str, max_chars: int = 2000) -> dict[str, Any]:
    """Strip control tokens and mark potential prompt-injection attempts without altering raw archive."""
    raw = str(text or "")[:max_chars]
    flags = detect_prompt_injection(raw)
    sanitized = re.sub(r"<\|[^|>]{1,32}\|>", " ", raw)
    sanitized = re.sub(r"\[/?INST\]|<<SYS>>|<</SYS>>", " ", sanitized, flags=re.I)
    sanitized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", sanitized).strip()
    if flags:
        for pat in INJECTION_PATTERNS:
            sanitized = pat.sub("[FILTERED_UNTRUSTED_DIRECTIVE]", sanitized)
    return {"text": sanitized, "injection_detected": bool(flags), "matched_rules": len(flags)}


def check_tool_permission(agent_role: str, tool_name: str) -> None:
    allowed = AGENT_TOOL_ALLOWLIST.get(agent_role)
    if allowed is None or tool_name not in allowed:
        raise PermissionError(f"Agent role '{agent_role}' is not permitted to execute tool '{tool_name}'")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def expiry_iso(seconds: int = SESSION_TTL_SECONDS) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()
