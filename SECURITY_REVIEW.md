# Security Review (`backend/security.py`)

- **Authentication:** PBKDF2-HMAC-SHA256 (`200,000` iterations, 16-byte random salt) with HMAC-signed `itsdangerous` session tokens stored in `HttpOnly`, `SameSite=Lax` cookies (or `Authorization: Bearer`) and revocable `sessions` table rows.
- **Workspace Isolation:** Every `/api/v2/workspaces/{ws_id}/*`, `/api/v2/investigations/{inv_id}/*`, `/api/v2/monitoring/*`, and `/api/v2/alerts/*` route verifies `owner_id == current_user.id`, returning `401` when unauthenticated and `403` for cross-user access.
- **Encrypted Credential Vault:** API keys stored in `credentials` are encrypted using authenticated HMAC-SHA256 keystream + MAC derived from a local 32-byte key (`MARKET_SECRET_KEY_FILE`) and returned strictly masked.
- **SSRF Defense (`validate_safe_url`):** Rejects non-HTTP(S) schemes (`file://`, `javascript:`, etc.), embedded credentials, `.local`/`.internal` hostnames, loopback, private, link-local (`169.254.x.x`), multicast, and reserved IPv4/IPv6 addresses after DNS resolution.
- **Prompt Injection Defense & Tool Boundaries:** `sanitize_untrusted_text` filters instruction-override patterns and control tokens; `AGENT_TOOL_ALLOWLIST` enforces per-agent tool permissions before execution.
