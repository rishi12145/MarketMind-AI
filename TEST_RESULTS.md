# Executed Test Results

> **Note:** Local `.venv` unit and pytest suites are verified below alongside the live Docker containerized Playwright E2E suite against `http://127.0.0.1:8765`.

1. **Docker Containerized End-to-End Playwright Acceptance Test (`test_docker_e2e.py`):**
   - **Result:** Passed (`DOCKER_E2E_AND_RESTART_PERSISTENCE_PASSED`, exit code `0`, `4m7s`).
   - **Coverage:** Verified fresh registration, wireless earbuds workspace creation, 694-record sync + live dynamic search, Competitor & Product Intelligence (including Hybrid Entity Matcher), Customer Intelligence, Market Trends & Opportunity Explorer, live SSE Autonomous Deep Research execution & Markdown report download, Agent Operations Centre, Knowledge Graph, Decision Lab, Reports, Monitoring rule creation + Controlled Test Event alert triggering, AI Evaluation Centre, `/oil`, `/sample`, runtime telemetry, and `docker compose restart` data/session persistence.
2. **Docker Runtime Health & Performance Probe:**
   - **Container:** `agenticproject-marketmind-1` healthy on `127.0.0.1:8765->8765/tcp`.
   - **Memory & Latency (`lightweight` profile):** Idle `177.6 – 180.4 MiB / 3.677 GiB` (`4.72% – 4.79%`), live investigation peak `935.6 MiB / 3.677 GiB` (`24.85%`), returning to `677.6 MiB` (`18.00%`) after model unload; end-to-end investigation `105.01 s` (`100%` completion rate, `18` verified findings).
3. **V2 Full-Stack & Runtime Test Suite (`pytest -v test_v2_platform.py`):**
   - `7` tests ran and passed (`7 passed` covering auth/workspace isolation, ML inference & SQLite caches, hybrid RAG & KG, LangGraph multi-agent verification, monitoring test events, runtime profiles/mutual exclusion/telemetry, and restart persistence).
4. **Baseline Unit Tests (`python -m unittest test_marketmind.py test_market_graph.py test_market_ml.py sources/electronics/test_catalog.py`):**
   - `19` tests ran and passed (`OK`).
