# MarketMind AI

Autonomous, multi-agent competitive market intelligence platform powered by a **lightweight hybrid cloud-local Agentic AI architecture** (LangGraph, Gemini/OpenAI/Ollama priority + lazy offline `Qwen2.5-0.5B-Instruct` fallback, Qdrant + BM25 hybrid RAG, NetworkX Knowledge Graph, SentenceTransformer/DistilBERT ML models, event-driven monitoring, and workspace-isolated SQLite persistence).

Designed to run smoothly inside Docker Desktop on **8 GB RAM laptops** (`~3.67 GiB` container limit) via the default `lightweight` execution profile (`unload_models_after_use`, mutual-exclusion local model loading, SQLite embedding/sentiment caches, and sequential investigation queuing), with an `advanced` profile option for higher-RAM hosts.

## Quick Start (Docker — Recommended)

```powershell
# Optional: enable preferred cloud Gemini LLM inference
$env:GEMINI_API_KEY="your-gemini-api-key"

docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Open `http://127.0.0.1:8765/` for the 16-view MarketMind AI Enterprise Platform.

- Optional Brent & WTI commodity intelligence demo: `http://127.0.0.1:8765/oil`
- Legacy fictional protein supplement sample workspace: `http://127.0.0.1:8765/sample`
- OpenAPI specification: `http://127.0.0.1:8765/docs`
- Runtime hardware & latency telemetry: `GET /api/v2/runtime/metrics`

## Configuring Cloud LLM Providers (Gemini Preferred)

MarketMind AI prioritizes cloud LLMs for fast, high-capacity agent reasoning while keeping local RAM under 1 GB:
1. **Environment variables** (before `docker compose up -d` or in `.env`):
   - `GEMINI_API_KEY` (preferred provider; defaults to `gemini-2.5-flash`)
   - `OPENAI_API_KEY` (plus optional `OPENAI_BASE_URL` and `MARKET_OPENAI_MODEL`)
   - `OLLAMA_HOST` / `MARKET_OLLAMA_MODEL` (for local Ollama server)
   - `MARKET_EXECUTION_PROFILE` (`lightweight` default, or `advanced`)
2. **In-App Settings UI**: Sign in -> open **Settings** -> save encrypted `gemini` / `openai` API credentials in your user vault and switch execution profiles dynamically.

## Quick Start (Local Python `.venv`)

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m backend.catalog
.\.venv\Scripts\python -m evaluation.setup_models
.\.venv\Scripts\python -m uvicorn backend.main:app --port 8765
```

## Tests & Benchmarks

- Baseline unit tests: `.\.venv\Scripts\python -m unittest test_marketmind.py test_market_graph.py test_market_ml.py sources/electronics/test_catalog.py`
- V2 full-stack & runtime tests: `.\.venv\Scripts\python -m pytest -v test_v2_platform.py`
- Containerized Playwright E2E acceptance test (with `docker compose restart`): `python test_docker_e2e.py`
- Comparative & hardware benchmarks: [BENCHMARK_RESULTS.md](file:///c:/Users/ASUS/OneDrive/Documents/Agentic%20project/BENCHMARK_RESULTS.md), [TEST_RESULTS.md](file:///c:/Users/ASUS/OneDrive/Documents/Agentic%20project/TEST_RESULTS.md), [evaluation/v2_benchmark_results.json](file:///c:/Users/ASUS/OneDrive/Documents/Agentic%20project/evaluation/v2_benchmark_results.json)
