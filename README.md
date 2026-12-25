<div align="center">

<img src="docs/assets/marketmind-banner.svg" alt="MarketMind AI — Autonomous Competitive Intelligence Platform" width="100%" />

# MarketMind AI — Autonomous Competitive Intelligence Platform

**Multi-Source Market Acquisition, Hybrid Qdrant + BM25 RAG, DistilBERT Aspect Sentiment, NetworkX Knowledge Graphs, and Stateful LangGraph Investigation**

<p>
  <img src="https://img.shields.io/badge/Python-3.13-0B1220?style=flat-square&logo=python&logoColor=06B6D4" alt="Python 3.13" />
  <img src="https://img.shields.io/badge/PyTorch-CPU%20Lightweight-0B1220?style=flat-square&logo=pytorch&logoColor=F43F5E" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FastAPI-REST%20%2B%20SSE-0B1220?style=flat-square&logo=fastapi&logoColor=10B981" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-6--Node%20Workflow-0B1220?style=flat-square&color=8B5CF6" alt="LangGraph" />
  <img src="https://img.shields.io/badge/Qdrant-Hybrid%20RAG-0B1220?style=flat-square&color=06B6D4" alt="Qdrant" />
  <img src="https://img.shields.io/badge/HuggingFace-DistilBERT%20%7C%20MiniLM%20%7C%20Qwen2.5-0B1220?style=flat-square&logo=huggingface&logoColor=F59E0B" alt="HuggingFace" />
  <img src="https://img.shields.io/badge/NetworkX-Knowledge%20Graph-0B1220?style=flat-square&color=10B981" alt="NetworkX" />
  <img src="https://img.shields.io/badge/SQLite-Checkpoints%20%26%20Ledger-0B1220?style=flat-square&logo=sqlite&logoColor=06B6D4" alt="SQLite" />
  <img src="https://img.shields.io/badge/Docker-Compose-0B1220?style=flat-square&logo=docker&logoColor=06B6D4" alt="Docker" />
</p>

<p>
  <a href="#01-project-overview">Overview</a> ·
  <a href="#03-platform-showcase--views">Demo</a> ·
  <a href="#04-end-to-end-system-architecture">Architecture</a> ·
  <a href="#05-technology-stack">Tech Stack</a> ·
  <a href="#06-verified-market-data-acquisition">Data Sources</a> ·
  <a href="#07-langgraph-multi-agent--verification-engine">Agentic AI</a> ·
  <a href="#08-real-ml-hybrid-rag--knowledge-graph">ML &amp; RAG</a> ·
  <a href="#10-measured-benchmarks--evaluations">Results</a> ·
  <a href="#13-installation-and-quick-start">Installation</a> ·
  <a href="#14-api-overview">API</a> ·
  <a href="#15-testing-and-reproducibility">Testing</a> ·
  <a href="#16-author-and-acknowledgements">Author</a>
</p>

</div>

---

## Documentation Index

| Document | Focus |
|---|---|
| [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md) | Completed milestones (`M1`–`M12`) across ingestion, ML, LangGraph, RAG, KG, monitoring, and UI |
| [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) | Measured Docker container memory/latency (before vs. after), ML holdouts, and 6-architecture evaluation |
| [TEST_RESULTS.md](TEST_RESULTS.md) | Unit, full-stack V2, Playwright browser E2E, and Docker persistence checks |
| [DATA_SOURCE_REGISTRY.md](DATA_SOURCE_REGISTRY.md) | Registered competitive intelligence feeds, SHA-256 provenance, and historical scope notes |
| [SECURITY_REVIEW.md](SECURITY_REVIEW.md) | PBKDF2 authentication, workspace isolation, encrypted vault, SSRF defense, and prompt injection guard |
| [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md) | External API key status, CPU fallback limits, upstream GDELT failures, and historical pricing scope |
| [AUDIT.md](AUDIT.md) | V2 repository structure and isolation boundaries between `/`, `/oil`, and `/sample` |

---

## 01. Project Overview

**MarketMind AI** is an autonomous, multi-tenant competitive intelligence platform that turns raw product catalogs, customer reviews, technical discussions, and competitor newsrooms into **citation-verified strategic recommendations**.

Users define a business workspace (company, website, product category, competitors, target geography, monitored features, and business objectives) and submit previously unseen natural-language research questions. A **LangGraph `StateGraph`** team plans tasks dynamically, gathers evidence via **Qdrant + BM25 hybrid search**, executes real **SentenceTransformer**, **DistilBERT**, **RapidFuzz**, and **NetworkX** analytics, verifies quotes and URLs against archived sources, runs conditional deep-research follow-up loops when coverage is thin, and streams live progress to a **16-view SaaS interface**.

> **Honest Provenance Guarantee:** Historical e-commerce records (`amazon-india`, `uci-audio`) are explicitly badged `Historical` (`historical=True`) and are never misrepresented as current market prices. The optional Brent/WTI oil benchmark (`/oil`) and fictional protein demo (`/sample`) remain strictly isolated from V2 research workspaces.

---

## 02. Problem Statement

Competitive market research tools typically fail on one or more of three fronts:
1. **Unverified LLM Summaries:** Generic chatbots hallucinate product specs, prices, and customer quotes without traceable source URLs or conflict checks.
2. **Static Dashboards Without Autonomy:** Prebuilt charts cannot answer arbitrary business questions (e.g., *"Investigate the Indian budget wireless earbuds market: compare competitor features, identify recurring complaints, and discover underserved requirements"*).
3. **Prohibitive Local Hardware Footprint:** Loading dense embeddings, transformer classifiers, and local LLMs simultaneously triggers out-of-memory crashes and swap thrashing on standard 8 GB RAM laptops (`~3.67 GiB` Docker Desktop VM caps).

MarketMind AI resolves all three via **evidence-pinned verification**, **dynamic LangGraph planning**, and a **hybrid cloud-local execution runtime (`lightweight` default profile)**.

---

## 03. Platform Showcase & Views

> *Note: The animated walkthrough below is a synthetic multi-scene illustration demonstrating the live 16-view workspace, LangGraph agent pipeline, and Knowledge Graph metrics without relying on external image hosts.*

<div align="center">
  <img src="docs/assets/marketmind-demo.gif" alt="MarketMind AI Interactive Platform Walkthrough (Synthetic Illustration)" width="90%" />
  <br /><br />
  <img src="docs/assets/marketmind-pipeline.svg" alt="MarketMind AI Hybrid Cloud-Local Multi-Agent Pipeline" width="94%" />
</div>

### 16-View Enterprise SaaS Interface (`frontend/index.html`)

| Dashboard Group | Views Included | Key Capabilities |
|---|---|---|
| **Overview & Setup** | `Executive Overview`, `Business Workspace`, `Data Source Management` | 3-step launchpad, 1-click **Quick Start** workspace + sync, competitor leaderboard, product showcase cards, connector health & freshness, SSRF-safe URL/RSS ingestion, global search, and slide-over **Record Detail Drawer** |
| **Market Explorer** | `Competitor Intelligence`, `Product Intelligence`, `Customer Intelligence`, `Market Trends`, `Market Opportunity Explorer` | Brand comparison + expandable **Competitor Dossiers**, card/table product catalog with sorting & pagination, interactive **Hybrid Entity Matcher**, DistilBERT sentiment ring + clickable aspect gauges, dated trend bar charts, and competitor feature matrices |
| **AI Research & Graph** | `Autonomous Deep Research`, `Agent Operations Centre`, `Market Knowledge Graph`, `Decision Intelligence Lab`, `Reports` | Open-ended question launcher, 6-stage pipeline stepper, SSE live execution traces, interactive NetworkX SVG graph with evidence drill-down, hybrid RAG sandbox, IQR/MAD price anomalies, Pearson/Spearman correlations, and Markdown/JSON report exports |
| **Operations & System** | `Monitoring and Alerts`, `AI Evaluation Centre`, `Settings` | Background rule configuration & controlled test events, reproducible ML & 6-architecture benchmarks, `lightweight` vs. `advanced` profile toggle, and encrypted Gemini/OpenAI/YouTube credential vault |

### Isolated Routes

| Route | Purpose |
|---|---|
| `http://127.0.0.1:8765/` | Primary multi-tenant MarketMind AI V2 competitive intelligence platform |
| `http://127.0.0.1:8765/oil` | Preserved Brent (`9,147` rows) & WTI (`9,561` rows) daily spot commodity benchmark demo |
| `http://127.0.0.1:8765/sample` | Preserved fictional protein supplement sample UI (strictly separated from research data) |
| `http://127.0.0.1:8765/docs` | FastAPI interactive OpenAPI specification |

---

## 04. End-to-End System Architecture

<div align="center">
  <img src="docs/assets/marketmind-architecture-flow.gif" alt="MarketMind AI Animated Architecture & Tech Stack Data-Flow Diagram" width="94%" />
</div>

```mermaid
flowchart LR
    U["Business Analyst"] --> FE["16-View SaaS UI (HTML/CSS/JS + SSE)"]
    FE -->|"REST / SSE / Cookies"| API["FastAPI Server (backend/main.py)"]
    API --> SEC["Auth, Isolation, SSRF & Prompt Guard (backend/security.py)"]
    API --> CAT["Connectors & URL Ingestion (backend/catalog.py)"]
    CAT -->|"SHA-256 Archives + Records"| DB["SQLite WAL Store (backend/store.py)"]
    API --> ML["ML Engine: MiniLM, DistilBERT, RapidFuzz, KMeans, Stats"]
    API --> RAG["Qdrant Vector Store + BM25 RRF (backend/rag.py)"]
    API --> KG["NetworkX Knowledge Graph (backend/kg.py)"]
    API --> RT["Runtime Profile & Queue Manager (backend/runtime.py)"]
    API -->|"Async Queue"| LG["LangGraph Multi-Agent Orchestrator (backend/agents.py)"]
    LG --> LLM["Hybrid LLM Router: Gemini -> OpenAI -> Ollama -> Lazy Qwen2.5"]
    LG --> RAG
    LG --> ML
    LG --> KG
    LG --> DB
    MON["Background Monitoring Worker (backend/monitoring.py)"] -->|"Rule Sweep / Test Events"| LG
    EVAL["Evaluation Runner (backend/evaluation_runner.py)"] --> DB
```

---

## 05. Technology Stack

<div align="center">
  <img src="docs/assets/marketmind-techstack.svg" alt="MarketMind AI Animated Technology Stack Architecture" width="96%" />
  <br /><br />
  <p>
    <img src="https://img.shields.io/badge/Python_3.13-071310?style=for-the-badge&logo=python&logoColor=10B981" alt="Python" />
    <img src="https://img.shields.io/badge/FastAPI-071310?style=for-the-badge&logo=fastapi&logoColor=10B981" alt="FastAPI" />
    <img src="https://img.shields.io/badge/LangGraph-071310?style=for-the-badge&logo=langchain&logoColor=8B5CF6" alt="LangGraph" />
    <img src="https://img.shields.io/badge/PyTorch-071310?style=for-the-badge&logo=pytorch&logoColor=F43F5E" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Hugging_Face-071310?style=for-the-badge&logo=huggingface&logoColor=F59E0B" alt="HuggingFace" />
    <img src="https://img.shields.io/badge/Scikit--Learn-071310?style=for-the-badge&logo=scikitlearn&logoColor=38BDF8" alt="Scikit-Learn" />
    <img src="https://img.shields.io/badge/Google_Gemini-071310?style=for-the-badge&logo=googlegemini&logoColor=38BDF8" alt="Gemini" />
    <img src="https://img.shields.io/badge/Qdrant_Vector-071310?style=for-the-badge&logo=qdrant&logoColor=06B6D4" alt="Qdrant" />
    <img src="https://img.shields.io/badge/SQLite_WAL-071310?style=for-the-badge&logo=sqlite&logoColor=38BDF8" alt="SQLite" />
    <img src="https://img.shields.io/badge/Docker-071310?style=for-the-badge&logo=docker&logoColor=06B6D4" alt="Docker" />
    <img src="https://img.shields.io/badge/Playwright_E2E-071310?style=for-the-badge&logo=playwright&logoColor=10B981" alt="Playwright" />
  </p>
</div>

| Layer | Technology | Role in MarketMind AI |
|---|---|---|
| **Runtime & Web** | Python `3.13`, FastAPI, Uvicorn | Async REST APIs, Server-Sent Events (`/stream`), background workers |
| **Agent Orchestration** | LangGraph `StateGraph`, Pydantic | Dynamic task planning, phased retrieval/analysis, verification gates, iterative gap loops |
| **LLM Providers** | Gemini API (`gemini-2.5-flash`), OpenAI-compatible, Ollama, Hugging Face `Qwen2.5-0.5B-Instruct` | Cloud-first reasoning with structured JSON parsing, retries, and lazy offline CPU fallback |
| **ML & NLP** | `sentence-transformers/all-MiniLM-L6-v2`, `distilbert-base-uncased-finetuned-sst-2-english`, RapidFuzz, Scikit-learn, SciPy | Dense embeddings, aspect sentiment, hybrid entity matching, KMeans clustering, TF-IDF topics, IQR/MAD anomalies, Pearson/Spearman |
| **Vector & Graph** | Qdrant (`qdrant-client`), NetworkX | Incremental vector indexing, RRF fusion + reranking, evidence-pinned entity/opportunity graphs |
| **Security & Storage** | SQLite (WAL mode), `itsdangerous`, PBKDF2-SHA256 | Multi-tenant workspace isolation, SHA-256 raw archives, SQLite ML caches, encrypted credential vault |
| **Deployment & QA** | Docker, Docker Compose, Pytest, Unittest, Playwright | Containerized deployment with persistent `/data` volume and full browser acceptance testing |

---

## 06. Verified Market Data Acquisition

All connectors in [backend/catalog.py](backend/catalog.py) execute live HTTP requests, store original URLs and retrieval timestamps, archive raw bytes by **SHA-256**, document restrictions, and expose honest connector errors (never fabricated records). Details: [DATA_SOURCE_REGISTRY.md](DATA_SOURCE_REGISTRY.md).

| Connector ID | Origin | Verified Snapshot | Provenance & Scope |
|---|---|---:|---|
| `autoeq` | GitHub (`AutoEq/results/INDEX.md`) | `229` models | Indexed headphone/earbud model taxonomy |
| `amazon-india` | Historical Amazon India electronics dataset | `170` records (`85` products + `85` reviews) | **Historical (`historical=True`)** INR catalog & reviews |
| `uci-audio` | UCI ML Repository (Sentiment Labelled Sentences) | `74` excerpts | **Historical** English audio review sentiment (CC BY 4.0) |
| `samsung-news` | Samsung Global Newsroom RSS (`galaxy-buds`) | `18` items | Official dated product announcements |
| `apple-news` | Apple Newsroom RSS | `20` items | Dated official newsroom releases |
| `soundguys-news` | SoundGuys RSS Feed | `10` items | Dated consumer audio coverage |
| `hn-earbuds` | Hacker News Algolia API (stories) | `56` items | Dated developer & buyer discussions |
| `hn-comments` | Hacker News Algolia API (comments) | `57` items | Dated granular user feedback |
| `github-audio` | GitHub Public Repositories API | `30` repos | Open-source audio / ANC / DSP technology signals |
| `gdelt-audio` | GDELT Doc v2 API | `0` (upstream `HTTP 400` / timeout) | Surfaced transparently as `ERROR` in Data Source Management |

Plus **live dynamic search** across Hacker News, GitHub, and open feeds, and **SSRF-protected custom URL/RSS ingestion** (`POST /api/v2/workspaces/{ws_id}/ingest-url`).

---

## 07. LangGraph Multi-Agent & Verification Engine

```mermaid
flowchart TD
    START(["User Business Objective"]) --> SUP["1. Supervisor Agent (Dynamic Task Plan)"]
    SUP --> DISC["2. Market Discovery & Safe Live Acquisition"]
    DISC --> RET["3a. Specialists Retrieval Phase (Qdrant + BM25 + Entity Resolution)"]
    RET --> ANA["3b. Specialists Analysis Phase (KG Neighbors, Anomalies, Clusters, Trends)"]
    ANA --> VER["4. Evidence Verification Agent (Exact Quote/URL Audit + Conflict Check)"]
    VER -->|"Gaps or Price/Sentiment Conflicts & Budget Remaining"| LOOP["5. Deep Research Agent (Follow-Up Sub-Queries)"]
    LOOP --> RET
    VER -->|"Verified Coverage Satisfied"| STRAT["6. Strategy Agent (Grounded Recommendations & Report)"]
    STRAT --> END(["Persisted Markdown / JSON Report + Knowledge Graph Update"])
```

- **12 Preserved Capabilities:** `supervisor`, `market_discovery`, `data_acquisition`, `competitor_intelligence`, `product_intelligence`, `pricing_intelligence`, `customer_sentiment`, `trend_discovery`, `market_gap`, `deep_research`, `evidence_verification`, and `strategy`.
- **Two-Phase Specialist Execution:** Grouping dense retrieval (`all-MiniLM`) before transformer sentiment/clustering (`DistilBERT`) prevents repeated model-eviction thrashing under 8 GB RAM limits while keeping identical SSE trace events and per-role tool allowlists (`AGENT_TOOL_ALLOWLIST`).

---

## 08. Real ML, Hybrid RAG & Knowledge Graph

- **Hybrid Entity Resolution ([market_ml.py](backend/market_ml.py)):** Combines RapidFuzz token sorting/partial ratios, Jaccard overlap, `SequenceMatcher`, and `all-MiniLM-L6-v2` cosine similarity with a strict model-number conflict guard (e.g., matching `Samsung Galaxy Buds2 Pro` <-> `Samsung Galaxy Buds 2 Pro` while rejecting `OnePlus Nord Buds 2` vs `OnePlus Nord Buds 3`).
- **DistilBERT + Aspect-Based Sentiment:** Clause-level aspect splitting across battery, ANC/isolation, microphone/call quality, comfort/fit, connectivity, and pricing, backed by persistent SQLite inference caches (`embeddings.sqlite3`, `sentiment.sqlite3`).
- **Agentic Hybrid RAG ([rag.py](backend/rag.py)):** Incremental Qdrant vector upserts (`skipped_existing` tracking), multi-clause query decomposition, Reciprocal Rank Fusion (`Qdrant + BM25`), metadata/temporal filtering (`after`/`before`/`kind`/`geography`/`exclude_historical`), dense cosine reranking, and URL/title deduplication.
- **Evidence-Backed Knowledge Graph ([kg.py](backend/kg.py)):** Builds persistent NetworkX `Company`, `Competitor`, `Brand`, `Product`, `Feature`, `Complaint`, `Demand`, `Trend`, and `Opportunity` nodes/edges where every edge retains source `evidence_ids` and `source_urls`.

---

## 09. Hybrid Cloud-Local Runtime (8 GB RAM Optimized)

Engineered in [backend/runtime.py](backend/runtime.py) and [backend/llm.py](backend/llm.py) so MarketMind AI runs reliably inside Docker Desktop on 8 GB Windows laptops (`3.677 GiB` container limit):

| Setting / Behavior | `lightweight` Profile (Default) | `advanced` Profile |
|---|---|---|
| **LLM Provider Chain** | `gemini` -> `openai` -> `ollama` -> lazy `Qwen2.5-0.5B-Instruct` | Same priority; higher limits |
| **Startup Auto-Load** | Disabled (`0` local ML/LLM models loaded at boot) | Disabled until first use |
| **Model Residency** | Mutual exclusion (`evict_other_models`) + auto-unload after use | Concurrent models allowed |
| **Batch Sizes & Threads** | Embedding batch `16`, Sentiment batch `8`, `torch_num_threads=2` | Higher batch sizes & concurrency |
| **Investigation Queue** | Sequential (`max_concurrent_investigations=1`) | Concurrent execution supported |
| **Token Budgets** | `cloud_max_tokens=700`, `local_max_tokens=64` | `cloud_max_tokens=1024`, larger local output |

---

## 10. Measured Benchmarks & Evaluations

Full JSON outputs are stored in [evaluation/v2_benchmark_results.json](evaluation/v2_benchmark_results.json) and detailed in [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md).

### A. Container Hardware Optimization (Live Docker `3.677 GiB` Cap, Offline CPU Fallback)

| Metric | Before Optimization | After Optimization (`lightweight`) |
|---|---|---|
| **Application Startup Time** | Not isolated | **`6.68 s`** (`loaded_models: {}`) |
| **Fresh Idle Container RAM (`docker stats`)** | `148.5 MiB` (`3.94%`) | **`177.6 – 180.4 MiB`** (`4.72% – 4.79%`) |
| **Peak Investigation RAM (`docker stats`)** | `2.249 GiB` (`61.16%`) | **`935.6 MiB`** (`24.85%`), returning to **`677.6 MiB`** (`18.00%`) |
| **LLM Planning Latency (`plan_tasks`, CPU)** | `186.15 – 189.52 s` | **`61.22 s`** (`61,224.72 ms`) |
| **Cached Query Embedding Latency** | `11,799.81 ms` cold uncached | **`19.70 ms`** median (`14.02 ms` last) |
| **End-to-End Investigation Duration** | Timed out (`budget_stopped`) | **`105.01 s`** (`100%` completed, `18` verified findings, `0` conflicts) |

### B. ML & Retrieval Holdout Benchmarks (`workspace_id=1`, `664` records)

- **UCI Sentiment Holdout (`790` train / `197` test):** Majority Baseline Macro F1 `0.3345` · Multinomial NB Macro F1 `0.8057` · **DistilBERT CPU Macro F1 `0.9492`** (`94.92%` accuracy, `36.26 ms` median).
- **Amazon India ASIN Known-Item Retrieval (`85` products, `40` review queries):** Recall@1 **`0.35`**, Recall@10 **`0.50`**, MRR@10 **`0.40625`** (`82.12 ms` median).
- **Hybrid Entity Resolution (`12` benchmark pairs):** Precision `0.75`, Recall `0.50`, **F1 `0.60`**, Accuracy `0.6667` (`16.33 ms` median).

### C. 6-Architecture Comparative Evaluation (`Qwen2.5-0.5B-Instruct` CPU Fallback)

| Architecture | Status | Task Comp. | Citation Acc. | Coverage | Unsupported | Tool OK | Latency (ms) | Tokens | Cost |
|---|---|---|---|---|---|---|---|---|---|
| `single_llm` | `measured` | `1.0` | `0.0` | `0.0` | `1` | — | `27,700.07` | `159` | `$0.00` |
| `single_llm_rag` | `measured` | `1.0` | `0.0` | `0.0` | `0` | `1.0` | `30,554.55` | `632` | `$0.00` |
| `fixed_multi_agent` | `measured` | `1.0` | `1.0` | `1.0` | `0` | `1.0` | `9,330.82` | `0` | `$0.00` |
| `dynamic_multi_agent` | `measured` | `1.0` | `1.0` | `1.0` | `0` | `1.0` | `63,595.40` | `1,446` | `$0.00` |
| `dynamic_multi_agent_verification` | `measured` | `1.0` | `1.0` | `1.0` | `0` | `1.0` | `66,215.98` | `1,446` | `$0.00` |
| `dynamic_multi_agent_iterative` | `measured` | `1.0` | `1.0` | `1.0` | `0` | `1.0` | `71,737.94` | `1,446` | `$0.00` |

> *Note: Cloud LLM metrics (`gemini-2.5-flash` / `openai`) are not listed above because no external API credentials were configured during evaluation. Configure a key in `.env` or Settings to measure cloud benchmarks directly from the UI.*

---

## 11. Security & Persistence

- **Authentication & Sessions:** PBKDF2-HMAC-SHA256 (`200,000` iterations) + HMAC-signed `HttpOnly`, `SameSite=Lax` cookies (`itsdangerous`).
- **Strict Tenant Isolation:** Every workspace, investigation, alert, monitoring rule, and record detail route enforces `owner_id == current_user.id` (`401` / `403`).
- **Encrypted Credential Vault:** Stored API keys (`gemini`, `openai`, `openai_base_url`, `youtube`) are encrypted at rest using a local key file (`MARKET_SECRET_KEY_FILE`) and returned strictly masked.
- **SSRF & Prompt Injection Defense:** `validate_safe_url` resolves DNS and blocks private, loopback, link-local (`169.254.x.x`), `.internal`, and non-HTTP(S) URLs; `sanitize_untrusted_text` filters untrusted instruction overrides before LLM prompts.

---

## 12. Repository Structure

```text
├── backend/
│   ├── main.py                 # FastAPI app, V2 REST + SSE routes, /oil & /sample routes
│   ├── agents.py               # LangGraph StateGraph orchestration, verification & deep research loops
│   ├── llm.py                  # Hybrid LLM router (Gemini -> OpenAI -> Ollama -> lazy Qwen2.5 fallback)
│   ├── catalog.py              # 10 market connectors, dynamic HN/GitHub/GDELT search & SSRF URL ingestion
│   ├── market_ml.py            # MiniLM embeddings, DistilBERT aspect sentiment, RapidFuzz ER, KMeans, stats
│   ├── rag.py                  # Persistent Qdrant + BM25 RRF search, decomposition & reranking
│   ├── kg.py                   # Evidence-backed NetworkX Knowledge Graph & competitor feature matrix
│   ├── monitoring.py           # Background monitoring worker, alert deduplication & controlled test events
│   ├── runtime.py              # Execution profiles (lightweight/advanced), model eviction & queue telemetry
│   ├── evaluation_runner.py    # ML holdout & 6-architecture comparative evaluation suite
│   ├── security.py             # Auth, workspace guards, encrypted vault, SSRF & prompt-injection filters
│   ├── store.py                # SQLite WAL schema, record persistence & SHA-256 evidence archive
│   ├── research.py             # Isolated Brent & WTI commodity intelligence benchmark module (/oil)
│   ├── engine.py               # Preserved legacy fictional sample workspace engine (/sample)
│   └── market_graph.py         # Preserved legacy graph definitions
├── frontend/
│   ├── index.html              # 16-view product-launch SaaS web application
│   ├── research.html           # Optional Brent & WTI oil benchmark UI
│   └── sample.html             # Preserved fictional sample workspace UI
├── sources/electronics/        # Cached connectors, status manifests & SHA-256 archives
├── evaluation/                 # Setup script, sentiment/retrieval benchmarks & v2_benchmark_results.json
├── docs/assets/                # Animated SVG hero banner & pipeline diagrams
├── Dockerfile                  # Python 3.13 slim container definition
├── docker-compose.yml          # Container config with persistent market-data volume & healthcheck
├── requirements.txt            # Locked runtime dependencies
├── test_v2_platform.py         # 7 full-stack security, ML, RAG, KG, LangGraph & persistence tests
├── test_e2e_browser.py         # Full Playwright Chromium/Edge E2E acceptance suite (local uvicorn)
└── test_docker_e2e.py          # Containerized Playwright E2E + docker compose restart persistence suite
```

---

## 13. Installation and Quick Start

### Option A — Docker Compose (Recommended)

```powershell
# Optional: enable preferred cloud Gemini LLM inference
$env:GEMINI_API_KEY="your-gemini-api-key"

docker compose config --quiet
docker compose up --build -d
docker compose ps
```

*(Optional one-time download for offline CPU models inside Docker:)*
```powershell
docker compose run --rm --volume "./.models:/app/.models" marketmind python -m evaluation.setup_models
docker compose restart
```

### Option B — Local Python 3.13 (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m backend.catalog
.\.venv\Scripts\python -m evaluation.setup_models
.\.venv\Scripts\python -m uvicorn backend.main:app --host 127.0.0.1 --port 8765
```

Open **http://127.0.0.1:8765/**, create an account, and click **Quick Start: Create & Load Market Data Now** to explore the full synced marketplace immediately.

---

## 14. API Overview

Interactive OpenAPI documentation is available at `/docs` when running. Key endpoint groups:

- **Health & Runtime:** `GET /api/v2/health`, `GET /api/v2/runtime/metrics`, `POST /api/v2/runtime/unload-models`
- **Auth & Settings:** `POST /api/v2/auth/{register,login,logout}`, `GET /api/v2/auth/me`, `PUT /api/v2/settings/profile`, `GET/PUT/DELETE /api/v2/settings/credentials`
- **Workspaces & Ingestion:** `GET/POST /api/v2/workspaces`, `PUT /api/v2/workspaces/{ws_id}`, `POST /api/v2/workspaces/{ws_id}/sync`, `POST /api/v2/workspaces/{ws_id}/ingest-url`, `GET /api/v2/workspaces/{ws_id}/records`, `GET /api/v2/workspaces/{ws_id}/records/{record_id}`
- **Intelligence Views:** `GET /api/v2/workspaces/{ws_id}/{overview,competitors,products,customers,trends,opportunities,graph,lab}`, `POST /api/v2/entity-match`
- **Investigations & Reports:** `POST /api/v2/workspaces/{ws_id}/investigations`, `GET /api/v2/investigations/{inv_id}`, `GET /api/v2/investigations/{inv_id}/stream` (SSE), `POST /api/v2/investigations/{inv_id}/cancel`, `GET /api/v2/investigations/{inv_id}/report`
- **Monitoring & Evaluations:** `GET/POST /api/v2/workspaces/{ws_id}/monitoring/rules`, `POST /api/v2/workspaces/{ws_id}/monitoring/{sweep,test-event}`, `GET /api/v2/workspaces/{ws_id}/alerts`, `GET /api/v2/evaluations`, `POST /api/v2/workspaces/{ws_id}/evaluations/run`

---

## 15. Testing and Reproducibility

| Suite | Command | Verified Result |
|---|---|---|
| **Baseline Unit Tests** | `.\.venv\Scripts\python -m unittest test_marketmind.py test_market_graph.py test_market_ml.py sources/electronics/test_catalog.py` | **19/19 passed** (`0.168 s`) |
| **V2 Full-Stack Platform Tests** | `.\.venv\Scripts\python -m pytest -v test_v2_platform.py` | **7/7 passed** (`348.45 s`) |
| **Playwright Browser E2E** | `python test_e2e_browser.py` | **Passed** (`E2E_BROWSER_ACCEPTANCE_PASSED`, zero JS console errors) |
| **Docker E2E + Restart Persistence** | `python test_docker_e2e.py` | **Passed** (`DOCKER_E2E_AND_RESTART_PERSISTENCE_PASSED` against live container) |

---

## 16. Author and Acknowledgements

**Rishikesh Gopal**  
B.Tech in Computer Science and Engineering — Indian Institute of Information Technology Vadodara (Class of 2027)  
GitHub: [@rishi12145](https://github.com/rishi12145)

**Built with:** [LangGraph](https://langchain-ai.github.io/langgraph/), [FastAPI](https://fastapi.tiangolo.com/), [Qdrant](https://qdrant.tech/), [NetworkX](https://networkx.org/), [Hugging Face Transformers](https://huggingface.co/), [SentenceTransformers](https://www.sbert.net/), [RapidFuzz](https://github.com/rapidfuzz/RapidFuzz), and [Playwright](https://playwright.dev/).
