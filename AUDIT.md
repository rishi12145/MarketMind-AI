# Repository Audit (V2)

## Main Platform (`/`)
- `frontend/index.html` now provides the 16-view enterprise SaaS competitive intelligence UI wired to `/api/v2/*` endpoints (`Executive Overview`, `Business Workspace`, `Competitor Intelligence`, `Product Intelligence`, `Customer Intelligence`, `Market Trends`, `Market Opportunity Explorer`, `Autonomous Deep Research`, `Agent Operations Centre`, `Market Knowledge Graph`, `Decision Intelligence Lab`, `Reports`, `Monitoring and Alerts`, `Data Source Management`, `AI Evaluation Centre`, `Settings`).
- Every UI view is backed by persisted SQLite state (`backend/store.py`), local Qdrant vector storage (`backend/rag.py`), NetworkX Knowledge Graph (`backend/kg.py`), real CPU ML/NLP (`backend/market_ml.py`), real LangGraph multi-agent orchestration (`backend/agents.py`), and background monitoring (`backend/monitoring.py`).

## Preserved Demos (Kept Distinct)
- `/sample` (`frontend/sample.html` + `backend/engine.py`): retains the legacy fictional protein supplement demo workspace on `/api/snapshot`, `/api/run`, `/api/rule`, `/api/report/{run_id}`.
- `/oil` and `/research` (`frontend/research.html` + `backend/research.py`): retains the optional Brent and WTI crude oil benchmark demonstration with version-aware bootstrap seeding.
