# Benchmark Results (Measured)

Full reproducible ML/Agent evaluation outputs are saved in [evaluation/v2_benchmark_results.json](file:///c:/Users/ASUS/OneDrive/Documents/Agentic%20project/evaluation/v2_benchmark_results.json).

## 1. Hardware & Container Optimization Benchmarks (8 GB RAM Laptop / 3.677 GiB Docker Limit)

Measured live inside `agenticproject-marketmind-1` (`python:3.13-slim`, CPU `2 cores / 4 threads`, Docker Desktop WSL2 memory cap `3.677 GiB`) running against `http://127.0.0.1:8765`. External cloud APIs (`GEMINI_API_KEY`, `OPENAI_API_KEY`) and Ollama were not configured in this environment, so LLM steps ran on the offline `Qwen2.5-0.5B-Instruct` CPU fallback.

| Metric | Before Optimization | After Optimization (`lightweight` profile) | Notes |
| --- | --- | --- | --- |
| Application startup time | Not isolated | `6.68 s` | Zero local ML/LLM models loaded at startup (`loaded_models: {}`) |
| Fresh idle container RAM (`docker stats`) | `148.5 MiB` (`3.94%`) | `177.6 – 180.4 MiB` (`4.72% – 4.79%`) | Remains under `5%` of container limit across restarts |
| Live peak container RAM during investigation (`docker stats`) | `2,302.8 MiB` (`2.249 GiB`, `61.16%`) | `935.6 MiB` (`24.85%`), `677.6 MiB` after unload | Mutual exclusion (`embedding` / `sentiment` / `local_hf`) + auto-unload drops active footprint by ~`59%` |
| Kernel lifetime `ru_maxrss` high-water mark | `2.249 GiB`+ | `2,193.47 MiB` (across full E2E + sync + DistilBERT) | Captured across sequential multi-stage browser E2E workload in same container uptime |
| `plan_tasks` LLM planning latency (local CPU) | `186,152.32 – 189,523.48 ms` | `61,224.72 ms` (`61.22 s`) | ~`3x` faster planning; eliminates float32 cast overhead and swap thrashing |
| Embedding generation latency | Uncached batch | `19.70 ms` median (`14.02 ms` warm, `11,799.81 ms` cold batch) | SQLite embedding cache + incremental Qdrant indexing (`skipped_existing` on re-sync) |
| Full 694-record sync + Qdrant + KG build | `592.4 MiB` RSS | `72.0 s` (`694` Qdrant vectors, `374` KG nodes / `1,001` edges) | Batched (`embedding_batch_size=16`), incremental vector upserts |
| End-to-end investigation duration (`elapsed_ms`) | Timed out at `budget_stopped` | `105,008.49 ms` (`105.01 s`, median `104,868.59 ms`) | `synthesize_strategy`: `41,476.58 ms` |
| Structured output validity & completion rate | Incomplete (`budget_stopped`) | `100%` completed (`2/2` runs `status="completed"`) | Valid JSON schema: `3` planned tasks, `18` verified findings (`0` rejected, `0` conflicts), `3` recommendations |

### External Cloud Inference Status
- Cloud LLM latency and structured output runs (`gemini-2.5-flash` via `GEMINI_API_KEY` or `OPENAI_API_KEY`) are **not measured** here because no paid/external API credentials or running Ollama service were present in the container environment.

## 2. ML Benchmarks (`workspace_id=1`, `664` records)
- **UCI Sentiment Holdout (`790` train / `197` test):**
  - Majority baseline: Macro F1 `0.3345`, Accuracy `0.5025`, median `0.0297 ms`
  - Multinomial Naive Bayes: Macro F1 `0.8057`, Accuracy `0.8020`, median `0.0092 ms`
  - DistilBERT (`distilbert-base-uncased-finetuned-sst-2-english` CPU): Macro F1 `0.9492`, Accuracy `0.9492`, median `36.2617 ms`
- **Amazon India ASIN Known-Item Retrieval (`85` products, `40` review queries):**
  - Recall@1: `0.35`, Recall@10: `0.50`, MRR@10: `0.40625`, median `82.12 ms`
- **Hybrid Entity Resolution (`12` benchmark pairs):**
  - Precision: `0.75`, Recall: `0.50`, F1: `0.60`, Accuracy: `0.6667`, median `16.33 ms`

## 3. 6-Architecture Comparative Evaluation (`Qwen2.5-0.5B-Instruct` CPU)
| Architecture | Status | Task Comp. | Citation Acc. | Coverage | Unsupported | Tool OK | Latency (ms) | Tokens | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `single_llm` | measured | 1.0 | 0.0 | 0.0 | 1 | — | 27,700.07 | 159 | $0.00 |
| `single_llm_rag` | measured | 1.0 | 0.0 | 0.0 | 0 | 1.0 | 30,554.55 | 632 | $0.00 |
| `fixed_multi_agent` | measured | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 9,330.82 | 0 | $0.00 |
| `dynamic_multi_agent` | measured | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 63,595.40 | 1,446 | $0.00 |
| `dynamic_multi_agent_verification` | measured | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 66,215.98 | 1,446 | $0.00 |
| `dynamic_multi_agent_iterative` | measured | 1.0 | 1.0 | 1.0 | 0 | 1.0 | 71,737.94 | 1,446 | $0.00 |
