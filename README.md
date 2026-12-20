# MarketMind AI

MarketMind AI helps you answer market research questions and check the evidence behind the answers. For example, you can ask **“What do buyers of budget wireless earbuds complain about most?”** Instead of reading every review yourself, you can start with a report, then follow its citations back to the records it used.

The included research catalog focuses on consumer electronics. Some records are historical: they can help you compare products or spot recurring complaints, but they do **not** establish today's prices or market share.

## Run it with Docker

You need Docker Desktop (or Docker Engine with Compose) and an internet connection for the first build. No API key is needed to open the app.

1. [Download the project ZIP](https://github.com/rishi12145/MarketMind-AI/archive/refs/heads/main.zip) and extract it, or clone the repository.
2. Open a terminal in the folder containing `docker-compose.yml`. Start Docker, then run:

   ```sh
   docker compose up --build -d
   ```

3. Open [MarketMind AI](http://127.0.0.1:8765/) in your browser. Choose **Create Account** and follow the workspace setup.

The first build downloads the app's dependencies and can take several minutes. If the page does not open, run `docker compose ps` to check the service and `docker compose logs --tail=50` to see startup errors. To stop the app, use `docker compose down`. Your workspace data stays in the Docker volume.

## Try your first investigation

1. Open the investigation form and enter: **“Which battery-life complaints recur in the wireless earbud records? Cite examples and tell me where the evidence is thin.”**
2. Uncheck **Enable live dynamic source acquisition** to start with the existing catalog. Leave it checked when you want the app to try fetching new records.
3. Select **Start Autonomous Investigation**. When the report is ready, open a citation and compare the finding with its source. A few complaints can illustrate a problem; they do not tell you how common it is across all buyers.

### Which dashboard should I use?

| Open | What you'll find |
| --- | --- |
| [Research workspace](http://127.0.0.1:8765/) | The main app for investigations, source records, and reports. Start here. |
| [Oil dashboard](http://127.0.0.1:8765/oil) | A separate example for Brent and WTI crude oil data. |
| [Sample dashboard](http://127.0.0.1:8765/sample) | A **fictional** protein supplement scenario for exploring the interface. It is not research evidence. |
| [Interactive API docs](http://127.0.0.1:8765/docs) | A developer reference for the running server. |

## Choose how to run the AI models

**Cloud:** For model-assisted investigations, open **Settings** and save a Gemini or OpenAI API key in your user vault. Alternatively, set `GEMINI_API_KEY` or `OPENAI_API_KEY` in your shell before starting Docker. Keep real keys out of the repository.

**Local:** Model weights are not included in the download. To install the local search, sentiment, and Qwen language models for Docker, run the following from the project folder after building the image. This one-time download needs internet access; the files remain on your machine.

```sh
docker compose run --rm --volume "./.models:/app/.models" marketmind python -m evaluation.setup_models
docker compose restart
```

Local language generation can be slow on a CPU. The default `lightweight` profile is intended for lower-memory laptops. See [known limitations](./KNOWN_LIMITATIONS.md) for measured timings and data coverage.

## Run without Docker (Windows)

Install Python 3.13, then run these commands in PowerShell from the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn backend.main:app --port 8765
```

Open the same [local app](http://127.0.0.1:8765/). To download local models for this setup, use `.\.venv\Scripts\python -m evaluation.setup_models`. To refresh the electronics catalog, use `.\.venv\Scripts\python -m backend.catalog`.

## For contributors

The [backend](./backend/) runs the API and research workflow. The [frontend](./frontend/) contains the browser interface. Start with the [data source registry](./DATA_SOURCE_REGISTRY.md) to understand the evidence, or the [architecture decisions](./ARCHITECTURE_DECISIONS.md) to understand the implementation.

With the Python environment above, run the baseline and platform tests:

```powershell
.\.venv\Scripts\python -m unittest test_marketmind.py test_market_graph.py test_market_ml.py sources/electronics/test_catalog.py
.\.venv\Scripts\python -m pytest -v test_v2_platform.py
```

For recorded outcomes rather than setup instructions, see [test results](./TEST_RESULTS.md) and [benchmarks](./BENCHMARK_RESULTS.md).