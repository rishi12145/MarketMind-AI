"""Browser-based End-to-End Acceptance Test using Playwright (Chromium/Edge) against live uvicorn server."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
VENV_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
PORT = 8771
BASE = f"http://127.0.0.1:{PORT}"


def start_server(env: dict[str, str], log_path: Path) -> subprocess.Popen:
    log_file = log_path.open("wb")
    proc = subprocess.Popen(
        [VENV_PY, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(ROOT),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + 75
    while time.time() < deadline:
        if proc.poll() is not None:
            out = log_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(f"Server exited early ({proc.returncode}): {out}")
        try:
            with opener.open(f"{BASE}/api/v2/health", timeout=5) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(0.5)
    proc.kill()
    out = log_path.read_text(encoding="utf-8", errors="replace")
    raise RuntimeError(f"Server failed to start within 75s: {out}")


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        env = os.environ.copy()
        env.update({
            "MARKET_V2_DB": str(td / "v2.sqlite3"),
            "MARKET_DB": str(td / "legacy.sqlite3"),
            "MARKET_QDRANT_DIR": str(td / "qdrant"),
            "MARKET_ML_CACHE": str(td / "ml_cache"),
            "MARKET_SECRET_KEY_FILE": str(td / "secret.key"),
        })

        proc = start_server(env, td / "server1.log")
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, channel="msedge")
                context = browser.new_context(accept_downloads=True)
                page = context.new_page()
                console_errors = []
                page.on("pageerror", lambda err: console_errors.append(str(err)))

                # 1. Open main app & register account
                page.goto(BASE, wait_until="networkidle")
                page.get_by_role("button", name="Create Account").click()
                page.locator('input[name="name"]').fill("Acceptance Tester")
                page.locator('input[name="email"]').fill("e2e@marketmind.local")
                page.locator('input[name="password"]').fill("SecurePass123!")
                page.locator('#authForm button.primary').click()
                page.wait_for_selector("aside .nav-btn")

                # 2. Configure Business Workspace for wireless earbuds
                page.get_by_role("button", name="Business Workspace", exact=True).click()
                page.wait_for_selector("#wsForm")
                page.get_by_role("button", name="Create New Workspace", exact=True).click()
                page.wait_for_selector("text=Verified & Normalized Records")

                # 3. Data Source Management: Sync real connectors
                page.get_by_role("button", name="Data Source Management", exact=True).click()
                page.wait_for_selector("text=Registered Market Data Connectors")
                page.get_by_role("button", name="Sync Workspace Corpus (Cached + Live)", exact=True).click()
                page.wait_for_selector("text=Synced workspace:", timeout=240000)

                # 4. Explore Intelligence views, Dossiers, Detail Modal & Knowledge Graph
                tab_checks = [
                    ("Competitor Intelligence", "text=Brand & Competitor Matrix"),
                    ("Product Intelligence", "text=Product Catalog Overview"),
                    ("Customer Intelligence", "text=Aspect-Based Sentiment Breakdown"),
                    ("Market Trends", "text=Temporal Trend Analysis"),
                    ("Market Opportunity Explorer", "text=Knowledge Graph Market Gaps"),
                    ("Market Knowledge Graph", "svg.kg-canvas circle"),
                ]
                for tab, sel in tab_checks:
                    page.get_by_role("button", name=tab, exact=True).click()
                    try:
                        page.wait_for_selector(sel, timeout=120000)
                    except Exception as exc:
                        print(f"DEBUG_TAB_{tab}:", page.locator("main.view").inner_text()[:600], flush=True)
                        raise exc

                # Test Competitor Dossier + Product Detail Modal + Global Search
                page.get_by_role("button", name="Competitor Intelligence", exact=True).click()
                page.locator(".loading-bar").wait_for(state="detached", timeout=60000)
                page.get_by_role("button", name="Inspect All Details").first.click()
                page.wait_for_selector("text=Complete Competitor Dossier:")

                page.get_by_role("button", name="Product Intelligence", exact=True).click()
                page.locator(".loading-bar").wait_for(state="detached", timeout=60000)
                page.get_by_role("button", name="View Details").first.click()
                page.wait_for_selector("text=Full Content / Description", timeout=30000)
                page.get_by_role("button", name="Close ✕").click()

                page.locator('#globalSearchForm input[name="gq"]').fill("earbuds")
                page.locator('#globalSearchForm button[type="submit"]').click()
                page.wait_for_selector("text=Market Search:", timeout=30000)
                page.locator(".modal-panel button:has-text('View Full Details')").first.wait_for(timeout=30000)
                page.get_by_role("button", name="Close ✕").click()

                page.get_by_role("button", name="Market Knowledge Graph", exact=True).click()
                page.locator(".loading-bar").wait_for(state="detached", timeout=60000)
                page.wait_for_selector("svg.kg-canvas circle", timeout=60000)
                page.locator("svg.kg-canvas circle").first.click(force=True)
                page.wait_for_selector(".banner.info")

                # 5. Decision Intelligence Lab hybrid RAG
                page.get_by_role("button", name="Decision Intelligence Lab", exact=True).click()
                page.locator(".loading-bar").wait_for(state="detached", timeout=60000)
                page.wait_for_selector("#labSearchForm")
                page.locator('#labSearchForm input[name="q"]').fill("battery drain and anc")
                page.get_by_role("button", name="Run Hybrid RAG", exact=True).click()
                page.wait_for_selector("text=Method:", timeout=120000)

                # 6. Autonomous Deep Research: submit unseen objective & observe completion
                page.get_by_role("button", name="Autonomous Deep Research", exact=True).click()
                page.wait_for_selector("#invForm")
                page.get_by_role("button", name="Start Autonomous Investigation", exact=True).click()
                try:
                    page.locator("main.view .card h3 .pill", has_text="completed").wait_for(timeout=360000)
                except Exception as exc:
                    print("DEBUG_MAIN_VIEW:", page.locator("main.view").inner_text()[:1000], flush=True)
                    raise exc
                page.wait_for_selector("text=Download Markdown Report")

                # Download persisted Markdown report via browser
                with page.expect_download() as dl_info:
                    page.get_by_role("link", name="Download Markdown Report").click()
                dl = dl_info.value
                dl_path = td / dl.suggested_filename
                dl.save_as(dl_path)
                assert "MarketMind AI Competitive Intelligence Report" in dl_path.read_text(encoding="utf-8")

                # 7. Observe Agent Operations Centre live trace
                page.get_by_role("button", name="Agent Operations Centre", exact=True).click()
                page.wait_for_selector("text=evidence_verification")

                # 8. Monitoring and Alerts: configure rule + trigger controlled test event
                page.get_by_role("button", name="Monitoring and Alerts", exact=True).click()
                page.wait_for_selector("#ruleForm")
                page.get_by_role("button", name="Save Monitoring Rule", exact=True).click()
                page.wait_for_selector("text=Monitoring rule saved.")
                page.get_by_role("button", name="Trigger Controlled Test Event", exact=True).click()
                page.wait_for_selector("text=CONTROLLED TEST EVENT", timeout=180000)

                # 9. AI Evaluation Centre: run & view genuine benchmarks
                page.get_by_role("button", name="AI Evaluation Centre", exact=True).click()
                page.wait_for_selector("text=Research-Grade Comparative Benchmarks")
                page.get_by_role("button", name="Run Full Benchmark Suite", exact=True).click()
                page.wait_for_selector("text=6-Architecture Comparative Evaluation", timeout=1200000)

                # 10. Verify optional Oil Benchmark & Sample routes
                page.goto(f"{BASE}/oil", wait_until="networkidle")
                page.wait_for_selector("text=Commodity Benchmark Demo")
                page.goto(f"{BASE}/sample", wait_until="networkidle")
                page.wait_for_selector("text=Sample Workspace")

                browser.close()
        except Exception:
            print("SERVER1_POLL:", proc.poll(), flush=True)
            print("SERVER1_LOG_TAIL:\n", (td / "server1.log").read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
            raise
        finally:
            proc.terminate()
            proc.wait(timeout=15)

        # 11. Restart server process and verify saved data persists in browser
        proc2 = start_server(env, td / "server2.log")
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True, channel="msedge")
                page = browser.new_page()
                page.on("pageerror", lambda err: console_errors.append(str(err)))
                page.goto(BASE, wait_until="networkidle")
                page.locator('input[name="email"]').fill("e2e@marketmind.local")
                page.locator('input[name="password"]').fill("SecurePass123!")
                page.locator('#authForm button.primary').click()
                page.wait_for_selector("text=Verified & Normalized Records")
                page.get_by_role("button", name="Reports", exact=True).click()
                page.wait_for_selector("text=Report #1")
                page.get_by_role("button", name="Monitoring and Alerts", exact=True).click()
                page.wait_for_selector("text=CONTROLLED TEST EVENT")
                page.get_by_role("button", name="AI Evaluation Centre", exact=True).click()
                page.wait_for_selector("text=6-Architecture Comparative Evaluation")
                browser.close()
                assert not console_errors, f"Browser JS errors: {console_errors}"
                print("E2E_BROWSER_ACCEPTANCE_PASSED")
        finally:
            proc2.terminate()
            proc2.wait(timeout=15)


if __name__ == "__main__":
    main()
