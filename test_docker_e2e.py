"""Playwright E2E Browser & Restart Persistence Test against live Docker container on http://127.0.0.1:8765."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8765"
ROOT = Path(__file__).resolve().parent


def wait_healthy(timeout: int = 90) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with opener.open(f"{BASE}/api/v2/health", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise RuntimeError("Container did not become healthy in time")


def main() -> None:
    wait_healthy(90)
    email = f"docker-e2e-{int(time.time())}@marketmind.local"
    password = "DockerPass123!"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        td = Path(tmp)
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="msedge")
            context = browser.new_context(accept_downloads=True)
            page = context.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda err: errors.append(str(err)))

            # 1. Register user in containerized MarketMind AI
            page.goto(BASE, wait_until="networkidle")
            page.get_by_role("button", name="Create Account").click()
            page.locator('input[name="name"]').fill("Docker Operator")
            page.locator('input[name="email"]').fill(email)
            page.locator('input[name="password"]').fill(password)
            page.locator("#authForm button.primary").click()
            page.wait_for_selector("aside .nav-btn")

            # 2. Create wireless earbuds workspace
            page.get_by_role("button", name="Business Workspace", exact=True).click()
            page.wait_for_selector("#wsForm")
            page.get_by_role("button", name="Create New Workspace", exact=True).click()
            page.wait_for_selector("text=Verified & Normalized Records")

            # 3. Data Source Management: sync connectors + test dynamic discovery search
            page.get_by_role("button", name="Data Source Management", exact=True).click()
            page.wait_for_selector("text=Registered Market Data Connectors")
            page.get_by_role("button", name="Sync Workspace Corpus (Cached + Live)", exact=True).click()
            page.wait_for_selector("text=Synced workspace:", timeout=240000)

            page.locator('#dynSearchForm input[name="dynamic_query"]').fill("wireless earbuds anc")
            page.get_by_role("button", name="Discover & Ingest Live", exact=True).click()
            page.wait_for_selector("text=Dynamic search", timeout=150000)

            # 4. Competitor Intelligence
            page.get_by_role("button", name="Competitor Intelligence", exact=True).click()
            page.wait_for_selector("text=Brand & Competitor Matrix", timeout=60000)

            # 5. Product Intelligence + Interactive Entity Matcher
            page.get_by_role("button", name="Product Intelligence", exact=True).click()
            page.wait_for_selector("#entityMatchForm", timeout=60000)
            page.get_by_role("button", name="Check Hybrid Similarity", exact=True).click()
            page.wait_for_selector("text=MATCHED", timeout=30000)

            # 6. Customer Intelligence + Aspect Filter
            page.get_by_role("button", name="Customer Intelligence", exact=True).click()
            page.wait_for_selector("text=Aspect-Based Sentiment Breakdown", timeout=60000)
            page.wait_for_selector("text=Sampled Customer Excerpts", timeout=30000)

            # 7. Market Trends & Market Opportunity Explorer (with Competitor Feature Gap Matrix)
            page.get_by_role("button", name="Market Trends", exact=True).click()
            page.wait_for_selector("text=Temporal Trend Analysis", timeout=60000)
            page.get_by_role("button", name="Market Opportunity Explorer", exact=True).click()
            page.wait_for_selector("text=Competitor Feature Gap Matrix", timeout=60000)

            # 8. Market Knowledge Graph + Interactive Node Inspection
            page.get_by_role("button", name="Market Knowledge Graph", exact=True).click()
            page.wait_for_selector("svg.kg-canvas circle", timeout=60000)
            page.locator("svg.kg-canvas circle").first.click(force=True)
            page.wait_for_selector(".banner.info")

            # 9. Decision Intelligence Lab hybrid RAG
            page.get_by_role("button", name="Decision Intelligence Lab", exact=True).click()
            page.wait_for_selector("#labSearchForm")
            page.locator('#labSearchForm input[name="q"]').fill("battery drain and call quality")
            page.get_by_role("button", name="Run Hybrid RAG", exact=True).click()
            page.wait_for_selector("text=Method:", timeout=30000)

            # 10. Autonomous Deep Research (live SSE streaming + Verification Audit + Markdown download)
            page.get_by_role("button", name="Autonomous Deep Research", exact=True).click()
            page.wait_for_selector("#invForm")
            page.get_by_role("button", name="Start Autonomous Investigation", exact=True).click()
            page.locator("main.view .card h3 .pill", has_text="completed").wait_for(timeout=360000)
            page.wait_for_selector("text=Evidence Verification Audit:")

            with page.expect_download() as dl_info:
                page.get_by_role("link", name="Download Markdown Report").click()
            dl = dl_info.value
            dl_path = td / dl.suggested_filename
            dl.save_as(dl_path)
            assert "MarketMind AI Competitive Intelligence Report" in dl_path.read_text(encoding="utf-8")

            # 11. Agent Operations Centre + Live Runtime Telemetry
            page.get_by_role("button", name="Agent Operations Centre", exact=True).click()
            page.wait_for_selector("text=evidence_verification")
            page.wait_for_selector("text=Process RSS")

            # 12. Monitoring and Alerts: save rule + controlled test event
            page.get_by_role("button", name="Monitoring and Alerts", exact=True).click()
            page.wait_for_selector("#ruleForm")
            page.get_by_role("button", name="Save Monitoring Rule", exact=True).click()
            page.wait_for_selector("text=Monitoring rule saved.")
            page.get_by_role("button", name="Trigger Controlled Test Event", exact=True).click()
            page.wait_for_selector("text=CONTROLLED TEST EVENT", timeout=360000)

            # 13. AI Evaluation Centre: run genuine benchmark suite inside container
            page.get_by_role("button", name="AI Evaluation Centre", exact=True).click()
            page.wait_for_selector("text=Research-Grade Comparative Benchmarks")
            page.get_by_role("button", name="Run Full Benchmark Suite", exact=True).click()
            page.wait_for_selector("text=6-Architecture Comparative Evaluation", timeout=600000)

            # 14. Settings, Execution Profile & Credential Vault
            page.get_by_role("button", name="Settings", exact=True).click()
            page.wait_for_selector("text=Execution Profile & Hybrid Cloud-Local Policy")
            page.wait_for_selector("text=Encrypted API Credential Vault")

            # 15. Verify preserved /oil and /sample demos in container
            page.goto(f"{BASE}/oil", wait_until="networkidle")
            page.wait_for_selector("text=Commodity Benchmark Demo")
            page.goto(f"{BASE}/sample", wait_until="networkidle")
            page.wait_for_selector("text=Sample Workspace")

            browser.close()

        # 16. Restart Docker container and verify persistent volume retains everything!
        env = os.environ.copy()
        env["PATH"] = (
            r"C:\Users\ASUS\AppData\Local\Programs\DockerDesktop\resources\bin;"
            + env.get("PATH", "")
        )
        docker_exe = shutil.which("docker", path=env["PATH"]) or "docker"
        subprocess.run([docker_exe, "compose", "restart", "marketmind"], cwd=str(ROOT), env=env, check=True)
        wait_healthy(90)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, channel="msedge")
            page = browser.new_page()
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(BASE, wait_until="networkidle")
            page.locator('input[name="email"]').fill(email)
            page.locator('input[name="password"]').fill(password)
            page.locator("#authForm button.primary").click()
            page.wait_for_selector("text=Verified & Normalized Records")
            page.get_by_role("button", name="Reports", exact=True).click()
            page.wait_for_selector("text=Download Markdown")
            page.get_by_role("button", name="Monitoring and Alerts", exact=True).click()
            page.wait_for_selector("text=CONTROLLED TEST EVENT")
            page.get_by_role("button", name="AI Evaluation Centre", exact=True).click()
            page.wait_for_selector("text=6-Architecture Comparative Evaluation")
            browser.close()

        assert not errors, f"Browser page errors: {errors}"
        print("DOCKER_E2E_AND_RESTART_PERSISTENCE_PASSED")


if __name__ == "__main__":
    main()
