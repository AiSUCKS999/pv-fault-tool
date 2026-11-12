"""Real-browser acceptance and screenshots from the public Streamlit entry point."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen
from zipfile import ZipFile

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PV_PUBLIC_SCREENSHOT_DIR", ROOT.parent / "outputs" / "public_pv_product_polish")).resolve()


def test_public_app_screenshots_and_real_farm_evidence():
    OUT.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address=127.0.0.1",
               f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false"]
    with (OUT / "streamlit.log").open("w", encoding="utf-8") as log:
        # Own and reap the local server inside this bounded foreground test.
        server = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with urlopen(url + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(0.2)
            else:
                raise AssertionError("Public app failed to start. See streamlit.log.")
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="msedge", headless=True)
                try:
                    exercise_public_app(browser, url)
                finally:
                    browser.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def exercise_public_app(browser, url):
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
    page.set_default_timeout(30_000)
    page.set_default_navigation_timeout(30_000)
    page_errors = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))

    def heading(name):
        expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()

    def button(name):
        return page.get_by_role("button", name=name, exact=True)

    def step(name):
        page.get_by_test_id("stSidebar").get_by_text(name, exact=True).click()
        heading(name)

    def screenshot(name):
        expect(page.get_by_test_id("stException")).to_have_count(0)
        expect(page.locator('[data-stale="true"]')).to_have_count(0)
        main = page.get_by_test_id("stMain")
        viewport = page.viewport_size
        extra_height = main.evaluate("main => main.scrollHeight - main.clientHeight")
        try:
            if extra_height > 0:
                page.set_viewport_size({**viewport, "height": viewport["height"] + extra_height})
            main.evaluate("main => main.scrollTop = 0")
            page.screenshot(path=str(OUT / (name + ".png")), full_page=True, animations="disabled", timeout=20_000)
        finally:
            if extra_height > 0:
                page.set_viewport_size(viewport)

    def download(name):
        with page.expect_download(timeout=30_000) as event:
            button(name).click()
        return event.value.path().read_bytes()

    page.goto(url)
    heading("Scene Setup")
    expect(page.locator(".pv-scene-status")).to_contain_text("No farm loaded")
    screenshot("01-generated-scene-setup")
    button("LOAD FARM").click()
    expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=120_000)
    page.get_by_test_id("stImage").filter(has_text="Original generated farm").locator("img").evaluate(
        "image => image.decode()")
    screenshot("01b-generated-farm-loaded")
    page.get_by_test_id("stSidebar").get_by_text("Real PV Farm", exact=True).click()
    expect(page.get_by_text("PV photograph", exact=True)).to_be_visible()
    button("LOAD FARM").click()
    expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=100_000)
    expect(page.locator(".pv-scene-status")).to_contain_text("0 simulated faults")
    page.get_by_test_id("stImage").filter(has_text="Original Real Farm photograph").locator("img").evaluate(
        "image => image.decode()")
    screenshot("02-real-farm-source")

    step("Review")
    expect(page.get_by_text("No simulated faults in this scene.", exact=False)).to_be_visible()
    step("Presentation")
    component = page.frame_locator('iframe[title*="pv_scene_display"]').frame_locator("#display")
    expect(component.locator("#status")).to_contain_text("0 simulated faults", timeout=40_000)
    expect(component.locator('[data-distance="CLOSE"]')).to_be_disabled()

    step("Faults")
    page.evaluate("""() => {
        window.sawRealFarmRender = false;
        const observer = new MutationObserver(() => {
            if (document.body.innerText.includes('Rendering Real Farm fault images…')) {
                window.sawRealFarmRender = true;
                observer.disconnect();
            }
        });
        observer.observe(document.body, {childList: true, subtree: true, characterData: true});
    }""")
    button("GENERATE FAULTS").click()
    expect(page.get_by_text("Fault preview ready", exact=True)).to_be_visible(timeout=120_000)
    assert page.evaluate("window.sawRealFarmRender")
    expect(page.locator(".pv-scene-status")).to_contain_text("3 simulated faults")
    screenshot("03-real-farm-faults")

    step("Presentation")
    base = component.locator("#base")
    expect(component.locator("#status")).to_contain_text("3 simulated faults", timeout=40_000)
    base.evaluate("image => image.decode()")
    original_ids = base.evaluate("() => payload.faults.map(fault => fault.id)")
    assert len(original_ids) == len(set(original_ids)) == 3
    component.get_by_role("button", name="THERMAL", exact=True).click()
    component.get_by_role("button", name="BOUNDING BOX", exact=True).click()
    expect(component.locator("[data-fault]")).to_have_count(3)
    base.evaluate("image => image.decode()")
    screenshot("04-real-farm-thermal-presentation")
    component.locator(f'[data-label="{original_ids[0]}"] text').click()
    expect(component.locator("#status")).to_contain_text(original_ids[0])

    step("Review")
    page.set_viewport_size({"width": 1440, "height": 1350})
    expect(page.get_by_role("heading", name="Close-up evidence")).to_be_visible()
    expect(page.get_by_text(f"Fault ID {original_ids[0]}", exact=False)).to_be_visible()
    page.get_by_test_id("stImage").filter(has_text="Simulated thermal").locator("img").evaluate(
        "image => image.decode()")
    screenshot("05-real-farm-review")
    page.get_by_text("Evidence filenames and checksums", exact=True).click()
    expect(page.get_by_text("Source pixel SHA-256", exact=False)).to_be_visible()
    displayed_references = page.get_by_test_id("stExpander").locator("code").all_text_contents()
    assert len(displayed_references) == 6
    page.set_viewport_size({"width": 1440, "height": 1750})
    screenshot("06-real-farm-evidence")

    page.set_viewport_size({"width": 1440, "height": 1000})
    step("Export")
    expect(page.get_by_text("Synthetic simulation data. Physical ground truth is unverified.", exact=False)).to_be_visible()
    expect(button("DOWNLOAD IMAGES & METADATA")).to_be_visible(timeout=90_000)
    screenshot("07-real-farm-export")
    annotations = json.loads(download("DOWNLOAD ANNOTATIONS"))
    assert annotations["synthetic_only"] is True and annotations["physical_ground_truth_verified"] is False
    assert [fault["id"] for fault in annotations["faults"]] == original_ids
    rows = list(csv.DictReader(io.StringIO(download("DOWNLOAD FAULT CSV").decode("utf-8-sig"))))
    assert [row["id"] for row in rows] == original_ids
    assert all(row["synthetic_only"] == "True" and row["physical_ground_truth_verified"] == "False" for row in rows)
    with ZipFile(io.BytesIO(download("DOWNLOAD IMAGES & METADATA"))) as bundle:
        journal = json.loads(bundle.read("scene_log.json"))
        current = journal["experiments"][journal["active"]["Real Farm"]]["revisions"][-1]
        assert current["synthetic_only"] is True and current["physical_ground_truth_verified"] is False
        assert [fault["id"] for fault in current["faults"]] == original_ids
        assert len([ref for ref in current["references"] if ref["stage"].startswith("CLOSE_")]) == 9
        selected_references = [ref for ref in current["references"] if ref["stage"] == "CLOSE_" + original_ids[0]]
        assert displayed_references == [ref[key] for ref in selected_references for key in ("filename", "sha256")]
        for ref in current["references"]:
            assert hashlib.sha256(bundle.read(ref["filename"])).hexdigest() == ref["sha256"]
    assert not page_errors
