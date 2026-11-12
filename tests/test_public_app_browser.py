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
from test_browser_acceptance import assert_overlay_layout, click_fault_target

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PV_PUBLIC_SCREENSHOT_DIR", ROOT.parent / "outputs" / "public_pv_refinement" / "after")).resolve()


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
    expect(button("Continue to Layout")).to_have_count(0)
    step("Layout")
    expect(page.get_by_text("Load a generated farm in Scene Setup", exact=False)).to_be_visible()
    expect(button("APPLY LAYOUT")).to_have_count(0)
    page.get_by_test_id("stSidebar").get_by_text("DATA COLLECTION", exact=True).click()
    heading("Data Collection")
    expect(button("PREPARE SCENARIO")).to_have_count(0)
    screenshot("02-collection-recovery")
    button("Go to Scene Setup").click()
    button("LOAD FARM").click()
    expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=120_000)
    page.get_by_test_id("stImage").filter(has_text="Original generated farm").locator("img").evaluate(
        "image => image.decode()")
    button("Continue to Layout").click()
    heading("Layout")
    for name, value in [("Rows", "2"), ("Arrays per row", "4")]:
        field = page.get_by_role("spinbutton", name=name, exact=True)
        field.fill(value)
        field.press("Tab")
    button("APPLY LAYOUT").click()
    expect(page.get_by_text("Layout applied", exact=True)).to_be_visible(timeout=120_000)
    expect(page.locator(".pv-scene-status")).to_contain_text("2 × 4 layout")
    screenshot("03-generated-layout")
    page.get_by_test_id("stSidebar").get_by_text("Real PV Farm", exact=True).click()
    expect(page.get_by_text("PV photograph", exact=True)).to_be_visible()
    button("LOAD FARM").click()
    expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=100_000)
    expect(page.locator(".pv-scene-status")).to_contain_text("0 simulated faults")
    page.get_by_test_id("stImage").filter(has_text="Original Real Farm photograph").locator("img").evaluate(
        "image => image.decode()")
    button("Continue to Layout").click()
    heading("Layout")
    expect(page.get_by_text("Prepared modules", exact=True)).to_be_visible()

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
    screenshot("04-real-farm-faults")

    step("Presentation")
    base = component.locator("#base")
    expect(component.locator("#status")).to_contain_text("3 simulated faults", timeout=40_000)
    base.evaluate("image => image.decode()")
    original_ids = base.evaluate("() => payload.faults.map(fault => fault.id)")
    assert len(original_ids) == len(set(original_ids)) == 3
    component.get_by_role("button", name="THERMAL", exact=True).click()
    component.get_by_role("button", name="BOUNDING BOX", exact=True).click()
    expect(component.locator("[data-fault]")).to_have_count(3)
    expect(page.get_by_text("Thermal colors represent simulated relative intensities.", exact=False)).to_be_visible()
    assert_overlay_layout(component)
    base.evaluate("image => image.decode()")
    screenshot("05-real-farm-thermal-presentation")
    click_fault_target(page, component.locator(f'[data-label="{original_ids[0]}"]'), original_ids[0])
    expect(component.locator("#status")).to_contain_text(original_ids[0])
    component.get_by_role("button", name="FAR", exact=True).click()
    component.get_by_role("button", name="FULLSCREEN", exact=True).click()
    expect(component.locator("#screen:fullscreen")).to_be_visible()
    assert_overlay_layout(component)
    click_fault_target(page, component.locator(f'[data-bbox="{original_ids[-1]}"]'), original_ids[-1])
    assert base.evaluate("() => state.distance === 'CLOSE' && fault().id") == original_ids[-1]
    component.locator("#screen").evaluate("() => document.exitFullscreen()")
    component.get_by_role("button", name="FAR", exact=True).click()

    step("Review")
    page.set_viewport_size({"width": 1440, "height": 1350})
    expect(page.get_by_role("heading", name="Close-up evidence")).to_be_visible()
    expect(page.get_by_text(f"Fault ID {original_ids[0]}", exact=False)).to_be_visible()
    page.get_by_test_id("stImage").filter(has_text="Synthetic Thermal").locator("img").evaluate(
        "image => image.decode()")
    detail = page.locator(".st-key-public_module_detail img")
    detail_sizes = detail.evaluate_all("images => images.map(img => [img.naturalWidth, img.naturalHeight])")
    assert len(detail_sizes) == 3 and all(size == detail_sizes[0] for size in detail_sizes)
    screenshot("06-real-farm-review")
    page.get_by_text("Full close-up", exact=True).click()
    full = page.locator(".st-key-public_full_close img")
    expect(full).to_have_count(3)
    full_sizes = full.evaluate_all("async images => {await Promise.all(images.map(img => img.decode())); return images.map(img => [img.naturalWidth,img.naturalHeight]);}")
    assert all(size == full_sizes[0] for size in full_sizes) and full_sizes[0][1] > detail_sizes[0][1]
    page.get_by_text("Module detail", exact=True).click()
    page.get_by_text("Evidence filenames and checksums", exact=True).click()
    expect(page.get_by_text("Source pixel SHA-256", exact=False)).to_be_visible()
    displayed_references = page.get_by_test_id("stExpander").locator("code").all_text_contents()
    assert len(displayed_references) == 6
    page.set_viewport_size({"width": 1440, "height": 1750})
    screenshot("07-real-farm-evidence")

    page.set_viewport_size({"width": 1440, "height": 1000})
    step("Export")
    expect(page.get_by_text("Synthetic simulation data. Physical ground truth is unverified.", exact=False)).to_be_visible()
    expect(button("DOWNLOAD IMAGES & METADATA")).to_be_visible(timeout=90_000)
    screenshot("08-real-farm-export")
    summary_html = download("DOWNLOAD INSPECTION SUMMARY").decode()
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
    report = browser.new_page(viewport={"width": 1100, "height": 1000})
    report.set_content(summary_html)
    expect(report.get_by_role("heading", name="PV inspection summary")).to_be_visible()
    expect(report.locator("article")).to_have_count(3)
    for fault in current["faults"]:
        entry = report.locator("article").filter(has_text=fault["id"])
        expect(entry).to_contain_text(fault["module_id"])
        expect(entry).to_contain_text(f"Severity {fault['severity']} / 10")
    expect(report.locator("article img")).to_have_count(9)
    assert report.locator("article img").evaluate_all("async imgs => {await Promise.all(imgs.map(i => i.decode())); return imgs.every(i => i.naturalWidth > 0);}")
    expect(report.locator("body")).to_contain_text(f"Source ID {current['source']['identity']} · Revision {current['revision']}")
    expect(report.locator(".notice")).to_contain_text("Physical ground truth is unverified")
    report.emulate_media(media="print")
    expect(report.get_by_role("button", name="Print / Save PDF")).to_be_hidden()
    assert report.pdf().startswith(b"%PDF")
    report.screenshot(path=str(OUT / "09-printable-summary.png"), full_page=True)
    report.close()

    button("Continue to Data Collection").click()
    heading("Data Collection")
    expect(page.get_by_text("Cases will appear here after you prepare them.", exact=True)).to_be_visible()
    button("PREPARE SCENARIO").click()
    expect(page.get_by_text("Scenario prepared", exact=True)).to_be_visible(timeout=120_000)
    log = list(csv.DictReader(io.StringIO(download("DOWNLOAD COLLECTION LOG").decode("utf-8-sig"))))
    assert len(log) == 1 and log[0]["Source"] == current["source"]["identity"]
    assert log[0]["Mode"] == "Real Farm" and log[0]["Case ID"] and log[0]["Experiment ID"]
    screenshot("10-real-farm-data-collection")

    assert not page_errors
    page.close()

    # Start at a narrow viewport to exercise the default collapsed sidebar.
    page = browser.new_page(viewport={"width": 390, "height": 844})
    page.set_default_timeout(30_000)
    page.on("pageerror", lambda error: page_errors.append(str(error)))
    page.goto(url + "/?base_source=real_farm")
    button("LOAD FARM").click()
    expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=120_000)
    button("Continue to Layout").click()
    button("Continue to Faults").click()
    button("GENERATE FAULTS").click()
    expect(page.get_by_text("Fault preview ready", exact=True)).to_be_visible(timeout=120_000)
    button("Continue to Presentation").click()
    component = page.frame_locator('iframe[title*="pv_scene_display"]').frame_locator("#display")
    component.get_by_role("button", name="THERMAL", exact=True).click()
    component.get_by_role("button", name="BOUNDING BOX", exact=True).click()
    component.locator("#base").evaluate("image => image.decode()")
    assert_overlay_layout(component)
    screenshot("11-narrow-presentation")
    button("Continue to Review").click()
    expect(page.get_by_role("heading", name="Close-up evidence")).to_be_visible()
    expect(page.locator(".st-key-public_module_detail img")).to_have_count(3)
    images = page.locator(".st-key-public_module_detail img")
    assert images.evaluate_all("""async imgs => {
        await Promise.all(imgs.map(image => image.decode()));
        const positions = imgs.map(image => image.getBoundingClientRect());
        return positions.every((rect, i) => rect.width > 230 && rect.left >= 0 &&
            rect.right <= window.innerWidth && (!i || rect.top >= positions[i-1].bottom));
    }""")
    assert page.get_by_test_id("stMain").evaluate("main => main.scrollWidth <= main.clientWidth")
    screenshot("12-narrow-review")
    assert not page_errors
