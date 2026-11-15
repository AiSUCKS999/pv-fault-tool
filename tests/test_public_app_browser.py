"""Release acceptance against the public Streamlit entry point in Edge."""
import base64
import csv
import hashlib
import io
import json
import os
from math import ceil, floor
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlencode, urljoin
from urllib.request import urlopen
from zipfile import ZipFile

from PIL import Image, ImageChops
from playwright.sync_api import expect, sync_playwright
import pytest

from browser_runtime import browser_channel, launch_browser
from test_browser_acceptance import assert_overlay_layout, click_fault_target

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("PV_PUBLIC_SCREENSHOT_DIR", ROOT.parent / "outputs" / "public_pv_release_acceptance" / "browser")).resolve()


@pytest.fixture(scope="module")
def public_browser():
    OUT.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.address=127.0.0.1",
               f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false"]
    with (OUT / "streamlit.log").open("w", encoding="utf-8") as log:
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
                browser = launch_browser(playwright)
                try:
                    yield browser, url
                finally:
                    browser.close()
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)


def screenshot(page, name):
    expect(page.get_by_test_id("stException")).to_have_count(0)
    expect(page.locator('[data-stale="true"]')).to_have_count(0)
    main = page.get_by_test_id("stMain")
    viewport = page.viewport_size
    extra = main.evaluate("main => main.scrollHeight - main.clientHeight")
    try:
        if extra > 0:
            page.set_viewport_size({**viewport, "height": viewport["height"] + extra})
        main.evaluate("main => main.scrollTop = 0")
        page.screenshot(path=str(OUT / f"{name}.png"), full_page=True, animations="disabled", timeout=20_000)
    finally:
        if extra > 0:
            page.set_viewport_size(viewport)


def read_image(page, img):
    img.evaluate("image => image.decode()")
    response = page.request.get(urljoin(page.url, img.get_attribute("src")), timeout=15_000)
    assert response.ok
    return Image.open(io.BytesIO(response.body())).convert("RGB")


def verify_report(browser, summary, current, close_images, name, desktop):
    report = browser.new_page(viewport={"width": 1100, "height": 1000})
    try:
        report.set_content(summary)
        expect(report.get_by_role("heading", name="PV inspection summary")).to_be_visible()
        expect(report.locator("article")).to_have_count(len(current["faults"]))
        for fault in current["faults"]:
            entry = report.locator("article").filter(has_text=fault["id"])
            expect(entry).to_contain_text(fault["module_id"])
            expect(entry).to_contain_text(f"Severity {fault['severity']} / 10")
            imgs = entry.locator("img")
            expect(imgs).to_have_count(3)
            urls = imgs.evaluate_all("async imgs => {await Promise.all(imgs.map(img => img.decode())); return imgs.map(img => img.src);}")
            for key, url in zip(("original", "rgb", "thermal"), urls, strict=True):
                expected = close_images[fault["id"]][key].copy()
                expected.thumbnail((300, 180))
                actual = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
                assert actual.size == expected.size and actual.tobytes() == expected.tobytes()
        expect(report.locator("body")).to_contain_text(f"Source ID {current['source']['identity']} · Revision {current['revision']}")
        expect(report.locator(".notice")).to_contain_text("Physical ground truth is unverified")
        expect(report.locator(".notice")).to_contain_text("simulated relative intensities")
        # Verify the button invokes the browser print hook, then exercise Edge's
        # actual print engine through its print-to-PDF interface.
        report.evaluate("() => {window.print = () => {window.printRequested = true;};}")
        report.get_by_role("button", name="Print / Save PDF").click()
        assert report.evaluate("window.printRequested")
        report.emulate_media(media="print")
        expect(report.get_by_role("button", name="Print / Save PDF")).to_be_hidden()
        printed = report.pdf(print_background=True, prefer_css_page_size=True)
        assert printed.startswith(b"%PDF")
        if desktop:
            (OUT / f"{name}-summary.html").write_text(summary, encoding="utf-8")
            (OUT / f"{name}-{browser_channel()}-print.pdf").write_bytes(printed)
    finally:
        report.close()


@pytest.mark.parametrize("mode", ["Generated", "Real Farm"])
@pytest.mark.parametrize("width", [1440, 390], ids=["desktop", "narrow"])
def test_public_app_release(public_browser, mode, width):
    browser, url = public_browser
    photo = mode == "Real Farm"
    name = ("real-farm" if photo else "generated") + ("-desktop" if width == 1440 else "-narrow")
    page = browser.new_page(viewport={"width": width, "height": 1000 if width == 1440 else 844}, accept_downloads=True)
    page.set_default_timeout(30_000)
    page_errors = []
    page.on("pageerror", lambda error: page_errors.append(str(error)))

    def button(label):
        return page.get_by_role("button", name=label, exact=True)

    def check_step(heading):
        expect(page.get_by_role("heading", name=heading, exact=True)).to_be_visible()
        expect(page.get_by_test_id("stException")).to_have_count(0)
        expect(page.locator('[data-stale="true"]')).to_have_count(0, timeout=45_000)
        assert page.get_by_test_id("stMain").evaluate("""main =>
            main.scrollWidth <= main.clientWidth && document.documentElement.scrollWidth <= innerWidth"""), heading

    def go(label, heading):
        button(label).click()
        check_step(heading)

    def download(label):
        with page.expect_download(timeout=30_000) as event:
            button(label).click()
        return event.value.path().read_bytes()

    def scale_of(images, factor):
        scale_key = {0: "fit", 1: "native", 2: "double"}[factor]
        expect(page.locator(f'[class*="st-key-public_pixel_{scale_key}_"]').first).to_be_visible()
        expect(images).to_have_count(3)
        assert images.evaluate_all("""async (imgs, factor) => {
            await Promise.all(imgs.map(img => img.decode()));
            return imgs.length === 3 && imgs.every(img => {
                const rect = img.getBoundingClientRect();
                return factor === 0 ? rect.width <= img.naturalWidth && rect.height <= img.naturalHeight
                    && Math.abs(rect.width / img.naturalWidth - rect.height / img.naturalHeight) < 0.015
                    : Math.abs(rect.width - img.naturalWidth * factor) < 0.1
                    && Math.abs(rect.height - img.naturalHeight * factor) < 0.1;
            });
        }""", factor)
        check_step("Review")

    try:
        params = urlencode({"base_source": "real_farm" if photo else "generated", "section": "DATA COLLECTION"})
        page.goto(f"{url}/?{params}")
        check_step("Data Collection")
        expect(page.locator(".pv-scene-status")).to_contain_text("No farm loaded")
        expect(button("PREPARE SCENARIO")).to_have_count(0)
        go("Go to Scene Setup", "Scene Setup")
        expect(button("Continue to Layout")).to_have_count(0)
        button("LOAD FARM").click()
        expect(page.get_by_text("Farm loaded", exact=True)).to_be_visible(timeout=120_000)
        check_step("Scene Setup")
        go("Continue to Layout", "Layout")
        if photo:
            expect(page.get_by_text("Prepared modules", exact=True)).to_be_visible()
        else:
            for label, value in [("Rows", "2"), ("Arrays per row", "4")]:
                field = page.get_by_role("spinbutton", name=label, exact=True)
                field.fill(value)
                field.press("Tab")
            button("APPLY LAYOUT").click()
            expect(page.get_by_text("Layout applied", exact=True)).to_be_visible(timeout=120_000)
            expect(page.locator(".pv-scene-status")).to_contain_text("2 × 4 layout")
        check_step("Layout")
        go("Continue to Faults", "Faults")
        if photo:
            page.evaluate("""() => {
                window.sawRender = false;
                const observer = new MutationObserver(() => {
                    if (document.body.innerText.includes('Rendering Real Farm fault images…')) {
                        window.sawRender = true;
                        observer.disconnect();
                    }
                });
                observer.observe(document.body, {childList: true, subtree: true, characterData: true});
            }""")
        button("GENERATE FAULTS").click()
        expect(page.get_by_text("Fault preview ready", exact=True)).to_be_visible(timeout=120_000)
        expect(page.locator(".pv-scene-status")).to_contain_text("3 simulated faults")
        if photo:
            assert page.evaluate("window.sawRender")
        check_step("Faults")
        go("Continue to Presentation", "Presentation")
        component = page.frame_locator('iframe[title*="pv_scene_display"]').frame_locator("#display")
        base = component.locator("#base")
        expect(component.locator("#status")).to_contain_text("3 simulated faults", timeout=40_000)
        ids = base.evaluate("() => payload.faults.map(fault => fault.id)")
        assert len(ids) == len(set(ids)) == 3
        component.get_by_role("button", name="THERMAL", exact=True).click()
        component.get_by_role("button", name="BOUNDING BOX", exact=True).click()
        expect(component.locator("[data-fault]")).to_have_count(3)
        assert_overlay_layout(component)
        base.evaluate("image => image.decode()")
        screenshot(page, f"{name}-presentation")
        label = component.locator(f'[data-label="{ids[0]}"] rect')
        label.click()
        expect(component.locator("#status")).to_contain_text(ids[0])
        if width == 1440:
            component.get_by_role("button", name="FAR", exact=True).click()
            component.get_by_role("button", name="FULLSCREEN", exact=True).click()
            expect(component.locator("#screen:fullscreen")).to_be_visible()
            assert_overlay_layout(component)
            click_fault_target(page, component.locator(f'[data-bbox="{ids[-1]}"]'), ids[-1])
            assert base.evaluate("() => state.distance === 'CLOSE' && fault().id") == ids[-1]
            component.locator("#screen").evaluate("() => document.exitFullscreen()")
        go("Continue to Review", "Review")
        expect(page.get_by_text(f"Fault ID {ids[0]}", exact=False)).to_be_visible()
        detail = page.locator(".st-key-public_module_detail img")
        scale_of(detail, 0)
        original, faulted, thermal = [read_image(page, img) for img in detail.all()]
        assert original.size == faulted.size == thermal.size
        screenshot(page, f"{name}-review-fit")
        page.get_by_text("1:1 pixels", exact=True).click()
        scale_of(detail, 1)
        screenshot(page, f"{name}-review-native")
        page.get_by_text("2× pixels", exact=True).click()
        scale_of(detail, 2)
        page.get_by_text("Highlight RGB changes", exact=True).click()
        expect(page.get_by_role("strong").filter(has_text="RGB changed pixels")).to_be_visible()
        overlay = read_image(page, detail.nth(1))
        cyan = (0, 231, 255)
        assert list(overlay.getdata()) == [
            cyan if before != after else after for before, after in zip(original.getdata(), faulted.getdata(), strict=True)
        ]
        page.get_by_text("Compare matched Far thermal views", exact=True).click()
        pair = page.locator(".st-key-public_thermal_comparison img")
        expect(pair).to_have_count(2)
        thermal_pair = [read_image(page, img) for img in pair.all()]
        assert all(img.size == original.size for img in thermal_pair)
        screenshot(page, f"{name}-review-comparisons")
        page.get_by_text("Highlight RGB changes", exact=True).click()
        page.get_by_text("Compare matched Far thermal views", exact=True).click()
        page.get_by_text("Fit", exact=True).click()
        page.get_by_text("Full close-up", exact=True).click()
        full = page.locator(".st-key-public_full_close img")
        scale_of(full, 0)
        page.get_by_text("1:1 pixels", exact=True).click()
        scale_of(full, 1)
        full_views = dict(zip(("original", "rgb", "thermal"), [read_image(page, img) for img in full.all()]))
        full_size = full_views["original"].size
        assert full_size[0] >= original.width and full_size[1] > original.height
        page.get_by_text("Evidence filenames and checksums", exact=True).click()
        expect(page.get_by_text("Source pixel SHA-256", exact=False)).to_be_visible()
        displayed_refs = page.get_by_test_id("stExpander").locator("code").all_text_contents()
        assert len(displayed_refs) == 6
        go("Continue to Export", "Export")
        expect(page.get_by_text("Synthetic simulation data. Physical ground truth is unverified.", exact=False)).to_be_visible()
        expect(button("DOWNLOAD IMAGES & METADATA")).to_be_visible(timeout=90_000)
        expect(page.locator('[data-stale="true"]')).to_have_count(0)
        summary = download("DOWNLOAD INSPECTION SUMMARY").decode()
        annotations = json.loads(download("DOWNLOAD ANNOTATIONS"))
        assert annotations["synthetic_only"] is True and annotations["physical_ground_truth_verified"] is False
        assert [fault["id"] for fault in annotations["faults"]] == ids
        csv_faults = list(csv.DictReader(io.StringIO(download("DOWNLOAD FAULT CSV").decode("utf-8-sig"))))
        assert [row["id"] for row in csv_faults] == ids
        assert all(row["synthetic_only"] == "True" and row["physical_ground_truth_verified"] == "False" for row in csv_faults)
        with ZipFile(io.BytesIO(download("DOWNLOAD IMAGES & METADATA"))) as bundle:
            journal = json.loads(bundle.read("scene_log.json"))
            current = journal["experiments"][journal["active"][mode]]["revisions"][-1]
            assert current["source"] == annotations["source"]
            assert current["synthetic_only"] is True and current["physical_ground_truth_verified"] is False
            assert [fault["id"] for fault in current["faults"]] == ids
            assert len([ref for ref in current["references"] if ref["stage"].startswith("CLOSE_")]) == 9
            refs = {(ref["stage"], ref["modality"]): ref for ref in current["references"]}
            for ref in refs.values():
                assert hashlib.sha256(bundle.read(ref["filename"])).hexdigest() == ref["sha256"]
            close_images = {}
            for fault in current["faults"]:
                oid = fault["id"]
                close_images[oid] = {}
                for key in ("original", "rgb", "thermal"):
                    ref = refs[(f"CLOSE_{oid}", key)]
                    left, top, right, bottom = ref["crop_bounds"]
                    x1, y1, x2, y2 = fault["module_bbox"]
                    region = max(left, floor(x1)), max(top, floor(y1)), min(right, ceil(x2)), min(bottom, ceil(y2))
                    image = Image.open(io.BytesIO(bundle.read(ref["filename"]))).convert("RGB")
                    if oid == ids[0]:
                        assert image.size == full_views[key].size
                        assert ImageChops.difference(image, full_views[key]).getbbox() is None
                    close_images[oid][key] = image.crop((region[0]-left, region[1]-top, region[2]-left, region[3]-top))
                if oid == ids[0]:
                    for key, displayed in zip(("original", "rgb", "thermal"), (original, faulted, thermal)):
                        assert ImageChops.difference(close_images[oid][key], displayed).getbbox() is None
                    for key, displayed in zip(("healthy_thermal", "thermal"), thermal_pair):
                        expected = Image.open(io.BytesIO(bundle.read(refs[("FAR", key)]["filename"]))).convert("RGB").crop(region)
                        assert ImageChops.difference(expected, displayed).getbbox() is None
            assert displayed_refs == [refs[(f"CLOSE_{ids[0]}", key)][item]
                                      for key in ("original", "rgb", "thermal") for item in ("filename", "sha256")]
        verify_report(browser, summary, current, close_images, name, width == 1440)
        go("Continue to Data Collection", "Data Collection")
        expect(page.get_by_text("Cases will appear here after you prepare them.", exact=True)).to_be_visible()
        button("PREPARE SCENARIO").click()
        expect(page.get_by_text("Scenario prepared", exact=True)).to_be_visible(timeout=120_000)
        check_step("Data Collection")
        catalog = list(csv.DictReader(io.StringIO(download("DOWNLOAD CASE CATALOG").decode("utf-8-sig"))))
        log = list(csv.DictReader(io.StringIO(download("DOWNLOAD COLLECTION LOG").decode("utf-8-sig"))))
        assert len(log) == 1 and log[0]["Source"] == current["source"]["identity"] and log[0]["Mode"] == mode
        assert log[0]["Experiment ID"] and any(row["Case ID"] == log[0]["Case ID"] for row in catalog)
        screenshot(page, f"{name}-data-collection")
        if width == 1440:
            for previous in ("Export", "Review", "Presentation"):
                go(f"Back to {previous}", previous)
            expect(component.locator("#status")).to_contain_text("0 simulated faults")
            expect(component.locator('[data-distance="CLOSE"]')).to_be_disabled()
        assert not page_errors
    finally:
        page.close()
