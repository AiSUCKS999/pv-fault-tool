"""Bounded browser acceptance: clean/annotated views and real Streamlit controls."""
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

import pytest
from browser_runtime import launch_browser

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/experiment_recovery"


def click_fault_target(page, target, expected_id):
    """Use the actual pointer and verify the visible target owns the point."""
    assert target.evaluate("""(el, id) => {
        const {x, y, width, height} = el.getBoundingClientRect();
        const hit = document.elementFromPoint(x + width / 2, y + height / 2);
        return hit?.closest('[data-fault]')?.getAttribute('data-fault') === id &&
               (el === hit || el.contains(hit));
    }""", expected_id)
    rect = target.bounding_box()
    page.mouse.click(rect["x"] + rect["width"] / 2, rect["y"] + rect["height"] / 2)


def assert_overlay_layout(scope):
    assert scope.locator("#labels").evaluate("""svg => {
        const viewport = svg.getBoundingClientRect();
        const rects = selector => [...svg.querySelectorAll(selector)].map(el => el.getBoundingClientRect());
        const labels = rects('[data-label]'), boxes = rects('[data-bbox]');
        const overlap = (a, b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
        return labels.length > 0 && labels.every((label, i) =>
            label.left >= viewport.left && label.right <= viewport.right &&
            label.top >= viewport.top && label.bottom <= viewport.bottom &&
            !boxes.some(box => overlap(label, box)) && !labels.slice(i + 1).some(other => overlap(label, other)));
    }""")


def test_scene_browser_boxes_and_same_fault_navigation():
    # Generate both real scenarios with the current viewer, even if an earlier
    # checkout already left standalone HTML under artifacts/.
    import runpy
    helpers=runpy.run_path(str(ROOT/"tests/test_scene_experiment.py"))
    ns=helpers["ns"].__wrapped__()
    helpers["test_generated_full_scene_and_recovery"](ns)
    helpers["test_real_multiple_faults_same_geometry_and_photograph"](ns)
    playwright=pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as p:
        browser=launch_browser(p)
        try:
            page=browser.new_page(viewport={"width":1920,"height":1080})
            for name in ("generated_6x6","real_05"):
                page.goto((OUT/(name+".html")).as_uri())
                page.locator("#base").evaluate("e=>e.decode()")
                original_ids=page.evaluate("payload.faults.map(f=>f.id)")
                page.locator("#fullscreen").click();page.wait_for_function("document.fullscreenElement!==null")
                page.keyboard.press("r");page.screenshot(path=str(OUT/(name+"_browser_clean_rgb.png")))
                assert page.locator("[data-fault]").count()==0
                page.keyboard.press("b");page.screenshot(path=str(OUT/(name+"_browser_boxes_rgb.png")))
                assert page.locator("[data-fault]").count()==len(original_ids)
                page.keyboard.press("t");page.screenshot(path=str(OUT/(name+"_browser_boxes_thermal.png")))
                assert page.evaluate("payload.faults.map(f=>f.id)")==original_ids
                assert_overlay_layout(page)
                first = page.locator("[data-bbox]").first
                expected = first.get_attribute("data-bbox")
                # Keep the original unforced rectangle click that caught the regression.
                page.locator("[data-fault] rect").first.click()
                assert page.evaluate("state.distance")=="CLOSE"
                selected=page.evaluate("fault().id")
                assert selected == expected and selected in original_ids
                page.screenshot(path=str(OUT/(name+"_browser_close.png")))
                page.keyboard.press("ArrowRight")
                assert page.evaluate("fault().id")!=selected
                page.keyboard.press("f")
                edges = page.locator("[data-bbox]").evaluate_all("""rects => {
                    const view = document.querySelector('#labels').getBoundingClientRect();
                    return rects.map(el => {
                        const r = el.getBoundingClientRect();
                        return [el.dataset.bbox, Math.min(r.left-view.left, r.top-view.top, view.right-r.right, view.bottom-r.bottom)];
                    }).sort((a, b) => a[1] - b[1]);
                }""")
                for attribute in ("data-bbox", "data-label"):
                    for oid, _ in edges:
                        click_fault_target(page, page.locator(f'[{attribute}="{oid}"]'), oid)
                        assert page.evaluate("state.distance") == "CLOSE"
                        assert page.evaluate("fault().id") == oid
                        page.keyboard.press("f")
                page.keyboard.press("b")
                assert page.locator("[data-fault]").count()==0
                assert page.evaluate("payload.faults.map(f=>f.id)")==original_ids
                page.evaluate("document.exitFullscreen()")
        finally:browser.close()


def test_live_local_streamlit_no_typing_and_capture_bridge():
    playwright=pytest.importorskip("playwright.sync_api")
    OUT.mkdir(parents=True,exist_ok=True)
    with socket.socket() as s:s.bind(("127.0.0.1",0));port=s.getsockname()[1]
    # Child server exists only inside this foreground, bounded test. Always reap.
    with (OUT/"browser_server.log").open("w",encoding="utf-8") as log:
        process=subprocess.Popen([sys.executable,"-m","streamlit","run","tests/legacy_ui_fixture.py","--server.headless=true","--server.address=127.0.0.1",
            f"--server.port={port}","--browser.gatherUsageStats=false"],cwd=ROOT,stdout=log,stderr=log)
        try:
            deadline=time.monotonic()+25
            while time.monotonic()<deadline:
                try:
                    urllib.request.urlopen(f"http://localhost:{port}/_stcore/health",timeout=1).close();break
                except OSError:time.sleep(.2)
            else:raise AssertionError("Bounded test server did not start")
            with playwright.sync_playwright() as p:
                browser=launch_browser(p)
                try:
                    page=browser.new_page(viewport={"width":1920,"height":1080},accept_downloads=True)
                    page.set_default_timeout(55000)
                    page.goto(f"http://localhost:{port}/?location=grass_open&custom_layout=1&row_count=6&panels_per_row=6&section=DATA%20COLLECTION")
                    page.get_by_role("button",name="GENERATE EXPERIMENT",exact=True).click()
                    # The retained internal recording controls live in a collapsed details panel.
                    page.get_by_text("Advanced Options · Recording", exact=True).click()
                    page.get_by_role("button",name="SAVE EXPERIMENT",exact=True).wait_for()
                    assert page.locator('[data-testid="stException"]').count()==0
                    page.screenshot(path=str(OUT/"generated_collection_ui.png"),full_page=True)
                    frame=next(f for f in page.frames if f.locator("#screen").count())
                    frame.locator('[data-distance="CLOSE"]').click()
                    button=page.get_by_role("button",name="CONFIRM CLOSE RECORDED",exact=True)
                    from playwright.sync_api import expect
                    expect(button).to_be_enabled(timeout=15000)
                    frame.locator("#next").click()
                    expect(button).to_be_enabled()
                    button.click()
                    page.get_by_text("Close recordings confirmed: 1/6",exact=True).wait_for()
                    page.get_by_role("button",name="CONFIRM FAR RECORDED",exact=True).click()
                    page.get_by_role("button",name="SAVE EXPERIMENT",exact=True).click()
                    page.get_by_role("button",name="NEXT EXPERIMENT",exact=True).wait_for()
                    # The journal ZIP is built after the recording widgets. Wait
                    # for that rerun to publish the current download URL.
                    expect(page.get_by_test_id("stStatusWidget")).to_be_hidden(timeout=55000)
                    expect(page.locator('[data-stale="true"]')).to_have_count(0,timeout=55000)
                    page.screenshot(path=str(OUT/"generated_collection_saved_ui.png"),full_page=True)
                    with page.expect_download() as download:
                        page.get_by_role("button",name="DOWNLOAD SESSION ZIP / BACKUP",exact=True).click()
                    download.value.save_as(OUT/"browser_scene_session.zip")
                    import zipfile
                    with zipfile.ZipFile(OUT/"browser_scene_session.zip") as z:
                        data=json.loads(z.read("scene_log.json"))
                        exp=next(iter(data["experiments"].values()))
                        assert len(exp["revisions"][0]["faults"])==6
                        event=next(e for e in exp["events"] if e.get("stage")=="CLOSE")
                        assert event["fault_id"]==exp["revisions"][0]["faults"][1]["id"]
                    assert page.locator('[data-testid="stException"]').count()==0
                finally:browser.close()
        finally:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
