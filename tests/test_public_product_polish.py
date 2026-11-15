"""Public workflow guidance and operation-state regressions."""

from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image
from streamlit.testing.v1 import AppTest
from streamlit_testing import app_state

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pv_inspection_summary import highlight_rgb_changes, modality_note, module_bounds, module_crop


def app():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


def test_deep_link_and_navigation_restore_mode_specific_step():
    page = app()
    page.query_params["base_source"] = "real_farm"
    page.query_params["section"] = "Review"
    page.run()
    assert page.title[0].value == "Review"
    assert "Load a photograph" in page.info[0].value

    next(button for button in page.button if button.label == "Go to Scene Setup").click().run()
    assert page.title[0].value == "Scene Setup"
    assert len(page.selectbox(key="public_farm_Real").options) == 14
    assert not any(button.label == "Continue to Layout" for button in page.button)
    page.radio(key="public_section_Real Farm").set_value("Layout").run()
    assert page.title[0].value == "Layout"
    assert "photograph" in page.info[0].value

    page.radio(key="public_mode").set_value("Generated PV Farm").run()
    assert page.title[0].value == "Scene Setup"
    page.radio(key="public_mode").set_value("Real PV Farm").run()
    assert page.title[0].value == "Layout"
    assert not page.exception


def test_fault_selection_error_leaves_the_loaded_scene_intact():
    page = app()
    page.query_params["section"] = "Faults"
    page.run()
    next(button for button in page.button if button.label == "Go to Scene Setup").click().run()
    next(button for button in page.button if button.label == "LOAD FARM").click().run()
    next(button for button in page.button if button.label == "Continue to Layout").click().run()
    next(button for button in page.button if button.label == "Continue to Faults").click().run()
    before = dict(page.session_state["pv_scene_journal_v1"]["active"])
    page.multiselect(key="public_fault_classes_Generated").set_value([])
    next(button for button in page.button if button.label == "GENERATE FAULTS").click().run()

    assert "Select at least one fault type" in page.error[0].value
    assert "set Faulted modules to 0" in page.error[0].value
    assert page.session_state["pv_scene_journal_v1"]["active"] == before
    assert not page.exception


def test_generated_review_requires_an_explicitly_loaded_farm():
    page = app()
    page.query_params["section"] = "Review"
    page.run()
    assert page.title[0].value == "Review"
    assert "Load a generated farm" in page.info[0].value
    assert not page.session_state["pv_scene_journal_v1"]["active"]
    assert [button.label for button in page.button] == ["Go to Scene Setup"]
    assert not page.exception


def test_operation_surfaces_allocation_failure_and_action():
    def page():
        import streamlit as st
        from pv_public_ui import run_operation

        def allocate():
            raise MemoryError()

        run_operation({"st": st}, allocate, pending="Rendering", complete="Ready",
                      failed="Render failed", next_action="Try fewer faults.")

    result = AppTest.from_function(page).run()
    assert not result.exception
    assert result.status[0].label == "Render failed"
    assert result.status[0].state == "error"
    assert "memory available" in result.error[0].value
    assert "Try fewer faults" in result.error[0].value


def test_review_module_area_uses_identical_source_pixel_windows():
    image = Image.new("RGB", (8, 16))
    image.putdata([(i, i, i) for i in range(128)])
    close = {"bounds": (10, 20, 18, 36), "original": image, "rgb": image.copy(), "thermal": image.copy()}
    fault = {"module_bbox": (9.2, 24.9, 16.2, 30.1), "rgb_classification": "Thermal only"}
    views = module_crop(close, fault)
    expected = image.crop((0, 4, 7, 11))
    assert all(view.size == expected.size and view.tobytes() == expected.tobytes() for view in views.values())
    assert module_bounds(close, fault) == (10, 24, 17, 31)
    assert close["bounds"] == (10, 20, 18, 36) and close["original"].size == (8, 16)
    assert "RGB images can look the same" in modality_note(fault)


def test_rgb_overlay_marks_only_nonzero_channel_differences():
    original = Image.new("RGB", (3, 1), (10, 20, 30))
    faulted = original.copy()
    faulted.putpixel((1, 0), (10, 19, 30))
    faulted.putpixel((2, 0), (10, 20, 31))
    overlay, count = highlight_rgb_changes(original, faulted)
    assert count == 2
    assert [overlay.getpixel((x, 0)) for x in range(3)] == [(10, 20, 30), (0, 231, 255), (0, 231, 255)]
    assert faulted.getpixel((1, 0)) == (10, 19, 30)
    unchanged, count = highlight_rgb_changes(original, original)
    assert count == 0 and unchanged.tobytes() == original.tobytes()


def test_public_capture_budget_keeps_existing_evidence_and_rolls_back_collection(monkeypatch):
    import pv_scene_ui
    from pv_scene_log import SceneJournal

    page = app().run()
    next(button for button in page.button if button.label == "LOAD FARM").click().run()
    assert not page.exception and not page.error
    journal = SceneJournal(app_state(page))
    original = journal.active("Generated")
    archive = journal.bundle()
    monkeypatch.setattr(pv_scene_ui, "PUBLIC_REFERENCE_LIMIT", sum(map(len, journal.blobs.values())))
    page.radio(key="public_section_Generated").set_value("DATA COLLECTION").run()
    next(button for button in page.button if button.label == "PREPARE SCENARIO").click().run()

    assert not page.exception
    assert "Download the session ZIP" in page.error[0].value
    after = SceneJournal(app_state(page))
    assert after.active("Generated") == original
    with ZipFile(BytesIO(archive)) as original_zip, ZipFile(BytesIO(after.bundle())) as retained_zip:
        assert retained_zip.namelist() == original_zip.namelist()
        assert all(retained_zip.read(name) == original_zip.read(name) for name in original_zip.namelist())
    assert "public_collection_results" not in page.session_state
    assert "pv_dc_before_preparation" not in page.session_state
    assert "pv_dc_active_case" not in page.session_state
    assert page.session_state["pv_scene_frames_Generated"][1]["signature"] == original["revisions"][-1]["signature"]
