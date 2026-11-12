"""Public workflow guidance and operation-state regressions."""

from pathlib import Path
import sys

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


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
    next(button for button in page.button if button.label == "Continue to Layout").click().run()
    assert page.title[0].value == "Layout"
    assert "photograph" in page.info[0].value

    page.radio(key="public_mode").set_value("Generated PV Farm").run()
    assert page.title[0].value == "Scene Setup"
    page.radio(key="public_mode").set_value("Real PV Farm").run()
    assert page.title[0].value == "Layout"
    assert not page.exception


def test_fault_selection_error_is_actionable_without_creating_a_scene():
    page = app()
    page.query_params["section"] = "Faults"
    page.run()
    page.multiselect(key="public_fault_classes_Generated").set_value([])
    next(button for button in page.button if button.label == "GENERATE FAULTS").click().run()

    assert "Select at least one fault type" in page.error[0].value
    assert "set Faulted modules to 0" in page.error[0].value
    assert not page.session_state["pv_scene_journal_v1"]["active"]
    assert not page.exception


def test_generated_review_prepares_the_default_farm():
    page = app()
    page.query_params["section"] = "Review"
    page.run()
    assert page.title[0].value == "Review"
    assert "No simulated faults" in page.info[0].value
    assert page.session_state["pv_scene_journal_v1"]["active"]["Generated"]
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
