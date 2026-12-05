# Thin Streamlit entrypoint. The app is split into editable section files.
# The sections are executed in one shared namespace to preserve the old script behavior
# while making each part small enough to edit in VS Code.
from pathlib import Path
import sys

_TOOL_DIR = Path(__file__).resolve().parent
if str(_TOOL_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOL_DIR))
_SECTION_FILES = [
    "pv_faults.py",
    "pv_patch_bank.py",
    "pv_layout.py",
    "pv_annotations.py",
    "pv_render_rgb.py",
    "pv_thermal_realism.py",
    "pv_render_thermal.py",
    "pv_real_thermal_faults.py",
    "pv_real_rgb_faults.py",
    "pv_reference_demo.py",
    "pv_real_farm.py",
    "pv_real_farm_camera.py",
    "pv_real_farm_catalog.py",
    "pv_real_thermal_input.py",
    "pv_realistic_render.py",
    "pv_ui.py",
]

for _section in _SECTION_FILES:
    _path = _TOOL_DIR / _section
    exec(compile(_path.read_text(encoding="utf-8-sig"), str(_path), "exec"), globals())

PUBLIC_UI_REVISION = "simple-public-20261206-v2"


def load_public_interface():
    # Community Cloud can rerun app.py while retaining imported UI modules.
    # Refresh only UI code once per deployment, never the simulation engines.
    import importlib
    presentation = importlib.import_module("pv_presentation")
    refreshed = getattr(presentation, "PUBLIC_UI_REVISION", None) != PUBLIC_UI_REVISION
    if refreshed:
        importlib.reload(presentation)
        import sys
        for name in ("pv_real_farm_rgb_view", "pv_scene_frames", "pv_scene_ui"):
            if name in sys.modules:
                importlib.reload(sys.modules[name])
    interface = importlib.import_module("pv_public_ui")
    if (refreshed or getattr(interface, "PUBLIC_UI_REVISION", None) != PUBLIC_UI_REVISION
            or getattr(interface, "show_presentation", None) is not presentation.show_presentation):
        importlib.reload(interface)
    return interface


def public_main():
    st.set_page_config(page_title="PV Fault Tool", layout="wide")
    ui_css()
    app_state_defaults()
    load_public_interface().render_public_app(globals())


if __name__ == "__main__":
    public_main()
