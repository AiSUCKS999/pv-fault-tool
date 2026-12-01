# Real-data thermal faults.
#
# Every fault is transplanted from a REAL drone infrared image instead of being
# drawn: module-level faults come from InfraredSolarModules (real IR module
# crops), substring / reversed-polarity faults from the 8-class aerial
# "anomalies-detection v14" frames (the same labels this tool uses). Each bank
# item is a temperature-rise map (degC above the healthy module), built by
# tools in artifacts/fault_physics_poc and stored in
# assets/real_thermal_fault_bank.
#
# Section file: executed in the shared app namespace after pv_render_thermal.py.
# Turn off with environment variable PV_REAL_THERMAL_FAULTS=0.
import json as _rtf_json
import os as _rtf_os

REAL_THERMAL_FAULT_BANK_DIR = ROOT / "assets" / "real_thermal_fault_bank"
REAL_THERMAL_FAULTS_ENABLED = _rtf_os.environ.get("PV_REAL_THERMAL_FAULTS", "1") != "0"
# Scalar thermal master runs 24..254 with healthy modules around 174..198.
REAL_THERMAL_CODES_PER_DEGC = 4.0

# tool fault -> (bank class, how to place it on the module)
REAL_THERMAL_FAULT_MAP = {
    "SingleHotSpot": ("Hot-Spot", "module"),
    "MultiHotSpot": ("Hot-Spot-Multi", "module"),
    "SingleDiode": ("aerial_SingleDiode", "substring1"),
    "MultiDiode": ("aerial_MultiDiode", "substring2"),
    "SingleByPassed": ("aerial_SingleByPassed", "substring1"),
    "MultiByPassed": ("aerial_MultiByPassed", "substring2"),
    "StringReversedPolarity": ("aerial_StringReversedPolarity", "module"),
    "StringOpenCircuit": ("Offline-Module", "module_lift"),
    "PartialShading": ("Shadowing", "module"),
    "SoilingDust": ("Soiling", "module"),
    "Bird droppings": ("Soiling", "module"),
    "CellCracking": ("Cracking", "module"),
    "SurfaceObstruction": ("Vegetation", "module"),
}

_REAL_THERMAL_BANK_CACHE = {}


def _real_thermal_bank(bank_class):
    if bank_class in _REAL_THERMAL_BANK_CACHE:
        return _REAL_THERMAL_BANK_CACHE[bank_class]
    items = []
    manifest_path = REAL_THERMAL_FAULT_BANK_DIR / "manifest.json"
    if manifest_path.exists():
        manifest = _rtf_json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in manifest.get("classes", {}).get(bank_class, []):
            path = REAL_THERMAL_FAULT_BANK_DIR / entry["file"]
            if path.exists():
                patch = np.load(path).astype(np.float32)
                # Deep negatives are leftover frame/background pixels from the
                # source crop, not real cool cells: floor them.
                patch = np.maximum(patch, -6.0 if bank_class == "Shadowing" else -3.0)
                items.append((patch, entry.get("source", "")))
    _REAL_THERMAL_BANK_CACHE[bank_class] = items
    return items


def apply_real_thermal_fault(temp, cell, fault_type, scale, trace=None):
    """Add a real fault's temperature rise onto the module. Returns True if applied."""
    if not REAL_THERMAL_FAULTS_ENABLED or cell is None:
        return False
    fault_type = canonical_fault_type(fault_type)
    mapping = REAL_THERMAL_FAULT_MAP.get(fault_type)
    if mapping is None:
        return False
    bank_class, placement = mapping
    bank = _real_thermal_bank(bank_class)
    if not bank:
        return False
    box = (cell.get("fault_bbox_px") or cell.get("active_module_bbox_px")
           or cell.get("module_bbox_px"))
    if box:
        x1, y1, x2, y2 = (int(round(box[k])) for k in ("x1", "y1", "x2", "y2"))
    else:
        x1, y1, x2, y2 = (int(round(v)) for v in fault_bounds_for_cell(cell))
    h_img, w_img = temp.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    w, h = x2 - x1, y2 - y1
    if w < 4 or h < 4:
        return False
    rng = np.random.default_rng(seed_for(cell.get("id", "cell"), fault_type, "real-thermal-fault"))
    delta, source = bank[int(rng.integers(len(bank)))]
    delta = np.array(delta, copy=True)
    # severity 1..10 scales the real rise around its natural height (7 = as measured)
    gain = float(np.clip(scale, 1, 10)) / 7.0
    portrait = h >= w

    if placement in ("module", "module_lift"):
        if (delta.shape[0] >= delta.shape[1]) != portrait:
            delta = np.rot90(delta)
        if rng.random() < 0.5:
            delta = delta[:, ::-1]
        patch = cv2.resize(np.ascontiguousarray(delta), (w, h), interpolation=cv2.INTER_CUBIC)
        if cell.get("fault_bbox_px") and fault_type == "SurfaceObstruction":
            # local object box inside the module: soften its edges, no hard rectangle
            ry = np.sin(np.linspace(0, np.pi, h))[:, None] ** 0.6
            rx = np.sin(np.linspace(0, np.pi, w))[None, :] ** 0.6
            patch = patch * (ry * rx).astype(np.float32)
        if placement == "module_lift":      # open circuit: whole module/string uniformly warmer
            patch = patch + 3.5
        temp[y1:y2, x1:x2] += patch * gain * REAL_THERMAL_CODES_PER_DEGC
    else:
        frac = 1 / 3 if placement == "substring1" else 2 / 3
        if portrait:      # substrings run along the long side
            delta = np.rot90(delta)
            sw, sh = max(2, int(w * frac)), h
            slot = int(rng.integers(0, 3 - int(round(frac * 3)) + 1))
            sx, sy = slot * w // 3, 0
        else:
            sw, sh = w, max(2, int(h * frac))
            slot = int(rng.integers(0, 3 - int(round(frac * 3)) + 1))
            sx, sy = 0, slot * h // 3
        patch = cv2.resize(np.ascontiguousarray(delta), (sw, sh), interpolation=cv2.INTER_CUBIC)
        temp[y1 + sy:y1 + sy + sh, x1 + sx:x1 + sx + sw] += patch * gain * REAL_THERMAL_CODES_PER_DEGC

    if trace is not None:
        support = np.zeros(temp.shape[:2], np.float32)
        support[y1:y2, x1:x2] = 1.0
        trace.update({"engine": "real_thermal_fault_bank", "bank_class": bank_class,
                      "source": source, "placement": placement,
                      "production_model": "real_thermal_fault_bank",
                      "renderer_class": "REAL_DATA", "reference_quality_status": "REAL_DATA",
                      "reference_bank_path": str(REAL_THERMAL_FAULT_BANK_DIR),
                      "canonical_support": support, "fallback_used": False,
                      "production_fault_render_failed": False})
    return True
