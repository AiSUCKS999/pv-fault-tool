# Thermal conversion, thermal fault rendering, and thermal color tints.
def thermal_palette(value):
    stops = [
        (0, (8, 0, 30)),
        (32, (24, 0, 72)),
        (64, (46, 0, 116)),
        (96, (97, 3, 135)),
        (120, (158, 14, 111)),
        (144, (211, 40, 65)),
        (168, (244, 88, 20)),
        (184, (251, 130, 6)),
        (208, (255, 187, 5)),
        (232, (255, 231, 17)),
        (246, (255, 246, 86)),
        (255, (255, 255, 220)),
    ]
    for idx in range(len(stops) - 1):
        left_v, left_c = stops[idx]
        right_v, right_c = stops[idx + 1]
        if value <= right_v:
            ratio = 0 if right_v == left_v else (value - left_v) / (right_v - left_v)
            return tuple(int(left_c[channel] + (right_c[channel] - left_c[channel]) * ratio) for channel in range(3))
    return stops[-1][1]


@st.cache_data(show_spinner=False)
def thermal_lut():
    return [thermal_palette(value) for value in range(256)]


def temperature_to_rgb(temp):
    palette = []
    for color in thermal_lut():
        palette.extend(color)
    pal_img = temp.convert("P")
    pal_img.putpalette(palette)
    return pal_img.convert("RGB")


def thermal_terrain_settings(location_id):
    location_id = normalize_location_id(location_id)
    settings = {
        "scenario_1": (146, 42),
        "grass_open": (146, 42),
        "agri_rows": (150, 44),
        "agri_field_new": (150, 44),
        "desert_farm": (108, 40),
        "desert_track": (108, 40),
        "farm_lake": (118, 34),
        "floating_water": (118, 34),
        "rooftop": (150, 38),
        "rooftop_warehouse": (150, 38),
    }
    return settings.get(location_id, (146, 40))


def thermal_overlay_alpha(location_id):
    location_id = normalize_location_id(location_id)
    settings = {
        "desert_farm": 0.60,
        "desert_track": 0.60,
        "scenario_1": 0.66,
        "grass_open": 0.66,
        "agri_rows": 0.62,
        "agri_field_new": 0.62,
        "farm_lake": 0.58,
        "floating_water": 0.58,
        "rooftop": 0.66,
        "rooftop_warehouse": 0.66,
    }
    return settings.get(location_id, 0.64)


def thermal_noise(shape, rng, amplitude, sigma):
    noise = rng.normal(0, amplitude, size=shape).astype(np.float32)
    return cv2.GaussianBlur(noise, (0, 0), sigma)


HOTSPOT_PRODUCTION_BANK_DIR = ROOT / "assets" / "fault_reference_bank" / "thermal_hotspot" / "production_hotspot_bank"
THERMAL_HOTSPOT_V1 = "FROZEN"
_PRODUCTION_HOTSPOT_RESIDUALS = None

SUBMODULE_FAULT_PRODUCTION_STATUS = "READY_FOR_GATED_INTEGRATION"
SUBMODULE_FAULT_ENABLED_PATH = ROOT / "assets" / "fault_reference_bank" / "submodule_fault_production_enabled.json"
SUBMODULE_FAULT_BANKS = {
    "SingleDiode": ROOT / "assets" / "fault_reference_bank" / "bypass_diode_fault" / "production_model_v3_robust",
    "SingleByPassed": ROOT / "assets" / "fault_reference_bank" / "bypassed_substring_section" / "production_model_live",
}
_PRODUCTION_SUBMODULE_SIGNALS = {}
_PRODUCTION_SUBMODULE_ENABLED = None


def _resolve_hotspot_bank_path(relative_path):
    path_text = str(relative_path or "").replace("\\", "/")
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    parts = list(path.parts)
    if parts and parts[0] == HOTSPOT_PRODUCTION_BANK_DIR.name:
        return HOTSPOT_PRODUCTION_BANK_DIR.parent / path
    return HOTSPOT_PRODUCTION_BANK_DIR / path


def production_hotspot_residuals():
    global _PRODUCTION_HOTSPOT_RESIDUALS
    if _PRODUCTION_HOTSPOT_RESIDUALS is not None:
        return _PRODUCTION_HOTSPOT_RESIDUALS

    records = []
    metadata_root = HOTSPOT_PRODUCTION_BANK_DIR / "production_approved"
    if not metadata_root.exists():
        _PRODUCTION_HOTSPOT_RESIDUALS = []
        return _PRODUCTION_HOTSPOT_RESIDUALS

    for meta_path in sorted(metadata_root.rglob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if meta.get("production_quality_status") != "PRODUCTION_APPROVED":
            continue
        residual_path = _resolve_hotspot_bank_path(meta.get("residual"))
        support_path = _resolve_hotspot_bank_path(meta.get("support_mask"))
        if not residual_path or not residual_path.exists() or not support_path or not support_path.exists():
            continue
        try:
            residual = np.asarray(Image.open(residual_path).convert("L"), dtype=np.float32) / 255.0
            support = np.asarray(Image.open(support_path).convert("L"), dtype=np.float32) / 255.0
        except Exception:
            continue
        if residual.size == 0 or support.size == 0 or float(residual.max(initial=0.0)) <= 0.01 or float(support.max(initial=0.0)) <= 0.01:
            continue
        records.append(
            {
                "reference_id": meta.get("reference_id", residual_path.stem),
                "duplicate_family_id": meta.get("duplicate_family_id"),
                "source_dataset": meta.get("source_dataset"),
                "morphology_family": meta.get("morphology_family", "SUBMODULE_REGION"),
                "compact_core_family": (float(meta.get("mask_residual_agreement", {}).get("max_component_elongation", 99)) <= 4.0 and int(meta.get("mask_residual_agreement", {}).get("support_component_count", 0)) == 1),
                "resolved_core": all(int(np.ptp(axis)) + 1 >= 4 for axis in np.nonzero((support > .10) & (residual > .04))) if np.any((support > .10) & (residual > .04)) else False,
                "residual": residual,
                "support": support,
            }
        )
    _PRODUCTION_HOTSPOT_RESIDUALS = records
    return _PRODUCTION_HOTSPOT_RESIDUALS


# Severity changes amplitude/coverage, not reference or random shape. The
# existing severity-7 morphology seed is retained across the severity sweep.
def apply_production_hotspot_residual(temp, cell, fault_type, scale, reference_id=None, trace=None):
    fault_type = canonical_fault_type(fault_type)
    if fault_type not in HOTSPOT_FAULTS:
        return False

    residuals = production_hotspot_residuals()
    if fault_type == "SingleHotSpot" and not reference_id:
        # Single hotspots use the approved compact-core family. Long line-like
        # reference anomalies remain available through explicit reference pins.
        residuals = [item for item in residuals if item.get("compact_core_family")] or residuals
        # A two-pixel-wide source core cannot preserve irregular morphology at
        # Far sampling. Prefer resolved APPROVED compact cores; explicit pins
        # retain their original reference. No residual gain or footprint change.
        residuals = [item for item in residuals if item.get("resolved_core")] or residuals
    if not residuals:
        if trace is not None:
            trace["failure_reason"] = "hotspot_production_bank_empty"
        return False
    if reference_id:
        residuals = [item for item in residuals if item.get("reference_id") == reference_id]
        if not residuals:
            if trace is not None:
                trace["failure_reason"] = f"hotspot_reference_not_found:{reference_id}"
            return False

    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, fault_type)
    x1, y1, x2, y2 = clamp_bbox_to_field(temp, (x1, y1, x2, y2))
    if x2 <= x1 or y2 <= y1:
        return False

    # A far-view cell can project to only a few source pixels. The thermal
    # sensor model downsamples that footprint again, which previously reduced
    # approved residuals to zero while still reporting that they were applied.
    # Give the anomaly a small, module-relative sensor footprint while keeping
    # its center anchored to the selected cell.
    module_box = cell.get("active_module_bbox_px") or cell.get("module_bbox_px") or {}
    mx1 = int(module_box.get("x1", x1))
    my1 = int(module_box.get("y1", y1))
    mx2 = int(module_box.get("x2", x2))
    my2 = int(module_box.get("y2", y2))
    mx1, my1, mx2, my2 = clamp_bbox_to_field(temp, (mx1, my1, mx2, my2))
    if mx2 > mx1 and my2 > my1:
        module_w, module_h = mx2 - mx1, my2 - my1
        footprint_w = min(module_w, max(x2 - x1, 12, int(round(module_w * 0.40))))
        footprint_h = min(module_h, max(y2 - y1, 10, int(round(module_h * 0.42))))
        origin_info = cell.get("fault_origin_px") if isinstance(cell, dict) else None
        center_x = float(origin_info.get("x", (x1 + x2) / 2)) if origin_info else (x1 + x2) / 2
        center_y = float(origin_info.get("y", (y1 + y2) / 2)) if origin_info else (y1 + y2) / 2
        x1 = int(clamp(round(center_x - footprint_w / 2), mx1, max(mx1, mx2 - footprint_w)))
        y1 = int(clamp(round(center_y - footprint_h / 2), my1, max(my1, my2 - footprint_h)))
        x2, y2 = x1 + footprint_w, y1 + footprint_h

    rng = np.random.default_rng(seed_for(cell.get("id", "hotspot"), fault_type, 7, "production-hotspot-v1"))
    severity = clamp(scale, 1, 10) / 10.0
    spot_count = 1 if fault_type == "SingleHotSpot" else int(rng.integers(2, 6))
    used = set()
    applied = False
    trace_residual = np.zeros_like(temp, dtype=np.float32) if trace is not None else None
    trace_support = np.zeros_like(temp, dtype=np.float32) if trace is not None else None
    trace_references = []
    trace_source_field = None
    trace_source_support = None

    for spot_idx in range(spot_count):
        candidates = [item for item in residuals if item["reference_id"] not in used] or residuals
        ref = candidates[int(rng.integers(0, len(candidates)))]
        used.add(ref["reference_id"])
        field = np.array(ref["residual"], dtype=np.float32, copy=True)
        support = np.array(ref["support"], dtype=np.float32, copy=True)
        # Bank canvases can contain several separated detections and mostly
        # empty image area. Map ONE connected reference anomaly, not the whole
        # camera frame compressed a second time into a cell-sized footprint.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            ((support > 0.10) & (field > 0.04)).astype(np.uint8), connectivity=8)
        if count > 1:
            energy = np.bincount(labels.ravel(), weights=field.ravel(), minlength=count)
            energy[0] = 0
            peaks = np.zeros(count, np.float32)
            np.maximum.at(peaks, labels.ravel(), field.ravel())
            energy[peaks < float(field.max()) * 0.90] = 0
            label = int(np.argmax(energy))
            rx, ry, rw, rh = map(int, stats[label, :4])
            # Isolate the chosen connected anomaly before cropping: an adjacent
            # reference detection must not become a second single-hotspot core.
            selected = (labels == label).astype(np.uint8)
            selected = cv2.dilate(selected, np.ones((3, 3), np.uint8))
            field *= selected
            support *= selected
            padding = max(4, int(round(max(rw, rh) * 0.40)))
            sx1,sy1 = max(0,rx-padding),max(0,ry-padding)
            sx2,sy2 = min(field.shape[1],rx+rw+padding),min(field.shape[0],ry+rh+padding)
            field = field[sy1:sy2,sx1:sx2]
            support = support[sy1:sy2,sx1:sx2]
        # Retain the reference core and disperse its own residual into the
        # surrounding laminate. This is scalar conduction, before acquisition.
        spread = cv2.GaussianBlur(field, (0, 0), max(0.8, min(field.shape) * 0.11))
        field = field + spread * 0.85
        trace_source_field = field.copy()
        trace_source_support = support.copy()
        if field.size == 0 or support.size == 0:
            continue

        bw, bh = max(2, x2 - x1), max(2, y2 - y1)
        scale_jitter = float(rng.uniform(0.82, 1.12))
        fit = min(bw / field.shape[1], bh / field.shape[0]) * min(1.0, scale_jitter)
        target_w = int(clamp(round(field.shape[1] * fit), 2, bw))
        target_h = int(clamp(round(field.shape[0] * fit), 2, bh))
        field = cv2.resize(field, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        support = cv2.resize(support, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        field = np.clip(field, 0, 1.5)
        support = np.clip(support, 0, 1)

        origin_info = cell.get("fault_origin_px") if isinstance(cell, dict) else None
        if origin_info:
            cx = float(origin_info.get("x", (x1 + x2) / 2))
            cy = float(origin_info.get("y", (y1 + y2) / 2))
        else:
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
        if fault_type == "MultiHotSpot":
            cx += bw * float(rng.uniform(-0.28, 0.28))
            cy += bh * float(rng.uniform(-0.24, 0.24))
        px1 = int(clamp(round(cx - target_w / 2), x1, max(x1, x2 - target_w)))
        py1 = int(clamp(round(cy - target_h / 2), y1, max(y1, y2 - target_h)))
        px2, py2 = px1 + target_w, py1 + target_h
        px1, py1, px2, py2 = clamp_bbox_to_field(temp, (px1, py1, px2, py2))
        if px2 <= px1 or py2 <= py1:
            continue

        local_field = field[: py2 - py1, : px2 - px1]
        local_support = support[: py2 - py1, : px2 - px1]
        if local_field.shape != temp[py1:py2, px1:px2].shape:
            continue

        strength = (34.0 + 58.0 * severity) * float(rng.uniform(0.90, 1.12))
        region = temp[py1:py2, px1:px2]
        before = region.copy()
        region += local_field * strength
        if trace is not None:
            trace_residual[py1:py2, px1:px2] += temp[py1:py2, px1:px2] - before
            trace_support[py1:py2, px1:px2] = np.maximum(trace_support[py1:py2, px1:px2], local_support)
            trace_references.append(ref.get("reference_id"))
        applied = True

    if trace is not None and applied:
        trace.update({
            "production_model": "thermal_hotspot_production_bank",
            "reference_id": trace_references[0] if len(trace_references) == 1 else trace_references,
            "reference_bank_path": str(HOTSPOT_PRODUCTION_BANK_DIR),
            "reference_quality_status": "PRODUCTION_APPROVED",
            "canonical_residual": trace_residual,
            "canonical_support": trace_support,
            "source_field": trace_source_field,
            "source_support": trace_source_support,
            "fallback_used": False,
        })
        if fault_type == "SingleHotSpot":
            # Expose the existing module-relative placement envelope. Real
            # Farm fits active reference support, rather than its padding.
            trace["placement_bbox_px"] = [int(x1), int(y1), int(x2), int(y2)]
    return applied


def production_submodule_enabled(fault_type):
    global _PRODUCTION_SUBMODULE_ENABLED
    fault_type = canonical_fault_type(fault_type)
    if fault_type not in SUBMODULE_FAULT_BANKS:
        return False
    if _PRODUCTION_SUBMODULE_ENABLED is None:
        if not SUBMODULE_FAULT_ENABLED_PATH.exists():
            _PRODUCTION_SUBMODULE_ENABLED = {}
        else:
            try:
                _PRODUCTION_SUBMODULE_ENABLED = json.loads(SUBMODULE_FAULT_ENABLED_PATH.read_text(encoding="utf-8"))
            except Exception:
                _PRODUCTION_SUBMODULE_ENABLED = {}
    return bool(_PRODUCTION_SUBMODULE_ENABLED.get("enabled", {}).get(fault_type))


def production_submodule_signals(fault_type):
    fault_type = canonical_fault_type(fault_type)
    if fault_type in _PRODUCTION_SUBMODULE_SIGNALS:
        return _PRODUCTION_SUBMODULE_SIGNALS[fault_type]
    bank_dir = SUBMODULE_FAULT_BANKS.get(fault_type)
    if not bank_dir:
        _PRODUCTION_SUBMODULE_SIGNALS[fault_type] = []
        return []
    index_path = bank_dir / "production_signal_index.json"
    if not index_path.exists():
        _PRODUCTION_SUBMODULE_SIGNALS[fault_type] = []
        return []
    try:
        rows = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        _PRODUCTION_SUBMODULE_SIGNALS[fault_type] = []
        return []
    records = []
    for row in rows:
        if row.get("production_quality_status") != "PRODUCTION_APPROVED":
            continue
        try:
            field_path = bank_dir / row["field"]
            support_path = bank_dir / row["support_mask"]
            field = np.asarray(Image.open(field_path).convert("L"), dtype=np.float32) / 255.0
            support = np.asarray(Image.open(support_path).convert("L"), dtype=np.float32) / 255.0
        except Exception:
            continue
        if field.size == 0 or support.size == 0 or float(field.max(initial=0.0)) <= 0.02 or float(support.max(initial=0.0)) <= 0.02:
            continue
        item = dict(row)
        item["field_array"] = field
        item["support_array"] = support
        records.append(item)
    _PRODUCTION_SUBMODULE_SIGNALS[fault_type] = records
    return records


def selected_production_submodule_signal(fault_type, cell, scale):
    records = production_submodule_signals(fault_type)
    if not records:
        return None
    rng = np.random.default_rng(seed_for(cell.get("id", "submodule"), fault_type, 7, "production-submodule-ref"))
    families_used = set()
    ordered = []
    for _ in range(min(len(records), 7)):
        ref = records[int(rng.integers(0, len(records)))]
        family = ref.get("duplicate_family_id") or ref.get("reference_id")
        if family in families_used and len(families_used) < len(records):
            continue
        families_used.add(family)
        ordered.append(ref)
    return ordered[0] if ordered else records[int(rng.integers(0, len(records)))]


def submodule_target_bbox(cell, fault_type, ref, rng):
    active = cell.get("active_module_bbox_px") if isinstance(cell, dict) else None
    module = cell.get("module_bbox_px") if isinstance(cell, dict) else None
    if active:
        ax1 = int(active.get("x1", cell.get("x1", 0)))
        ay1 = int(active.get("y1", cell.get("y1", 0)))
        ax2 = int(active.get("x2", cell.get("x2", 0)))
        ay2 = int(active.get("y2", cell.get("y2", 0)))
    elif module:
        ax1 = int(module.get("x1", cell.get("x1", 0)))
        ay1 = int(module.get("y1", cell.get("y1", 0)))
        ax2 = int(module.get("x2", cell.get("x2", 0)))
        ay2 = int(module.get("y2", cell.get("y2", 0)))
    else:
        ax1, ay1, ax2, ay2 = int(cell["x1"]), int(cell["y1"]), int(cell["x2"]), int(cell["y2"])
    aw, ah = max(2, ax2 - ax1), max(2, ay2 - ay1)
    cell_col = int(cell.get("module_cell_col") or 3)
    cell_row = int(cell.get("module_cell_row") or 4)
    origin = cell.get("fault_origin_px") if isinstance(cell, dict) else None
    ox = float(origin.get("x", ax1 + aw * (cell_col - 0.5) / CUSTOM_MODULE_CELL_COLS)) if origin else ax1 + aw * (cell_col - 0.5) / CUSTOM_MODULE_CELL_COLS
    oy = float(origin.get("y", ay1 + ah * (cell_row - 0.5) / CUSTOM_MODULE_CELL_ROWS)) if origin else ay1 + ah * (cell_row - 0.5) / CUSTOM_MODULE_CELL_ROWS

    ref_w = clamp(float(ref.get("width_fraction", 0.24)), 0.04, 0.82)
    ref_h = clamp(float(ref.get("height_fraction", 0.36)), 0.04, 0.92)
    if fault_type == "SingleByPassed":
        section_w = clamp(float(rng.triangular(0.22, 0.29, 0.38)), 0.22, 0.38)
        section_h = clamp(float(rng.triangular(0.74, 0.88, 0.98)), 0.74, 0.98)
        target_w = int(max(3, aw * section_w))
        target_h = int(max(3, ah * section_h))
        section_centers = np.linspace(ax1 + aw * 0.14, ax2 - aw * 0.14, 5)
        target_cx = float(section_centers[max(0, min(4, cell_col - 1))])
        target_cx += aw * float(rng.uniform(-0.025, 0.025))
        target_cy = ay1 + ah * 0.50 + ah * float(rng.uniform(-0.015, 0.015))
    else:
        target_w = int(max(3, aw * clamp(ref_w * float(rng.uniform(0.90, 1.18)), 0.16, 0.72)))
        target_h = int(max(3, ah * clamp(ref_h * float(rng.uniform(0.84, 1.14)), 0.08, 0.46)))
        if target_w < target_h * 0.75:
            target_w = int(min(aw * 0.72, max(target_w, target_h * float(rng.uniform(1.0, 1.7)))))
        target_cx = clamp(ox + aw * float(rng.uniform(-0.06, 0.06)), ax1 + target_w / 2, ax2 - target_w / 2)
        target_cy = clamp(oy + ah * float(rng.uniform(-0.05, 0.05)), ay1 + target_h / 2, ay2 - target_h / 2)

    x1 = int(clamp(round(target_cx - target_w / 2), ax1, ax2 - target_w))
    y1 = int(clamp(round(target_cy - target_h / 2), ay1, ay2 - target_h))
    return x1, y1, x1 + target_w, y1 + target_h


def apply_production_submodule_fault_signal(temp, cell, fault_type, scale, reference_id=None, trace=None):
    fault_type = canonical_fault_type(fault_type)
    if fault_type not in {"SingleDiode", "SingleByPassed"}:
        return False
    if not production_submodule_enabled(fault_type):
        if trace is not None:
            trace["failure_reason"] = f"production_model_disabled:{fault_type}"
        return False
    if reference_id:
        ref = next((item for item in production_submodule_signals(fault_type) if item.get("reference_id") == reference_id), None)
    else:
        ref = selected_production_submodule_signal(fault_type, cell, scale)
    if not ref:
        if trace is not None:
            trace["failure_reason"] = f"production_reference_not_found:{reference_id or fault_type}"
        return False

    rng = np.random.default_rng(seed_for(cell.get("id", "submodule"), fault_type, 7, ref.get("reference_id", "ref")))
    x1, y1, x2, y2 = submodule_target_bbox(cell, fault_type, ref, rng)
    x1, y1, x2, y2 = clamp_bbox_to_field(temp, (x1, y1, x2, y2))
    if x2 <= x1 or y2 <= y1:
        return False
    w, h = x2 - x1, y2 - y1

    field = cv2.resize(np.array(ref["field_array"], dtype=np.float32, copy=True), (w, h), interpolation=cv2.INTER_CUBIC)
    support = cv2.resize(np.array(ref["support_array"], dtype=np.float32, copy=True), (w, h), interpolation=cv2.INTER_CUBIC)
    field = np.clip(field, 0, 1)
    support = np.clip(support, 0, 1)
    if float(field.max(initial=0.0)) <= 0.02 or float(support.max(initial=0.0)) <= 0.02:
        return False

    severity = clamp(scale, 1, 10) / 10.0
    # Reference fields already encode the core, shoulder and thermal spread.
    # Preserve that morphology once; extra diffusion and opacity multiplication
    # formerly flattened and attenuated the anomaly before sensor acquisition.
    strength = ((40.0 + 55.0 * severity) if fault_type == "SingleDiode"
                else (22.0 + 36.0 * severity))

    region = temp[y1:y2, x1:x2]
    before = region.copy()
    region += field * strength
    if trace is not None:
        trace_residual = np.zeros_like(temp, dtype=np.float32)
        trace_support = np.zeros_like(temp, dtype=np.float32)
        trace_residual[y1:y2, x1:x2] = temp[y1:y2, x1:x2] - before
        trace_support[y1:y2, x1:x2] = support
        trace.update({
            "production_model": "bypass_diode_v3_robust" if fault_type == "SingleDiode" else "bypassed_substring_live_filtered",
            "reference_id": ref.get("reference_id"),
            "reference_bank_path": str(SUBMODULE_FAULT_BANKS[fault_type]),
            "reference_quality_status": ref.get("production_quality_status", "PRODUCTION_APPROVED"),
            "canonical_residual": trace_residual,
            "canonical_support": trace_support,
            "source_field": np.array(ref["field_array"], dtype=np.float32, copy=True),
            "source_support": np.array(ref["support_array"], dtype=np.float32, copy=True),
            "fallback_used": False,
        })
    return True


def blend_temp_patch(temp, box, patch, alpha):
    x1, y1, x2, y2 = box
    h, w = temp.shape
    x1, x2 = clamp(x1, 0, w), clamp(x2, 0, w)
    y1, y2 = clamp(y1, 0, h), clamp(y2, 0, h)
    if x2 <= x1 or y2 <= y1:
        return
    local = patch[: y2 - y1, : x2 - x1]
    temp[y1:y2, x1:x2] = temp[y1:y2, x1:x2] * (1 - alpha) + local * alpha


class FaultGeometryError(ValueError):
    pass


def clipped_effect_roi(temp, requested_bbox, effect_mask, fault_type, target_id):
    """Return aligned temp ROI and effect mask after clipping a requested bbox to the image."""
    if temp is None or effect_mask is None:
        raise FaultGeometryError(f"Fault application geometry error: empty field or mask for {fault_type} target={target_id}")
    if temp.ndim != 2:
        raise FaultGeometryError(f"Fault application geometry error: expected HxW temperature field, got {temp.shape}")

    x1, y1, x2, y2 = [int(round(float(value))) for value in requested_bbox]
    h, w = temp.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return None, None, (cx1, cy1, cx2, cy2)

    local = temp[cy1:cy2, cx1:cx2]
    mask = np.asarray(effect_mask, dtype=np.float32)
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mx1 = cx1 - x1
    my1 = cy1 - y1
    mx2 = mx1 + local.shape[1]
    my2 = my1 + local.shape[0]
    mask_local = mask[my1:my2, mx1:mx2]
    if local.shape[:2] != mask_local.shape[:2]:
        raise FaultGeometryError(
            "Fault application geometry error: "
            f"fault_type={fault_type}, target={target_id}, "
            f"requested_bbox={(x1, y1, x2, y2)}, clipped_bbox={(cx1, cy1, cx2, cy2)}, "
            f"local_shape={local.shape[:2]}, mask_shape={mask.shape[:2]}, mask_local_shape={mask_local.shape[:2]}"
        )
    return local, mask_local, (cx1, cy1, cx2, cy2)


def apply_local_thermal_effect(temp, requested_bbox, effect_mask, fault_type, target_id, updater):
    local, mask_local, clipped_bbox = clipped_effect_roi(temp, requested_bbox, effect_mask, fault_type, target_id)
    if local is None:
        return clipped_bbox
    updated = updater(local, mask_local)
    if updated is not None:
        updated = np.asarray(updated, dtype=np.float32)
        if updated.shape[:2] != local.shape[:2]:
            raise FaultGeometryError(
                "Fault application geometry error: updater returned wrong shape "
                f"fault_type={fault_type}, target={target_id}, local_shape={local.shape[:2]}, updated_shape={updated.shape[:2]}"
            )
        local[:] = updated
    return clipped_bbox


def clamp_bbox_to_field(temp, bbox):
    h, w = temp.shape[:2]
    x1, y1, x2, y2 = [int(round(float(value))) for value in bbox]
    return (
        clamp(x1, 0, w),
        clamp(y1, 0, h),
        clamp(x2, 0, w),
        clamp(y2, 0, h),
    )


def real_fault_patch_boxes(fault_type, bx1, by1, bx2, by2, rng, origin=None):
    bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
    if fault_type in HOTSPOT_FAULTS:
        count = 1 if fault_type == "SingleHotSpot" else int(rng.integers(2, 5))
        boxes = []
        for _ in range(count):
            if fault_type == "SingleHotSpot":
                sw = min(bw, max(1, int(bw * rng.uniform(0.34, 0.56))))
                sh = min(bh, max(1, int(bh * rng.uniform(0.40, 0.66))))
            else:
                sw = min(bw, max(1, int(bw * rng.uniform(0.08, 0.15))))
                sh = min(bh, max(1, int(bh * rng.uniform(0.28, 0.48))))
            if origin is not None:
                ox, oy = origin
                jitter_x = 0 if fault_type == "SingleHotSpot" else bw * rng.uniform(-0.18, 0.18)
                jitter_y = 0 if fault_type == "SingleHotSpot" else bh * rng.uniform(-0.18, 0.18)
                cx = int(clamp(round(float(ox) + jitter_x), bx1 + sw // 2, bx2 - max(1, sw // 2)))
                cy = int(clamp(round(float(oy) + jitter_y), by1 + sh // 2, by2 - max(1, sh // 2)))
            else:
                cx = int(bx1 + bw * rng.uniform(0.24, 0.76))
                cy = int(by1 + bh * rng.uniform(0.24, 0.76))
            x1 = clamp(cx - sw // 2, bx1, max(bx1, bx2 - sw))
            y1 = clamp(cy - sh // 2, by1, max(by1, by2 - sh))
            boxes.append((x1, y1, x1 + sw, y1 + sh))
        return boxes
    if fault_type in CRACKING_FAULTS:
        sw = min(bw, max(1, int(bw * rng.uniform(0.82, 1.00))))
        sh = min(bh, max(1, int(bh * rng.uniform(0.82, 1.00))))
        cx = int(bx1 + bw * rng.uniform(0.45, 0.55))
        cy = int(by1 + bh * rng.uniform(0.45, 0.55))
        x1 = clamp(cx - sw // 2, bx1, max(bx1, bx2 - sw))
        y1 = clamp(cy - sh // 2, by1, max(by1, by2 - sh))
        return [(x1, y1, x1 + sw, y1 + sh)]
    if fault_type in DIODE_FAULTS:
        count = 1 if fault_type in {"SingleDiode", "DB"} else 2
        band_h = max(3, int(bh * (0.56 if count == 1 else 0.42)))
        boxes = []
        for idx in range(count):
            cy = int(by1 + (idx + 0.5) * bh / count + rng.normal(0, bh * 0.05))
            y1 = clamp(cy - band_h // 2, by1, by2 - band_h)
            inset = int(bw * rng.uniform(0.00, 0.08))
            boxes.append((bx1 + inset, y1, bx2 - inset, y1 + band_h))
        return boxes
    if fault_type in BYPASSED_FAULTS:
        count = 1 if fault_type == "SingleByPassed" else 2
        section_w = max(3, int(bw * (0.62 if count == 1 else 0.42)))
        boxes = []
        for idx in range(count):
            cx = int(bx1 + (idx + 0.5) * bw / count + rng.normal(0, bw * 0.04))
            x1 = clamp(cx - section_w // 2, bx1, bx2 - section_w)
            y_pad = int(bh * rng.uniform(0.00, 0.08))
            boxes.append((x1, by1 + y_pad, x1 + section_w, by2 - y_pad))
        return boxes
    if fault_type in SURFACE_OBSTRUCTION_FAULTS | SOILING_FAULTS:
        inset_x = int(bw * rng.uniform(0.00, 0.08))
        inset_y = int(bh * rng.uniform(0.00, 0.10))
        return [(bx1 + inset_x, by1 + inset_y, bx2 - inset_x, by2 - inset_y)]
    if fault_type in STRING_FAULTS | LEGACY_LINE_FAULTS:
        stripe_w = max(3, int(bw * (0.55 if fault_type == "StringOpenCircuit" else 0.78)))
        cx = int(bx1 + bw * rng.uniform(0.38, 0.62))
        x1 = clamp(cx - stripe_w // 2, bx1, bx2 - stripe_w)
        return [(x1, by1, x1 + stripe_w, by2)]
    return [(bx1, by1, bx2, by2)]


def organic_fault_mask(width, height, fault_type, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if fault_type in HOTSPOT_FAULTS:
        cx = width * rng.uniform(0.44, 0.56)
        cy = height * rng.uniform(0.42, 0.58)
        rx = max(1.0, width * rng.uniform(0.18, 0.30))
        ry = max(1.0, height * rng.uniform(0.20, 0.34))
        base = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * rng.uniform(1.35, 1.85))
        rough = smooth_unit_field((height, width), seed_for(seed, "hotspot-organic"), max(0.8, min(width, height) * 0.13), octaves=3)
        mask = base * (0.72 + rough * 0.38)
    elif fault_type in DIODE_FAULTS:
        center = height * rng.uniform(0.42, 0.58)
        band = max(1.0, height * rng.uniform(0.30, 0.43))
        mask = np.exp(-((yy - center) / band) ** 2)
        mask *= 0.88 + 0.34 * smooth_unit_field((height, width), seed_for(seed, "diode-organic"), max(1.0, width * 0.16), octaves=2)
    elif fault_type in BYPASSED_FAULTS:
        mask = 0.82 + 0.30 * smooth_unit_field((height, width), seed_for(seed, "bypass-organic"), max(1.0, min(width, height) * 0.18), octaves=2)
        edge = np.minimum.reduce([xx / max(1, width - 1), 1 - xx / max(1, width - 1), yy / max(1, height - 1), 1 - yy / max(1, height - 1)])
        mask *= np.clip(edge * 6.0, 0, 1)
    elif fault_type in STRING_FAULTS | LEGACY_LINE_FAULTS:
        if fault_type == "StringReversedPolarity":
            diag = np.abs((yy / max(1, height - 1)) - (xx / max(1, width - 1)))
            anti = np.abs((yy / max(1, height - 1)) - (1 - xx / max(1, width - 1)))
            mask = np.maximum(np.exp(-(diag / 0.25) ** 2), 0.70 * np.exp(-(anti / 0.32) ** 2))
        else:
            center = width * rng.uniform(0.45, 0.55)
            band = max(1.0, width * rng.uniform(0.34, 0.48))
            mask = np.exp(-((xx - center) / band) ** 2)
        mask *= 0.86 + 0.28 * smooth_unit_field((height, width), seed_for(seed, "string-organic"), max(1.0, min(width, height) * 0.20), octaves=2)
    elif fault_type in SURFACE_OBSTRUCTION_FAULTS:
        slope = rng.uniform(-0.32, 0.32)
        intercept = height * rng.uniform(0.25, 0.45)
        boundary = intercept + slope * (xx - width * 0.5)
        soft = np.clip((yy - boundary) / max(1.0, height * 0.22), 0, 1)
        rough = smooth_unit_field((height, width), seed_for(seed, "shade-organic"), max(1.0, min(width, height) * 0.22), octaves=3)
        mask = np.clip(soft * (0.72 + 0.42 * rough), 0, 1)
    elif fault_type in SOILING_FAULTS:
        broad = smooth_unit_field((height, width), seed_for(seed, "soil-broad"), max(1.0, min(width, height) * 0.24), octaves=4)
        speckle = smooth_unit_field((height, width), seed_for(seed, "soil-speckle"), max(0.7, min(width, height) * 0.055), octaves=3)
        clumps = np.clip((broad - 0.38) / 0.38, 0, 1)
        dust = np.clip((speckle - 0.42) / 0.34, 0, 1)
        mask = np.clip(clumps * 0.78 + dust * 0.34, 0, 1)
        mask *= cell_edge_feather(width, height, strength=6.0)
    elif fault_type in CRACKING_FAULTS:
        cloudy = smooth_unit_field((height, width), seed_for(seed, "crack-cloud"), max(1.0, min(width, height) * 0.20), octaves=4)
        fine = smooth_unit_field((height, width), seed_for(seed, "crack-fine"), max(0.7, min(width, height) * 0.045), octaves=3)
        edge = np.abs(cv2.Laplacian(fine.astype(np.float32), cv2.CV_32F))
        impact = np.exp(-(((xx - width * 0.52) / max(1.0, width * 0.34)) ** 2 + ((yy - height * 0.50) / max(1.0, height * 0.40)) ** 2))
        mask = np.clip((cloudy - 0.36) / 0.42, 0, 1) * impact
        mask = np.maximum(mask, np.clip(edge * 1.8, 0, 1) * impact)
    else:
        mask = smooth_unit_field((height, width), seed_for(seed, "block-organic"), max(1.0, min(width, height) * 0.20), octaves=2)

    coarse = smooth_unit_field((height, width), seed_for(seed, "fault-coarse-breakup"), max(1.0, min(width, height) * 0.11), octaves=3)
    fine = smooth_unit_field((height, width), seed_for(seed, "fault-fine-islands"), max(0.7, min(width, height) * 0.045), octaves=2)
    breakup = np.clip((coarse - 0.16) / 0.72, 0.18, 1.0)
    islands = np.clip((fine - 0.50) / 0.28, 0, 1)
    mask = mask * (0.70 + coarse * 0.42) * breakup
    mask = np.maximum(mask, mask * islands * 1.16)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.45, min(width, height) * 0.045))
    return np.clip(mask, 0, 1)


def normalized_patch_field(patch, size, seed):
    width, height = size
    if patch is None or width <= 1 or height <= 1:
        return None, None
    rgb = patch[:, :, :3] if patch.ndim == 3 and patch.shape[2] >= 3 else patch
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    low, high = np.percentile(gray, [8, 96])
    if high - low < 4:
        return None, None
    field = np.clip((gray - low) / (high - low), 0, 1)
    field = cv2.GaussianBlur(field, (0, 0), max(0.45, min(width, height) * 0.045))
    texture = smooth_unit_field((height, width), seed, max(1.0, min(width, height) * 0.18), octaves=2)
    field = np.clip(field * 0.82 + texture * 0.18, 0, 1)
    alpha = np.clip((field - 0.18) / 0.64, 0, 1)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.45, min(width, height) * 0.055))
    if patch.ndim == 3 and patch.shape[2] == 4:
        mask = cv2.resize(patch[:, :, 3].astype(np.float32) / 255.0, (width, height), interpolation=cv2.INTER_CUBIC)
        mask = cv2.GaussianBlur(np.clip(mask, 0, 1), (0, 0), max(0.35, min(width, height) * 0.025))
        alpha = np.clip(np.maximum(alpha * 0.38, mask), 0, 1)
        field = np.clip(field * (0.46 + mask * 0.74), 0, 1)
    return field, alpha


def cell_edge_feather(width, height, strength=8.0):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    edge = np.minimum.reduce(
        [
            xx / max(1, width - 1),
            1 - xx / max(1, width - 1),
            yy / max(1, height - 1),
            1 - yy / max(1, height - 1),
        ]
    )
    return np.clip(edge * strength, 0, 1)


def suppress_gridlike_mask(mask):
    cleaned = np.clip(mask.astype(np.float32), 0, 1).copy()
    if cleaned.size == 0:
        return cleaned
    h, w = cleaned.shape
    if w >= 8:
        col_profile = cleaned.mean(axis=0)
        col_cut = max(0.32, float(np.percentile(col_profile, 90)))
        grid_cols = col_profile > col_cut
        if np.any(grid_cols):
            kernel = np.ones(3, dtype=np.uint8)
            grid_cols = np.convolve(grid_cols.astype(np.uint8), kernel, mode="same") > 0
            cleaned[:, grid_cols] *= 0.26
    if h >= 8:
        row_profile = cleaned.mean(axis=1)
        row_cut = max(0.32, float(np.percentile(row_profile, 90)))
        grid_rows = row_profile > row_cut
        if np.any(grid_rows):
            kernel = np.ones(3, dtype=np.uint8)
            grid_rows = np.convolve(grid_rows.astype(np.uint8), kernel, mode="same") > 0
            cleaned[grid_rows, :] *= 0.26
    return np.clip(cleaned, 0, 1)


def crack_patch_texture_mask(patch, size, seed):
    width, height = size
    if patch is None or width <= 1 or height <= 1:
        return None, None

    rgb = patch[:, :, :3] if patch.ndim == 3 and patch.shape[2] >= 3 else patch
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    low, high = np.percentile(gray, [3, 98])
    gray_norm = np.clip((gray - low) / max(1.0, high - low), 0, 1)

    if patch.ndim == 3 and patch.shape[2] == 4:
        alpha = cv2.resize(patch[:, :, 3].astype(np.float32) / 255.0, (width, height), interpolation=cv2.INTER_CUBIC)
        alpha = cv2.GaussianBlur(np.clip(alpha, 0, 1), (0, 0), max(0.25, min(width, height) * 0.012))
    else:
        alpha = None

    blur = cv2.GaussianBlur(gray_norm, (0, 0), max(0.9, min(width, height) * 0.085))
    contrast = np.abs(gray_norm - blur)
    edge = np.abs(cv2.Laplacian(gray_norm.astype(np.float32), cv2.CV_32F))
    bright = np.clip((gray_norm - np.percentile(gray_norm, 72)) / 0.24, 0, 1)
    dark = np.clip((np.percentile(gray_norm, 30) - gray_norm) / 0.22, 0, 1)
    candidate = np.maximum.reduce(
        [
            bright * 0.95,
            dark * 0.48,
            np.clip(contrast * 3.0, 0, 1),
            np.clip(edge * 2.3, 0, 1),
        ]
    )
    if alpha is not None and np.max(alpha) > 0.08:
        candidate = np.maximum(candidate * 0.48, alpha)

    threshold = np.percentile(candidate, 78)
    mask = np.clip((candidate - threshold) / max(0.08, 1.0 - threshold), 0, 1)
    texture = smooth_unit_field((height, width), seed, max(1.0, min(width, height) * 0.14), octaves=2)
    mask = np.clip(mask * (0.78 + texture * 0.36), 0, 1)
    mask = suppress_gridlike_mask(mask)
    mask *= cell_edge_feather(width, height, strength=9.5)
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(0.25, min(width, height) * 0.010))
    return gray_norm, np.clip(mask, 0, 1)


def apply_real_thermal_fault_patch(temp, cell, fault_type, scale):
    fault_type = canonical_fault_type(fault_type)
    if fault_type in SURFACE_OBSTRUCTION_FAULTS:
        return False
    rng = np.random.default_rng(seed_for(cell["id"], fault_type, 7, "real-patch"))
    patch = selected_fault_patch(fault_type, seed_for(cell["id"], fault_type, 7, "patch-choice"))
    if patch is None:
        return False

    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, fault_type)
    x1, y1, x2, y2 = clamp_bbox_to_field(temp, (x1, y1, x2, y2))
    if x2 <= x1 or y2 <= y1:
        return temp
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    pad_x = 0 if w < 9 else max(1, int(w * 0.06))
    pad_y = 0 if h < 9 else max(1, int(h * 0.08))
    bx1, by1, bx2, by2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y
    if bx2 <= bx1 or by2 <= by1:
        bx1, by1, bx2, by2 = x1, y1, x2, y2
    bx1, by1, bx2, by2 = clamp_bbox_to_field(temp, (bx1, by1, bx2, by2))
    if bx2 <= bx1 or by2 <= by1:
        return temp

    severity = clamp(scale, 1, 10) / 10
    origin_info = cell.get("fault_origin_px") if isinstance(cell, dict) else None
    origin = None
    if origin_info:
        origin = (
            clamp(float(origin_info.get("x", (bx1 + bx2) / 2)), bx1, bx2),
            clamp(float(origin_info.get("y", (by1 + by2) / 2)), by1, by2),
        )
    boxes = real_fault_patch_boxes(fault_type, bx1, by1, bx2, by2, rng, origin=origin)
    for idx, box in enumerate(boxes):
        px1, py1, px2, py2 = box
        pw, ph = max(2, px2 - px1), max(2, py2 - py1)
        if fault_type in CRACKING_FAULTS:
            field, alpha = crack_patch_texture_mask(patch, (pw, ph), seed_for(cell["id"], fault_type, idx, "crack-mask"))
        else:
            field, alpha = normalized_patch_field(patch, (pw, ph), seed_for(cell["id"], fault_type, idx, "patch-field"))
        if field is None:
            continue
        organic = organic_fault_mask(pw, ph, fault_type, seed_for(cell["id"], fault_type, idx, "organic-mask"))
        if fault_type in HOTSPOT_FAULTS:
            field = np.clip(field * (0.36 + organic * 0.92), 0, 1)
            alpha = np.clip(np.clip((field - 0.42) / 0.46, 0, 1) * (0.45 + organic * 0.88), 0, 1)
        elif fault_type in CRACKING_FAULTS:
            alpha = np.clip(alpha * (0.76 + organic * 0.42), 0, 1)
        else:
            field = np.clip(field * (0.58 + organic * 0.72), 0, 1)
            alpha = np.clip(alpha * (0.32 + organic * 1.05), 0, 1)

        region = temp[py1:py2, px1:px2]
        if region.shape[:2] != field.shape:
            continue

        if fault_type in HOTSPOT_FAULTS:
            yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
            cx = pw * rng.uniform(0.42, 0.58)
            cy = ph * rng.uniform(0.42, 0.58)
            rx = max(1.0, pw * rng.uniform(0.16, 0.26))
            ry = max(1.0, ph * rng.uniform(0.18, 0.30))
            core = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 2.2)
            hot_islands = np.clip(np.maximum(core, field * organic) - 0.18, 0, 1)
            patch_alpha = np.clip(alpha * 0.42 + hot_islands * 0.68, 0, 0.88)
            lift = hot_islands * (38 + 64 * severity) + core * (66 + 84 * severity)
            target = np.maximum(region + lift, 218 + hot_islands * (32 + 34 * severity) + core * (28 + 34 * severity))
            cool_base = region - (1 - patch_alpha) * (4 + 8 * severity)
            temp[py1:py2, px1:px2] = cool_base * (1 - patch_alpha) + target * patch_alpha
        elif fault_type in SURFACE_OBSTRUCTION_FAULTS:
            patch_alpha = np.clip(np.maximum(alpha, organic * 0.82) * (0.78 + 0.30 * severity), 0, 0.94)
            cool = patch_alpha * (48 + 54 * severity)
            rim = cv2.Laplacian(patch_alpha.astype(np.float32), cv2.CV_32F)
            warm_edge = np.clip(rim, 0, 1) * (82 + 86 * severity)
            yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
            hot = np.zeros((ph, pw), dtype=np.float32)
            for _ in range(2):
                cx = pw * rng.uniform(0.20, 0.58)
                cy = ph * rng.uniform(0.28, 0.72)
                rx = max(1.0, pw * rng.uniform(0.18, 0.30))
                ry = max(1.0, ph * rng.uniform(0.22, 0.38))
                hot = np.maximum(hot, np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 1.35))
            temp[py1:py2, px1:px2] = np.maximum(region - cool + warm_edge, region + hot * (92 + 118 * severity))
        elif fault_type in CRACKING_FAULTS:
            cx = pw * rng.uniform(0.44, 0.56)
            cy = ph * rng.uniform(0.42, 0.58)
            angle = rng.uniform(-0.70, 0.70)
            if ph > pw:
                angle += math.pi / 2

            path = []
            bend = 0.0
            bend_velocity = rng.normal(0, 0.030)
            length = rng.uniform(0.58, 0.76)
            wave = rng.uniform(1.45, 2.75)
            phase = rng.uniform(-math.pi, math.pi)
            for point_idx in range(11):
                t = point_idx / 10.0 - 0.5
                bend_velocity += rng.normal(0, 0.035)
                bend = np.clip(bend + bend_velocity, -0.150, 0.150)
                bend += 0.050 * math.sin((t + 0.5) * math.pi * wave + phase)
                along = t * length
                px = cx + along * pw * math.cos(angle) - bend * pw * math.sin(angle)
                py = cy + along * ph * math.sin(angle) + bend * ph * math.cos(angle)
                path.append((clamp(int(round(px)), 1, pw - 2), clamp(int(round(py)), 1, ph - 2)))

            core_mask = np.zeros((ph, pw), dtype=np.float32)
            hot_mask = np.zeros((ph, pw), dtype=np.float32)
            warm_mask = np.zeros((ph, pw), dtype=np.float32)
            points = np.array(path, dtype=np.int32)
            core_width_px = max(1, int(round(min(pw, ph) * rng.uniform(0.020, 0.030))))
            hot_width_px = max(core_width_px + 2, int(round(min(pw, ph) * rng.uniform(0.090, 0.130))))
            warm_width_px = max(hot_width_px + 3, int(round(min(pw, ph) * rng.uniform(0.220, 0.300))))
            cv2.polylines(core_mask, [points], False, 1.0, core_width_px, lineType=cv2.LINE_AA)
            cv2.polylines(hot_mask, [points], False, 1.0, hot_width_px, lineType=cv2.LINE_AA)
            cv2.polylines(warm_mask, [points], False, 1.0, warm_width_px, lineType=cv2.LINE_AA)

            core = cv2.GaussianBlur(core_mask, (0, 0), max(0.35, core_width_px * 0.45))
            hot = cv2.GaussianBlur(hot_mask, (0, 0), max(0.65, hot_width_px * 0.40))
            warm = cv2.GaussianBlur(warm_mask, (0, 0), max(0.90, warm_width_px * 0.45))
            hot_ring = np.clip(hot - core * 0.48, 0, 1)
            warm_halo = np.clip(warm - hot * 0.40, 0, 1)

            texture = np.clip(0.74 + 0.20 * field + 0.10 * organic, 0.65, 1.0)
            core = np.clip(core * (0.90 + 0.10 * texture), 0, 1)
            hot_ring = np.clip(hot_ring * texture, 0, 1)
            warm_halo = np.clip(warm_halo * (0.92 + 0.08 * texture), 0, 1)

            cool_core = 86 + field * 18 - core * (10 + 12 * severity)
            warm_target = region + warm_halo * (64 + 58 * severity) + hot_ring * (124 + 130 * severity)
            warm_target = np.maximum(warm_target, 226 + warm_halo * (42 + 42 * severity) + hot_ring * (64 + 64 * severity))

            warm_alpha = np.clip(warm_halo * 0.70 + hot_ring * 0.94, 0, 0.97)
            cracked = region * (1 - warm_alpha) + warm_target * warm_alpha
            core_alpha = np.clip(core * (0.88 + 0.10 * severity), 0, 0.96)
            temp[py1:py2, px1:px2] = cracked * (1 - core_alpha) + cool_core * core_alpha
        elif fault_type in SOILING_FAULTS:
            soil = np.clip(np.maximum(alpha * 0.92, organic * 0.70), 0, 1)
            patch_alpha = np.clip(soil * (0.84 + 0.20 * severity), 0, 0.96)
            cool_target = np.minimum(region - soil * (62 + 70 * severity), 82 + field * (16 + 12 * severity))
            rim = cv2.GaussianBlur(np.abs(cv2.Laplacian(soil.astype(np.float32), cv2.CV_32F)), (0, 0), 0.55)
            warm_edge = np.clip(rim, 0, 1) * (24 + 32 * severity)
            temp[py1:py2, px1:px2] = region * (1 - patch_alpha) + cool_target * patch_alpha + warm_edge
        elif fault_type in DIODE_FAULTS:
            band = np.clip((field - 0.10) / 0.58, 0, 1)
            patch_alpha = np.clip(np.maximum(alpha * 0.52, band * (0.78 + 0.24 * severity)), 0, 0.94)
            lift = (0.40 + band * 0.95) * (92 + 104 * severity)
            target = np.maximum(region + lift, 240 + band * (50 + 52 * severity))
            temp[py1:py2, px1:px2] = region * (1 - patch_alpha) + target * patch_alpha
        elif fault_type in BYPASSED_FAULTS | THERMAL_BLOCK_FAULTS:
            patch_alpha = np.clip(np.clip((field - 0.15) / 0.58, 0, 1) * (0.62 + 0.28 * severity), 0, 0.86)
            lift = (0.30 + field * 0.88) * (74 + 82 * severity)
            target = np.maximum(region + lift, 232 + field * (40 + 42 * severity))
            temp[py1:py2, px1:px2] = region * (1 - patch_alpha) + target * patch_alpha
        elif fault_type in STRING_FAULTS | LEGACY_LINE_FAULTS:
            patch_alpha = np.clip(np.clip((field - 0.16) / 0.62, 0, 1) * (0.58 + 0.24 * severity), 0, 0.78)
            lift = (0.26 + field * 0.82) * (66 + 76 * severity)
            cool = (1 - patch_alpha) * (5 + 8 * severity) if fault_type == "StringOpenCircuit" else 0
            target = np.maximum(region + lift, 220 + field * (20 + 30 * severity))
            temp[py1:py2, px1:px2] = (region - cool) * (1 - patch_alpha) + target * patch_alpha
        else:
            patch_alpha = np.clip(alpha * (0.45 + 0.25 * severity), 0, 0.78)
            lift = (0.25 + field * 0.75) * (24 + 44 * severity)
            temp[py1:py2, px1:px2] = region * (1 - patch_alpha) + (region + lift) * patch_alpha
    return True


def fallback_fault_tint_field(width, height, fault_type, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if fault_type in HOTSPOT_FAULTS:
        cx = width * rng.uniform(0.38, 0.62)
        cy = height * rng.uniform(0.35, 0.65)
        rx = max(1.0, width * rng.uniform(0.20, 0.34))
        ry = max(1.0, height * rng.uniform(0.24, 0.40))
        field = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) * 1.15)
    elif fault_type in DIODE_FAULTS:
        center = height * rng.uniform(0.42, 0.58)
        band = max(1.0, height * rng.uniform(0.18, 0.28))
        field = np.exp(-((yy - center) / band) ** 2)
    elif fault_type in STRING_FAULTS | LEGACY_LINE_FAULTS:
        center = width * rng.uniform(0.42, 0.58)
        band = max(1.0, width * rng.uniform(0.16, 0.24))
        field = np.exp(-((xx - center) / band) ** 2)
    else:
        field = smooth_unit_field((height, width), seed, max(1.0, min(width, height) * 0.20), octaves=2)
    field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), max(0.45, min(width, height) * 0.055))
    return np.clip(field, 0, 1)


def thermal_fault_tint_mask(shape, cell, fault_type, scale):
    fault_type = canonical_fault_type(fault_type)
    height, width = shape[:2]
    mask = np.zeros((height, width), dtype=np.float32)
    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, fault_type)
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    pad_x = 0 if w < 9 else max(1, int(w * 0.06))
    pad_y = 0 if h < 9 else max(1, int(h * 0.08))
    bx1, by1, bx2, by2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y
    if bx2 <= bx1 or by2 <= by1:
        bx1, by1, bx2, by2 = x1, y1, x2, y2

    rng = np.random.default_rng(seed_for(cell["id"], fault_type, 7, "thermal-tint"))
    patch = selected_fault_patch(fault_type, seed_for(cell["id"], fault_type, 7, "tint-patch-choice"))
    origin_info = cell.get("fault_origin_px") if isinstance(cell, dict) else None
    origin = None
    if origin_info:
        origin = (
            clamp(float(origin_info.get("x", (bx1 + bx2) / 2)), bx1, bx2),
            clamp(float(origin_info.get("y", (by1 + by2) / 2)), by1, by2),
        )
    boxes = real_fault_patch_boxes(fault_type, bx1, by1, bx2, by2, rng, origin=origin)
    for idx, box in enumerate(boxes):
        px1, py1, px2, py2 = box
        px1, px2 = clamp(px1, bx1, bx2), clamp(px2, bx1, bx2)
        py1, py2 = clamp(py1, by1, by2), clamp(py2, by1, by2)
        if px2 <= px1 or py2 <= py1:
            continue
        local_w, local_h = px2 - px1, py2 - py1
        field = None
        if patch is not None:
            field, _ = normalized_patch_field(patch, (local_w, local_h), seed_for(cell["id"], fault_type, idx, "tint-field"))
        if field is None:
            field = fallback_fault_tint_field(local_w, local_h, fault_type, seed_for(cell["id"], fault_type, idx, "fallback-tint"))
        organic = organic_fault_mask(local_w, local_h, fault_type, seed_for(cell["id"], fault_type, idx, "tint-organic-mask"))
        if fault_type in HOTSPOT_FAULTS:
            field = np.clip(field * (0.34 + organic * 0.96), 0, 1)
            alpha = np.clip((field - 0.38) / 0.42, 0, 1) * np.clip(0.22 + organic * 0.82, 0, 1)
        else:
            field = np.clip(field * (0.52 + organic * 0.78), 0, 1)
            alpha = np.clip((field - 0.08) / 0.66, 0, 1) * np.clip(0.40 + organic * 0.96, 0, 1)
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.35, min(local_w, local_h) * 0.04))
        mask[py1:py2, px1:px2] = np.maximum(mask[py1:py2, px1:px2], alpha[:local_h, :local_w])

    # Absolute clip to the selected cell/module interior.
    cell_mask = np.zeros_like(mask)
    cv2.rectangle(cell_mask, (x1, y1), (x2 - 1, y2 - 1), 1.0, -1)
    preserve = panel_segmentation_preserve_mask(shape, cell)
    return np.clip(mask * cell_mask * (1.0 - preserve * 0.68), 0, 1)


def surface_obstruction_shape(width, height, seed):
    rng = np.random.default_rng(seed)
    mask = np.zeros((height, width), dtype=np.float32)
    if width <= 2 or height <= 2:
        return mask

    top_left = (int(width * rng.uniform(-0.08, 0.18)), int(height * rng.uniform(0.04, 0.22)))
    top_right = (int(width * rng.uniform(0.54, 1.08)), int(height * rng.uniform(0.16, 0.38)))
    bottom_right = (int(width * rng.uniform(0.38, 0.98)), int(height * rng.uniform(0.58, 0.96)))
    bottom_left = (int(width * rng.uniform(-0.10, 0.22)), int(height * rng.uniform(0.42, 0.84)))
    cv2.fillPoly(mask, [np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.int32)], 0.78)

    leaf_count = int(rng.integers(2, 5))
    for _ in range(leaf_count):
        cx = int(width * rng.uniform(0.12, 0.78))
        cy = int(height * rng.uniform(0.18, 0.82))
        rx = max(1, int(width * rng.uniform(0.08, 0.18)))
        ry = max(1, int(height * rng.uniform(0.12, 0.28)))
        cv2.ellipse(mask, (cx, cy), (rx, ry), float(rng.uniform(-55, 55)), 0, 360, 0.92, -1, cv2.LINE_AA)

    texture = smooth_unit_field(
        (height, width),
        seed_for(seed, "surface-obstruction-texture"),
        max(1.0, min(width, height) * 0.16),
        octaves=3,
    )
    mask *= np.clip(0.62 + texture * 0.42, 0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.45, min(width, height) * 0.030))
    mask = np.where(mask > 0.065, mask, 0).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.30, min(width, height) * 0.010))
    return np.clip(mask, 0, 0.95)


def polygon_roi_clip(cell, polygon_key, bounds):
    """Return a local antialiased mask that keeps a fault on its real panel polygon."""
    x1, y1, x2, y2 = bounds
    local_w, local_h = max(0, x2 - x1), max(0, y2 - y1)
    if local_w <= 0 or local_h <= 0:
        return np.zeros((local_h, local_w), dtype=np.float32)
    polygon = cell.get(polygon_key) if isinstance(cell, dict) else None
    if not polygon or len(polygon) < 3:
        return np.ones((local_h, local_w), dtype=np.float32)
    points = np.asarray(
        [[round(float(px) - x1), round(float(py) - y1)] for px, py in polygon],
        dtype=np.int32,
    )
    clip = np.zeros((local_h, local_w), dtype=np.float32)
    cv2.fillPoly(clip, [points], 1.0, lineType=cv2.LINE_AA)
    return np.clip(cv2.GaussianBlur(clip, (0, 0), 0.45), 0, 1)


def apply_surface_obstruction_rgb_tint(output, cell, scale):
    height, width = output.shape[:2]
    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, "SurfaceObstruction")
    x1, x2 = clamp(x1, 0, width), clamp(x2, 0, width)
    y1, y2 = clamp(y1, 0, height), clamp(y2, 0, height)
    if x2 <= x1 or y2 <= y1:
        return output

    local_w, local_h = x2 - x1, y2 - y1
    severity = clamp(scale, 1, 10) / 10
    shadow = surface_obstruction_shape(local_w, local_h, seed_for(cell["id"], 7, "surface-obstruction-rgb"))

    edge = np.clip(cv2.Laplacian(shadow.astype(np.float32), cv2.CV_32F), 0, 1)
    hot = cv2.GaussianBlur(edge, (0, 0), max(0.35, min(local_w, local_h) * 0.012))
    hot = np.clip(hot * 0.24, 0, 0.22)

    # Keep the obstruction coherent across the close-view panel surface. Strong
    # seam preservation made the mask look like a tiny regular cell grid.
    preserve = panel_segmentation_preserve_mask(output.shape, cell)[y1:y2, x1:x2]
    panel_clip = polygon_roi_clip(cell, "active_module_polygon", (x1, y1, x2, y2))
    visible_shadow = np.clip(shadow * panel_clip * (1.0 - preserve * 0.12), 0, 1)
    visible_hot = np.clip(hot * panel_clip * (1.0 - preserve * 0.10), 0, 1)

    region = output[y1:y2, x1:x2]
    cool_color = np.array([202, 70, 18], dtype=np.float32)
    warm_color = np.array([238, 112, 24], dtype=np.float32)
    white_hot = np.array([255, 174, 58], dtype=np.float32)

    cool_alpha = (visible_shadow * (0.42 + 0.16 * severity))[..., None]
    region = region * (1 - cool_alpha) + cool_color * cool_alpha
    warm_alpha = (visible_hot * (0.12 + 0.05 * severity))[..., None]
    region = region * (1 - warm_alpha) + warm_color * warm_alpha
    core_alpha = (np.clip((visible_hot - 0.34) / 0.30, 0, 1) * (0.02 + 0.03 * severity))[..., None]
    region = region * (1 - core_alpha) + white_hot * core_alpha
    output[y1:y2, x1:x2] = region
    return output


def apply_soiling_rgb_tint(output, cell, scale):
    height, width = output.shape[:2]
    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, "SoilingDust")
    x1, x2 = clamp(x1, 0, width), clamp(x2, 0, width)
    y1, y2 = clamp(y1, 0, height), clamp(y2, 0, height)
    if x2 <= x1 or y2 <= y1:
        return output

    local_w, local_h = x2 - x1, y2 - y1
    severity = clamp(scale, 1, 10) / 10
    seed = seed_for(cell["id"], 7, "close-soiling-rgb")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:local_h, 0:local_w].astype(np.float32)
    cx = local_w * (0.50 + rng.uniform(-0.035, 0.035))
    cy = local_h * (0.58 + rng.uniform(-0.035, 0.035))
    rx = max(1.0, local_w * 0.72)
    ry = max(1.0, local_h * 0.68)
    dust = np.exp(-0.58 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)).astype(np.float32)
    fine = smooth_unit_field(
        (local_h, local_w),
        seed_for(seed, "fine"),
        max(0.8, min(local_w, local_h) * 0.055),
        octaves=2,
    )
    dust = np.clip(dust * (0.72 + fine * 0.16), 0, 1)
    dust *= np.linspace(0.62, 1.0, local_h, dtype=np.float32)[:, None]
    dust *= cell_edge_feather(local_w, local_h, strength=4.2)
    dust = cv2.GaussianBlur(dust.astype(np.float32), (0, 0), max(0.55, min(local_w, local_h) * 0.030))
    dust *= polygon_roi_clip(cell, "active_module_polygon", (x1, y1, x2, y2))

    region = output[y1:y2, x1:x2]
    cool_color = np.array([196, 66, 16], dtype=np.float32)
    dust_alpha = (dust * (0.48 + 0.22 * severity))[..., None]
    region = region * (1 - dust_alpha) + cool_color * dust_alpha

    specks = np.clip((fine - 0.72) / 0.24, 0, 1) * dust
    speck_alpha = (specks * (0.12 + 0.10 * severity))[..., None]
    region = region * (1 - speck_alpha) + np.array([132, 38, 8], dtype=np.float32) * speck_alpha
    output[y1:y2, x1:x2] = region
    return output


def apply_cell_cracking_rgb_tint(output, cell, scale):
    height, width = output.shape[:2]
    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, "CellCracking")
    x1, x2 = clamp(x1, 0, width), clamp(x2, 0, width)
    y1, y2 = clamp(y1, 0, height), clamp(y2, 0, height)
    if x2 <= x1 or y2 <= y1:
        return output

    local_w, local_h = x2 - x1, y2 - y1
    severity = clamp(scale, 1, 10) / 10

    patch = selected_fault_patch("CellCracking", seed_for(cell["id"], 7, "cell-crack-patch"))
    field = None
    real_mask = None
    if patch is not None:
        field, real_mask = crack_patch_texture_mask(patch, (local_w, local_h), seed_for(cell["id"], 7, "cell-crack-field"))
    if field is None:
        field = smooth_unit_field((local_h, local_w), seed_for(cell["id"], 7, "cell-crack-fallback"), max(1.0, min(local_w, local_h) * 0.14), octaves=3)
        real_mask = np.clip((field - np.percentile(field, 78)) / 0.24, 0, 1)
    field = cv2.GaussianBlur(field.astype(np.float32), (0, 0), max(0.45, min(local_w, local_h) * 0.035))
    if real_mask is not None:
        real_mask = cv2.GaussianBlur(np.clip(real_mask.astype(np.float32), 0, 1), (0, 0), max(0.35, min(local_w, local_h) * 0.018))

    bright_fracture = np.clip((field - 0.68) / 0.24, 0, 1)
    crack = np.clip(np.maximum(real_mask, bright_fracture * 0.42), 0, 1)
    edge_source = crack
    edge = np.abs(cv2.Laplacian(edge_source.astype(np.float32), cv2.CV_32F))
    edge = cv2.GaussianBlur(np.clip(edge * 2.2, 0, 1), (0, 0), max(0.35, min(local_w, local_h) * 0.018))
    bloom = cv2.GaussianBlur(crack.astype(np.float32), (0, 0), max(0.9, min(local_w, local_h) * 0.110))
    crack = cv2.GaussianBlur(np.clip(crack, 0, 1), (0, 0), max(0.35, min(local_w, local_h) * 0.014))
    hot = np.clip(edge * 0.32 + bloom * (0.82 + 0.18 * severity), 0, 1)

    preserve = panel_segmentation_preserve_mask(output.shape, cell)[y1:y2, x1:x2]
    cell_clip = polygon_roi_clip(cell, "source_polygon", (x1, y1, x2, y2))
    visible_crack = np.clip(crack * cell_clip * (1.0 - preserve * 0.50), 0, 1)
    visible_hot = np.clip(hot * cell_clip * (1.0 - preserve * 0.38), 0, 1)

    region = output[y1:y2, x1:x2]
    cool_color = np.array([188, 52, 14], dtype=np.float32)
    warm_color = np.array([242, 126, 44], dtype=np.float32)
    white_hot = np.array([255, 218, 118], dtype=np.float32)
    cool_alpha = (np.clip(visible_crack - visible_hot * 0.20, 0, 1) * (0.24 + 0.12 * severity))[..., None]
    region = region * (1 - cool_alpha) + cool_color * cool_alpha
    warm_alpha = (visible_hot * (0.70 + 0.18 * severity))[..., None]
    region = region * (1 - warm_alpha) + warm_color * warm_alpha
    core_alpha = (np.clip((visible_hot - 0.52) / 0.30, 0, 1) * (0.26 + 0.14 * severity))[..., None]
    region = region * (1 - core_alpha) + white_hot * core_alpha

    # Add a deterministic fracture path after palette mapping so a crack stays
    # legible in the complete four-module close view instead of becoming a blob.
    rng = np.random.default_rng(seed_for(cell["id"], 7, "close-crack-path"))
    path = []
    for index in range(9):
        t = index / 8.0
        px = int(round(local_w * (0.12 + 0.76 * t)))
        py = int(round(local_h * (0.28 + 0.44 * t + rng.normal(0, 0.055))))
        path.append((clamp(px, 0, local_w - 1), clamp(py, 0, local_h - 1)))
    fracture = np.zeros((local_h, local_w), dtype=np.float32)
    cv2.polylines(
        fracture,
        [np.asarray(path, dtype=np.int32)],
        False,
        1.0,
        max(1, int(round(min(local_w, local_h) * 0.045))),
        lineType=cv2.LINE_AA,
    )
    branch = np.asarray(
        [
            path[4],
            (clamp(int(local_w * 0.60), 0, local_w - 1), clamp(int(local_h * 0.40), 0, local_h - 1)),
            (clamp(int(local_w * 0.69), 0, local_w - 1), clamp(int(local_h * 0.27), 0, local_h - 1)),
        ],
        dtype=np.int32,
    )
    cv2.polylines(
        fracture,
        [branch],
        False,
        0.82,
        max(1, int(round(min(local_w, local_h) * 0.030))),
        lineType=cv2.LINE_AA,
    )
    fracture *= cell_clip
    fracture_core = cv2.GaussianBlur(fracture, (0, 0), max(0.30, min(local_w, local_h) * 0.012))
    fracture_halo = cv2.GaussianBlur(fracture, (0, 0), max(0.65, min(local_w, local_h) * 0.085))
    halo_alpha = (fracture_halo * (0.54 + 0.18 * severity))[..., None]
    region = region * (1 - halo_alpha) + warm_color * halo_alpha
    line_alpha = (fracture_core * (0.82 + 0.14 * severity))[..., None]
    region = region * (1 - line_alpha) + np.array([126, 28, 6], dtype=np.float32) * line_alpha
    output[y1:y2, x1:x2] = region
    return output


def apply_thermal_fault_tints(thermal_rgb, tint_items):
    if not tint_items:
        return thermal_rgb
    output = thermal_rgb.astype(np.float32)
    for cell, fault_type, scale in tint_items:
        if canonical_fault_type(fault_type) in SURFACE_OBSTRUCTION_FAULTS:
            output = apply_surface_obstruction_rgb_tint(output, cell, scale)
            continue
        if canonical_fault_type(fault_type) in CRACKING_FAULTS:
            output = apply_cell_cracking_rgb_tint(output, cell, scale)
            continue
        if canonical_fault_type(fault_type) in SOILING_FAULTS:
            output = apply_soiling_rgb_tint(output, cell, scale)
            continue
        mask = thermal_fault_tint_mask(output.shape, cell, fault_type, scale)
        if not np.any(mask > 0.01):
            continue
        severity = clamp(scale, 1, 10) / 10
        if canonical_fault_type(fault_type) in HOTSPOT_FAULTS:
            color = np.array([255, 218, 72], dtype=np.float32)
            strength = 0.88 + 0.12 * severity
        elif canonical_fault_type(fault_type) in DIODE_FAULTS:
            color = np.array([255, 205, 62], dtype=np.float32)
            strength = 0.90 + 0.14 * severity
        elif canonical_fault_type(fault_type) in BYPASSED_FAULTS:
            color = np.array([252, 166, 48], dtype=np.float32)
            strength = 0.78 + 0.16 * severity
        elif canonical_fault_type(fault_type) in STRING_FAULTS | LEGACY_LINE_FAULTS:
            color = np.array([245, 138, 44], dtype=np.float32)
            strength = 0.62 + 0.18 * severity
        elif canonical_fault_type(fault_type) in SOILING_FAULTS:
            color = np.array([52, 24, 96], dtype=np.float32)
            strength = 0.84 + 0.18 * severity
        else:
            color = np.array([248, 154, 46], dtype=np.float32)
            strength = 0.64 + 0.16 * severity
        core = np.clip((mask - 0.42) / 0.38, 0, 1)
        rim = np.clip(mask - core * 0.72, 0, 1)
        cool = np.array([74, 16, 102], dtype=np.float32)
        rim_alpha = (rim * 0.18)[..., None]
        output = output * (1 - rim_alpha) + cool * rim_alpha
        alpha = (mask * strength)[..., None]
        output = output * (1 - alpha) + color * alpha
        if canonical_fault_type(fault_type) in HOTSPOT_FAULTS:
            white_alpha = (core * (0.34 + 0.22 * severity))[..., None]
        elif canonical_fault_type(fault_type) in DIODE_FAULTS:
            white_alpha = (core * (0.28 + 0.18 * severity))[..., None]
        elif canonical_fault_type(fault_type) in SOILING_FAULTS:
            white_alpha = (core * (0.03 + 0.03 * severity))[..., None]
        else:
            white_alpha = (core * (0.10 + 0.08 * severity))[..., None]
        output = output * (1 - white_alpha) + np.array([255, 246, 158], dtype=np.float32) * white_alpha
    return np.clip(output, 0, 255).astype(np.uint8)


def apply_thermal_fault(
    temp, cell, fault_type, scale, production_reference_id=None,
    production_trace=None, require_production=False, allow_reference_patch=True,
):
    if cell is None:
        return temp
    fault_type = canonical_fault_type(fault_type)
    # Real-data faults first: transplanted from real drone IR images.
    _real_fault = globals().get("apply_real_thermal_fault")
    if _real_fault is not None and _real_fault(temp, cell, fault_type, scale, production_trace):
        return temp
    if apply_production_hotspot_residual(temp, cell, fault_type, scale, production_reference_id, production_trace):
        return temp
    if fault_type in HOTSPOT_FAULTS and require_production:
        if production_trace is not None:
            production_trace["production_fault_render_failed"] = True
            production_trace["fallback_used"] = False
        raise FaultGeometryError(f"Production hotspot rendering failed for {cell.get('id', 'unknown')}")
    if apply_production_submodule_fault_signal(temp, cell, fault_type, scale, production_reference_id, production_trace):
        return temp
    if fault_type in {"SingleDiode", "SingleByPassed"} and require_production:
        if production_trace is not None:
            production_trace["production_fault_render_failed"] = True
            production_trace["fallback_used"] = False
        raise FaultGeometryError(f"Production {fault_type} rendering failed for {cell.get('id', 'unknown')}")
    if fault_type == "StringOpenCircuit" and require_production:
        if production_trace is not None:
            production_trace.update({
                "production_fault_render_failed": True,
                "fallback_used": False,
                "failure_reason": "insufficient_production_references",
                "production_model": "open_circuit_offline_module_pattern",
                "reference_bank_path": "assets/fault_reference_bank/open_circuit_offline_module_pattern/semantic_production_approved",
                "reference_quality_status": "PARTIALLY_SUPPORTED",
                "approved_reference_count": 5,
                "required_action": "collect_and_semantically_qualify_additional_independent_real_references",
            })
        raise FaultGeometryError(
            "Production Open-Circuit / Offline Module Pattern is unavailable: "
            "only 5 semantically approved real references exist, which is insufficient for production integration."
        )
    if allow_reference_patch and apply_real_thermal_fault_patch(temp, cell, fault_type, scale):
        return temp
    x1, y1, x2, y2 = fault_render_bounds_for_cell(cell, fault_type)
    w = max(4, x2 - x1)
    h = max(4, y2 - y1)
    pad_x = 0 if w < 9 else max(1, int(w * 0.06))
    pad_y = 0 if h < 9 else max(1, int(h * 0.08))
    bx1, by1, bx2, by2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y
    if bx2 <= bx1 or by2 <= by1:
        bx1, by1, bx2, by2 = x1, y1, x2, y2
    bw, bh = bx2 - bx1, by2 - by1
    if bw <= 0 or bh <= 0:
        return temp
    severity = clamp(scale, 1, 10) / 10
    rng = np.random.default_rng(seed_for(cell["id"], fault_type, 7, "thermal-field"))

    if fault_type in HOTSPOT_FAULTS:
        origin_info = cell.get("fault_origin_px") if isinstance(cell, dict) else None
        spot_count = 1 if fault_type == "SingleHotSpot" else int(rng.integers(2, 5))
        for spot_idx in range(spot_count):
            if origin_info:
                base_x = float(origin_info.get("x", bx1 + bw * 0.5))
                base_y = float(origin_info.get("y", by1 + bh * 0.5))
                jitter_x = 0 if fault_type == "SingleHotSpot" else bw * rng.uniform(-0.16, 0.16)
                jitter_y = 0 if fault_type == "SingleHotSpot" else bh * rng.uniform(-0.16, 0.16)
                center_x = clamp(base_x + jitter_x, bx1 + bw * 0.18, bx2 - bw * 0.18)
                center_y = clamp(base_y + jitter_y, by1 + bh * 0.18, by2 - bh * 0.18)
            else:
                center_x = bx1 + bw * rng.uniform(0.28, 0.72)
                center_y = by1 + bh * rng.uniform(0.30, 0.70)
            radius_x = max(1.4, bw * rng.uniform(0.22, 0.34) * (0.75 + 0.50 * severity))
            radius_y = max(1.2, bh * rng.uniform(0.24, 0.38) * (0.75 + 0.50 * severity))
            spread = max(radius_x, radius_y) * 3.8
            hx1 = clamp(int(center_x - spread), bx1, bx2 - 1)
            hy1 = clamp(int(center_y - spread), by1, by2 - 1)
            hx2 = clamp(int(center_x + spread) + 1, hx1 + 1, bx2)
            hy2 = clamp(int(center_y + spread) + 1, hy1 + 1, by2)
            local_w, local_h = hx2 - hx1, hy2 - hy1
            yy, xx = np.mgrid[0:local_h, 0:local_w].astype(np.float32)
            dx = xx + hx1 - center_x
            dy = yy + hy1 - center_y
            angle = rng.uniform(-0.9, 0.9)
            xr = np.cos(angle) * dx + np.sin(angle) * dy
            yr = -np.sin(angle) * dx + np.cos(angle) * dy
            dist = (xr / radius_x) ** 2 + (yr / radius_y) ** 2
            halo = np.exp(-dist * 0.55)
            core = np.exp(-dist * 2.9)
            rough = smooth_unit_field((local_h, local_w), seed_for(cell["id"], 7, spot_idx, "hotspot-edge"), max(1.0, min(local_w, local_h) * 0.20), octaves=3)
            mask = np.clip(halo * (0.78 + rough * 0.35), 0, 1)
            mask *= 0.82 + 0.24 * np.sin((xx * 0.19) + (yy * 0.11) + float(rng.uniform(-2.0, 2.0)))
            mask = np.clip(mask, 0, 1)
            region = temp[hy1:hy2, hx1:hx2]
            lift = mask * (22 + 36 * severity) + core * (58 + 78 * severity)
            target = np.maximum(region + lift, 218 + mask * (30 + 38 * severity) + core * (26 + 30 * severity))
            spot_alpha = np.clip((mask - 0.035) / 0.58, 0, 1)
            temp[hy1:hy2, hx1:hx2] = region * (1.0 - spot_alpha) + target * spot_alpha

    elif fault_type == "PartialShading":
        shade_bbox = cell.get("active_module_bbox_px") if isinstance(cell, dict) else None
        if shade_bbox:
            sx1 = int(round(shade_bbox.get("x1", bx1)))
            sy1 = int(round(shade_bbox.get("y1", by1)))
            sx2 = int(round(shade_bbox.get("x2", bx2)))
            sy2 = int(round(shade_bbox.get("y2", by2)))
        else:
            sx1, sy1, sx2, sy2 = bx1, by1, bx2, by2
        sw, sh = max(1, sx2 - sx1), max(1, sy2 - sy1)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        direction = rng.uniform(-0.85, 0.85)
        along = (np.cos(direction) * (xx / max(1, sw - 1)) + np.sin(direction) * (yy / max(1, sh - 1)))
        along = (along - along.min()) / max(1e-6, float(along.max() - along.min()))
        edge = np.clip((along - rng.uniform(0.28, 0.46)) / rng.uniform(0.18, 0.30), 0, 1)
        cloud = smooth_unit_field((sh, sw), seed_for(cell["id"], 7, "partial-shade-cloud"), max(2.0, min(sw, sh) * 0.24), octaves=3)
        shade = np.clip((edge * 0.72 + cloud * 0.44 - 0.18) * (0.74 + 0.28 * severity), 0, 0.92).astype(np.float32)
        shade = cv2.GaussianBlur(shade, (0, 0), max(0.8, min(sw, sh) * 0.035))

        def apply_partial_shade(local, shade_local):
            cool_delta = shade_local * (26 + 34 * severity)
            uneven_rebound = cv2.GaussianBlur(shade_local, (0, 0), max(0.7, min(shade_local.shape) * 0.035)) * (4 + 7 * severity)
            return local - cool_delta + uneven_rebound

        apply_local_thermal_effect(
            temp,
            (sx1, sy1, sx2, sy2),
            shade,
            fault_type,
            cell.get("id", "unknown"),
            apply_partial_shade,
        )

    elif fault_type in DIODE_FAULTS:
        band_count = 1 if fault_type in {"SingleDiode", "DB"} else 2
        for band_idx in range(band_count):
            local_by1 = by1 + int((band_idx - (band_count - 1) / 2) * bh * 0.34)
            local_by2 = by2 + int((band_idx - (band_count - 1) / 2) * bh * 0.34)
            local_by1 = clamp(local_by1, y1, y2 - 2)
            local_by2 = clamp(local_by2, local_by1 + 2, y2)
            local_bh = max(3, local_by2 - local_by1)
            band_h = max(2, int(local_bh * (0.18 + 0.15 * severity)))
            cy = local_by1 + local_bh // 2
            band = np.zeros((local_bh, bw), dtype=np.float32)
            mid = cy - local_by1
            pts = np.array(
                [
                    [0, clamp(mid - band_h // 2 + int(rng.integers(-2, 3)), 0, local_bh - 1)],
                    [bw - 1, clamp(mid - band_h // 2 + int(rng.integers(-2, 3)), 0, local_bh - 1)],
                    [bw - 1, clamp(mid + band_h // 2 + int(rng.integers(-2, 3)), 0, local_bh - 1)],
                    [0, clamp(mid + band_h // 2 + int(rng.integers(-2, 3)), 0, local_bh - 1)],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(band, [pts], 1.0)
            band *= pv_environment_multiplier((local_bh, bw), seed_for(cell["id"], band_idx, "diode-band-texture"), strength=0.22)
            band = cv2.GaussianBlur(band, (0, 0), max(0.7, band_h * 0.22))
            temp[local_by1:local_by2, bx1:bx2] += band[:local_bh, :bw] * (36 + 52 * severity)

    elif fault_type in BYPASSED_FAULTS:
        section_count = 1 if fault_type == "SingleByPassed" else 2
        section_w = max(3, int(bw * rng.uniform(0.24, 0.38)))
        for section_idx in range(section_count):
            sx = bx1 + int((section_idx + 0.5) * bw / section_count - section_w / 2 + rng.normal(0, bw * 0.06))
            sx = clamp(sx, bx1, bx2 - section_w)
            local = temp[by1:by2, sx:sx + section_w]
            field = smooth_unit_field(local.shape, seed_for(cell["id"], section_idx, "bypassed-field"), max(1.0, min(local.shape) * 0.22), octaves=2)
            contrast = (field - 0.45) * (24 + 28 * severity)
            local[:, :] = np.clip(local + contrast + (10 + 24 * severity), 0, 255)

    elif fault_type in STRING_FAULTS:
        fault = np.zeros((bh, bw), dtype=np.float32)
        if fault_type == "StringOpenCircuit":
            stripe_x = int(bw * rng.uniform(0.35, 0.65))
            cv2.line(fault, (stripe_x, 0), (stripe_x + int(rng.normal(0, 2)), bh - 1), 1.0, max(1, int(bw * 0.18)))
            temp[by1:by2, bx1:bx2] -= (1 - fault[:bh, :bw]) * (6 + 12 * severity)
        else:
            cv2.line(fault, (0, int(bh * 0.30)), (bw - 1, int(bh * 0.68)), 1.0, max(1, int(min(bw, bh) * 0.18)))
            cv2.line(fault, (0, int(bh * 0.70)), (bw - 1, int(bh * 0.32)), 0.65, max(1, int(min(bw, bh) * 0.10)))
        fault = cv2.GaussianBlur(fault, (0, 0), max(0.65, min(bw, bh) * 0.12))
        temp[by1:by2, bx1:bx2] += fault[:bh, :bw] * (42 + 54 * severity)

    elif fault_type in LEGACY_LINE_FAULTS:
        fault = np.zeros((bh, bw), dtype=np.float32)
        points = []
        for idx in range(6):
            t = idx / 5
            points.append((int(bw * t), clamp(int(bh * (0.18 + 0.64 * rng.random())), 0, bh - 1)))
        cv2.polylines(fault, [np.array(points, dtype=np.int32)], False, 1.0, max(1, int(min(bw, bh) * 0.12)))
        fault = cv2.GaussianBlur(fault, (0, 0), max(0.5, min(bw, bh) * 0.06))
        temp[by1:by2, bx1:bx2] += fault[:bh, :bw] * (34 + 46 * severity)

    elif fault_type in THERMAL_BLOCK_FAULTS:
        mask = np.array(irregular_mask((bw, bh), seed_for(cell["id"], "thermal-block-mask"), blobs=5), dtype=np.float32) / 255.0
        mask = cv2.GaussianBlur(mask, (0, 0), max(0.8, min(bw, bh) * 0.08))
        temp[by1:by2, bx1:bx2] += mask[:bh, :bw] * (32 + 54 * severity)

    elif fault_type == "Bypass diode":
        band_h = max(2, int(bh * (0.22 + 0.20 * severity)))
        cy = by1 + bh // 2
        band = np.zeros((bh, bw), dtype=np.float32)
        mid = cy - by1
        pts = np.array(
            [
                [0, clamp(mid - band_h // 2 + int(rng.integers(-2, 3)), 0, bh - 1)],
                [bw - 1, clamp(mid - band_h // 2 + int(rng.integers(-2, 3)), 0, bh - 1)],
                [bw - 1, clamp(mid + band_h // 2 + int(rng.integers(-2, 3)), 0, bh - 1)],
                [0, clamp(mid + band_h // 2 + int(rng.integers(-2, 3)), 0, bh - 1)],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(band, [pts], 1.0)
        band *= pv_environment_multiplier((bh, bw), seed_for(cell["id"], "bypass-band-texture"), strength=0.18)
        band = cv2.GaussianBlur(band, (0, 0), max(0.7, band_h * 0.18))
        temp[by1:by2, bx1:bx2] += band[:bh, :bw] * (44 + 54 * severity)

    elif fault_type in SOILING_FAULTS | {"Bird droppings", "Snow cover"}:
        mask = organic_fault_mask(bw, bh, fault_type, seed_for(cell["id"], "dust-mask"))
        if fault_type == "Bird droppings":
            cool_delta = 38 + 30 * severity
            warm_rim = 18 + 18 * severity
        elif fault_type == "Snow cover":
            cool_delta = 54 + 42 * severity
            warm_rim = 6 + 8 * severity
        else:
            cool_delta = 34 + 44 * severity
            warm_rim = 14 + 18 * severity
        temp[by1:by2, bx1:bx2] -= mask[:bh, :bw] * cool_delta
        edge = cv2.Laplacian(mask, cv2.CV_32F)
        temp[by1:by2, bx1:bx2] += np.clip(edge, 0, 1)[:bh, :bw] * warm_rim

    elif fault_type in SURFACE_OBSTRUCTION_FAULTS:
        shade = surface_obstruction_shape(bw, bh, seed_for(cell["id"], 7, "surface-obstruction-temp"))
        def apply_shade(local, shade_local):
            cool_target = 104 + 18 * (1 - shade_local)
            return local * (1 - shade_local * (0.50 + 0.10 * severity)) + cool_target * (shade_local * (0.50 + 0.10 * severity))
        apply_local_thermal_effect(
            temp,
            (bx1, by1, bx2, by2),
            shade,
            fault_type,
            cell.get("id", "unknown"),
            apply_shade,
        )
        edge = np.clip(cv2.Laplacian(shade, cv2.CV_32F), 0, 1)
        apply_local_thermal_effect(
            temp,
            (bx1, by1, bx2, by2),
            edge,
            fault_type,
            cell.get("id", "unknown"),
            lambda local, edge_local: local + edge_local * (8 + 14 * severity),
        )

    elif fault_type == "Electrical / open circuit":
        fault = np.zeros((bh, bw), dtype=np.float32)
        cv2.line(fault, (bw // 2, 0), (bw // 2, bh - 1), 1.0, max(1, int(bw * 0.22)))
        cv2.line(fault, (0, bh // 2), (bw - 1, bh // 2), 0.55, max(1, int(bh * 0.16)))
        fault = cv2.GaussianBlur(fault, (0, 0), max(0.65, min(bw, bh) * 0.10))
        temp[by1:by2, bx1:bx2] += fault[:bh, :bw] * (48 + 52 * severity)
        temp[by1:by2, bx1:bx2] -= (1 - fault[:bh, :bw]) * (8 + 10 * severity)

    elif fault_type == "Degradation / resistance":
        gradient = np.linspace(0.15, 1.0, bw, dtype=np.float32)[None, :]
        waviness = rng.normal(0, 0.18, size=(bh, bw)).astype(np.float32)
        waviness = cv2.GaussianBlur(waviness, (0, 0), max(0.7, min(bw, bh) * 0.12))
        field = np.clip(gradient + waviness, 0, 1)
        temp[by1:by2, bx1:bx2] += field[:bh, :bw] * (18 + 28 * severity)

    else:
        crack = np.zeros((bh, bw), dtype=np.float32)
        points = []
        for idx in range(7):
            t = idx / 6
            px = int(bw * t)
            py = int(bh * (0.22 + 0.58 * t) + rng.integers(-max(1, bh // 5), max(2, bh // 5)))
            points.append((px, clamp(py, 0, bh - 1)))
        cv2.polylines(crack, [np.array(points, dtype=np.int32)], False, 1.0, max(1, int(min(bw, bh) * 0.10)))
        crack = cv2.GaussianBlur(crack, (0, 0), max(0.5, min(bw, bh) * 0.035))
        temp[by1:by2, bx1:bx2] -= crack[:bh, :bw] * (34 + 24 * severity)
        for px, py in points[1:-1:2]:
            r = max(1, int(min(bw, bh) * (0.10 + 0.04 * severity)))
            cv2.circle(temp[by1:by2, bx1:bx2], (px, py), r, 245 + 10 * severity, -1)

    return temp


def legacy_apply_sensor_model(temp, location_id, scene_distance="close"):
    """Make the scalar temperature field behave like a thermal camera."""
    h, w = temp.shape
    settings = thermal_scene_settings(scene_distance)
    sensor_scale = max(0.78, float(settings["sensor_scale"]))
    sensor_blur = min(0.60, float(settings["sensor_blur"]))
    detail_strength = float(settings["detail_strength"])
    rng = np.random.default_rng(seed_for(location_id, "sensor-model", scene_distance))

    pixel_scale = max(1.0, max(h, w) / 2400.0)
    source = np.asarray(temp, dtype=np.float32)
    core = cv2.GaussianBlur(source, (0, 0), max(sensor_blur, 0.72 * pixel_scale))
    halo = cv2.GaussianBlur(source, (0, 0), 1.8 * pixel_scale)
    psf_variation = thermal_coherent_field(temp.shape, seed_for(location_id, "optical-response"), (24, 32))
    out = core
    for start in range(0, h, 128):
        rows = slice(start, start + 128)
        halo_weight = np.clip(0.22 + psf_variation[rows] * 0.06, 0.10, 0.36)
        out[rows] = core[rows] * (1 - halo_weight) + halo[rows] * halo_weight
    del halo, psf_variation, halo_weight

    small = cv2.resize(
        out,
        (max(8, int(round(w * sensor_scale))), max(8, int(round(h * sensor_scale)))),
        interpolation=cv2.INTER_AREA,
    )
    del out, core
    sh, sw = small.shape
    # A detector lattice establishes correlation in source-scene coordinates;
    # its texture remains observable when a native scene is shown as a crop.
    detector_scale = min(1.0, 1500.0 / max(sh, sw))
    dh, dw = max(16, int(round(sh * detector_scale))), max(16, int(round(sw * detector_scale)))
    detector = rng.normal(0, 1.70, (dh, dw)).astype(np.float32)
    detector = cv2.GaussianBlur(detector, (0, 0), 0.55)
    detector += rng.normal(0, 0.22, (1, dw)).astype(np.float32)
    detector += rng.normal(0, 0.18, (dh, 1)).astype(np.float32)
    small += cv2.resize(detector, (sw, sh), interpolation=cv2.INTER_CUBIC)
    small += thermal_coherent_field(small.shape, seed_for(location_id, "detector-nonuniformity"), (65, 85)) * 0.55
    local_mean = cv2.GaussianBlur(small, (0, 0), 2.0)
    contrast = thermal_coherent_field(
        small.shape, seed_for(location_id, "sensor-local-response", scene_distance), (18, 24)
    ) * 0.022
    small += (small - local_mean) * np.clip(contrast, -0.05, 0.05)
    small += rng.normal(0, 0.16 * detail_strength, (1, sw)).astype(np.float32)
    small += rng.normal(0, 0.12 * detail_strength, (sh, 1)).astype(np.float32)

    del detector, local_mean, contrast
    out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    del small
    xx = np.arange(w, dtype=np.float32)[None, :]
    yy = np.arange(h, dtype=np.float32)[:, None]
    for start in range(0, h, 128):
        rows = slice(start, start + 128)
        r2 = ((xx - w / 2.0) / max(1.0, w / 2.0)) ** 2 + ((yy[rows] - h / 2.0) / max(1.0, h / 2.0)) ** 2
        out[rows] = out[rows] - r2 * (0.6 + 0.3 * detail_strength)
    np.clip(out, 0, 255, out=out)
    return out


def apply_sensor_model(temp, location_id, scene_distance="close", support_mask=None):
    """One native acquisition, shared by spatial Far/Close views.

    Do not diffuse reference faults through a second halo, shrink/enlarge the
    detector plane, and then blur it again. The reference PSF is already present
    in production residuals; a restrained optical integration preserves it.
    """
    if st.session_state.get("thermal_renderer_mode") == "Legacy Thermal (Fallback)":
        return legacy_apply_sensor_model(temp, location_id, "far")
    source = np.asarray(temp, dtype=np.float32)
    out = cv2.GaussianBlur(source, (0, 0), 0.55)
    if support_mask is not None:
        # Integrate the PV material separately at its physical perimeter. Hot
        # substrate must not replace the cooler metal/glass scalar response.
        weight = (np.asarray(support_mask) > 0).astype(np.float32)
        pv = cv2.GaussianBlur(source * weight, (0, 0), 0.55)
        coverage = cv2.GaussianBlur(weight, (0, 0), 0.55)
        for start in range(0, out.shape[0], 128):
            rows = slice(start, start + 128)
            inside = weight[rows] > 0
            out[rows][inside] = (pv[rows] / np.maximum(coverage[rows], 1e-6))[inside]
        del weight, pv, coverage
    rng = np.random.default_rng(seed_for(location_id, "native-detector"))
    # Bounded row allocations retain repeatable sensor noise in scene coordinates.
    for start in range(0, out.shape[0], 128):
        rows = slice(start, start + 128)
        out[rows] += rng.normal(0, 0.70, out[rows].shape).astype(np.float32)
    np.clip(out, 0, 255, out=out)
    return out


def thermalize(
    image,
    location_id,
    include_pv,
    fault_cell=None,
    fault_type=None,
    fault_scale=DEFAULT_FAULT_SCALE,
    fault_records=None,
    scene_distance="close",
):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    fault_records = thermal_records_for_distance(fault_records, scene_distance)
    if fault_type and not thermal_records_for_distance([{"fault_type": fault_type}], scene_distance):
        fault_type = None
    frame = np.array(rgb)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    temp = thermal_background_realism(np.empty(gray.shape, np.float32), rgb, location_id)
    scene_drift = thermal_scene_drift(temp.shape, seed_for(location_id, "healthy-thermal-scene"))

    if include_pv:
        healthy_module_support = np.zeros(temp.shape, np.uint8)
        healthy_shadow_geometry = []

        for row in panels(location_id):
            x1, y1, x2, y2 = row["x1"], row["y1"], row["x2"], row["y2"]
            row_w = max(1, x2 - x1)
            row_h = max(1, y2 - y1)
            row_gray = gray[y1:y2, x1:x2]

            if row_gray.size == 0:
                continue

            panel_min, panel_max = thermal_pv_operating_range(location_id)

            module_count = (
                custom_panels_per_row(location_id)
                if custom_layout_enabled()
                else max(
                    1,
                    len(cells_for_row(location_id, row["id"]))
                    // max(1, CUSTOM_MODULE_CELL_COLS * CUSTOM_MODULE_CELL_ROWS),
                )
            )

            panel_local = procedural_thermal_panel_row(
                (row_w, row_h),
                module_count,
                seed_for(location_id, row["id"], "old-procedural-thermal-row"),
                panel_min,
                panel_max,
            )

            grad_x = np.linspace(-4, 4, row_w, dtype=np.float32)[None, :]
            grad_y = np.linspace(2, -2, row_h, dtype=np.float32)[:, None]
            panel_local += grad_x + grad_y
            panel_local = panel_local.astype(np.float32)
            panel_local += scene_drift[y1:y2, x1:x2]

            row_mask = np.zeros((row_h, row_w), dtype=np.uint8)
            for layout in module_layouts_for_row(row, module_count):
                polygon = np.rint(module_visual_polygon(row, layout, "outer")).astype(np.int32)
                cv2.fillConvexPoly(healthy_module_support, polygon, 255)
                healthy_shadow_geometry.append(polygon)


            if custom_layout_enabled():
                for layout in module_layouts_for_row(row, module_count):
                    poly = module_visual_polygon(row, layout, "outer").copy()
                    poly[:, 0] -= x1
                    poly[:, 1] -= y1
                    cv2.fillPoly(row_mask, [np.round(poly).astype(np.int32)], 255, cv2.LINE_AA)
            else:
                cv2.rectangle(row_mask, (0, 0), (row_w - 1, row_h - 1), 255, -1)

            row_mask = cv2.GaussianBlur(row_mask, (0, 0), max(0.75, row_h * 0.045)).astype(np.float32) / 255.0
            row_mask = np.clip(row_mask * 0.98, 0, 0.98)

            temp[y1:y2, x1:x2] = temp[y1:y2, x1:x2] * (1.0 - row_mask) + panel_local * row_mask

        temp = thermal_boundary_response(
            temp, healthy_module_support, seed_for(location_id, "healthy-boundary-response"),
            location_id=location_id, source_image=rgb, geometries=healthy_shadow_geometry,
        )
        temp = thermal_refine_background_materials(temp, rgb, location_id, healthy_shadow_geometry)

        if fault_records:
            for record in fault_records:
                row = row_by_id(location_id, record["row_id"])
                cell = cell_with_fault_bbox(
                    cell_by_id(location_id, row["id"], record["target_cell_id"]),
                    record,
                )
                temp = apply_thermal_fault(
                    temp,
                    cell,
                    record["fault_type"],
                    record.get("fault_scale", fault_scale),
                )
        elif fault_cell is not None and fault_type:
            temp = apply_thermal_fault(temp, fault_cell, fault_type, fault_scale)

    temp = apply_sensor_model(temp, location_id, scene_distance)

    return thermal_display_rgb_from_scalar(temp, location_id, scene_distance)
