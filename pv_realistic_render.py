# Realistic Real-Farm renderer (thermal camera + RGB surface faults).
#
# Section file: executed in the shared app namespace after the other engines,
# so the two functions below replace the older versions everywhere:
#   real_farm_camera_acquisition  -> physically based synthetic thermal camera
#   apply_real_rgb_fault          -> RGB soiling / cracked glass / debris
#
# Model, in short:
#   * Every pixel gets an apparent temperature in degC. Ground temperature
#     comes from what the RGB photo shows (green vegetation is cool, dry grass
#     and bare soil are hot, shadows are cool), then heat-diffused.
#   * Every module is rendered in its own canonical plane (cells, substrings,
#     junction box, frame cooling) and warped onto its photographed outline.
#   * Faults are temperature rises on that same cell grid, using the
#     signatures in IEC TS 62446-3 and drone-IR datasets: one hot cell,
#     a hot substring (1/3 module), a uniformly warm module, warm crack
#     fragments, a hot cell under debris, a warm dust band, etc.
#   * The camera samples that field like a 640 x 512 radiometric drone camera:
#     optics blur, sensor noise, fixed-pattern noise, vignetting and a locked
#     (survey-style) temperature span, shown with the Ironbow palette.
# Turn off with environment variable PV_REALISTIC_RENDER=0.
import os as _rr_os

RR_ENABLED = _rr_os.environ.get("PV_REALISTIC_RENDER", "1") != "0"
RR_REVISION = "realistic-thermal-v3-photo-frames"
RR_SENSOR = (640, 512)
RR_WORKING_MAX = 2000          # far-view temperature plane, longest side (px)
RR_CLOSE_MAX = 1400            # close-view temperature plane, longest side (px)
RR_PV_BASE_C = 47.0            # healthy module under ~800 W/m2
RR_FRAME_C = 34.5              # aluminium frame (low emissivity, reflects sky)
# Fault visibility for the LED-wall test: multiplies every fault's temperature
# change, widens point faults and strengthens RGB surface faults.
# 1.0 = physical survey values. Override with env PV_FAULT_GAIN.
RR_FAULT_GAIN = float(_rr_os.environ.get("PV_FAULT_GAIN", "2.2"))
RR_SPAN_ABOVE_PV = 12.0        # display span ends this far above healthy panels

_RR_IRONBOW_POINTS = [
    (0.00, (0, 0, 12)), (0.08, (20, 4, 72)), (0.20, (78, 3, 132)), (0.34, (142, 14, 140)),
    (0.48, (196, 42, 96)), (0.60, (230, 86, 30)), (0.72, (247, 135, 6)), (0.84, (253, 190, 32)),
    (0.93, (255, 232, 120)), (1.00, (255, 255, 236)),
]


def _rr_lut():
    xs = np.array([p[0] for p in _RR_IRONBOW_POINTS], np.float32)
    cs = np.array([p[1] for p in _RR_IRONBOW_POINTS], np.float32)
    t = np.linspace(0, 1, 256, dtype=np.float32)
    return np.stack([np.interp(t, xs, cs[:, k]) for k in range(3)], 1).astype(np.uint8)


RR_IRONBOW = _rr_lut()


# ---------------------------------------------------------------- utilities
def _rr_rng(*parts):
    return np.random.default_rng(seed_for("rr", *parts) % (2 ** 32))


def _rr_noise_grid(key, shape=(48, 48)):
    """Deterministic coarse noise, sampled per view so every scale agrees."""
    return _rr_rng("grid", key).normal(0, 1, shape).astype(np.float32)


def _rr_sample_grid(grid, full_size, bounds, out_size):
    """Sample a whole-image coarse grid over `bounds` (native px) at out_size."""
    W, H = full_size
    gh, gw = grid.shape
    x1, y1, x2, y2 = bounds
    ow, oh = out_size
    xs = (np.linspace(x1, x2, ow, dtype=np.float32) / max(W, 1)) * (gw - 1)
    ys = (np.linspace(y1, y2, oh, dtype=np.float32) / max(H, 1)) * (gh - 1)
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(grid, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)


def _rr_quad_size(quad):
    q = np.float32(quad)
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return float(w), float(h)


def _rr_grid(w, h):
    """(cols along u, rows along v) cell grid; 6 cells across the short side."""
    long_side, short_side = max(w, h), max(min(w, h), 1e-3)
    n_long = int(np.clip(round(6 * long_side / short_side), 6, 12))
    return (n_long, 6) if w >= h else (6, n_long)


def _rr_substring_axis(cols, rows):
    """Substrings are pairs of cell lines running along the long side."""
    return "u" if cols <= rows else "v"   # axis across which the 3 substrings split


def _rr_module_center(module):
    return np.float32(module["active_polygon_rgb"]).mean(0)


# ------------------------------------------------------------ ground model
def _rr_ground(rgb, pv, m_px, full_size, bounds):
    """Apparent ground temperature from the photo (degC)."""
    f = rgb.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    exg = 2 * g - r - b
    veg = np.clip((exg - 0.02) / 0.12, 0, 1) * np.clip((g - 0.06) / 0.10, 0, 1)
    # shadow: much darker than the local ground level
    ground_only = np.where(pv, np.nan, lum).astype(np.float32)
    fill = np.nanmedian(ground_only) if np.isfinite(ground_only).any() else 0.4
    ground_only = np.where(np.isnan(ground_only), fill, ground_only)
    sig = max(3.0, m_px * 2.5)
    local = cv2.GaussianBlur(ground_only, (0, 0), sig)
    shadow = np.clip((0.55 - lum / np.maximum(local, 0.03)) / 0.35, 0, 1)
    shadow = np.maximum(shadow, np.clip((0.10 - lum) / 0.07, 0, 1))
    t_bare = 33.0 + 6.0 * np.clip(1.0 - lum, 0, 1)             # dry grass/sand ~34-36, dark soil ~39
    # transpiring grass/crops: lush dark green coolest, pale/dry green warmer,
    # so the thermal texture follows the real vegetation in the photo
    vigour = np.clip(exg / 0.35, 0, 1)
    t_veg = 26.0 + 12.0 * np.clip(lum, 0, 0.8) + 3.0 * (1 - vigour)
    # shaded ground is cooler, but heat lag softens and limits it
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), max(0.7, m_px * 0.04))
    t = veg * t_veg + (1 - veg) * t_bare - 9.0 * shadow
    # heat diffusion + soil moisture patches
    t = cv2.GaussianBlur(t, (0, 0), max(0.6, m_px * 0.03))
    oh, ow = t.shape
    # only a very gentle large-scale soil-moisture drift; all fine texture
    # comes from the photo itself (no random blobs)
    t += 0.35 * _rr_sample_grid(_rr_noise_grid("moisture", (6, 6)), full_size, bounds, (ow, oh))
    return t.astype(np.float32)


# ------------------------------------------------------------ module model
_RR_TEMPLATE_CACHE = {}


def _rr_template(cols, rows, ppc, seed):
    """Healthy module, canonical plane, degC relative to the module base."""
    key = (cols, rows, ppc, seed)
    if key in _RR_TEMPLATE_CACHE:
        return _RR_TEMPLATE_CACHE[key]
    W, H = cols * ppc, rows * ppc
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    short = min(W, H)
    d_edge = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)) / short
    # Frames and inter-module gaps are NOT drawn from the geometry outlines
    # (they never line up perfectly with the photo); they are taken from the
    # photo's own white frame lines in _rr_temperature. Only a soft edge
    # roll-off stays here.
    t = -0.6 * np.exp(-d_edge / 0.08)
    rng = _rr_rng("cells", seed)
    t += cv2.resize(rng.normal(0, 0.16, (rows, cols)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    # junction box on the back, near one short end, shows through the cells
    if W >= H:
        jx, jy = W * (0.11 if rng.random() < .5 else 0.89), H * 0.5
    else:
        jx, jy = W * 0.5, H * (0.11 if rng.random() < .5 else 0.89)
    t += 1.3 * np.exp(-(((xx - jx) ** 2 + (yy - jy) ** 2) / (2 * (0.07 * short) ** 2)))
    t = cv2.GaussianBlur(t, (0, 0), 0.6).astype(np.float32)
    _RR_TEMPLATE_CACHE[key] = (t, (jx / W, jy / H))
    return _RR_TEMPLATE_CACHE[key]


# -------------------------------------------------------------- fault model
def _rr_soft_rect(W, H, x1, y1, x2, y2, soft):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    ax = np.clip((xx - x1) / soft + .5, 0, 1) * np.clip((x2 - xx) / soft + .5, 0, 1)
    ay = np.clip((yy - y1) / soft + .5, 0, 1) * np.clip((y2 - yy) / soft + .5, 0, 1)
    return ax * ay


def _rr_cell_at(u, v, cols, rows):
    return int(np.clip(u * cols, 0, cols - 1)), int(np.clip(v * rows, 0, rows - 1))


def _rr_hot_cell(dt, ci, ri, ppc, peak, rng, core=True):
    H, W = dt.shape
    x1, y1 = ci * ppc, ri * ppc
    plateau = _rr_soft_rect(W, H, x1 + 1, y1 + 1, x1 + ppc - 1, y1 + ppc - 1, ppc * 0.10)
    dt += plateau * peak * rng.uniform(0.55, 0.7)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if RR_FAULT_GAIN > 1.0:
        # heat spreading into neighbouring cells keeps a point fault several
        # sensor pixels wide when filmed from the far pass
        hx, hy = x1 + ppc / 2, y1 + ppc / 2
        sig = ppc * (0.45 + 0.35 * min(RR_FAULT_GAIN - 1.0, 1.5))
        dt += peak * 0.42 * np.exp(-(((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * sig ** 2)))
    if core:
        cx, cy = x1 + ppc * rng.uniform(.3, .7), y1 + ppc * rng.uniform(.3, .7)
        dt += peak * 0.45 * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (ppc * 0.22) ** 2)))


def _rr_fault_delta(fault, cols, rows, ppc, uv, severity, seed, jbox_uv):
    """Temperature rise (K) in the canonical module plane."""
    W, H = cols * ppc, rows * ppc
    dt = np.zeros((H, W), np.float32)
    g = (0.55 + 0.065 * float(np.clip(severity, 1, 10))) * RR_FAULT_GAIN  # sev 7 -> gain
    rng = _rr_rng("fault", fault, seed)
    u, v = (float(np.clip(uv[0], 0.01, 0.99)), float(np.clip(uv[1], 0.01, 0.99)))
    ci, ri = _rr_cell_at(u, v, cols, rows)
    axis = _rr_substring_axis(cols, rows)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    def substring_band(k, span=1):
        if axis == "u":
            step = cols / 3
            a, b = int(round(k * step)) * ppc, int(round((k + span) * step)) * ppc
            return _rr_soft_rect(W, H, a, 0, b, H, ppc * 0.12)
        step = rows / 3
        a, b = int(round(k * step)) * ppc, int(round((k + span) * step)) * ppc
        return _rr_soft_rect(W, H, 0, a, W, b, ppc * 0.12)

    def cell_jitter(amount):
        return cv2.resize(rng.normal(0, amount, (rows, cols)).astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)

    jx, jy = jbox_uv[0] * W, jbox_uv[1] * H
    jbox = np.exp(-(((xx - jx) ** 2 + (yy - jy) ** 2) / (2 * (0.06 * min(W, H)) ** 2)))

    if fault == "SingleHotSpot":
        _rr_hot_cell(dt, ci, ri, ppc, 22.0 * g, rng)
    elif fault == "MultiHotSpot":
        cells = {(ci, ri)}
        while len(cells) < int(rng.integers(2, 5)):
            cells.add((int(rng.integers(cols)), int(rng.integers(rows))))
        for c, r in cells:
            _rr_hot_cell(dt, c, r, ppc, rng.uniform(12, 18) * g, rng)
    elif fault in ("SingleDiode", "SingleByPassed", "MultiDiode", "MultiByPassed"):
        span = 2 if fault.startswith("Multi") else 1
        k = int(np.clip((u if axis == "u" else v) * 3, 0, 3 - span))
        band = substring_band(k, span)
        rise = (6.0 if "Diode" in fault else 5.0) * g
        dt += band * (rise + cell_jitter(0.25 * g))
        if "Diode" in fault:                                   # the failed diode itself
            dt += jbox * 5.0 * g
    elif fault == "StringOpenCircuit":
        dt += 4.2 * g + cell_jitter(0.12 * g)
    elif fault == "StringReversedPolarity":
        dt += 5.5 * g + cell_jitter(0.3 * g) + jbox * 6.0 * g
    elif fault == "PartialShading":
        # soft shadow from one edge (pole, vegetation, neighbouring row)
        side = int(rng.integers(4))
        depth = rng.uniform(0.25, 0.45)
        warp = cv2.resize(rng.normal(0, 1, (4, 4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * 0.05
        coord = [xx / W, 1 - xx / W, yy / H, 1 - yy / H][side] + warp
        shade = np.clip((depth - coord) / 0.08, 0, 1)
        dt -= shade * 6.0 * g
        # the cell straddling the shadow edge goes into reverse bias
        edge = np.argwhere((shade > .35) & (shade < .65))
        if len(edge):
            py, px = edge[int(rng.integers(len(edge)))]
            _rr_hot_cell(dt, int(px // ppc), int(py // ppc), ppc, 14.0 * g, rng, core=False)
    elif fault in ("SoilingDust",):
        # dust settles on the lower edge, shading the bottom cell line
        mottle = cv2.resize(rng.normal(0, 1, (3, 4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        band = np.exp(-(H - 1 - yy) / (ppc * 0.8))
        dt += (1.0 + 0.25 * mottle) * 1.1 * g + band * 3.8 * g
    elif fault in ("SurfaceObstruction", "Bird droppings"):
        _rr_hot_cell(dt, ci, ri, ppc, 14.0 * g, rng, core=False)
        cx, cy = u * W, v * H
        dt += 6.0 * g * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * (ppc * 0.25) ** 2)))
    elif fault == "CellCracking":
        # warm, sharply bounded fragments of the cracked cells around the impact
        cx, cy = u * W, v * H
        _rr_hot_cell(dt, ci, ri, ppc, 9.0 * g, rng, core=False)      # impact cell runs hottest
        radius = ppc * (0.6 + 0.08 * severity)
        for r_ in range(rows):
            for c_ in range(cols):
                ccx, ccy = (c_ + .5) * ppc, (r_ + .5) * ppc
                dist = np.hypot(ccx - cx, ccy - cy)
                if dist > radius and (c_, r_) != (ci, ri):
                    continue
                theta = rng.uniform(0, np.pi)
                nx, ny = np.cos(theta), np.sin(theta)
                off = rng.uniform(-.25, .25) * ppc
                cell = _rr_soft_rect(W, H, c_ * ppc + 1, r_ * ppc + 1, (c_ + 1) * ppc - 1, (r_ + 1) * ppc - 1, ppc * .06)
                side = ((xx - ccx) * nx + (yy - ccy) * ny - off) > 0
                strength = (12.0 if (c_, r_) == (ci, ri) else rng.uniform(5, 9)) * g
                dt += cell * side * strength
    else:
        _rr_hot_cell(dt, ci, ri, ppc, 15.0 * g, rng)
    return dt


# ------------------------------------------------------------ scene context
def _rr_context(layers):
    st_ = st.session_state
    image = st_.get("real_farm_image")
    modules = layers.get("accepted_modules", [])
    key = (id(layers.get("master_scalar")), RR_REVISION)
    cached = layers.get("_rr_context")
    if cached and cached["key"] == key:
        return cached
    shorts = []
    for m in modules:
        w, h = _rr_quad_size(m["active_polygon_rgb"])
        shorts.append(min(w, h))
    ctx = {"key": key, "image": image.convert("RGB"), "modules": modules,
           "lookup": {m["module_id"]: m for m in modules},
           "mask": np.asarray(layers["pv_module_union_mask"]) > 0,
           "m_native": float(np.median(shorts)) if shorts else 40.0,
           "views": {}}
    layers["_rr_context"] = ctx
    return ctx


def _rr_frame_lines(photo_white, table, modules, S0, m_px):
    oh, ow = table.shape
    lines = np.zeros((oh, ow), np.float32)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(table.astype(np.uint8), 8)
    quads = []
    for m in modules:
        q = np.float32(m["active_polygon_rgb"])
        if q.shape == (4, 2):
            quads.append(cv2.perspectiveTransform(q.reshape(1, 4, 2), S0)[0])
    if not quads:
        return lines
    quads = np.array(quads)
    centers = quads.mean(1)
    width = max(1, int(round(m_px * 0.05)))
    for c in range(1, n):
        x, y, w, h, area = stats[c]
        if area < max(20, (m_px * 0.5) ** 2):
            continue
        comp = lab[y:y + h, x:x + w] == c
        inside = (centers[:, 0] >= x) & (centers[:, 0] < x + w) & (centers[:, 1] >= y) & (centers[:, 1] < y + h)
        inside &= comp[np.clip(centers[:, 1].astype(int) - y, 0, h - 1), np.clip(centers[:, 0].astype(int) - x, 0, w - 1)]
        qs = quads[inside]
        if not len(qs):
            continue
        sub = photo_white[y:y + h, x:x + w] * comp
        for axis in (0, 1):                      # 0: vertical lines (x positions), 1: horizontal lines
            coord = qs[:, :, axis]
            edges = np.concatenate([coord.min(1), coord.max(1)]) - (x if axis == 0 else y)
            pitch = float(np.median(coord.max(1) - coord.min(1)))
            if pitch < 3:
                continue
            prof = sub.sum(0) / np.maximum(comp.sum(0), 1) if axis == 0 else sub.sum(1) / np.maximum(comp.sum(1), 1)
            prof = cv2.GaussianBlur(prof.astype(np.float32).reshape(1, -1), (0, 0), 0.8).ravel()
            L = len(prof)
            # every clear frame line the photo shows across this table, at least
            # ~0.6 module apart (module size from the outlines)
            base = cv2.blur(prof.reshape(1, -1), (max(3, int(pitch * 1.5)) | 1, 1)).ravel()
            prom = prof - base
            # the photo's own module spacing (autocorrelation), when it is
            # clearer than the outlines' median size
            pz = np.clip(prom, 0, None) - np.clip(prom, 0, None).mean()
            ac = np.correlate(pz, pz, "full")[L - 1:]
            lo_l, hi_l = max(3, int(pitch * 0.25)), min(L - 1, int(pitch * 1.6))
            spacing = pitch
            if hi_l > lo_l + 2 and ac[0] > 0:
                lag = lo_l + int(np.argmax(ac[lo_l:hi_l]))
                if ac[lag] > 0.25 * ac[0]:
                    spacing = lag
            mind = max(2, int(round(spacing * 0.6)))
            if _rr_os.environ.get('RR_DEBUG'): print('axis',axis,'L',L,'pitch',round(pitch,1),'spacing',spacing,'maxprom',round(float(prom.max()),3), 'ac', round(float(ac[int(spacing)]/max(ac[0],1e-9)),2) if hi_l>lo_l+2 else None)
            order = np.argsort(-prom)
            taken = np.zeros(L, bool)
            picks = []
            for k in order:
                if prom[k] < max(0.025, 0.28 * float(prom.max())):
                    break
                if k < 2 or k > L - 3 or taken[max(0, k - mind):k + mind + 1].any():
                    continue
                taken[k] = True
                picks.append(k)
            expected = L / max(spacing, 1) - 1
            if expected >= 3 and len(picks) < 0.7 * expected:
                # Faint photo lines on a regular row: fit an evenly spaced comb
                # (spacing near the module size, best phase) to the profile.
                best = None
                for sp in np.linspace(pitch * 0.8, pitch * 1.25, 19):
                    for ph in np.arange(0, sp, 0.5):
                        pos_ = np.arange(ph, L, sp).astype(int)
                        pos_ = pos_[(pos_ >= 2) & (pos_ <= L - 3)]
                        if len(pos_) < 2:
                            continue
                        sc = float(prom[pos_].mean())
                        if best is None or sc > best[0]:
                            best = (sc, pos_)
                if best is not None and best[0] > 0.01:
                    picks = list(best[1])
            for pos in picks:
                if axis == 0:
                    lines[y:y + h, x + max(0, pos - width // 2): x + pos + width // 2 + 1] = 1
                else:
                    lines[y + max(0, pos - width // 2): y + pos + width // 2 + 1, x:x + w] = 1
    lines *= table
    return cv2.GaussianBlur(lines, (0, 0), 0.5)



def _rr_temperature(ctx, bounds, scale, observations):
    """Apparent temperature (degC) of native `bounds` sampled at `scale`."""
    image, mask = ctx["image"], ctx["mask"]
    W, H = image.size
    x1, y1, x2, y2 = bounds
    ow, oh = max(2, int(round((x2 - x1) * scale))), max(2, int(round((y2 - y1) * scale)))
    rgb = np.asarray(image.crop(bounds).resize((ow, oh), Image.Resampling.BOX if scale < 1 else Image.Resampling.BICUBIC))
    pv = cv2.resize(mask[y1:y2, x1:x2].astype(np.uint8), (ow, oh), interpolation=cv2.INTER_NEAREST) > 0
    m_px = ctx["m_native"] * scale
    t = _rr_ground(rgb, pv, m_px, (W, H), bounds)

    # PV table area = module mask with the small gaps between modules closed
    k = max(3, int(round(m_px * 0.35)) | 1)
    table = cv2.morphologyEx(pv.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))) > 0
    # Module frames: straight lines across each PV table. Where a frame runs
    # comes from the module outlines (which modules exist); its exact pixel
    # position is snapped to the white frame line visible in the photo, so the
    # thermal grid lines up with the RGB and never breaks or crosses.
    f = rgb.astype(np.float32) / 255.0
    mn, mx = f.min(2), f.max(2)
    photo_white = np.clip((mn - 0.45) / 0.2, 0, 1) * np.clip((0.25 - (mx - mn)) / 0.12, 0, 1)
    S0 = np.array([[scale, 0, -x1 * scale], [0, scale, -y1 * scale], [0, 0, 1]], np.float64)
    white = _rr_frame_lines(photo_white, table, ctx["modules"], S0, m_px)
    # narrow dark gaps between tables inside a row (ground seen through them)
    lum_p = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).astype(np.float32)
    kg = max(3, int(round(m_px * 0.3)) | 1)
    gaps = cv2.morphologyEx(lum_p, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (kg, kg)))
    gaps = np.clip((gaps - 0.10) / 0.10, 0, 1) * np.clip((0.30 - lum_p) / 0.12, 0, 1) * table
    nb, glab, gst, _ = cv2.connectedComponentsWithStats((gaps > 0.5).astype(np.uint8), 8)
    keep = np.zeros(nb, bool)
    for i in range(1, nb):
        gw, gh = gst[i, 2], gst[i, 3]
        keep[i] = max(gw, gh) >= m_px * 0.8 and max(gw, gh) >= 4 * max(1, min(gw, gh))
    gaps = gaps * keep[glab]
    gaps = cv2.GaussianBlur(gaps.astype(np.float32), (0, 0), 0.6)

    # module surfaces
    pv_t = np.full((oh, ow), RR_PV_BASE_C, np.float32)
    pv_t += 0.7 * _rr_sample_grid(_rr_noise_grid("rows", (12, 12)), (W, H), bounds, (ow, oh))
    pv_t -= 0.6 * np.abs(_rr_sample_grid(_rr_noise_grid("sky", (8, 8)), (W, H), bounds, (ow, oh)))  # sky reflection
    frame = np.zeros((oh, ow), np.float32)
    weight = np.zeros((oh, ow), np.float32)
    by_module = {}
    for o in observations:
        by_module.setdefault(o.get("module_id"), []).append(o)
    ppc = int(np.clip(round(m_px / 6 * 1.5), 6, 40))
    S = np.array([[scale, 0, -x1 * scale], [0, scale, -y1 * scale], [0, 0, 1]], np.float64)
    footprints = {}
    for m in ctx["modules"]:
        q = np.float32(m["active_polygon_rgb"])
        if q.shape != (4, 2):
            continue
        lo, hi = q.min(0), q.max(0)
        if hi[0] < x1 or hi[1] < y1 or lo[0] > x2 or lo[1] > y2:
            continue
        mw, mh = _rr_quad_size(q)
        cols, rows = _rr_grid(mw, mh)
        tmpl, jbox_uv = _rr_template(cols, rows, ppc, seed_for(m["module_id"]) % 997)
        th, tw = tmpl.shape
        offset = float(_rr_rng("module", m["module_id"]).normal(0, 0.35))
        field = tmpl + offset
        for o in by_module.get(m["module_id"], []):
            fault = canonical_fault_type(o.get("diagnostic_fault_type") or o.get("observation_type") or "SingleHotSpot")
            delta = _rr_fault_delta(fault, cols, rows, ppc, o.get("local_uv", (.5, .5)),
                                    int(o.get("severity", 7)), f"{o.get('observation_id')}:{o.get('seed')}", jbox_uv)
            field = field + delta
            footprints[o.get("observation_id")] = (m, delta)
        src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        Hm = S @ cv2.getPerspectiveTransform(src, q).astype(np.float64)
        dst = cv2.perspectiveTransform(src.reshape(1, 4, 2), Hm)[0]
        rx1, ry1 = np.maximum(0, np.floor(dst.min(0)).astype(int) - 2)
        rx2, ry2 = np.minimum([ow, oh], np.ceil(dst.max(0)).astype(int) + 3)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        T_roi = np.array([[1, 0, -rx1], [0, 1, -ry1], [0, 0, 1]], np.float64) @ Hm
        size = (int(rx2 - rx1), int(ry2 - ry1))
        warped = cv2.warpPerspective(field, T_roi, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        support = cv2.warpPerspective(np.ones((th, tw), np.float32), T_roi, size, flags=cv2.INTER_LINEAR)
        frame[ry1:ry2, rx1:rx2] += warped * support
        weight[ry1:ry2, rx1:rx2] += support
    covered = weight > 1e-3
    module_rel = np.where(covered, frame / np.maximum(weight, 1e-3), 0.0)
    pv_field = pv_t + module_rel
    soft = cv2.GaussianBlur(table.astype(np.float32), (0, 0), max(0.4, m_px * 0.012))
    soft = np.where(table, np.maximum(soft, 0.85), soft * 0.6)
    t = soft * pv_field + (1 - soft) * t
    # aluminium frames reflect the cold sky -> cool lines, following the photo
    t = t * (1 - white * 0.75) + (RR_FRAME_C - 2.0) * (white * 0.75)
    t = t * (1 - gaps) + 31.0 * gaps                            # shaded ground under the gap
    return t.astype(np.float32), footprints


def _rr_camera(temp, healthy, out_size, distance, seed):
    """Sample a temperature plane like a 640x512 drone camera; return RGB."""
    oh, ow = temp.shape
    f = min(1.0, RR_SENSOR[0] / max(ow, oh * RR_SENSOR[0] / RR_SENSOR[1]))
    sw, sh = max(2, int(round(ow * f))), max(2, int(round(oh * f)))
    def acquire(t):
        s = cv2.resize(t, (sw, sh), interpolation=cv2.INTER_AREA) if f < 1 else t.copy()
        s = cv2.GaussianBlur(s, (0, 0), 0.75)                               # optics PSF
        rng = np.random.default_rng(seed)
        s = s + rng.normal(0, 0.06, s.shape).astype(np.float32)             # NETD ~50 mK
        s = s + rng.normal(0, 0.05, (1, s.shape[1])).astype(np.float32)     # column FPN
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        rr = ((xx - sw / 2) / (sw / 2)) ** 2 + ((yy - sh / 2) / (sh / 2)) ** 2
        return s - 0.7 * rr                                                  # vignetting
    sens = acquire(temp)
    base = acquire(healthy) if healthy is not None else sens
    # locked survey span, set on the healthy scene (faults may clip to white)
    # healthy modules sit in the orange; any fault a few K warmer goes
    # yellow-white, so faults stand out on the LED wall
    low = float(np.percentile(base, 0.8)) - 3.0                 # ground stays purple, not crushed black
    high = RR_PV_BASE_C + RR_SPAN_ABOVE_PV
    high = max(high, low + 14.0)
    norm = np.clip((sens - low) / (high - low), 0, 1)
    rgb = RR_IRONBOW[np.uint8(np.round(norm * 255))]
    if (sw, sh) != tuple(out_size):
        rgb = cv2.resize(rgb, tuple(out_size), interpolation=cv2.INTER_CUBIC if f < 1 else cv2.INTER_LINEAR)
    return rgb, norm


def realistic_thermal_view(layers, observations, distance, bounds=None, grayscale=False):
    ctx = _rr_context(layers)
    W, H = ctx["image"].size
    bounds = tuple(int(v) for v in (bounds or (0, 0, W, H)))
    vw, vh = bounds[2] - bounds[0], bounds[3] - bounds[1]
    limit = RR_WORKING_MAX if distance == "far" else RR_CLOSE_MAX
    scale = min(1.0, limit / max(vw, vh))
    if distance != "far" and scale >= 1.0 and max(vw, vh) < 700:
        scale = min(3.0, 700 / max(vw, vh))                  # close pass: drone is nearer
    cache_key = (bounds, round(scale, 4), distance)
    healthy = ctx["views"].get(cache_key)
    if healthy is None:
        healthy, _ = _rr_temperature(ctx, bounds, scale, [])
        ctx["views"] = dict(list(ctx["views"].items())[-2:]) | {cache_key: healthy}
    temp, footprints = (_rr_temperature(ctx, bounds, scale, observations) if observations else (healthy, {}))
    rgb, norm = _rr_camera(temp, healthy, (vw, vh), distance, seed_for("sensor", bounds, distance) % (2 ** 32))
    for o in observations:
        if o.get("observation_id") in footprints:
            m, delta = footprints[o["observation_id"]]
            q = np.float32(m["active_polygon_rgb"])
            o["footprint_rgb"] = {"status": "rendered synthetic apparent temperature", "native_pixels": int(abs(_rr_quad_size(q)[0] * _rr_quad_size(q)[1])),
                                  "bbox": [int(q[:, 0].min()), int(q[:, 1].min()), int(q[:, 0].max()) + 1, int(q[:, 1].max()) + 1],
                                  "peak_rise_c": float(delta.max()), "min_rise_c": float(delta.min()),
                                  "diagnosis": o.get("diagnostic_fault_type") or "SingleHotSpot", "engine": RR_REVISION}
    if grayscale:
        gray = np.uint8(np.round(norm * 255))
        gray = cv2.resize(gray, (vw, vh), interpolation=cv2.INTER_CUBIC)
        return Image.fromarray(gray).convert("RGB")
    return Image.fromarray(rgb, "RGB")


_rr_legacy_acquisition = real_farm_camera_acquisition


def real_farm_camera_acquisition(layers, observations, distance, bounds=None, grayscale=False, scalar_cache=None):
    if not RR_ENABLED:
        return _rr_legacy_acquisition(layers, observations, distance, bounds, grayscale, scalar_cache)
    distance = "far" if distance == "far" else "close"
    return realistic_thermal_view(layers, observations, distance, bounds, grayscale)


# =============================================================== RGB faults
def _rr_blob(h, w, rng, smooth=2.5, thresh=0.15):
    n = rng.normal(0, 1, (max(4, h // 3), max(4, w // 3))).astype(np.float32)
    n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    n = cv2.GaussianBlur(n, (0, 0), smooth)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    a = np.clip((n / (n.std() + 1e-6) * 0.35 + (1 - rr) - thresh) / 0.12, 0, 1)
    return a


def _rr_rgb_soiling(out, rect, sev, rng):
    x1, y1, x2, y2 = map(int, rect)
    w, h = x2 - x1, y2 - y1
    cols, rows = _rr_grid(w, h)
    cell = min(w / cols, h / rows)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    mottle = cv2.resize(rng.normal(0, 1, (5, 7)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), max(1.0, cell / 3))
    grain /= grain.std() + 1e-6
    band = np.exp(-(h - 1 - yy) / (h * 0.14))                            # dust collects on the lower edge
    streak = cv2.resize(rng.uniform(0, 1, (1, 3 * cols)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    streak = np.clip(streak - 0.6, 0, 1) * 2.5 * np.exp(-(h - 1 - yy) / (h * 0.5))
    a = (0.035 + 0.02 * sev) * (1 + 0.45 * mottle + 0.12 * grain) + band * 0.055 * sev + streak * 0.025 * sev
    a = np.clip(a * min(2.0, max(1.0, 0.5 + 0.5 * RR_FAULT_GAIN)), 0, 0.88)[..., None]
    dust = np.array([rng.uniform(150, 172), rng.uniform(128, 146), rng.uniform(96, 112)], np.float32)
    region = out[y1:y2, x1:x2]
    haze = cv2.GaussianBlur(region, (0, 0), max(1.0, cell / 6))
    region = region * (1 - a * 0.7) + haze * (a * 0.7)                   # film softens the cell grid
    out[y1:y2, x1:x2] = region * (1 - a) + dust * a


def _rr_rgb_cracked_glass(out, rect, center, sev, rng):
    x1, y1, x2, y2 = map(int, rect)
    w, h = x2 - x1, y2 - y1
    cx, cy = center[0] - x1, center[1] - y1
    R = max(w, h) * (0.2 + 0.04 * sev)
    lines = np.zeros((h, w), np.float32)
    ratio = float(globals().get("RR_CANVAS_PX_PER_NATIVE", 6.0))
    thick = max(1, int(round(0.5 * ratio * min(2.0, max(1.0, 0.5 + 0.5 * RR_FAULT_GAIN)))))
    n_rad = int(10 + 1.5 * sev)
    angles = np.sort(rng.uniform(0, 2 * np.pi, n_rad))
    radials = []
    for a0 in angles:
        pts, ang, r = [(cx, cy)], a0, 0.0
        length = R * rng.uniform(0.55, 1.0)
        while r < length:
            step = R * rng.uniform(0.04, 0.09)
            ang += rng.normal(0, 0.08)
            r += step
            pts.append((cx + r * np.cos(ang), cy + r * np.sin(ang)))
        radials.append(np.array(pts, np.float32))
        cv2.polylines(lines, [np.rint(np.array(pts) * 4).astype(np.int32)], False, 1.0, thick, cv2.LINE_AA, shift=2)
    # concentric fractures linking neighbouring radials, denser near the impact
    for ring in range(int(3 + sev * 0.6)):
        frac = (ring + 1) / (3 + sev * 0.6 + 1)
        rad = R * frac ** 1.6
        for i in range(n_rad):
            if rng.random() < 0.35:
                continue
            a, b = radials[i], radials[(i + 1) % n_rad]
            ia = min(len(a) - 1, int(len(a) * frac)); ib = min(len(b) - 1, int(len(b) * frac))
            if np.hypot(*(a[ia] - [cx, cy])) > rad * 1.6:
                continue
            mid = (a[ia] + b[ib]) / 2 + rng.normal(0, R * 0.01, 2)
            pts = np.array([a[ia], mid, b[ib]])
            cv2.polylines(lines, [np.rint(pts * 4).astype(np.int32)], False, 0.8, thick, cv2.LINE_AA, shift=2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy) / max(R, 1)
    scatter = np.clip(1 - rr, 0, 1) ** 1.8                                # crushed glass scatters light
    region = out[y1:y2, x1:x2]
    sky = np.array([212, 220, 228], np.float32)
    a_line = np.clip(lines * (0.28 + 0.02 * sev) * min(2.0, max(1.0, 0.5 + 0.5 * RR_FAULT_GAIN)), 0, 0.85)[..., None]
    a_hz = np.clip(scatter * (0.12 + 0.025 * sev) * min(2.0, max(1.0, 0.5 + 0.5 * RR_FAULT_GAIN)), 0, 0.7)[..., None]
    shadow = cv2.GaussianBlur(lines, (0, 0), thick * 1.2)[..., None] * 0.18
    region = region * (1 - shadow)
    region = region * (1 - a_hz) + sky * a_hz
    out[y1:y2, x1:x2] = region * (1 - a_line) + sky * a_line


def _rr_rgb_debris(out, rect, center, sev, rng, droppings=None):
    x1, y1, x2, y2 = map(int, rect)
    w, h = x2 - x1, y2 - y1
    cols, rows = _rr_grid(w, h)
    cell = min(w / cols, h / rows)
    droppings = rng.random() < 0.6 if droppings is None else droppings
    pieces = int(rng.integers(2, 5)) if droppings else int(rng.integers(3, 7))
    for i in range(pieces):
        size = cell * (rng.uniform(0.8, 1.3) if droppings else rng.uniform(0.9, 1.5)) * (0.75 + 0.04 * sev) * min(2.0, max(1.0, 0.5 + 0.5 * RR_FAULT_GAIN))
        if i == 0:
            px, py = center
        else:
            px, py = center[0] + rng.normal(0, cell * 0.45), center[1] + rng.normal(0, cell * 0.45)
        bw, bh = max(6, int(size * rng.uniform(0.8, 1.3))), max(6, int(size * rng.uniform(0.8, 1.3)))
        bx, by = int(px - bw / 2), int(py - bh / 2)
        bx, by = int(np.clip(bx, x1, x2 - bw)), int(np.clip(by, y1, y2 - bh))
        if bw >= w or bh >= h:
            continue
        a = _rr_blob(bh, bw, rng, smooth=max(1.0, bw / 10), thresh=0.25)
        region = out[by:by + bh, bx:bx + bw]
        # soft contact shadow, offset away from the sun
        sh = cv2.GaussianBlur(a, (0, 0), max(1.0, bw / 14))
        sh = np.roll(np.roll(sh, max(1, bw // 14), 1), max(1, bh // 14), 0)[..., None]
        region = region * (1 - 0.35 * sh)
        if droppings:
            base = np.array([226, 224, 214], np.float32)
            core = cv2.GaussianBlur(a, (0, 0), max(1.0, bw / 6))[..., None]
            tex = base - core * np.array([40, 44, 70], np.float32) * rng.uniform(.4, 1)
        else:
            hue = rng.choice([np.array([118, 92, 52]), np.array([96, 104, 50]), np.array([140, 110, 70])]).astype(np.float32)
            tex = hue[None, None, :] * (0.8 + 0.25 * cv2.GaussianBlur(rng.uniform(0, 1, (bh, bw)).astype(np.float32), (0, 0), 1.2)[..., None])
        alpha = a[..., None] * 0.96
        out[by:by + bh, bx:bx + bw] = region * (1 - alpha) + tex * alpha


_rr_legacy_rgb_fault = apply_real_rgb_fault


def apply_real_rgb_fault(canvas, module_rect, box, fault_type, severity, seed):
    """Realistic aerial RGB surface faults. canvas: uint8 HxWx3, module canonical."""
    if not RR_ENABLED:
        return _rr_legacy_rgb_fault(canvas, module_rect, box, fault_type, severity, seed)
    fault = canonical_fault_type(fault_type)
    if fault not in ("SoilingDust", "Bird droppings", "SurfaceObstruction", "CellCracking"):
        return None
    rng = _rr_rng("rgb", fault, seed)
    out = canvas.astype(np.float32).copy()
    sev = float(np.clip(severity, 1, 10))
    bx1, by1, bx2, by2 = box
    center = ((bx1 + bx2) / 2, (by1 + by2) / 2)
    if fault == "SoilingDust":
        _rr_rgb_soiling(out, module_rect, sev, rng)
    elif fault == "CellCracking":
        _rr_rgb_cracked_glass(out, module_rect, center, sev, rng)
    else:
        _rr_rgb_debris(out, module_rect, center, sev, rng, droppings=True if fault == "Bird droppings" else None)
    x1, y1, x2, y2 = map(int, module_rect)
    result = canvas.astype(np.float32).copy()
    result[y1:y2, x1:x2] = out[y1:y2, x1:x2]                               # never outside the module
    return np.clip(result, 0, 255).astype(np.uint8)

