# Real-photo RGB surface faults.
#
# Soiling, bird droppings, debris and cracks are transplanted from REAL photos
# of faulty PV panels (PanelWatch dataset), rectified top-down and stored in
# assets/real_rgb_fault_bank. Each effect is composited into the module's own
# canonical plane, so it follows the module outline after the inverse warp.
# Set PV_REAL_RGB_FAULTS=0 to fall back to the old painted effects.
import os as _os

REAL_RGB_FAULT_BANK_DIR = ROOT / "assets" / "real_rgb_fault_bank"
REAL_RGB_FAULTS_ENABLED = _os.environ.get("PV_REAL_RGB_FAULTS", "1") != "0"
REAL_RGB_FAULT_KIND = {"SoilingDust": "soiling", "Bird droppings": "soiling",
                       "SurfaceObstruction": "debris", "CellCracking": "crack"}
_REAL_RGB_BANK = {}


def _real_rgb_bank(kind):
    if kind in _REAL_RGB_BANK:
        return _REAL_RGB_BANK[kind]
    items = []
    manifest_path = REAL_RGB_FAULT_BANK_DIR / "manifest.json"
    if manifest_path.exists():
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")).get(kind, []):
            image = cv2.imread(str(REAL_RGB_FAULT_BANK_DIR / entry["file"]), cv2.IMREAD_UNCHANGED)
            if image is not None:
                if image.shape[2] == 4:
                    image = np.dstack([cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2RGB), image[:, :, 3]])
                else:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                items.append((image, entry.get("source", "")))
    _REAL_RGB_BANK[kind] = items
    return items


def _fit_orientation(texture, w, h):
    if (texture.shape[1] >= texture.shape[0]) != (w >= h):
        texture = np.rot90(texture).copy()
    return cv2.resize(texture, (max(1, int(w)), max(1, int(h))), interpolation=cv2.INTER_AREA)


def apply_real_rgb_fault(canvas, module_rect, box, fault_type, severity, seed):
    """Composite a real-photo surface fault into an RGB canvas (uint8 HxWx3).

    module_rect / box: (x1, y1, x2, y2) of the module and of the requested fault
    area in canvas pixels. Returns a new canvas, or None if not applicable."""
    if not REAL_RGB_FAULTS_ENABLED:
        return None
    kind = REAL_RGB_FAULT_KIND.get(canonical_fault_type(fault_type)) or REAL_RGB_FAULT_KIND.get(fault_type)
    bank = _real_rgb_bank(kind) if kind else []
    if not bank:
        return None
    rng = np.random.default_rng(seed_for(seed, fault_type, "real-rgb-fault"))
    texture, _source = bank[int(rng.integers(len(bank)))]
    if rng.random() < 0.5:
        texture = texture[:, ::-1]
    if rng.random() < 0.5:
        texture = texture[::-1]
    out = canvas.astype(np.float32).copy()
    sev = float(np.clip(severity, 1, 10))

    if kind == "soiling":
        # The whole module carries the real dirt film; only its deviation from
        # the photo's cleanest glass is added, so the scene's module shading stays.
        x1, y1, x2, y2 = map(int, module_rect)
        w, h = x2 - x1, y2 - y1
        th, tw = texture.shape[:2]
        inner = texture[int(th * .10):int(th * .90), int(tw * .10):int(tw * .90), :3]   # drop frame rim
        tex = _fit_orientation(np.ascontiguousarray(inner), w, h)
        lab = cv2.cvtColor(tex, cv2.COLOR_RGB2LAB).astype(np.float32)
        clean = np.percentile(lab.reshape(-1, 3), 15, axis=0)
        delta = lab - clean
        # remove the photo's own lighting gradient, keep its dirt film and texture
        sigma = max(w, h) / 3.0
        delta = delta - cv2.GaussianBlur(delta, (0, 0), sigma) + delta.reshape(-1, 3).mean(0)
        # damp the photo's own thin cell lines; the module already has its grid
        k = max(3, int(round(min(w, h) / 60)) * 2 + 1)
        film = cv2.morphologyEx(delta, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        delta = 0.15 * delta + 0.85 * film
        delta = np.minimum(delta, np.percentile(delta.reshape(-1, 3), 97, axis=0))   # no stray frame/sky glare
        target = cv2.cvtColor(np.clip(out[y1:y2, x1:x2], 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        target += delta * (0.35 + 0.065 * sev)
        out[y1:y2, x1:x2] = cv2.cvtColor(np.clip(target, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    elif kind == "crack":
        mx1, my1, mx2, my2 = map(int, module_rect)
        bx1, by1, bx2, by2 = map(int, box)
        side = int(max(bx2 - bx1, by2 - by1, 0.55 * min(mx2 - mx1, my2 - my1)) * (0.8 + 0.04 * sev))
        side = max(4, min(side, mx2 - mx1, my2 - my1))
        cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
        x1 = int(np.clip(cx - side // 2, mx1, mx2 - side)); y1 = int(np.clip(cy - side // 2, my1, my2 - side))
        tex = cv2.resize(np.ascontiguousarray(texture[:, :, :3]), (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
        region = out[y1:y1 + side, x1:x1 + side]
        tex_lab = cv2.cvtColor(tex.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        reg_lab = cv2.cvtColor(np.clip(region, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        # match the photo's base glass colour to this module, keep its crack contrast
        tex_lab += np.median(reg_lab.reshape(-1, 3), 0) - np.median(tex_lab.reshape(-1, 3), 0)
        matched = cv2.cvtColor(np.clip(tex_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)
        yy, xx = np.mgrid[0:side, 0:side].astype(np.float32)
        rr = np.hypot(xx - side / 2, yy - side / 2) / (side / 2)
        feather = (np.clip(1.15 - rr, 0, 1) ** 0.8)[..., None]
        out[y1:y1 + side, x1:x1 + side] = region * (1 - feather) + matched * feather
    else:  # debris / surface obstruction: real leaves and droppings with their own alpha
        x1, y1, x2, y2 = map(int, box)
        w, h = max(2, x2 - x1), max(2, y2 - y1)
        texture = np.ascontiguousarray(texture)
        if (texture.shape[1] >= texture.shape[0]) != (w >= h):
            texture = np.ascontiguousarray(np.rot90(texture))
        # take the densest window of real debris with the box's aspect ratio
        th, tw = texture.shape[:2]
        win_w = int(min(tw, max(16, tw * 0.28)))
        win_h = int(min(th, max(16, win_w * h / max(w, 1))))
        density = cv2.boxFilter(texture[:, :, 3].astype(np.float32), -1, (win_w, win_h), normalize=False,
                                borderType=cv2.BORDER_CONSTANT)
        cy, cx = np.unravel_index(int(np.argmax(density)), density.shape)
        sx = int(np.clip(cx - win_w // 2, 0, tw - win_w)); sy = int(np.clip(cy - win_h // 2, 0, th - win_h))
        tex = cv2.resize(texture[sy:sy + win_h, sx:sx + win_w], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
        alpha = np.clip(tex[:, :, 3:4] / 255.0 * (0.6 + 0.06 * sev), 0, 1)
        out[y1:y1 + h, x1:x1 + w] = out[y1:y1 + h, x1:x1 + w] * (1 - alpha) + tex[:, :, :3] * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
