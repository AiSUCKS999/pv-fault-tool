"""Display-only module crops and a printable summary of a captured revision."""

from datetime import datetime, timezone
from html import escape
from io import BytesIO
from math import ceil, floor

from PIL import Image, ImageChops

from pv_presentation import image_data


EVIDENCE_VIEWS = (
    ("original", "Original RGB"),
    ("rgb", "Faulted RGB"),
    ("thermal", "Synthetic Thermal"),
)
THERMAL_NOTE = "Thermal colors represent simulated relative intensities. They do not show measured temperatures."
DATA_NOTICE = (
    "Synthetic simulation data. Physical ground truth is unverified. In Real Farm, "
    "the base image is a photograph and the added faults and thermal views are simulated."
)


def module_bounds(close, fault):
    """Return the visible module window in integer source coordinates."""
    left, top, right, bottom = close["bounds"]
    x1, y1, x2, y2 = fault["module_bbox"]
    region = (max(left, floor(x1)), max(top, floor(y1)), min(right, ceil(x2)), min(bottom, ceil(y2)))
    if region[0] >= region[2] or region[1] >= region[3]:
        return close["bounds"]
    return region


def module_crop(close, fault):
    """Use the same source-pixel window in all three acquired images."""
    left, top, _, _ = close["bounds"]
    x1, y1, x2, y2 = module_bounds(close, fault)
    return {key: close[key].crop((x1 - left, y1 - top, x2 - left, y2 - top)) for key, _ in EVIDENCE_VIEWS}


def highlight_rgb_changes(original, faulted):
    """Color only pixels whose RGB bytes differ between the acquired images."""
    red, green, blue = ImageChops.difference(original.convert("RGB"), faulted.convert("RGB")).split()
    mask = ImageChops.lighter(ImageChops.lighter(red, green), blue).point([0] + [255] * 255)
    count = mask.histogram()[255]
    if not count:
        return faulted, 0
    color = Image.new("RGB", faulted.size, "#00e7ff")
    return Image.composite(color, faulted, mask), count


def modality_note(fault):
    if fault["rgb_classification"] == "Thermal only":
        return "This fault is modeled in thermal only. The RGB images can look the same."
    return "A surface effect is modeled in RGB. Its visibility can vary with the source image and fault severity."


def thumbnail_url(image):
    thumb = image.copy()
    thumb.thumbnail((300, 180))
    with BytesIO() as buffer:
        thumb.save(buffer, format="PNG")
        return image_data(buffer.getvalue())


def inspection_summary(frames, experiment, source_name, fault_name):
    revision = experiment["revisions"][-1]
    width, height = revision["source"]["size"]
    source_id = escape(revision["source"]["identity"])
    captured = datetime.fromisoformat(revision["created_utc"]).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    articles = []
    for fault in revision["faults"]:
        oid = fault["id"]
        images = module_crop(frames["close"][oid], fault)
        thumbnails = "".join(
            f'<figure><img src="{thumbnail_url(images[key])}" alt="{label} for {escape(oid, quote=True)}">'
            f"<figcaption>{label}</figcaption></figure>"
            for key, label in EVIDENCE_VIEWS
        )
        location = escape(str(fault["module_id"]))
        if all(fault.get(key) is not None for key in ("row", "array", "module")):
            position = ", ".join(f"{key.title()} {escape(str(fault[key]))}" for key in ("row", "array", "module"))
            location = f"{location} ({position})"
        articles.append(f"""<article>
<h2>{escape(fault_name(fault["fault_type"]))} <span>{escape(oid)}</span></h2>
<p>Module {location} · Severity {escape(str(fault["severity"]))} / 10</p>
<p class="note">{modality_note(fault)}</p><div class="views">{thumbnails}</div>
</article>""")
    details = "".join(articles) or "<p>No simulated faults in this revision.</p>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PV inspection summary</title><style>
*{{box-sizing:border-box}}body{{max-width:860px;margin:auto;padding:24px;color:#172e48;font:15px system-ui}}
h1{{margin:0 0 8px;font-size:1.75rem}}h2{{font-size:1.05rem;margin:0 0 4px}}h2 span{{font-weight:400}}
p{{margin:4px 0;overflow-wrap:anywhere}}.notice{{border-left:4px solid #8c620f;padding:8px 12px;margin:16px 0}}
.note,figcaption{{font-size:.88em}}article{{border-top:1px solid #b7c9dd;padding:12px 0;break-inside:avoid}}
.views{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:8px}}
figure{{margin:0;text-align:center}}img{{display:block;max-width:100%;max-height:115px;margin:0 auto 4px}}
button{{float:right;font:inherit;padding:6px 12px}}@page{{margin:14mm}}@media print{{button{{display:none}}body{{padding:0}}}}
</style></head><body><button type="button" onclick="window.print()">Print / Save PDF</button>
<h1>PV inspection summary</h1>
<p><strong>{escape(source_name)}</strong> · {escape(frames["mode"])}</p>
<p>Source ID {source_id} · Revision {revision["revision"]} · {width} × {height} source pixels · {len(articles)} simulated faults</p>
<p>Experiment {escape(experiment["experiment_id"])} · Captured {captured}</p>
<p class="notice"><strong>{DATA_NOTICE}</strong> {THERMAL_NOTE}</p>
{details}</body></html>"""
