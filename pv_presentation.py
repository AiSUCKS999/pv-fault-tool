"""Clean, standalone presentation of already acquired simulator frames."""
import base64
import json
from pathlib import Path

PUBLIC_UI_REVISION = "public-refinement-v2"


def presentation_html(payload, *, controller=True, channel="pv-presentation", simple=False):
    # No dimensions are baked into the viewport. Each image retains its native
    # pixels; contain/cover choose letterboxing/cropping, never stretching.
    data = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    script = Path(__file__).with_name("pv_presentation.js").read_text(encoding="utf-8")
    html = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PV presentation</title><style>
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;background:#000;color:#eee;font:14px system-ui;overflow:hidden}
body{display:flex;flex-direction:column}#controls{flex:none;padding:8px;background:#0c1520}
#toolbar,#advanced-content{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.control-group{display:flex;flex-wrap:wrap;gap:5px;align-items:center}
details{margin-top:6px}summary{cursor:pointer;padding:6px;color:#bdcbd9}#advanced-content{padding:8px 0}
#calibration-status{padding:6px 8px;color:#ffd28a}#notice{padding:4px 8px;color:#ffd28a}
button,select{font:inherit;color:#eee;background:#233446;border:1px solid #536579;border-radius:5px;padding:9px;cursor:pointer}
button[aria-pressed=true]{background:#17677b}#status{padding:4px 8px;color:#bbc9d5;font-size:12px}
#screen{position:relative;width:100%;flex:1;min-height:0;overflow:hidden;background:#000;outline:none}
#screen:fullscreen{width:100vw;height:100vh;cursor:none}body.presentation #screen{position:fixed;inset:0;width:100vw;height:100vh}
body.presentation #controls,body.presentation #status,body.presentation #calibration-status{display:none}
#gray{display:none;position:absolute;inset:0;background:rgb(128,128,128)}
#plane{position:absolute;overflow:hidden}#plane img{position:absolute;width:100%;height:100%;inset:0}
#compare{clip-path:inset(0 50% 0 0)}#labels{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
#labels [data-bbox],#labels [data-label] rect{cursor:pointer;pointer-events:all}
#labels text{fill:#fff;font:600 14px system-ui}
</style></head><body><div id="controls"><div id="toolbar">
<button id="fullscreen">PRESENT FULLSCREEN</button>
<div class="control-group" role="group" aria-label="Distance">
<button data-distance="FAR">FAR</button><button data-distance="CLOSE">CLOSE</button>
</div><div class="control-group" role="group" aria-label="Image mode">
<button data-mode="original">ORIGINAL RGB</button><button data-mode="rgb">FAULTED RGB</button><button data-mode="thermal">THERMAL</button>
</div><div class="control-group" role="group" aria-label="Fault overlays and selection">
<button id="boxes" aria-pressed="false">BOUNDING BOX</button>
<button id="previous" aria-label="Previous fault">PREVIOUS</button><button id="next" aria-label="Next fault">NEXT</button>
</div></div><details id="advanced"><summary>Advanced Options</summary><div id="advanced-content">
<button id="open">OPEN DISPLAY</button><button data-mode="compare">COMPARE</button>
<select id="fit" aria-label="Display scaling"><option value="fit">FIT · letterbox</option><option value="fill">FILL · crop edges</option></select>
<button id="clean">CLEAN FILMING</button>

<label>Zoom <input id="zoom" aria-label="Presentation zoom" type="range" min="1" max="3" step="0.05" value="1"></label>
</div><div id="status" role="status"></div></details><details id="calibration-options"><summary>LED Calibration (optional)</summary><select id="calibration" aria-label="LED Calibration Mode"><option value="off">LED calibration: off</option><option value="gray">Gray</option><option value="detail">PV detail (original RGB)</option><option value="fault">Fixed actual fault</option></select></details></div><div id="calibration-status" role="status" hidden></div><div id="notice" role="alert" hidden></div>
<div id="screen" tabindex="0"><div id="gray"></div><div id="plane"><img id="base" draggable="false"><img id="compare" draggable="false"></div><svg id="labels"></svg></div>
<script>const INITIAL=""" + data + ";const CONTROLLER=" + json.dumps(controller) + ";const CHANNEL=" + json.dumps(channel) + ";\n" + script + "</script></body></html>"

    if simple:
        # Delete the legacy control markup; it is not moved to another accordion.
        start=html.index('<details id="advanced">')
        end=html.index('<details id="calibration-options">',start)
        html=html[:start]+html[end:]
        calibration_controls='<select id="fit" aria-label="Display scaling"><option value="fit">FIT</option><option value="fill">FILL</option></select><label>Zoom <input id="zoom" aria-label="Presentation zoom" type="range" min="1" max="3" step="0.05" value="1"></label>'
        html=html.replace('</select></details>', '</select>'+calibration_controls+'</details>',1)
        html=html.replace('PRESENT FULLSCREEN','FULLSCREEN')
        html=html.replace('<body>', '<body class="public-view">')
        html=html.replace('</style>', """
.public-view #controls{padding:12px;background:#142d4b}
.public-view #toolbar{gap:8px 10px}
.public-view .control-group{background:#0e243e;padding:4px;border-radius:8px}
.public-view button,.public-view select{background:#213f61;border-color:#647c97;border-radius:7px}
.public-view #fullscreen{background:#eaf3ff;color:#142d4b;border-color:#eaf3ff;font-weight:700}
.public-view button[aria-pressed=true]{background:#266393;border-color:#a6cff0}
.public-view button:disabled{opacity:.55;cursor:default}
.public-view button:focus-visible,.public-view select:focus-visible{outline:2px solid #b3d8ff;outline-offset:2px}
.public-view #status{padding:8px 12px;background:#142d4b;color:#dae6f4}
</style>""", 1)
        html=html.replace('<div id="calibration-status"', '<div id="status" role="status"></div><div id="calibration-status"', 1)
    return html



def image_data(png):
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def show_presentation(ns, payload, key="scene"):
    import streamlit.components.v1 as components
    viewer=components.declare_component("pv_scene_display",path=str(Path(__file__).with_name("pv_presentation_component")))
    value=viewer(html=presentation_html(payload, channel="pv-display-" + key, simple=True),
        # Refresh already-open viewers too; acquisition/event signatures remain unchanged.
        signature=payload["revision"]+":"+PUBLIC_UI_REVISION,key="scene_display_"+key,default=None)
    if isinstance(value,dict) and value.get("signature")==payload["revision"]:
        ns["st"].session_state["pv_scene_view_"+key]=value
        from pv_scene_log import SceneJournal
        SceneJournal(ns["st"].session_state).record_presentation(key,value)
