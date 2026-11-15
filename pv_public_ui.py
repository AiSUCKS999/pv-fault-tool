"""The seven public steps over the existing simulator and scene journal."""

from copy import deepcopy
import csv
from html import escape
import io
from pathlib import Path

from pv_experiment_log import tag
from pv_inspection_summary import (
    DATA_NOTICE, EVIDENCE_VIEWS, THERMAL_NOTE, highlight_rgb_changes, inspection_summary, modality_note,
    module_bounds, module_crop,
)
from pv_presentation import show_presentation
from pv_scene_frames import acquire_scene, current_signature, presentation_payload
from pv_scene_log import SceneJournal, json_bytes
from pv_scene_ui import _capture, _error, _generate, _remove

PUBLIC_UI_REVISION = "public-release-v4"
SECTIONS = ["Scene Setup", "Layout", "Faults", "Presentation", "Review", "Export", "DATA COLLECTION"]
GUIDANCE = [
    "Choose the farm or photograph to use as the base for this simulation.",
    "Check how the panels are arranged before applying simulated faults.",
    "Choose how many modules to affect, which fault types to use, and their severity.",
    "Compare the original image with simulated RGB and thermal views.",
    "Inspect simulated faults and match each one to its exported evidence.",
    "Save the images and records you need from this session.",
    "Prepare a planned case and record its scene and fault IDs in the collection log.",
]
def csv_bytes(rows, fields):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def configuration(ns, mode):
    st = ns["st"]
    if mode == "Generated":
        scene = ns["selected_location"]()["id"]
        return {"scene": scene, "rows": ns["custom_row_count"](scene), "columns": ns["custom_panels_per_row"](scene)}
    return {"source": st.session_state.get("real_farm_state", {}).get("prepared_catalog_id")}


def request(ns, mode, count=0, classes=(), severity=7):
    return {**configuration(ns, mode), "count": count, "classes": list(classes), "severity": severity,
            "seed": 42, "policy": "Balanced", "placement": "Spread", "clear_existing": True}


def operation_error(ns, exc):
    if isinstance(exc, MemoryError) or ns.get("is_allocation_failure", lambda _: False)(exc):
        return "The scene exceeded the memory available for rendering."
    if isinstance(exc, (ValueError, RuntimeError, KeyError, OSError)):
        return str(exc) or "The operation could not finish."
    raise exc


def run_operation(ns, action, *, pending, complete, failed, next_action, detail=None):
    st = ns["st"]
    with st.status(pending, expanded=True) as status:
        if detail:
            st.write(detail)
        try:
            result = action()
            message = st.session_state.pop("pv_scene_error", None)
        except Exception as exc:
            message = operation_error(ns, exc)
        else:
            if not message:
                status.update(label=complete, state="complete", expanded=False)
                return result
        status.update(label=failed, state="error", expanded=False)
    st.error(f"{message}\n\n{next_action}")


def go_to(st, mode, section):
    st.session_state["public_section_" + mode] = section


def scene_required(st, mode, message):
    st.info(message)
    st.button("Go to Scene Setup", on_click=go_to, args=(st, mode, "Scene Setup"), type="primary")


def loaded_scene(st, mode):
    if mode == "Real Farm" and st.session_state.get("real_farm_image") is None:
        return None
    return SceneJournal(st.session_state).active(mode)


def source_setup(ns, mode):
    st = ns["st"]
    config = configuration(ns, mode)
    photo = mode == "Real Farm"
    controls, preview = st.columns([2, 3], gap="large")
    with controls:
        if photo:
            entries = {entry["id"]: entry["label"] for entry in ns["real_farm_catalog_entries"]()}
            default = config["source"] or "image_05"
        else:
            entries = {loc["id"]: loc["name"] for loc in ns["LOCATIONS"] if loc["id"] in ns["LAYOUT_CAPS"]}
            default = config["scene"]
        if not entries:
            st.error("No sources are available. Select the other source type in the sidebar to continue.")
            return
        choices = list(entries)
        with st.form("public_source_" + mode):
            choice = st.selectbox("PV photograph" if photo else "PV farm", choices,
                                  index=choices.index(default) if default in entries else 0,
                                  format_func=entries.__getitem__, key="public_farm_Real" if photo else "public_farm_Generated")
            st.caption("The photograph supplies the base image and panel positions." if photo
                       else "You can adjust rows and arrays in Layout.")
            if SceneJournal(st.session_state).active(mode):
                st.caption("Loading a source starts a new scene with zero simulated faults.")
            submitted = st.form_submit_button("LOAD FARM", type="primary")
        if submitted:
            req = request(ns, mode)
            req["source" if photo else "scene"] = choice
            run_operation(ns, lambda: _generate(ns, mode, req, public=True),
                          pending="Preparing Real Farm photograph…" if photo else "Preparing farm preview…",
                          complete="Farm loaded", failed="Farm could not be loaded",
                          next_action="Choose a different photograph and try again." if photo else
                          "Check the farm selection and layout, then try again.",
                          detail="Preparing the base image, thermal view and reference files. "
                                 "Larger scenes can take longer. Keep this tab open.")
    with preview:
        st.markdown("#### Source preview")
        if photo and st.session_state.get("real_farm_image") is not None:
            st.image(st.session_state["real_farm_image"], caption="Original Real Farm photograph", width="stretch")
        elif not photo and SceneJournal(st.session_state).active(mode):
            st.image(acquire_scene(ns, mode)["far"]["original"], caption="Original generated farm", width="stretch")
        else:
            with st.container(border=True):
                st.markdown("**No farm loaded**")
                st.caption("Select a source and use Load Farm to see the original image here.")


def layout(ns, mode):
    st = ns["st"]
    config = configuration(ns, mode)
    if mode == "Real Farm":
        state = st.session_state["real_farm_state"]
        st.metric("Prepared modules", len(state.get("modules", [])))
        st.caption("Panel positions come from the prepared photograph. Continue to Faults to choose simulated effects.")
        return
    with st.form("public_layout"):
        scene = config["scene"]
        suffix = f"{scene}_{config['rows']}x{config['columns']}"
        left, right = st.columns(2)
        rows = left.number_input("Rows", 1, ns["max_custom_rows"](scene), config["rows"], key="public_rows_" + suffix)
        columns = right.number_input("Arrays per row", 1, 6, config["columns"], key="public_columns_" + suffix)
        st.caption("Each array contains four modules. Applying a layout starts a new scene with zero simulated faults.")
        submitted = st.form_submit_button("APPLY LAYOUT", type="primary")
    if submitted:
        req = {**request(ns, mode), "rows": rows, "columns": columns}
        run_operation(ns, lambda: _generate(ns, mode, req, public=True), pending="Preparing the new layout…",
                      complete="Layout applied", failed="Layout could not be applied",
                      next_action="Try a different combination of rows and arrays.")


def faults(ns, mode):
    st = ns["st"]
    controls, preview = st.columns([2, 3], gap="large")
    with controls:
        with st.form("public_faults_" + mode):
            codes = [*ns["CLOSE_DIAGNOSTIC_FAULT_TYPES"], "SingleHotSpot", "PartialShading"]
            count = st.number_input("Faulted modules", 0, 12, 3, key="public_fault_count_" + mode)
            classes = st.multiselect("Fault types", codes, default=["SoilingDust", "SurfaceObstruction", "CellCracking"],
                                     format_func=ns["fault_display_name"], key="public_fault_classes_" + mode)
            severity = st.slider("Severity", 1, 10, 7, key="public_fault_severity_" + mode,
                                 help="Simulation intensity from 1 (low) to 10 (high).")
            st.caption("Generating a batch replaces the active faults. Use 0 for a healthy simulation.")
            submitted = st.form_submit_button("GENERATE FAULTS", type="primary")
        if submitted:
            if count and not classes:
                st.error("Select at least one fault type, or set Faulted modules to 0 for a healthy scene.")
            else:
                run_operation(ns, lambda: _generate(ns, mode, request(ns, mode, count, classes, severity), public=True),
                              pending="Rendering Real Farm fault images…" if mode == "Real Farm" else "Rendering fault images…",
                              complete="Fault preview ready" if count else "Healthy preview ready",
                              failed="Fault generation could not finish",
                              detail="Rendering RGB and thermal views and preparing the image references. "
                                     "Larger photographs and more faults can take longer. Keep this tab open.",
                              next_action="Try fewer faulted modules or return to Scene Setup to choose another source.")
        active = SceneJournal(st.session_state).active(mode)
        if active and active["revisions"][-1]["faults"] and st.button("CLEAR FAULTS"):
            run_operation(ns, lambda: _remove(ns, mode, True, public=True), pending="Updating the healthy reference…",
                          complete="Faults cleared", failed="Faults could not be cleared",
                          next_action="Try again or load a source in Scene Setup.")
    with preview:
        st.markdown("#### RGB preview")
        if active:
            st.image(acquire_scene(ns, mode)["far"]["rgb"], width="stretch",
                     caption="Whole-scene RGB · Thermal views are available in Presentation.")
        else:
            with st.container(border=True):
                st.markdown("**No fault preview yet**")
                st.caption("Generate a batch to see the simulated scene here.")


def frames_if_ready(ns, mode):
    st = ns["st"]
    active = loaded_scene(st, mode)
    signature = current_signature(ns, mode)
    recorded_signature = active["revisions"][-1]["signature"]
    cached = st.session_state.get("pv_scene_frames_" + mode)
    if cached and cached[0] == signature == recorded_signature:
        return cached[1]

    def refresh():
        frames = acquire_scene(ns, mode)
        if recorded_signature != frames["signature"]:
            _capture(ns, mode, public=True)
        return frames

    return run_operation(ns, refresh, pending="Preparing the scene references…", complete="Scene references ready",
                         failed="Scene references could not be prepared",
                         next_action="Return to Scene Setup and load the farm again.")


def source_label(ns, mode, source):
    identity = source["identity"]
    if mode == "Generated":
        return ns["location_by_id"](identity)["name"]
    return next((entry["label"] for entry in ns["real_farm_catalog_entries"]() if entry["id"] == identity), identity)


def show_evidence_images(st, images, views, area_key, scale):
    with st.container(key=area_key):
        with st.container(key="public_pixel_" + scale + "_" + area_key):
            for column, (modality, label) in zip(st.columns(len(views), gap="small"), views):
                with column:
                    image = images[modality]
                    st.markdown(f"**{label}**")
                    # An explicit source width bypasses Streamlit's default preview resize.
                    st.image(image, caption=label, width=image.width, output_format="PNG")


def review(ns, mode, frames):
    st = ns["st"]
    active = SceneJournal(st.session_state).active(mode)
    revision = active["revisions"][-1]
    st.caption(f"Experiment {active['experiment_id']} · Revision {revision['revision']} · Source {frames['source']['identity']}")
    if not frames["faults"]:
        st.info("No simulated faults in this scene. Export the healthy references or go to Faults to add a batch.")
        return
    rows = [{"Fault": ns["fault_display_name"](fault["fault_type"]), "Module": fault["module_id"],
             "Severity / 10": fault["severity"], "RGB expectation": fault["rgb_classification"], "Fault ID": fault["id"]}
            for fault in frames["faults"]]
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption("RGB expectation describes the simulation model. Inspect thermal-only effects in the thermal image.")
    fault_by_id = {fault["id"]: fault for fault in frames["faults"]}
    with st.container(key="public_review_evidence", border=True):
        st.markdown("#### Close-up evidence")
        selected = st.selectbox("Fault to inspect", list(fault_by_id),
                                format_func=lambda oid: f"{ns['fault_display_name'](fault_by_id[oid]['fault_type'])} · "
                                                        f"{fault_by_id[oid]['module_id']} · {oid}",
                                key=f"public_review_{mode}_{frames['signature']}")
        fault = fault_by_id[selected]
        st.caption(f"Fault ID {selected} · Module {fault['module_id']} · Severity {fault['severity']} / 10")
        st.caption(modality_note(fault))
        st.caption(THERMAL_NOTE)
        close = frames["close"][selected]
        view = st.radio("Image area", ["Module detail", "Full close-up"], horizontal=True, key="public_evidence_area")
        detail = view == "Module detail"
        images = module_crop(close, fault) if detail else close
        scale = st.radio("Image scale", ["Fit", "1:1 pixels", "2× pixels"], horizontal=True, key="public_image_scale")
        scale_key = {"Fit": "fit", "1:1 pixels": "native", "2× pixels": "double"}[scale]
        width, height = images["original"].size
        scale_note = {
            "fit": "Fit only shrinks images to fit the pane.",
            "native": "1:1 uses one browser CSS pixel per source pixel. Browser zoom and display density affect physical size.",
            "double": "2× enlarges the original pixels without adding detail.",
        }[scale_key]
        st.caption(f"{width} × {height} source pixels per view. {scale_note}")
        if scale_key != "fit":
            st.caption("Scroll within an image pane when the full image is larger than the pane.")
        views = EVIDENCE_VIEWS
        if st.toggle("Highlight RGB changes", key="public_rgb_changes"):
            overlay, changed = highlight_rgb_changes(images["original"], images["rgb"])
            images = {**images, "rgb": overlay}
            views = (EVIDENCE_VIEWS[0], ("rgb", "RGB changed pixels"), EVIDENCE_VIEWS[2])
            st.caption(f"{changed:,} RGB pixels changed in this area. Cyan marks exact RGB differences." if changed
                       else "No RGB pixel values changed in this area.")
        show_evidence_images(st, images, views, "public_module_detail" if detail else "public_full_close", scale_key)
        if st.toggle("Compare matched Far thermal views", key="public_thermal_pair"):
            bounds = module_bounds(close, fault) if detail else close["bounds"]
            views = (("healthy_thermal", "Healthy Thermal (Far)"), ("thermal", "Faulted Thermal (Far)"))
            thermal = {key: frames["far"][key].crop(bounds) for key, _ in views}
            st.caption("These crops use the same coordinates in the healthy and faulted Far thermal images.")
            show_evidence_images(st, thermal, views, "public_thermal_comparison", scale_key)
        with st.expander("Evidence filenames and checksums"):
            bounds = ", ".join(map(str, close["bounds"]))
            st.caption(f"Full close-up bounds in source pixels (left, top, right, bottom) · {bounds}")
            st.caption(f"Source pixel SHA-256 · {frames['source']['source_pixel_sha256']}")
            refs = [ref for ref in revision["references"] if ref["stage"] == "CLOSE_" + tag(selected)]
            labels = dict(EVIDENCE_VIEWS)
            for ref in refs:
                st.markdown(f"**{labels.get(ref['modality'], ref['modality'])}**  \n"
                            f"`{ref['filename']}`  \nSHA-256 `{ref['sha256']}`")


def export(ns, mode, frames):
    st = ns["st"]
    journal = SceneJournal(st.session_state)
    st.warning(DATA_NOTICE)
    with st.container(border=True):
        st.markdown("#### Printable inspection summary")
        st.caption("Open the downloaded HTML in your browser to print or save a PDF of the current scene and its faults.")
        summary = inspection_summary(frames, journal.active(mode), source_label(ns, mode, frames["source"]),
                                     ns["fault_display_name"])
        st.download_button("DOWNLOAD INSPECTION SUMMARY", summary, file_name="pv_inspection_summary.html",
                           mime="text/html", on_click="ignore")
    archive, tables = st.columns(2, gap="large")
    with archive, st.container(border=True):
        st.markdown("#### Session archive")
        st.write("All captured scenes and revisions from this session, with PNG images, PV masks, fault tables and a metadata log.")
        bundle = run_operation(ns, journal.bundle, pending="Packaging the session archive…",
                               complete="Session archive ready", failed="Session archive could not be prepared",
                               next_action="You can still download the current-scene annotations and fault CSV.")
        if bundle is not None:
            st.download_button("DOWNLOAD IMAGES & METADATA", bundle, file_name="pv_experiment.zip",
                               mime="application/zip", on_click="ignore", type="primary")
    with tables, st.container(border=True):
        st.markdown("#### Current-scene labels")
        labels = {"synthetic_only": True, "physical_ground_truth_verified": False}
        annotations = {"source": frames["source"], "image_size": list(frames["far"]["rgb"].size),
                       "coordinate_system": "native source pixels", **labels, "faults": frames["faults"]}
        st.caption("JSON · Fault IDs, module geometry and image coordinates in source pixels.")
        st.download_button("DOWNLOAD ANNOTATIONS", json_bytes(annotations), file_name="pv_annotations.json",
                           mime="application/json", on_click="ignore")
        st.caption("CSV · A flat list of the current simulated faults. Keep the JSON or ZIP with it for provenance.")
        rows = [dict(fault, **labels) for fault in frames["faults"]]
        fields = ["id", "fault_type", "module_id", "row", "array", "module", "severity", "cell_ids", "module_bbox", *labels]
        st.download_button("DOWNLOAD FAULT CSV", csv_bytes(rows, fields), file_name="pv_faults.csv",
                           mime="text/csv", on_click="ignore")
    st.caption("Session data is temporary. Download your files before closing the tab.")


def prepare_case(ns,mode,case,options):
    def action():
        if mode=='Real Farm' and case['Scenario stage']!='Healthy':
            required=2 if case['FAR observable code']=='Multiple SingleHotSpot observations' else 1
            if len(options.get('modules',[]))<required:raise ValueError(f'Select at least {required} target module(s) for this case.')
        from pv_data_collection_prepare import prepare_generated, prepare_real, restore
        st = ns["st"]
        state = st.session_state
        undo_keys = ("pv_dc_original_simulator", "pv_dc_before_preparation")
        saved = {key: state[key] for key in (*undo_keys, "pv_dc_active_case") if key in state}
        result = (prepare_generated if mode == "Generated" else prepare_real)(ns, case, options)
        try:
            exp = _capture(ns, mode, new=True, public=True)
        except Exception:
            previous = state["pv_dc_before_preparation"]
            st.query_params.clear()
            restore(ns, previous)
            state.pop("pv_dc_active_case", None)
            if "pv_dc_active_case" in saved:
                state["pv_dc_active_case"] = saved["pv_dc_active_case"]
            raise
        finally:
            for key in undo_keys:
                state.pop(key, None)
                if key in saved:
                    state[key] = saved[key]
        exp['case_id']=case['Case ID'];exp['planned_case']=deepcopy(case);exp['preparation']=result
        rows=ns['st'].session_state.setdefault('public_collection_results',[])
        rows.append({'Case ID':case['Case ID'],'Mode':mode,'Result':result['status'],'Source':exp['revisions'][-1]['source']['identity'],
            'Fault IDs':','.join(f['id'] for f in exp['revisions'][-1]['faults']),'Experiment ID':exp['experiment_id']})
    _error(ns,action)


def collection(ns,mode):
    st=ns['st'];from pv_data_collection import _load_cases
    cases=[c for c in _load_cases() if c['Source mode']==mode]
    priorities=list(dict.fromkeys(c['Priority'] for c in cases))
    chosen=st.multiselect('Priority',priorities,default=priorities,key='public_priorities_'+mode)
    filtered=[c for c in cases if c['Priority'] in chosen]
    if not filtered:st.info('Select at least one priority to find a planned case.');return
    byid={c['Case ID']:c for c in filtered}
    cid=st.selectbox('Test case',list(byid),format_func=lambda i:f"{i} · {byid[i]['Planned scenario']}",key='public_case_'+mode)
    case=byid[cid];options=configuration(ns,mode)
    if mode=='Real Farm':
        if not options.get('source'):scene_required(st,mode,'Load the photograph intended for this collection case.');return
        if case['Scenario stage']!='Healthy':
            state=st.session_state['real_farm_state'];image=st.session_state['real_farm_image']
            modules=ns['real_farm_camera_candidates'](state,image)[1];ids=[m['module_id'] for m in modules]
            required=2 if case['FAR observable code']=='Multiple SingleHotSpot observations' else 1
            options['modules']=st.multiselect('Target modules',ids,default=ids[:required],key='public_case_modules_'+cid+'_'+str(options.get('source')))
            if not options['modules']:st.info('Select a target module.');return
    if st.button("PREPARE SCENARIO", type="primary"):
        run_operation(ns, lambda: prepare_case(ns, mode, case, options), pending="Preparing the collection scenario…",
                      complete="Scenario prepared", failed="Scenario could not be prepared",
                      next_action="Check the selected case and scene, then try again.")
    results=[r for r in st.session_state.get('public_collection_results',[]) if r['Mode']==mode]
    st.markdown('#### Prepared cases')
    if results:
        st.dataframe(results,hide_index=True,use_container_width=True)
        st.download_button('DOWNLOAD COLLECTION LOG',csv_bytes(results,list(results[0])),file_name='pv_collection.csv',mime='text/csv',on_click='ignore')
    else:
        st.caption('Cases will appear here after you prepare them.')
    st.download_button('DOWNLOAD CASE CATALOG',Path(__file__).with_name('pv_data_collection_cases.csv').read_bytes(),file_name='pv_cases.csv',mime='text/csv',on_click='ignore')



def show_scene_status(ns, mode):
    st = ns["st"]
    active = loaded_scene(st, mode)
    if active:
        revision = active["revisions"][-1]
        source = source_label(ns, mode, revision["source"])
        count = len(revision["faults"])
        detail = f"{count} simulated fault{'s' if count != 1 else ''} · Revision {revision['revision']}"
        if mode == "Generated":
            detail = f"{revision['source']['rows']} × {revision['source']['columns']} layout · {detail}"
    else:
        source = "No farm loaded"
        detail = "Choose a source in Scene Setup"
    st.html(f'<div class="pv-scene-status" role="status"><span>Current scene</span>'
            f'<strong>{escape(source)}</strong><span>{escape(detail)}</span></div>')


def render_public_app(ns):
    st = ns["st"]
    st.html(Path(__file__).with_name("pv_public_style.css"))
    with st.sidebar:
        st.markdown("### PV Fault Tool")
        st.caption("Solar panel fault simulation")
        mode = st.radio("Source type", ["Generated PV Farm", "Real PV Farm"],
                        index=1 if st.query_params.get("base_source") == "real_farm" else 0, key="public_mode")
        mode = "Generated" if mode == "Generated PV Farm" else "Real Farm"
        st.divider()
        section_key = "public_section_" + mode
        last_key = "public_last_section_" + mode
        default = st.session_state.get(last_key)
        if "public_workflow_started" not in st.session_state:
            default = st.query_params.get("section")
        if default not in SECTIONS:
            default = SECTIONS[0]
        section = st.radio("Workflow", SECTIONS, index=SECTIONS.index(default), key=section_key)
        st.session_state[last_key] = section
        st.session_state["public_workflow_started"] = True

    for source_mode in ("Generated", "Real Farm"):
        if section != "Presentation" or source_mode != mode:
            st.session_state.pop("pv_scene_presentation_" + source_mode, None)

    # Retain the Real Farm memory safeguard for reproducible Generated caches.
    if mode == "Generated":
        st.session_state.pop("real_farm_generated_cache_released", None)
    elif not st.session_state.get("real_farm_generated_cache_released"):
        for name in ("cached_native_thermal_master", "cached_solar_render_thermal_base", "cached_module_field_thermal_scene"):
            cached = ns.get(name)
            if cached is not None and hasattr(cached, "clear"):
                cached.clear()
        st.session_state["real_farm_generated_cache_released"] = True

    values = {"base_source": "generated" if mode == "Generated" else "real_farm", "section": section}
    for key, value in values.items():
        if st.query_params.get(key) != value:
            st.query_params[key] = value

    index = SECTIONS.index(section)
    st.html(f'<div class="pv-step">Step {index + 1} of {len(SECTIONS)} · {escape(mode)}</div>')
    st.title("Data Collection" if section == "DATA COLLECTION" else section, anchor=False)
    st.markdown(GUIDANCE[index])
    scene_status = st.empty()
    try:
        if section == "Scene Setup":
            source_setup(ns, mode)
        elif not loaded_scene(st, mode):
            source = "a photograph" if mode == "Real Farm" else "a generated farm"
            scene_required(st, mode, f"Load {source} in Scene Setup before using this step.")
        elif section == "Layout":
            layout(ns, mode)
        elif section == "Faults":
            faults(ns, mode)
        elif section == "DATA COLLECTION":
            collection(ns, mode)
        else:
            frames = frames_if_ready(ns, mode)
            if frames is not None:
                if section == "Presentation":
                    saved = st.session_state.get("pv_scene_presentation_" + mode)
                    if not saved or saved[0] != frames["signature"]:
                        saved = (frames["signature"], presentation_payload(ns, frames))
                        st.session_state["pv_scene_presentation_" + mode] = saved
                    st.caption("Use Far for the whole scene. Choose Close or select a fault box for a module close-up.")
                    st.caption(THERMAL_NOTE)
                    show_presentation(ns, saved[1], key=mode)
                elif section == "Review":
                    review(ns, mode, frames)
                elif section == "Export":
                    export(ns, mode, frames)
    except Exception as exc:
        message = operation_error(ns, exc)
        st.error(f"{message}\n\nReturn to Scene Setup to try a different source or adjust the scene.")
    with scene_status.container():
        show_scene_status(ns, mode)
    if not loaded_scene(st, mode):
        if section == "Scene Setup":
            st.caption("Load the farm to continue to Layout.")
        return
    st.divider()
    back, forward = st.columns(2)
    if index:
        previous = SECTIONS[index - 1]
        back.button(f"Back to {previous}", on_click=go_to, args=(st, mode, previous))
    if index + 1 < len(SECTIONS):
        following = SECTIONS[index + 1]
        label = "Data Collection" if following == "DATA COLLECTION" else following
        forward.button(f"Continue to {label}", on_click=go_to, args=(st, mode, following))
