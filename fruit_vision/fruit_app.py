"""
Fruit Vision Field App — Multi-fruit analyzer
Run with:  streamlit run fruit_vision/fruit_app.py

Features:
  - Camera input OR file upload
  - Auto-detection (Apple / Banana / Orange) + manual box (all others)
  - Per-fruit color analysis, ripeness, defect detection, harvest recommendation
  - Per-fruit size calibration
  - Batch mode (color + ripeness, no depth — fast)
  - Session log with CSV export
"""

import csv
import io
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch
from ultralytics import YOLO

# ── Local imports ──────────────────────────────────────────────────────────────
_HERE = Path(__file__).parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_ROOT / "metric_depth"))

from fruit_color_pipeline import (  # noqa: E402
    classify_pixels, create_overlay, detect_defects, refine_mask,
)
from fruit_profiles import (  # noqa: E402
    COCO_FRUITS, FRUIT_NAMES, FRUIT_PROFILES,
    get_diameter, get_harvest_rec, get_ripeness, get_size_grade,
)
from pdf_report import generate as generate_pdf  # noqa: E402
from depth_anything_v2.dpt import DepthAnythingV2  # noqa: E402

# ── Constants ──────────────────────────────────────────────────────────────────
CHECKPOINT            = str(_ROOT / "metric_depth/checkpoints/depth_anything_v2_metric_hypersim_vitl.pth")
CALIBRATION_FILE      = str(_ROOT / "metric_depth/calibration/depth_calibration.json")
DIAM_CALIB_FILE       = str(_ROOT / "metric_depth/calibration/diameter_calibration.json")
CUSTOM_APPLE_MODEL    = str(_ROOT / "runs/detect/apple_orchard/weights/best.pt")
CUSTOM_ORANGE_MODEL   = str(_ROOT / "runs/detect/orange_orchard/weights/best.pt")
CUSTOM_MANGO_MODEL    = str(_ROOT / "runs/detect/mango_orchard/weights/best.pt")
CUSTOM_BANANA_MODEL   = str(_ROOT / "runs/detect/banana_orchard/weights/best.pt")
CUSTOM_PEAR_MODEL        = str(_ROOT / "runs/detect/pear_orchard/weights/best.pt")
CUSTOM_STRAWBERRY_MODEL  = str(_ROOT / "runs/detect/strawberry_orchard/weights/best.pt")
CUSTOM_PEACH_MODEL       = str(_ROOT / "runs/detect/peach_orchard/weights/best.pt")


# ── Depth helpers ──────────────────────────────────────────────────────────────
def load_depth_model(checkpoint, encoder="vitl", max_depth=20.0):
    configs = {
        "vits": {"encoder": "vits", "features": 64,  "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
    }
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = DepthAnythingV2(**{**configs[encoder], "max_depth": max_depth})
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model.to(device).eval()


def sanitize_depth(values):
    v = values[np.isfinite(values)]
    return v[v > 0]


def depth_refine_mask(mask, erode_iters=2):
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    if erode_iters <= 0:
        return binary
    kernel = np.ones((5, 5), np.uint8)
    refined = cv2.erode(binary, kernel, iterations=erode_iters)
    return refined if np.count_nonzero(refined) > 0 else binary


def make_depth_vis(depth, mask):
    vals = sanitize_depth(depth[mask > 0])
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if vals.size == 0:
        return out
    lo, hi = float(np.percentile(vals, 5)), float(np.percentile(vals, 95))
    if hi <= lo:
        hi = lo + 1e-6
    region = mask > 0
    norm = np.zeros(depth.shape, np.uint8)
    norm[region] = ((np.clip(depth[region], lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)
    vis = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    vis[~region] = 0
    return vis


# ── YOLO & mask helpers ────────────────────────────────────────────────────────
@st.cache_resource
def get_coco_model():
    return YOLO("yolov8n.pt")


@st.cache_resource
def get_custom_apple_model():
    return YOLO(CUSTOM_APPLE_MODEL)

@st.cache_resource
def get_custom_orange_model():
    return YOLO(CUSTOM_ORANGE_MODEL)

@st.cache_resource
def get_custom_mango_model():
    return YOLO(CUSTOM_MANGO_MODEL)

@st.cache_resource
def get_custom_banana_model():
    return YOLO(CUSTOM_BANANA_MODEL)

@st.cache_resource
def get_custom_pear_model():
    return YOLO(CUSTOM_PEAR_MODEL)

@st.cache_resource
def get_custom_strawberry_model():
    return YOLO(CUSTOM_STRAWBERRY_MODEL)

@st.cache_resource
def get_custom_peach_model():
    return YOLO(CUSTOM_PEACH_MODEL)


def _pick_model(coco_class):
    if coco_class == "apple"       and os.path.exists(CUSTOM_APPLE_MODEL):
        return get_custom_apple_model(), True
    if coco_class == "orange"      and os.path.exists(CUSTOM_ORANGE_MODEL):
        return get_custom_orange_model(), True
    if coco_class == "mango"       and os.path.exists(CUSTOM_MANGO_MODEL):
        return get_custom_mango_model(), True
    if coco_class == "banana"      and os.path.exists(CUSTOM_BANANA_MODEL):
        return get_custom_banana_model(), True
    if coco_class == "pear"        and os.path.exists(CUSTOM_PEAR_MODEL):
        return get_custom_pear_model(), True
    if coco_class == "strawberry"  and os.path.exists(CUSTOM_STRAWBERRY_MODEL):
        return get_custom_strawberry_model(), True
    if coco_class == "peach"       and os.path.exists(CUSTOM_PEACH_MODEL):
        return get_custom_peach_model(), True
    return get_coco_model(), False


@st.cache_data(show_spinner=False)
def detect_fruit(image_bytes, coco_class):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    model, use_custom = _pick_model(coco_class)
    dets = []
    for r in model(img, verbose=False):
        for box in r.boxes:
            cls_name = model.names[int(box.cls)].lower()
            if use_custom or cls_name == coco_class.lower():
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                dets.append({"x": x1, "y": y1, "width": x2-x1, "height": y2-y1, "conf": float(box.conf)})
    return sorted(dets, key=lambda d: d["conf"], reverse=True)


@st.cache_data(show_spinner=False)
def build_mask(image_bytes, x, y, width, height):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    h_img, w_img = img.shape[:2]
    x = max(0, x); y = max(0, y)
    width = min(width, w_img - x); height = min(height, h_img - y)
    gc = np.zeros(img.shape[:2], np.uint8)
    bgd = np.zeros((1, 65), np.float64); fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, gc, (x, y, width, height), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    result = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    k = np.ones((5, 5), np.uint8)
    result = cv2.morphologyEx(result, cv2.MORPH_OPEN, k)
    result = cv2.morphologyEx(result, cv2.MORPH_CLOSE, k)
    if np.count_nonzero(result) < 100:
        result = np.zeros(img.shape[:2], np.uint8)
        result[y:y+height, x:x+width] = 255
    return result


def session_to_csv(log):
    if not log:
        return b""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(log[0].keys()))
    writer.writeheader(); writer.writerows(log)
    return buf.getvalue().encode()


# ── Cached models ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_depth_model():
    return load_depth_model(CHECKPOINT)


@st.cache_data
def get_calibration():
    with open(CALIBRATION_FILE) as f:
        d = json.load(f)
    return float(d["scale"]), float(d["offset"])


@st.cache_data
def get_diam_calibration():
    with open(DIAM_CALIB_FILE) as f:
        d = json.load(f)
    return {"scale": float(d["scale"]), "offset": float(d["offset"]),
            "mae_cm": float(d["mae_cm"]), "samples": int(d["samples"])}


# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Fruit Vision Field App", page_icon="🍓", layout="wide")

if "session_log" not in st.session_state:
    st.session_state.session_log = []

st.title("🍓 Fruit Vision — Multi-Fruit Field Analyzer")

# ── Load models ────────────────────────────────────────────────────────────────
with st.spinner("Loading depth model (first run only)..."):
    depth_model = get_depth_model()

cal_scale, cal_offset = get_calibration()
diam_cal = get_diam_calibration()

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    st.subheader("Fruit selection")
    fruit_name = st.selectbox(
        "Which fruit?",
        FRUIT_NAMES,
        format_func=lambda n: f"{FRUIT_PROFILES[n]['emoji']} {n}",
    )
    profile = FRUIT_PROFILES[fruit_name]
    coco_class = profile.get("coco_class")

    if fruit_name not in COCO_FRUITS:
        st.info(f"Auto-detection not available for {fruit_name} yet. Use manual box.")

    st.divider()
    st.subheader("Color analysis")
    blur_size    = st.slider("Blur size",        1, 21, 5, step=2)
    erode_kernel = st.slider("Erode kernel",     0, 15, 0)
    trim_bottom  = st.slider("Trim bottom %",    0.0, 0.30, 0.0, step=0.01)
    min_sat      = st.slider("Min saturation",   0, 80, 10)
    min_val      = st.slider("Min value",        0, 80, 25)

    st.subheader("Depth mask")
    depth_erode = st.slider("Depth mask erosion", 0, 5, 2)

    st.divider()
    _custom_paths = {
        "Apple":      CUSTOM_APPLE_MODEL,
        "Orange":     CUSTOM_ORANGE_MODEL,
        "Mango":      CUSTOM_MANGO_MODEL,
        "Banana":     CUSTOM_BANANA_MODEL,
        "Pear":       CUSTOM_PEAR_MODEL,
        "Strawberry": CUSTOM_STRAWBERRY_MODEL,
        "Peach":      CUSTOM_PEACH_MODEL,
    }
    if fruit_name in _custom_paths and os.path.exists(_custom_paths[fruit_name]):
        st.success(f"Detection: Custom {fruit_name} model")
    elif coco_class:
        st.info(f"Detection: COCO yolov8n  ({fruit_name})")
    else:
        st.warning("Detection: manual box (no auto-detect)")
    st.caption(f"Depth cal: scale={cal_scale:.4f}, offset={cal_offset:.4f}")
    st.caption(f"Diameter cal: MAE={diam_cal['mae_cm']:.2f} cm  |  {fruit_name} scale={profile['diam_scale']:.2f}×")
    if profile.get("depth_calib_note"):
        st.warning(profile["depth_calib_note"])

    # ── GPS location ───────────────────────────────────────────────────────────
    st.divider()
    st.subheader("📍 GPS Location")

    if "location" in st.session_state:
        loc = st.session_state.location
        st.success(f"{loc['lat']:.5f}° N,  {abs(loc['lng']):.5f}° {'W' if loc['lng'] < 0 else 'E'}")
        if st.button("Clear location", key="clear_loc"):
            del st.session_state.location
            st.rerun()
    else:
        # Auto-detect via browser
        try:
            from streamlit_js_eval import get_geolocation
            if st.button("📍 Get my GPS location", key="get_loc"):
                st.session_state._fetch_loc = True

            if st.session_state.get("_fetch_loc"):
                loc_data = get_geolocation()
                if loc_data and "coords" in loc_data:
                    st.session_state.location = {
                        "lat":      loc_data["coords"]["latitude"],
                        "lng":      loc_data["coords"]["longitude"],
                        "accuracy": loc_data["coords"].get("accuracy"),
                    }
                    st.session_state._fetch_loc = False
                    st.rerun()
        except ImportError:
            pass

        # Manual fallback
        with st.expander("Enter GPS manually"):
            lat_in = st.number_input("Latitude",  -90.0,  90.0,  0.0, format="%.6f")
            lng_in = st.number_input("Longitude", -180.0, 180.0, 0.0, format="%.6f")
            if st.button("Set location", key="set_loc"):
                st.session_state.location = {"lat": lat_in, "lng": lng_in, "accuracy": None}
                st.rerun()

# ── Shared derived values (used by both tabs) ──────────────────────────────────
color_rules = profile["color_rules"]

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab_single, tab_batch = st.tabs(["📸 Single Fruit", "📦 Batch Analysis"])

# ══════════════════════════════════════════════════════════════════════════════
# SINGLE FRUIT TAB
def _render_single_tab():
    st.subheader("Input")

    input_mode = st.radio("Input method", ["📁 Upload file", "📷 Camera"], horizontal=True)

    _raw = None
    uploaded = None
    if input_mode == "📷 Camera":
        cam = st.camera_input(f"Point camera at a {fruit_name} and capture")
        if cam:
            _raw = cam.read()
    else:
        uploaded = st.file_uploader(
            f"Upload a {fruit_name} image (JPG/PNG)", type=["jpg", "jpeg", "png"],
            key="single_upload"
        )
        if uploaded:
            _raw = uploaded.read()

    if not _raw:
        st.info("Capture or upload an image above to get started.")
        return

    file_bytes = np.frombuffer(_raw, np.uint8)
    image_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not decode image.")
        return

    h, w = image_bgr.shape[:2]

    # ── Detection ──────────────────────────────────────────────────────────────
    st.subheader("Step 1 — Detection")
    best = None

    if coco_class:
        with st.spinner(f"Auto-detecting {fruit_name}..."):
            detections = detect_fruit(_raw, coco_class)
        if detections:
            best = detections[0]
            if len(detections) > 1:
                idx = st.selectbox(
                    f"{len(detections)} found — select one:",
                    range(len(detections)),
                    format_func=lambda i: f"{fruit_name} {i+1} ({detections[i]['conf']:.0%})",
                )
                best = detections[idx]
            else:
                st.success(f"{fruit_name} detected — {best['conf']:.0%} confidence.")
        else:
            st.warning("Not detected automatically. Use manual box below.")
    else:
        st.info("Draw a bounding box around the fruit using the controls below.")

    preview = image_bgr.copy()
    if best:
        thick = max(8, w // 300)
        cv2.rectangle(preview, (best["x"], best["y"]),
                      (best["x"]+best["width"], best["y"]+best["height"]), (0, 255, 0), thick)
    st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
             caption=f"{w}×{h} px", use_container_width=True)

    with st.expander("Adjust bounding box" if best else "Manual bounding box (required)", expanded=not bool(best)):
        c1, c2, c3, c4 = st.columns(4)
        bx = int(c1.number_input("X",      0, w-1, best["x"]      if best else w//4))
        by = int(c2.number_input("Y",      0, h-1, best["y"]      if best else h//4))
        bw = int(c3.number_input("Width",  1, w,   best["width"]  if best else w//2))
        bh = int(c4.number_input("Height", 1, h,   best["height"] if best else h//2))
        best = {"x": bx, "y": by, "width": bw, "height": bh}

    with st.spinner("Refining fruit mask..."):
        mask = build_mask(_raw, best["x"], best["y"], best["width"], best["height"])

    if np.count_nonzero(mask) < 50:
        st.error("Mask is empty — adjust the bounding box.")
        return
    st.caption(f"Mask: {np.count_nonzero(mask):,} pixels")

    # ── Color analysis ─────────────────────────────────────────────────────────
    color_mask = refine_mask(mask, erode_kernel=erode_kernel, trim_bottom_pct=trim_bottom)

    try:
        color_result = classify_pixels(image_bgr=image_bgr, mask=color_mask,
                                       color_rules=color_rules, blur_size=blur_size,
                                       min_saturation=min_sat, min_value=min_val)
    except ValueError as exc:
        st.error(str(exc))
        return

    overlay_rgb = cv2.cvtColor(
        create_overlay(image_bgr, color_mask, color_result["debug_masks"], color_rules),
        cv2.COLOR_BGR2RGB,
    )

    # ── Defect detection ───────────────────────────────────────────────────────
    defects = detect_defects(image_bgr, mask)

    # ── Depth inference ────────────────────────────────────────────────────────
    with st.spinner("Running metric depth estimation..."):
        depth_meters = depth_model.infer_image(image_bgr, 518)

    dh, dw = depth_meters.shape[:2]
    d_mask = depth_refine_mask(
        cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST) if (dh, dw) != (h, w) else mask,
        erode_iters=depth_erode,
    )
    depth_vis_rgb = cv2.cvtColor(make_depth_vis(depth_meters, d_mask), cv2.COLOR_BGR2RGB)

    # ── Results ────────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Step 2 — Results")

    col_color, col_depth = st.columns(2)
    with col_color:
        st.subheader("Color Overlay")
        st.image(overlay_rgb, use_container_width=True)
    with col_depth:
        st.subheader("Depth Map (masked)")
        st.image(depth_vis_rgb, use_container_width=True)

    # ── Key metrics row ────────────────────────────────────────────────────────
    st.divider()
    pcts     = color_result["percentages"]
    counts   = color_result["counts"]
    ripeness = get_ripeness(pcts, fruit_name)
    harvest_title, harvest_desc = get_harvest_rec(ripeness)

    depth_vals  = sanitize_depth(depth_meters[d_mask > 0])
    diameter_cm = None
    distance_cm = None
    size_code   = "?"
    size_label  = "-"

    if depth_vals.size >= 10:
        p05   = float(np.percentile(depth_vals, 5))
        med   = float(np.median(depth_vals))
        p95   = float(np.percentile(depth_vals, 95))
        distance_cm = (cal_scale * med + cal_offset) * 100.0
        raw_diff_cm = (p95 - p05) * cal_scale * 100.0
        diameter_cm = get_diameter(raw_diff_cm, diam_cal, fruit_name)
        size_code, size_label = get_size_grade(diameter_cm, fruit_name)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(f"{profile['emoji']} Ripeness", ripeness)
    m2.metric("Harvest", harvest_title, harvest_desc)
    m3.metric("Size Grade", size_code, size_label)
    m4.metric("Diameter", f"{diameter_cm:.1f} cm" if diameter_cm else "-")
    m5.metric("Distance", f"{distance_cm:.1f} cm" if distance_cm else "-")

    # ── Quality / defect row ───────────────────────────────────────────────────
    st.divider()
    st.subheader("Quality Assessment")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Quality Grade", defects["grade"], defects["description"])
    q2.metric("Defect area",   f"{defects['defect_pct']:.1f}%")
    q3.metric("Bruising",      f"{defects['bruise_pct']:.1f}%")
    q4.metric("Brown spots",   f"{defects['brown_pct']:.1f}%")

    # ── Color breakdown ────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Color Breakdown")
    cols = st.columns(len(color_rules) + 1)
    for i, (name, cfg) in enumerate(color_rules.items()):
        cols[i].metric(cfg["label"], f"{pcts.get(name,0):.1f}%", f"{counts.get(name,0):,} px")
    cols[-1].metric("Other", f"{pcts.get('other',0):.1f}%")
    st.bar_chart({cfg["label"]: pcts.get(name, 0) for name, cfg in color_rules.items()})

    # ── Log button ─────────────────────────────────────────────────────────────
    st.divider()
    entry_no = len(st.session_state.session_log) + 1
    if st.button(f"Log {fruit_name} #{entry_no} to session", type="primary"):
        entry = {
            "no": entry_no, "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "fruit": fruit_name,
            "image": (uploaded.name if uploaded else "camera"),
            "ripeness": ripeness, "harvest": harvest_title,
            "quality_grade": defects["grade"], "defect_pct": defects["defect_pct"],
            "size_grade": size_code,
            "diameter_cm": round(diameter_cm, 1) if diameter_cm else None,
            "distance_cm": round(distance_cm, 1) if distance_cm else None,
        }
        for name, cfg in color_rules.items():
            entry[f"{cfg['label'].lower()}_pct"] = round(pcts.get(name, 0), 1)
        st.session_state.session_log.append(entry)
        st.success(f"{fruit_name} #{entry_no} logged.")

    # ── Downloads ──────────────────────────────────────────────────────────────
    st.divider()
    dl1, dl2, dl3 = st.columns(3)
    ok1, buf1 = cv2.imencode(".png", cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
    if ok1:
        dl1.download_button("Download color overlay", buf1.tobytes(), "color_overlay.png", "image/png")
    ok2, buf2 = cv2.imencode(".png", cv2.cvtColor(depth_vis_rgb, cv2.COLOR_RGB2BGR))
    if ok2:
        dl2.download_button("Download depth map", buf2.tobytes(), "depth_map.png", "image/png")

    # ── PDF Report ─────────────────────────────────────────────────────────────
    img_filename = uploaded.name if uploaded else "camera"

    with st.spinner("Building PDF report..."):
        pdf_bytes = generate_pdf(
            fruit_name=fruit_name,
            image_bgr=image_bgr,
            overlay_rgb=overlay_rgb,
            pcts=pcts,
            color_rules=color_rules,
            ripeness=ripeness,
            harvest_title=harvest_title,
            harvest_desc=harvest_desc,
            defects=defects,
            diameter_cm=diameter_cm,
            distance_cm=distance_cm,
            size_code=size_code,
            size_label=size_label,
            location=st.session_state.get("location"),
            image_filename=img_filename,
        )

    pdf_name = f"fruit_report_{fruit_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    dl3.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=pdf_name,
        mime="application/pdf",
        type="primary",
    )


# ══════════════════════════════════════════════════════════════════════════════
with tab_single:
    _render_single_tab()


# ══════════════════════════════════════════════════════════════════════════════
# BATCH ANALYSIS TAB
# ══════════════════════════════════════════════════════════════════════════════
with tab_batch:
    st.subheader(f"Batch Analysis — {profile['emoji']} {fruit_name}")
    st.caption("Upload multiple images at once. Depth estimation is skipped for speed — color and ripeness only.")

    batch_files = st.file_uploader(
        f"Upload {fruit_name} images", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True, key="batch_upload"
    )

    if not batch_files:
        st.info("Upload multiple images above to analyze them all at once.")
    else:
        if st.button(f"Analyze {len(batch_files)} images", type="primary"):
            batch_results = []
            prog = st.progress(0, text="Starting...")

            for i, f in enumerate(batch_files):
                prog.progress((i + 1) / len(batch_files), text=f"Analyzing {f.name}...")
                raw = f.read()
                img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img_bgr is None:
                    batch_results.append({"image": f.name, "error": "Could not decode"})
                    continue

                bh_img, bw_img = img_bgr.shape[:2]
                box = None

                # Try auto-detection for COCO fruits
                if coco_class:
                    dets = detect_fruit(raw, coco_class)
                    if dets:
                        box = dets[0]

                if box is None:
                    box = {"x": bw_img//4, "y": bh_img//4,
                           "width": bw_img//2, "height": bh_img//2}

                b_mask = build_mask(raw, box["x"], box["y"], box["width"], box["height"])
                if np.count_nonzero(b_mask) < 50:
                    batch_results.append({"image": f.name, "error": "Empty mask — fruit not found"})
                    continue

                b_color_mask = refine_mask(b_mask, erode_kernel=erode_kernel, trim_bottom_pct=trim_bottom)
                try:
                    b_color = classify_pixels(
                        image_bgr=img_bgr, mask=b_color_mask, color_rules=color_rules,
                        blur_size=blur_size, min_saturation=min_sat, min_value=min_val,
                    )
                except ValueError:
                    batch_results.append({"image": f.name, "error": "Color analysis failed"})
                    continue

                b_pcts    = b_color["percentages"]
                b_defects = detect_defects(img_bgr, b_mask)
                b_ripe    = get_ripeness(b_pcts, fruit_name)
                b_harvest, _ = get_harvest_rec(b_ripe)

                row = {
                    "image":         f.name,
                    "ripeness":      b_ripe,
                    "harvest":       b_harvest,
                    "quality_grade": b_defects["grade"],
                    "defect_pct":    b_defects["defect_pct"],
                }
                for name, cfg in color_rules.items():
                    row[f"{cfg['label'].lower()}_pct"] = round(b_pcts.get(name, 0), 1)
                batch_results.append(row)

            prog.empty()

            if batch_results:
                st.success(f"Done — {len(batch_results)} images analyzed.")
                st.dataframe(batch_results, use_container_width=True, hide_index=True)

                # Summary stats
                valid = [r for r in batch_results if "error" not in r]
                if valid:
                    st.divider()
                    st.subheader("Summary")
                    from collections import Counter
                    ripe_counts = Counter(r["ripeness"] for r in valid)
                    grade_counts = Counter(r["quality_grade"] for r in valid)
                    s1, s2 = st.columns(2)
                    s1.write("**Ripeness breakdown**")
                    s1.bar_chart(dict(ripe_counts))
                    s2.write("**Quality grade breakdown**")
                    s2.bar_chart(dict(grade_counts))

                buf = io.StringIO()
                if batch_results:
                    writer = csv.DictWriter(buf, fieldnames=list(batch_results[0].keys()))
                    writer.writeheader(); writer.writerows(batch_results)
                st.download_button(
                    f"Export batch CSV ({len(batch_results)} rows)",
                    data=buf.getvalue().encode(),
                    file_name=f"batch_{fruit_name.lower()}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )


# ══════════════════════════════════════════════════════════════════════════════
# SESSION LOG (shared across tabs)
# ══════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("Session Log")

if not st.session_state.session_log:
    st.info("No fruits logged yet. Analyze a fruit in the Single Fruit tab and click 'Log to session'.")
else:
    st.dataframe(st.session_state.session_log, use_container_width=True, hide_index=True)
    lc1, lc2 = st.columns(2)
    lc1.download_button(
        f"Export session CSV ({len(st.session_state.session_log)} entries)",
        data=session_to_csv(st.session_state.session_log),
        file_name=f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
    )
    if lc2.button("Clear session log"):
        st.session_state.session_log = []
        st.rerun()
