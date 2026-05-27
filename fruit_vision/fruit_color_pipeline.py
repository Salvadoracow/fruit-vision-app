"""
Generic color classifier — works with any fruit color rules from fruit_profiles.py.
Replaces the apple-specific classifier in apple_color_pipeline.py.
"""

import cv2
import numpy as np


def smooth_image(image_bgr: np.ndarray, blur_size: int) -> np.ndarray:
    if blur_size <= 1:
        return image_bgr
    k = blur_size if blur_size % 2 == 1 else blur_size + 1
    return cv2.GaussianBlur(image_bgr, (k, k), 0)


def refine_mask(mask: np.ndarray, erode_kernel: int = 0, trim_bottom_pct: float = 0.0) -> np.ndarray:
    refined = mask.copy()
    if erode_kernel > 0:
        k = np.ones((erode_kernel, erode_kernel), dtype=np.uint8)
        refined = cv2.erode(refined, k, iterations=1)
    if trim_bottom_pct > 0:
        ys, _ = np.where(refined > 0)
        if len(ys):
            top, bottom = int(ys.min()), int(ys.max())
            trim = int(round(bottom - (bottom - top + 1) * trim_bottom_pct))
            refined[trim:bottom + 1, :] = 0
    return refined


def _hue_dist(hue_array: np.ndarray, center: float) -> np.ndarray:
    """Circular distance on the [0, 179] OpenCV hue wheel."""
    d = np.abs(hue_array.astype(np.float32) - center)
    return np.minimum(d, 180.0 - d)


def classify_pixels(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    color_rules: dict,
    blur_size: int = 5,
    min_saturation: int = 10,
    min_value: int = 25,
) -> dict:
    """
    Classify pixels inside `mask` according to `color_rules`.

    color_rules format (from fruit_profiles.py):
        {
          "red": {
              "ranges": [{"low": [H,S,V], "high": [H,S,V]}, ...],
              "hue_center": float,   # used for tie-breaking
              ...
          },
          ...
        }

    Returns dict with keys: total_pixels, counts, percentages, debug_masks.
    """
    img = smooth_image(image_bgr, blur_size)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    inside = mask > 0
    total = int(np.count_nonzero(inside))
    if total == 0:
        raise ValueError("Mask is empty — no pixels to analyze.")

    # Build binary mask for each color from its HSV ranges
    raw_masks: dict[str, np.ndarray] = {}
    for name, cfg in color_rules.items():
        m = np.zeros(mask.shape, np.uint8)
        for r in cfg["ranges"]:
            lo = np.array(r["low"],  dtype=np.uint8)
            hi = np.array(r["high"], dtype=np.uint8)
            m = cv2.bitwise_or(m, cv2.inRange(hsv, lo, hi))
        raw_masks[name] = m

    # Pixels that match at least one color range
    any_match = np.zeros(mask.shape, bool)
    for m in raw_masks.values():
        any_match |= m > 0

    valid = inside & any_match & (s_ch >= min_saturation) & (v_ch >= min_value)

    # For each valid pixel, assign the color whose hue_center is closest
    names = list(color_rules.keys())
    centers = [color_rules[n]["hue_center"] for n in names]
    dist_stack = np.stack([_hue_dist(h_ch, c) for c in centers], axis=0)
    best_idx = np.argmin(dist_stack, axis=0)

    labels = np.full(mask.shape, "other", dtype=object)
    for i, name in enumerate(names):
        labels[valid & (best_idx == i)] = name

    counts: dict[str, int] = {}
    percentages: dict[str, float] = {}
    debug_masks: dict[str, np.ndarray] = {}
    for name in names:
        cm = (labels == name).astype(np.uint8) * 255
        debug_masks[name] = cm
        c = int(np.count_nonzero(cm))
        counts[name] = c
        percentages[name] = 100.0 * c / total

    other_c = total - sum(counts.values())
    percentages["other"] = 100.0 * other_c / total

    return {
        "total_pixels": total,
        "counts": counts,
        "percentages": percentages,
        "debug_masks": debug_masks,
    }


def detect_defects(image_bgr: np.ndarray, mask: np.ndarray) -> dict:
    """
    Detect visual defects (bruising, brown rot) inside the fruit mask.
    Returns defect percentages and a quality grade A–D.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    inside = mask > 0
    total = int(np.count_nonzero(inside))
    if total == 0:
        return {"defect_pct": 0.0, "bruise_pct": 0.0, "brown_pct": 0.0,
                "grade": "N/A", "description": "No mask"}

    # Bruising: very dark pixels with some saturation (not just shadow)
    bruise = inside & (v_ch < 50) & (s_ch > 20)
    bruise_pct = 100.0 * int(np.count_nonzero(bruise)) / total

    # Brown rot / soft spots: brownish hue, moderate saturation, mid-low value
    brown_lo = np.array([8,  40,  40], np.uint8)
    brown_hi = np.array([22, 170, 150], np.uint8)
    brown_px  = inside & (cv2.inRange(hsv, brown_lo, brown_hi) > 0)
    brown_pct = 100.0 * int(np.count_nonzero(brown_px)) / total

    defect_pct = min(100.0, bruise_pct + brown_pct)

    if defect_pct < 3:
        grade, desc = "A", "No visible defects"
    elif defect_pct < 10:
        grade, desc = "B", "Minor defects"
    elif defect_pct < 25:
        grade, desc = "C", "Moderate defects"
    else:
        grade, desc = "D", "Significant defects — consider rejecting"

    return {
        "defect_pct": round(defect_pct, 1),
        "bruise_pct": round(bruise_pct, 1),
        "brown_pct":  round(brown_pct,  1),
        "grade":      grade,
        "description": desc,
    }


def create_overlay(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    debug_masks: dict,
    color_rules: dict,
) -> np.ndarray:
    overlay = np.zeros_like(image_bgr)
    for name, cm in debug_masks.items():
        bgr = color_rules[name].get("display_bgr", (128, 128, 128))
        overlay[cm > 0] = bgr
    overlay = cv2.bitwise_and(overlay, overlay, mask=mask)
    return cv2.addWeighted(image_bgr, 1.0, overlay, 0.6, 0)
