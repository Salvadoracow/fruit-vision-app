"""
Per-fruit configuration: color rules, ripeness logic, size grades.
Fruits supported: Apple, Banana, Orange, Pear, Peach, Strawberry, Mango.
(Blueberry and Cherry excluded — too small for reliable depth-based sizing.)
"""

_HARVEST = {
    "Overripe": ("Harvest immediately",  "Past peak — use or sell today"),
    "Ripe":     ("Ready now",            "Harvest today for best quality"),
    "Turning":  ("Harvest in 1–3 days",  "Approaching peak — monitor closely"),
    "Unripe":   ("Not ready yet",        "Wait 5–10 days depending on conditions"),
    "Mixed":    ("Monitor closely",      "Mixed signals — check again in 1–2 days"),
}

def get_harvest_rec(ripeness: str) -> tuple[str, str]:
    return _HARVEST.get(ripeness, ("Unknown", ""))


FRUIT_PROFILES = {
    "Apple": {
        "emoji": "🍎",
        "coco_class": "apple",
        "diam_scale": 1.0,
        "color_rules": {
            "red": {
                "ranges": [
                    {"low": [0,  50, 40], "high": [10,  255, 255]},
                    {"low": [165, 50, 40], "high": [179, 255, 255]},
                ],
                "hue_center": 0,
                "display_bgr": (0, 0, 220),
                "label": "Red",
            },
            "yellow": {
                "ranges": [{"low": [12, 30, 60], "high": [38, 255, 255]}],
                "hue_center": 25,
                "display_bgr": (0, 220, 220),
                "label": "Yellow",
            },
            "green": {
                "ranges": [{"low": [38, 30, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
        },
        "ripeness_fn": lambda p: (
            "Ripe"    if p.get("red",   0) >= 60 else
            "Unripe"  if p.get("green", 0) >= 60 else
            "Turning" if p.get("red",   0) >= 30 else
            "Mixed"
        ),
        "size_grades": [
            (0,   7.0,          "S", "Small  (< 7 cm)"),
            (7.0, 9.0,          "M", "Medium (7–9 cm)"),
            (9.0, float("inf"), "L", "Large  (> 9 cm)"),
        ],
        "depth_calib_note": None,
    },
    "Banana": {
        "emoji": "🍌",
        "coco_class": "banana",
        "diam_scale": 0.70,
        "color_rules": {
            "green": {
                "ranges": [{"low": [38, 30, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
            "yellow": {
                "ranges": [{"low": [18, 80, 100], "high": [38, 255, 255]}],
                "hue_center": 28,
                "display_bgr": (0, 220, 220),
                "label": "Yellow",
            },
            "brown": {
                "ranges": [{"low": [8, 30, 30], "high": [20, 180, 160]}],
                "hue_center": 12,
                "display_bgr": (40, 80, 140),
                "label": "Brown",
            },
        },
        "ripeness_fn": lambda p: (
            "Overripe" if p.get("brown",  0) >= 20 else
            "Ripe"     if p.get("yellow", 0) >= 60 else
            "Unripe"   if p.get("green",  0) >= 50 else
            "Turning"
        ),
        "size_grades": [
            (0,   3.0,          "S", "Small"),
            (3.0, 4.5,          "M", "Medium"),
            (4.5, float("inf"), "L", "Large"),
        ],
        "depth_calib_note": "Diameter proxy is approximate for bananas (calibration fitted on apples).",
    },
    "Orange": {
        "emoji": "🍊",
        "coco_class": "orange",
        "diam_scale": 1.05,
        "color_rules": {
            "orange": {
                "ranges": [{"low": [5, 100, 80], "high": [22, 255, 255]}],
                "hue_center": 13,
                "display_bgr": (0, 140, 255),
                "label": "Orange",
            },
            "green": {
                "ranges": [{"low": [38, 30, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
        },
        "ripeness_fn": lambda p: (
            "Ripe"    if p.get("orange", 0) >= 70 else
            "Unripe"  if p.get("green",  0) >= 50 else
            "Turning"
        ),
        "size_grades": [
            (0,   6.0,          "S", "Small  (< 6 cm)"),
            (6.0, 8.0,          "M", "Medium (6–8 cm)"),
            (8.0, float("inf"), "L", "Large  (> 8 cm)"),
        ],
        "depth_calib_note": None,
    },
    "Pear": {
        "emoji": "🍐",
        "coco_class": None,
        "diam_scale": 0.95,
        "color_rules": {
            "yellow": {
                "ranges": [{"low": [18, 30, 80], "high": [45, 255, 255]}],
                "hue_center": 30,
                "display_bgr": (0, 220, 220),
                "label": "Yellow",
            },
            "green": {
                "ranges": [{"low": [38, 25, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
            "brown": {
                "ranges": [{"low": [8, 20, 30], "high": [22, 160, 150]}],
                "hue_center": 15,
                "display_bgr": (40, 80, 140),
                "label": "Brown/Russet",
            },
        },
        "ripeness_fn": lambda p: (
            "Overripe" if p.get("brown",  0) >= 15 else
            "Ripe"     if p.get("yellow", 0) >= 50 else
            "Unripe"   if p.get("green",  0) >= 60 else
            "Turning"
        ),
        "size_grades": [
            (0,   5.5,          "S", "Small  (< 5.5 cm)"),
            (5.5, 7.0,          "M", "Medium (5.5–7 cm)"),
            (7.0, float("inf"), "L", "Large  (> 7 cm)"),
        ],
        "depth_calib_note": "Auto-detection not available yet — use the manual bounding box.",
    },
    "Peach": {
        "emoji": "🍑",
        "coco_class": None,
        "diam_scale": 1.0,
        "color_rules": {
            "orange_red": {
                "ranges": [
                    {"low": [0,  60, 80], "high": [15,  255, 255]},
                    {"low": [165, 60, 80], "high": [179, 255, 255]},
                ],
                "hue_center": 5,
                "display_bgr": (0, 80, 230),
                "label": "Orange-Red",
            },
            "yellow": {
                "ranges": [{"low": [15, 50, 100], "high": [35, 255, 255]}],
                "hue_center": 25,
                "display_bgr": (0, 220, 220),
                "label": "Yellow",
            },
            "green": {
                "ranges": [{"low": [38, 25, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
        },
        "ripeness_fn": lambda p: (
            "Unripe"  if p.get("green", 0) >= 40 else
            "Ripe"    if (p.get("orange_red", 0) + p.get("yellow", 0)) >= 70 else
            "Turning"
        ),
        "size_grades": [
            (0,   5.0,          "S", "Small  (< 5 cm)"),
            (5.0, 6.5,          "M", "Medium (5–6.5 cm)"),
            (6.5, float("inf"), "L", "Large  (> 6.5 cm)"),
        ],
        "depth_calib_note": "Auto-detection not available yet — use the manual bounding box.",
    },
    "Strawberry": {
        "emoji": "🍓",
        "coco_class": None,
        "diam_scale": 0.75,
        "color_rules": {
            "red": {
                "ranges": [
                    {"low": [0,  80, 60], "high": [10,  255, 255]},
                    {"low": [165, 80, 60], "high": [179, 255, 255]},
                ],
                "hue_center": 0,
                "display_bgr": (0, 0, 220),
                "label": "Red",
            },
            "pink_white": {
                "ranges": [
                    {"low": [0,   10, 150], "high": [15,  80, 255]},
                    {"low": [160, 10, 150], "high": [179, 80, 255]},
                ],
                "hue_center": 3,
                "display_bgr": (200, 180, 255),
                "label": "Pink/White",
            },
            "green": {
                "ranges": [{"low": [38, 25, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green (hull)",
            },
        },
        "ripeness_fn": lambda p: (
            "Ripe"    if p.get("red",        0) >= 70 else
            "Unripe"  if p.get("pink_white", 0) >= 30 else
            "Turning"
        ),
        "size_grades": [
            (0,   2.5,          "S", "Small  (< 2.5 cm)"),
            (2.5, 3.5,          "M", "Medium (2.5–3.5 cm)"),
            (3.5, float("inf"), "L", "Large  (> 3.5 cm)"),
        ],
        "depth_calib_note": "Size estimate is approximate for small fruits.",
    },
    "Mango": {
        "emoji": "🥭",
        "coco_class": None,
        "diam_scale": 1.20,
        "color_rules": {
            "yellow": {
                "ranges": [{"low": [18, 60, 100], "high": [38, 255, 255]}],
                "hue_center": 28,
                "display_bgr": (0, 220, 220),
                "label": "Yellow",
            },
            "orange": {
                "ranges": [{"low": [5, 100, 80], "high": [18, 255, 255]}],
                "hue_center": 12,
                "display_bgr": (0, 140, 255),
                "label": "Orange",
            },
            "red": {
                "ranges": [
                    {"low": [0,   60, 60], "high": [5,   255, 255]},
                    {"low": [170, 60, 60], "high": [179, 255, 255]},
                ],
                "hue_center": 0,
                "display_bgr": (0, 0, 200),
                "label": "Red",
            },
            "green": {
                "ranges": [{"low": [38, 25, 40], "high": [90, 255, 255]}],
                "hue_center": 60,
                "display_bgr": (0, 200, 0),
                "label": "Green",
            },
        },
        "ripeness_fn": lambda p: (
            "Unripe"  if p.get("green", 0) >= 60 else
            "Ripe"    if (p.get("yellow", 0) + p.get("orange", 0)) >= 60 else
            "Turning"
        ),
        "size_grades": [
            (0,    8.0,          "S", "Small  (< 8 cm)"),
            (8.0,  11.0,         "M", "Medium (8–11 cm)"),
            (11.0, float("inf"), "L", "Large  (> 11 cm)"),
        ],
        "depth_calib_note": "Auto-detection not available yet — use the manual bounding box.",
    },
}

FRUIT_NAMES = list(FRUIT_PROFILES.keys())
COCO_FRUITS = {name for name, p in FRUIT_PROFILES.items() if p["coco_class"] is not None}


def get_size_grade(diameter_cm: float, fruit_name: str) -> tuple[str, str]:
    for lo, hi, code, label in FRUIT_PROFILES[fruit_name]["size_grades"]:
        if lo <= diameter_cm < hi:
            return code, label
    return "?", "Unknown"


def get_ripeness(percentages: dict, fruit_name: str) -> str:
    return FRUIT_PROFILES[fruit_name]["ripeness_fn"](percentages)


def get_diameter(raw_diff_cm: float, diam_cal: dict, fruit_name: str) -> float:
    """Apply apple diameter calibration then scale for the specific fruit."""
    base = diam_cal["scale"] * raw_diff_cm + diam_cal["offset"]
    return base * FRUIT_PROFILES[fruit_name]["diam_scale"]
