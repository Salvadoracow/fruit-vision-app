"""
PDF report generator for Fruit Vision Field App.
Requires: fpdf2  (pip install fpdf2)

Generates a professional one-page field report including:
  - Fruit photo + color overlay
  - Key metrics (ripeness, harvest rec, quality, size, distance)
  - Color breakdown table with visual bars
  - GPS location (if provided)
"""

import os
import tempfile
from datetime import datetime

import cv2
import numpy as np
from fpdf import FPDF

# ── Color palette (RGB) ────────────────────────────────────────────────────────
_GREEN  = (46,  125, 50)
_LGREEN = (200, 230, 201)
_DARK   = (33,  33,  33)
_GRAY   = (120, 120, 120)
_LGRAY  = (245, 245, 245)
_WHITE  = (255, 255, 255)
_RED    = (198, 40,  40)
_ORANGE = (230, 81,  0)

_RIPENESS_COLOR = {
    "Ripe":     _GREEN,
    "Turning":  _ORANGE,
    "Unripe":   _GRAY,
    "Overripe": _RED,
    "Mixed":    _GRAY,
}
_GRADE_COLOR = {"A": _GREEN, "B": (27, 94, 32), "C": _ORANGE, "D": _RED}


class _PDF(FPDF):
    def footer(self):
        self.set_y(-11)
        self.set_draw_color(*_GREEN)
        self.set_line_width(0.4)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(1)
        self.set_font("Helvetica", "I", 7)
        self.set_text_color(*_GRAY)
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        self.cell(0, 4, f"Fruit Vision Field App  ·  {ts}  ·  Page {self.page_no()}", align="C")


def _tmp(img_bgr: np.ndarray) -> str:
    f = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    cv2.imwrite(f.name, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 97])
    return f.name


def _section(pdf: FPDF, title: str):
    pdf.set_fill_color(*_GREEN)
    pdf.set_text_color(*_WHITE)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(0, 6, f"  {title}", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*_DARK)
    pdf.ln(1)


def _kv(pdf: FPDF, key: str, value: str, alt: bool = False,
        value_rgb: tuple = None):
    bg = _LGRAY if alt else _WHITE
    pdf.set_fill_color(*bg)
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(55, 6, f" {key}", fill=True, border="LTB")
    pdf.set_font("Helvetica", "", 9)
    if value_rgb:
        pdf.set_text_color(*value_rgb)
    pdf.cell(133, 6, f" {value}", fill=True, border="RTB", new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(*_DARK)


def generate(
    *,
    fruit_name: str,
    image_bgr: np.ndarray,
    overlay_rgb: np.ndarray,
    pcts: dict,
    color_rules: dict,
    ripeness: str,
    harvest_title: str,
    harvest_desc: str,
    defects: dict,
    diameter_cm: float | None,
    distance_cm: float | None,
    size_code: str,
    size_label: str,
    location: dict | None = None,
    image_filename: str = " -",
) -> bytes:
    """Return a completed PDF as bytes."""

    tmp_files: list[str] = []

    try:
        pdf = _PDF(orientation="P", unit="mm", format="A4")
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_margins(10, 10, 10)

        # ── Header bar ─────────────────────────────────────────────────────────
        pdf.set_fill_color(*_GREEN)
        pdf.rect(0, 0, 210, 22, "F")
        pdf.set_xy(10, 5)
        pdf.set_font("Helvetica", "B", 15)
        pdf.set_text_color(*_WHITE)
        pdf.cell(0, 12, "FRUIT VISION -- FIELD ANALYSIS REPORT")

        # ── Metadata strip ─────────────────────────────────────────────────────
        pdf.set_xy(10, 26)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*_GRAY)
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        pdf.cell(70, 5, f"Date / Time:  {ts}")
        pdf.cell(60, 5, f"Fruit:  {fruit_name}")
        pdf.cell(0,  5, f"File:  {image_filename}", new_x="LMARGIN", new_y="NEXT")

        if location:
            acc_str = f"  ±{location['accuracy']:.0f} m" if location.get("accuracy") else ""
            pdf.set_xy(10, pdf.get_y())
            pdf.cell(0, 5,
                f"GPS:  {location['lat']:.6f}° N   "
                f"{abs(location['lng']):.6f}° {'W' if location['lng'] < 0 else 'E'}"
                f"{acc_str}",
                new_x="LMARGIN", new_y="NEXT")

        pdf.set_text_color(*_DARK)
        pdf.ln(3)

        # ── Photos side by side ────────────────────────────────────────────────
        _section(pdf, "PHOTOS")
        y0 = pdf.get_y()

        orig_path = _tmp(image_bgr)
        over_path = _tmp(cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR))
        tmp_files += [orig_path, over_path]

        # Fit each image into a 92 x 80 mm box keeping the original aspect ratio
        ih, iw = image_bgr.shape[:2]
        max_w, max_h = 92.0, 80.0
        scale = min(max_w / iw, max_h / ih)
        img_w = iw * scale
        img_h = ih * scale

        # Center each image within its 95 mm column so captions align neatly
        col_w = 95.0
        off = (col_w - img_w) / 2
        pdf.image(orig_path, x=10  + off, y=y0, w=img_w, h=img_h)
        pdf.image(over_path, x=105 + off, y=y0, w=img_w, h=img_h)

        pdf.set_xy(10, y0 + img_h + 1)
        pdf.set_font("Helvetica", "I", 7)
        pdf.set_text_color(*_GRAY)
        pdf.cell(95, 4, "Original photo", align="C")
        pdf.cell(95, 4, "Color overlay  - ripeness zones highlighted", align="C")
        pdf.set_text_color(*_DARK)
        pdf.ln(7)

        # ── Key results ────────────────────────────────────────────────────────
        _section(pdf, "KEY RESULTS")

        ripe_col  = _RIPENESS_COLOR.get(ripeness,  _DARK)
        grade_col = _GRADE_COLOR.get(defects["grade"], _DARK)

        _kv(pdf, "Ripeness",      ripeness,                               alt=True,  value_rgb=ripe_col)
        _kv(pdf, "Harvest rec.",  f"{harvest_title}  - {harvest_desc}")
        _kv(pdf, "Quality grade", f"{defects['grade']}  - {defects['description']}", alt=True, value_rgb=grade_col)
        _kv(pdf, "Defect area",
            f"{defects['defect_pct']:.1f}%  "
            f"(bruising {defects['bruise_pct']:.1f}%  ·  brown spots {defects['brown_pct']:.1f}%)")
        _kv(pdf, "Diameter",
            f"{diameter_cm:.1f} cm  ({diameter_cm * 10:.0f} mm)" if diameter_cm else " -",
            alt=True)
        _kv(pdf, "Size grade",    f"{size_code}  - {size_label}")
        _kv(pdf, "Distance",      f"{distance_cm:.1f} cm" if distance_cm else " -", alt=True)
        pdf.ln(4)

        # ── Color breakdown ────────────────────────────────────────────────────
        _section(pdf, "COLOR BREAKDOWN")

        # Table header
        pdf.set_fill_color(*_LGREEN)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(55, 6, " Color",       fill=True, border=1)
        pdf.cell(30, 6, " Percentage",  fill=True, border=1)
        pdf.cell(103,6, " Visual bar",  fill=True, border=1, new_x="LMARGIN", new_y="NEXT")

        for i, (name, cfg) in enumerate(color_rules.items()):
            pct  = pcts.get(name, 0.0)
            alt  = (i % 2 == 0)
            bg   = _LGRAY if alt else _WHITE
            pdf.set_fill_color(*bg)
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(55, 7, f"  {cfg['label']}", fill=True, border=1)
            pdf.cell(30, 7, f"  {pct:.1f}%",     fill=True, border=1)

            # Visual percentage bar inside the last cell
            bar_x = pdf.get_x() + 2
            bar_y = pdf.get_y() + 2
            bar_w = max(0.5, pct * 0.95)           # 100% → 95 mm wide
            bgr   = cfg.get("display_bgr", (128, 128, 128))
            pdf.cell(103, 7, "", fill=True, border=1, new_x="LMARGIN", new_y="NEXT")
            # Draw bar on top of the cell we just drew
            pdf.set_fill_color(bgr[2], bgr[1], bgr[0])   # BGR → RGB
            pdf.rect(bar_x, bar_y, bar_w, 3, "F")

        # Other row
        other_pct = pcts.get("other", 0.0)
        pdf.set_fill_color(*_WHITE)
        pdf.set_font("Helvetica", "I", 8)
        pdf.set_text_color(*_GRAY)
        pdf.cell(55, 6, "  Other / unclassified", border=1)
        pdf.cell(30, 6, f"  {other_pct:.1f}%",    border=1)
        pdf.cell(103,6, "",                        border=1, new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(*_DARK)
        pdf.ln(4)

        # ── Disclaimer ─────────────────────────────────────────────────────────
        pdf.set_font("Helvetica", "I", 7)
        pdf.set_text_color(*_GRAY)
        pdf.multi_cell(0, 4,
            "Note: Diameter and distance estimates use metric depth inference calibrated on apple "
            "samples and scaled per fruit type. Results may vary with lighting, camera angle, and "
            "fruit variety. Color classification is HSV-based and can be affected by lighting.")

        return bytes(pdf.output())

    finally:
        for p in tmp_files:
            try:
                os.unlink(p)
            except OSError:
                pass
