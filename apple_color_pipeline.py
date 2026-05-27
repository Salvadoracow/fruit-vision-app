import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_COLOR_RULES = {
    "red": [
        {"low": [0, 15, 35], "high": [10, 255, 255]},
        {"low": [170, 15, 35], "high": [179, 255, 255]},
    ],
    "yellow": [
        {"low": [12, 10, 40], "high": [40, 255, 255]},
    ],
    "green": [
        {"low": [36, 10, 35], "high": [95, 255, 255]},
    ],
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def clip_points(points, width, height):
    pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
    return pts


def scale_polygon_points(points, scale_x=1.0, scale_y=1.0, offset_x=0.0, offset_y=0.0):
    scaled = []
    for x, y in points:
        scaled.append([
            x * scale_x + offset_x,
            y * scale_y + offset_y,
        ])
    return scaled


def polygon_to_mask(image_shape, polygon_points):
    height, width = image_shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = clip_points(polygon_points, width, height)
    if len(pts) < 3:
        raise ValueError("Polygon needs at least 3 points.")
    cv2.fillPoly(mask, [pts], 255)
    return mask


def yolo_box_to_mask(image_shape, yolo_row, scale_x=1.0, scale_y=1.0, offset_x=0.0, offset_y=0.0):
    parts = yolo_row.strip().split()
    if len(parts) < 5:
        raise ValueError("YOLO row must be: class x_center y_center width height")

    _, cx, cy, bw, bh = map(float, parts[:5])
    height, width = image_shape[:2]

    x1 = int(round(((cx - bw / 2.0) * width) * scale_x + offset_x))
    y1 = int(round(((cy - bh / 2.0) * height) * scale_y + offset_y))
    x2 = int(round(((cx + bw / 2.0) * width) * scale_x + offset_x))
    y2 = int(round(((cy + bh / 2.0) * height) * scale_y + offset_y))

    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(0, min(width - 1, x2))
    y2 = max(0, min(height - 1, y2))

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
    return mask


def read_roboflow_polygon(annotation_path):
    payload = load_json(annotation_path)

    if isinstance(payload, dict):
        if isinstance(payload.get("points"), list):
            return [[point["x"], point["y"]] for point in payload["points"]]

        if isinstance(payload.get("annotations"), list):
            for item in payload["annotations"]:
                points = item.get("points")
                if isinstance(points, list) and points:
                    return [[point["x"], point["y"]] for point in points]

        if isinstance(payload.get("predictions"), list):
            for item in payload["predictions"]:
                points = item.get("points")
                if isinstance(points, list) and points:
                    return [[point["x"], point["y"]] for point in points]

    raise ValueError(
        "Could not find polygon points in Roboflow JSON. "
        "Expected `points`, `annotations[].points`, or `predictions[].points`."
    )


def load_mask_from_annotation(
    image,
    annotation_path,
    annotation_type,
    annotation_width=None,
    annotation_height=None,
    offset_x=0.0,
    offset_y=0.0,
):
    annotation_path = Path(annotation_path)
    image_height, image_width = image.shape[:2]

    scale_x = 1.0
    scale_y = 1.0
    if annotation_width and annotation_height:
        scale_x = image_width / annotation_width
        scale_y = image_height / annotation_height

    if annotation_type == "roboflow-json":
        polygon = read_roboflow_polygon(annotation_path)
        polygon = scale_polygon_points(
            polygon,
            scale_x=scale_x,
            scale_y=scale_y,
            offset_x=offset_x,
            offset_y=offset_y,
        )
        return polygon_to_mask(image.shape, polygon)

    if annotation_type == "yolo-txt":
        first_line = annotation_path.read_text(encoding="utf-8").splitlines()[0]
        return yolo_box_to_mask(
            image.shape,
            first_line,
            scale_x=scale_x,
            scale_y=scale_y,
            offset_x=offset_x,
            offset_y=offset_y,
        )

    raise ValueError(f"Unsupported annotation type: {annotation_type}")


def smooth_image(image_bgr, blur_size):
    if blur_size <= 1:
        return image_bgr
    if blur_size % 2 == 0:
        blur_size += 1
    return cv2.GaussianBlur(image_bgr, (blur_size, blur_size), 0)


def refine_mask(mask, erode_kernel=0, trim_bottom_pct=0.0):
    refined = mask.copy()

    if erode_kernel and erode_kernel > 0:
        kernel = np.ones((erode_kernel, erode_kernel), dtype=np.uint8)
        refined = cv2.erode(refined, kernel, iterations=1)

    if trim_bottom_pct and trim_bottom_pct > 0:
        ys, xs = np.where(refined > 0)
        if len(ys) > 0:
            top = int(ys.min())
            bottom = int(ys.max())
            height = bottom - top + 1
            trim_start = int(round(bottom - height * trim_bottom_pct))
            refined[trim_start : bottom + 1, :] = 0

    return refined


def build_color_masks(hsv_image, color_rules):
    color_masks = {}
    for color_name, ranges in color_rules.items():
        merged = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        for rule in ranges:
            low = np.array(rule["low"], dtype=np.uint8)
            high = np.array(rule["high"], dtype=np.uint8)
            merged = cv2.bitwise_or(merged, cv2.inRange(hsv_image, low, high))
        color_masks[color_name] = merged
    return color_masks


def classify_pixels(image_bgr, mask, color_rules, blur_size=5, min_saturation=10, min_value=25):
    clean_image = smooth_image(image_bgr, blur_size)
    hsv = cv2.cvtColor(clean_image, cv2.COLOR_BGR2HSV)

    inside = mask > 0
    total_pixels = int(np.count_nonzero(inside))
    if total_pixels == 0:
        raise ValueError("Mask is empty. No pixels available for analysis.")

    color_masks = build_color_masks(hsv, color_rules)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    # Give every pixel one final label only.
    labels = np.full(mask.shape, "other", dtype=object)
    scores = {}

    scores["red"] = np.minimum(np.abs(hue - 0), np.abs(hue - 179)) + (255 - saturation) * 0.02
    scores["yellow"] = np.abs(hue - 25) + (255 - saturation) * 0.02
    scores["green"] = np.abs(hue - 60) + (255 - saturation) * 0.02

    candidate_colors = list(color_rules.keys())
    stacked_scores = np.stack([scores[name] for name in candidate_colors], axis=0)
    best_indexes = np.argmin(stacked_scores, axis=0)

    combined_candidate_mask = np.zeros(mask.shape, dtype=bool)
    for color_name in candidate_colors:
        combined_candidate_mask |= color_masks[color_name] > 0

    valid = inside & combined_candidate_mask & (saturation >= min_saturation) & (value >= min_value)
    for index, color_name in enumerate(candidate_colors):
        labels[valid & (best_indexes == index)] = color_name

    counts = {}
    percentages = {}
    final_masks = {}
    for color_name in candidate_colors:
        color_mask = (labels == color_name).astype(np.uint8) * 255
        final_masks[color_name] = color_mask
        count = int(np.count_nonzero(color_mask))
        counts[color_name] = count
        percentages[color_name] = 100.0 * count / total_pixels

    other_count = total_pixels - sum(counts.values())
    percentages["other"] = 100.0 * other_count / total_pixels

    return {
        "total_pixels": total_pixels,
        "counts": counts,
        "percentages": percentages,
        "debug_masks": final_masks,
    }


def create_overlay(image_bgr, object_mask, final_masks):
    overlay = np.zeros_like(image_bgr)
    palette = {
        "red": (0, 0, 255),
        "yellow": (0, 255, 255),
        "green": (0, 255, 0),
    }

    for color_name, color_value in palette.items():
        color_mask = final_masks.get(color_name)
        if color_mask is not None:
            overlay[color_mask > 0] = color_value

    overlay = cv2.bitwise_and(overlay, overlay, mask=object_mask)
    return cv2.addWeighted(image_bgr, 1.0, overlay, 0.6, 0)


def parse_args():
    parser = argparse.ArgumentParser(description="Measure apple color percentages from annotations.")
    parser.add_argument("--image", required=True, help="Path to image file.")
    parser.add_argument(
        "--annotation",
        required=True,
        help="Path to Roboflow JSON polygon or YOLO TXT annotation.",
    )
    parser.add_argument(
        "--annotation-type",
        required=True,
        choices=["roboflow-json", "yolo-txt"],
        help="Annotation format to read.",
    )
    parser.add_argument(
        "--color-config",
        help="Optional JSON file to override HSV color ranges.",
    )
    parser.add_argument(
        "--blur-size",
        type=int,
        default=5,
        help="Odd Gaussian blur size. Use 1 to disable smoothing.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Folder where mask, overlay, and JSON outputs are saved.",
    )
    parser.add_argument(
        "--annotation-width",
        type=float,
        help="Width of the image version used to create the annotation coordinates.",
    )
    parser.add_argument(
        "--annotation-height",
        type=float,
        help="Height of the image version used to create the annotation coordinates.",
    )
    parser.add_argument(
        "--offset-x",
        type=float,
        default=0.0,
        help="Optional x offset to apply after scaling annotation coordinates.",
    )
    parser.add_argument(
        "--offset-y",
        type=float,
        default=0.0,
        help="Optional y offset to apply after scaling annotation coordinates.",
    )
    parser.add_argument(
        "--min-saturation",
        type=int,
        default=10,
        help="Minimum HSV saturation for a pixel to receive a color label.",
    )
    parser.add_argument(
        "--min-value",
        type=int,
        default=25,
        help="Minimum HSV value for a pixel to receive a color label.",
    )
    parser.add_argument(
        "--erode-kernel",
        type=int,
        default=0,
        help="Optional erosion kernel size to shrink the mask and reduce edge leakage.",
    )
    parser.add_argument(
        "--trim-bottom-pct",
        type=float,
        default=0.0,
        help="Optional fraction of the mask height to remove from the bottom, e.g. 0.08.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    annotation_path = Path(args.annotation)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    color_rules = DEFAULT_COLOR_RULES
    if args.color_config:
        color_rules = load_json(args.color_config)

    object_mask = load_mask_from_annotation(
        image,
        annotation_path,
        args.annotation_type,
        annotation_width=args.annotation_width,
        annotation_height=args.annotation_height,
        offset_x=args.offset_x,
        offset_y=args.offset_y,
    )
    object_mask = refine_mask(
        object_mask,
        erode_kernel=args.erode_kernel,
        trim_bottom_pct=args.trim_bottom_pct,
    )
    result = classify_pixels(
        image_bgr=image,
        mask=object_mask,
        color_rules=color_rules,
        blur_size=args.blur_size,
        min_saturation=args.min_saturation,
        min_value=args.min_value,
    )

    object_only = cv2.bitwise_and(image, image, mask=object_mask)
    overlay = create_overlay(image, object_mask, result["debug_masks"])

    stem = image_path.stem
    cv2.imwrite(str(output_dir / f"{stem}_mask.png"), object_mask)
    cv2.imwrite(str(output_dir / f"{stem}_object_only.png"), object_only)
    cv2.imwrite(str(output_dir / f"{stem}_overlay.png"), overlay)

    payload = {
        "image": str(image_path),
        "annotation": str(annotation_path),
        "annotation_type": args.annotation_type,
        "total_pixels": result["total_pixels"],
        "counts": {
            **result["counts"],
            "other": result["total_pixels"] - sum(result["counts"].values()),
        },
        "percentages": result["percentages"],
    }
    save_json(output_dir / f"{stem}_color_report.json", payload)

    print("Saved outputs to:", output_dir)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
