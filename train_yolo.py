"""
Train a YOLOv8 apple detector on the Roboflow dataset.

Usage:
    python train_yolo.py
"""

import os
from pathlib import Path

from ultralytics import YOLO

DATASET_DIR = Path(__file__).parent / "datasets" / "apple-orchard"
DATA_YAML   = DATASET_DIR / "data.yaml"
OUTPUT_DIR  = Path(__file__).parent / "runs" / "detect" / "apple_orchard"

# Fix relative paths in data.yaml for YOLO to resolve correctly
_yaml_text = DATA_YAML.read_text()
_fixed = _yaml_text.replace(
    "train: ../train/images",
    f"train: {(DATASET_DIR / 'train' / 'images').as_posix()}",
).replace(
    "val: ../valid/images",
    f"val: {(DATASET_DIR / 'valid' / 'images').as_posix()}",
).replace(
    "test: ../test/images",
    f"test: {(DATASET_DIR / 'test' / 'images').as_posix()}",
)

FIXED_YAML = DATASET_DIR / "data_fixed.yaml"
FIXED_YAML.write_text(_fixed)
print(f"Fixed data.yaml written to: {FIXED_YAML}")

model = YOLO("yolov8n.pt")

results = model.train(
    data=str(FIXED_YAML),
    epochs=100,
    imgsz=512,
    batch=16,
    patience=20,           # early stop if no improvement for 20 epochs
    project=str(OUTPUT_DIR.parent),
    name="apple_orchard",
    exist_ok=True,
    device=0 if __import__("torch").cuda.is_available() else "cpu",
    workers=4,
)

best_weights = OUTPUT_DIR / "weights" / "best.pt"
print(f"\nTraining complete. Best weights: {best_weights}")
print(f"mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
