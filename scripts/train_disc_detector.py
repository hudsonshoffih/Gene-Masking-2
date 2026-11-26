"""Retrain the paper-disc detector (single class 'disc') from the Roboflow
labels in model/{train,valid}. Colour (positive/negative) is decided
afterwards by a fixed Lab a* threshold, so YOLO only has to find discs.

Output: model/weights/disc_detector.pt
"""
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data/paper_yolo"


def build_dataset() -> Path:
    """Copy model/{train,valid} into a single-class ('disc') YOLO dataset."""
    if DS.exists():
        shutil.rmtree(DS)
    for split in ("train", "valid"):
        (DS / split / "images").mkdir(parents=True)
        (DS / split / "labels").mkdir(parents=True)
        for img in (ROOT / "model" / split / "images").glob("*.jpg"):
            shutil.copy(img, DS / split / "images")
        for lab in (ROOT / "model" / split / "labels").glob("*.txt"):
            rows = [l.split() for l in lab.read_text().splitlines() if len(l.split()) >= 5]
            (DS / split / "labels" / lab.name).write_text("".join("0 " + " ".join(r[1:]) + "\n" for r in rows))
    yaml = DS / "data.yaml"
    yaml.write_text(f"path: {DS}\ntrain: train/images\nval: valid/images\nnc: 1\nnames: ['disc']\n")
    return yaml


def pick_device() -> str:
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


if __name__ == "__main__":
    data_yaml = build_dataset()
    weights_dir = ROOT / "model/weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights_dir / "yolov8n.pt"))  # COCO-pretrained nano model (auto-downloaded)
    model.train(
        data=str(data_yaml),
        epochs=150, patience=0, close_mosaic=30, imgsz=640, batch=4,
        device=pick_device(), workers=0, seed=0,
        # heavy augmentation — only 5 training images
        degrees=20, perspective=0.0005, scale=0.5, translate=0.15,
        fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.4, hsv_v=0.4, mosaic=1.0,
        project=str(ROOT / "runs"), name="disc", exist_ok=True, verbose=False, plots=True,
    )
    last = ROOT / "runs/disc/weights/last.pt"  # best.pt is picked on only 2 val images and peaks too early
    shutil.copy(last, weights_dir / "disc_detector.pt")
    print("saved model/weights/disc_detector.pt")
