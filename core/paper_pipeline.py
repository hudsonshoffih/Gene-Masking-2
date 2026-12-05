"""Paper pipeline (petri dish with blue/violet discs).

1. YOLO disc detector (single class 'disc', retrained from the Roboflow labels
   in model/; weights in model/weights/disc_detector.pt).
2. Grey-world white balance of the whole photo.
3. Median Lab a* of each disc's inner ellipse → fixed threshold:
      a* < 0  → positive (blue)       a* > 0 → negative (violet)
   |a*| <= BORDERLINE → 'borderline' (check by eye).
   Calibrated on all 52 labelled discs: positives -8…-1, negatives +1…+9;
   leave-one-image-out 51/52 (scripts in reports/phase3_report.md).

No K-means: an all-positive or all-negative dish is handled correctly.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from core.paper_features import disc_features
from core.plot import intensity_plot, intensity_plot_grouped
from core.preprocess import exposure_check, normalise, resize_longest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "model/weights/disc_detector.pt"
A_THRESHOLD = 0.25    # float-Lab a*: closest positive −0.92, closest negative +1.45 (clean)
BORDERLINE = 0.6
CONF_FLOOR = 0.25      # absolute minimum confidence
DUP_OVERLAP = 0.4     # see select_relative()
CONF_RELATIVE = 0.4    # …and ≥ 40% of the most confident disc


@lru_cache(maxsize=1)
def _model():
    from ultralytics import YOLO  # imported lazily: heavy
    if not WEIGHTS.exists():
        raise FileNotFoundError(f"{WEIGHTS} missing — run scripts/train_disc_detector.py")
    return YOLO(str(WEIGHTS))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def _io_smaller(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    sm = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / sm if sm > 0 else 0.0


def select_relative(dets: list[dict]) -> list[dict]:
    """Keep confident detections and remove duplicate boxes on the same disc.

    * confidence ≥ max(CONF_FLOOR, CONF_RELATIVE × best) — robust to photos
      where the whole image scores lower (unusual lighting / zoom);
    * a box that mostly lies inside a more confident box (intersection over
      the smaller box > DUP_OVERLAP) is a duplicate of the same disc.
    """
    if not dets:
        return []
    top = max(d["conf"] for d in dets)
    cand = sorted((d for d in dets if d["conf"] >= max(CONF_FLOOR, CONF_RELATIVE * top)), key=lambda d: -d["conf"])
    kept: list[dict] = []
    for d in cand:
        if all(_io_smaller(d["box"], k["box"]) <= DUP_OVERLAP for k in kept):
            kept.append(d)
    return kept


DETECT_PREP = "normalise"     # "raw" | "normalise"  (see scripts/robustness.py)
DETECT_SIZES = (640, 1024)    # multi-scale: small (zoomed-out) dishes still found
WORK_LONGEST = 2048           # analyse at most this many px on the longest side (speed)


def detect_discs(rgb: np.ndarray, prep: str | None = None, sizes=None) -> list[dict]:
    prep = prep or DETECT_PREP
    img = normalise(rgb) if prep == "normalise" else rgb
    dets = []
    for sz in (sizes or DETECT_SIZES):
        res = _model().predict(img, conf=0.01, iou=0.5, imgsz=sz, verbose=False)[0]
        dets += [{"box": tuple(float(v) for v in b), "conf": float(c)}
                 for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy())]
    return select_relative(dets)


def classify_discs(rgb: np.ndarray, boxes: list[tuple], colour_img: np.ndarray | None = None) -> list[dict]:
    # flat-field + white balance + exposure, no denoise (median over the disc is enough)
    wb = colour_img if colour_img is not None else normalise(rgb, do_denoise=False)
    out = []
    for b in boxes:
        f = disc_features(wb, b)
        if f is None:
            continue
        a = f["a_star"]
        res = "borderline" if abs(a - A_THRESHOLD) <= BORDERLINE else ("positive" if a < A_THRESHOLD else "negative")
        out.append({"box": tuple(b), "result": res, **f})
    return out


def _order(discs: list[dict]) -> list[dict]:
    """Number discs clockwise from 12 o'clock around their common centre."""
    if not discs:
        return discs
    cx = np.mean([(d["box"][0] + d["box"][2]) / 2 for d in discs])
    cy = np.mean([(d["box"][1] + d["box"][3]) / 2 for d in discs])
    ang = lambda d: (np.degrees(np.arctan2((d["box"][1] + d["box"][3]) / 2 - cy,
                                           (d["box"][0] + d["box"][2]) / 2 - cx)) + 90) % 360
    return sorted(discs, key=ang)


def render_overlay(rgb: np.ndarray, discs: list[dict]) -> np.ndarray:
    img = rgb.copy()
    s = max(1.0, min(img.shape[:2]) / 600)
    col = {"positive": (0, 110, 255), "negative": (200, 0, 200), "borderline": (255, 140, 0)}
    for i, d in enumerate(discs):
        x1, y1, x2, y2 = map(int, d["box"])
        c = col[d["result"]]
        ov = img.copy()
        cv2.ellipse(ov, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, c, -1)
        img = cv2.addWeighted(img, 0.65, ov, 0.35, 0)
        cv2.ellipse(img, ((x1 + x2) // 2, (y1 + y2) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, c, max(2, int(2 * s)))
        label = f"#{i + 1} {d['result'][:3].upper()}"
        fs = max(0.45 * s, (x2 - x1) / 140)   # scale with the disc so labels stay readable
        thick = max(1, int(round(fs * 2)))
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, thick)
        tx, ty = (x1 + x2) // 2 - tw // 2, (y1 + y2) // 2 + th // 2
        cv2.rectangle(img, (tx - 4, ty - th - 4), (tx + tw + 4, ty + 6), (255, 255, 255), -1)
        cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, c, thick)
    return img


def analyze(rgb: np.ndarray, expected_discs: int | None = 8) -> dict:
    work, _ = resize_longest(rgb, WORK_LONGEST)
    quality = exposure_check(work)
    dets = detect_discs(work)
    colour_img = normalise(work, do_denoise=False)
    discs = _order(classify_discs(work, [d["box"] for d in dets], colour_img))
    if not discs:
        return {"ok": False, "error": "No paper discs detected.", "warnings": quality}
    warnings = list(quality)
    if expected_discs and len(discs) != expected_discs:
        warnings.append(f"Detected {len(discs)} discs, expected {expected_discs}. Check the overlay.")
    if any(d["result"] == "borderline" for d in discs):
        warnings.append("Some discs are borderline (colour between blue and violet). Confirm by eye.")
    out = {
        "ok": True,
        "discs": [{"index": i + 1, "box": [round(v, 1) for v in d["box"]], "result": d["result"],
                   "a_star": round(d["a_star"], 2), "b_star": round(d["b_star"], 2), "L": round(d["L"], 1),
                   "rgb": d["rgb"]}
                  for i, d in enumerate(discs)],
        "positive": sum(d["result"] == "positive" for d in discs),
        "negative": sum(d["result"] == "negative" for d in discs),
        "borderline": sum(d["result"] == "borderline" for d in discs),
        "warnings": warnings,
        "overlay": render_overlay(colour_img, discs),
        "threshold": {"feature": "a* (float Lab, after flat-field + white balance)",
                      "value": A_THRESHOLD, "borderline": BORDERLINE},
    }
    out["plot"], out["plot_data"] = intensity_plot("paper", out["discs"], A_THRESHOLD, BORDERLINE)
    out["plot_grouped"] = intensity_plot_grouped("paper", out["discs"], A_THRESHOLD, BORDERLINE)
    return out
