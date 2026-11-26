"""LEGACY paper pipeline — the Colab notebook logic (cells 19-27), kept only
for side-by-side comparison in the dashboard and reports.

Known problems (see reports/phase1_report.md): Hough places duplicate circles
and misses discs, then pads to 8; K-means always splits into two groups.
Replaced by core/paper_pipeline.py (YOLO disc detector + fixed a* threshold).
"""
from __future__ import annotations

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------- detection
def find_petri_dish(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=500,
                               param1=50, param2=30, minRadius=100, maxRadius=500)
    if circles is not None:
        circles = np.uint16(np.around(circles))
        largest = max(circles[0], key=lambda c: c[2])
        return {"center": (int(largest[0]), int(largest[1])), "radius": int(largest[2])}
    h, w = image.shape[:2]
    return {"center": (w // 2, h // 2), "radius": min(w, h) // 2 - 20}


def _fill_missing_slots(existing, petri_dish, slot_radius):
    cx, cy = petri_dish["center"]
    ring_radius = (np.mean([s["dist_from_dish_center"] for s in existing])
                   if existing else petri_dish["radius"] * 0.65)
    expected = [i * (2 * np.pi / 8) - np.pi / 2 for i in range(8)]
    occupied = [s["angle"] for s in existing]
    out = list(existing)
    for ang in expected:
        taken = False
        for occ in occupied:
            d = abs(ang - occ)
            if d > np.pi:
                d = 2 * np.pi - d
            if d < np.deg2rad(20):
                taken = True
                break
        if not taken:
            out.append({
                "center": (int(cx + ring_radius * np.cos(ang)), int(cy + ring_radius * np.sin(ang))),
                "radius": slot_radius, "area": np.pi * slot_radius ** 2, "circularity": 0.9,
                "angle": ang, "dist_from_dish_center": ring_radius, "source": "estimated",
            })
    return sorted(out, key=lambda s: s["angle"])[:8]


def detect_slots(image: np.ndarray, petri_dish: dict):
    h, w = image.shape[:2]
    dcx, dcy = petri_dish["center"]
    dr = petri_dish["radius"]

    dish_mask = np.zeros((h, w), np.uint8)
    cv2.circle(dish_mask, (dcx, dcy), dr - 15, 255, -1)

    # Strategy 1: Hough circles
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.bitwise_and(gray, gray, mask=dish_mask)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    exp_r = int(dr * 0.08)
    min_r = max(int(exp_r * 0.6), 8)
    max_r = int(exp_r * 1.8)
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=min_r * 2,
                               param1=50, param2=15, minRadius=min_r, maxRadius=max_r)
    slots = []
    if circles is not None:
        for x, y, r in np.uint16(np.around(circles))[0]:
            x, y, r = int(x), int(y), int(r)
            dist = float(np.hypot(x - dcx, y - dcy))
            if dr * 0.3 < dist < dr * 0.85:
                slots.append({"center": (x, y), "radius": r, "area": np.pi * r * r,
                              "circularity": 1.0, "angle": float(np.arctan2(y - dcy, x - dcx)),
                              "dist_from_dish_center": dist, "source": "hough"})

    # Strategy 2: colour mask (backup for faint slots)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    color_mask = cv2.inRange(hsv, np.array([70, 20, 20]), np.array([170, 255, 255]))
    color_mask = cv2.bitwise_and(color_mask, color_mask, mask=dish_mask)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, k, iterations=2)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, k, iterations=1)
    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area, max_area = (dr * 0.015) ** 2 * np.pi, (dr * 0.3) ** 2 * np.pi
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        per = cv2.arcLength(cnt, True)
        if per == 0:
            continue
        circ = 4 * np.pi * area / per ** 2
        if circ < 0.4:
            continue
        (x, y), r = cv2.minEnclosingCircle(cnt)
        x, y, r = int(x), int(y), int(r)
        dist = float(np.hypot(x - dcx, y - dcy))
        if dist < dr * 0.25 or dist > dr * 0.9:
            continue
        if any(np.hypot(x - s["center"][0], y - s["center"][1]) < min_r * 1.5 for s in slots):
            continue
        slots.append({"center": (x, y), "radius": r, "area": area, "circularity": circ,
                      "angle": float(np.arctan2(y - dcy, x - dcx)),
                      "dist_from_dish_center": dist, "source": "color"})

    if len(slots) < 8:
        slots = _fill_missing_slots(slots, petri_dish, exp_r)
    if len(slots) > 8:
        ring = np.mean([s["dist_from_dish_center"] for s in slots])
        slots = sorted(slots, key=lambda s: abs(s["dist_from_dish_center"] - ring) * 2
                       + (1 - s["circularity"]))[:8]
    return sorted(slots, key=lambda s: s["angle"]), color_mask


# ---------------------------------------------------------------- features
def slot_features(image: np.ndarray, slot: dict) -> dict | None:
    x, y = slot["center"]
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, (x, y), max(int(slot["radius"] * 0.6), 3), 255, -1)
    sel = mask > 0
    if sel.sum() < 5:
        return None
    return {
        "mean_rgb": image[sel].mean(0),
        "mean_lab": cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[sel].mean(0),
        "mean_hsv": cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[sel].mean(0),
    }


def classify_kmeans(feats: list[dict]) -> list[str]:
    """Notebook classifier: 2-cluster K-means; higher Lab a = violet."""
    X = np.array([[f["mean_lab"][1], f["mean_lab"][2], f["mean_hsv"][0], f["mean_hsv"][1],
                   f["mean_rgb"][2] - f["mean_rgb"][0], f["mean_rgb"][2] - f["mean_rgb"][1]]
                  for f in feats])
    labels = KMeans(n_clusters=2, random_state=42, n_init=30).fit_predict(
        StandardScaler().fit_transform(X))
    a0 = X[labels == 0, 0].mean() if (labels == 0).any() else 0
    a1 = X[labels == 1, 0].mean() if (labels == 1).any() else 0
    violet = 0 if a0 > a1 else 1
    return ["violet" if l == violet else "blue" for l in labels]


# ---------------------------------------------------------------- pipeline
def preprocess(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    L = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(L)
    out = cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2RGB)
    return cv2.bilateralFilter(out, 9, 75, 75)


def render_overlay(rgb: np.ndarray, petri_dish: dict, slots: list[dict]) -> np.ndarray:
    img = rgb.copy()
    cv2.circle(img, petri_dish["center"], petri_dish["radius"], (0, 200, 0), 3)
    for i, s in enumerate(slots):
        x, y = s["center"]; r = s["radius"]
        pos = s["result"] == "positive"
        ov = img.copy()
        cv2.circle(ov, (x, y), r, (0, 130, 255) if pos else (230, 0, 230), -1)
        img = cv2.addWeighted(img, 0.55, ov, 0.45, 0)
        cv2.circle(img, (x, y), r, (0, 0, 255) if pos else (255, 0, 255), 4)
        label = f"#{i + 1} {'POS' if pos else 'NEG'}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (x - tw // 2 - 5, y - th // 2 - 5), (x + tw // 2 + 5, y + th // 2 + 5), (255, 255, 255), -1)
        cv2.putText(img, label, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 255) if pos else (200, 0, 200), 2)
    return img


def analyze(rgb: np.ndarray) -> dict:
    """Run the paper pipeline on an RGB image. Returns a JSON-friendly dict
    plus `overlay` (RGB ndarray) and `color_mask` for display."""
    enhanced = preprocess(rgb)
    dish = find_petri_dish(enhanced)
    slots, color_mask = detect_slots(enhanced, dish)

    kept, feats = [], []
    for s in slots:
        f = slot_features(enhanced, s)
        if f is not None:
            kept.append(s); feats.append(f)
    if len(feats) < 2:
        return {"ok": False, "error": f"Only {len(feats)} usable slots found", "petri_dish": dish}

    classes = classify_kmeans(feats)
    for s, f, c in zip(kept, feats, classes):
        s["colour"] = c
        s["result"] = "positive" if c == "blue" else "negative"
        s["lab_a"] = float(f["mean_lab"][1])

    # Blue first, then violet, each sorted by Lab a (as in the notebook)
    ordered = sorted(kept, key=lambda s: (s["colour"] != "blue", s["lab_a"]))
    return {
        "ok": True,
        "petri_dish": dish,
        "slots": [{k: v for k, v in s.items() if k in
                   ("center", "radius", "source", "colour", "result", "lab_a")} for s in ordered],
        "positive": sum(s["result"] == "positive" for s in ordered),
        "negative": sum(s["result"] == "negative" for s in ordered),
        "overlay": render_overlay(rgb, dish, ordered),
        "color_mask": color_mask,
    }
