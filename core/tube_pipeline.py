"""Tube pipeline (Calcein / Xylenol Orange). The operator chooses the dye;
this module finds every tube's liquid in the photo and calls each one
positive / negative / borderline from its Lab colour.

Works on both a single-tube crop and a photo of several tubes in a row.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.preprocess import exposure_check, normalise, resize_longest
from core.plot import intensity_plot, intensity_plot_grouped
from core.tube_features import _saturated_core, _split_reflection

WORK_LONGEST = 1600  # analyse at most this many px on the longest side (speed)

DYES = {
    "calcein": {"name": "Calcein", "positive": "green", "negative": "golden"},
    "xylenol": {"name": "Xylenol Orange", "positive": "pale yellow", "negative": "blood red"},
}

# Decision rules, calibrated in scripts/calibrate_tube_thresholds.py on the 39
# unique reference crops. Values in CIE-Lab with OpenCV scaling (a*, b* = a-128, b-128).
#  Calcein:  positive (green) has a* well below 0; negative (golden) a* > 0.
#  Xylenol:  use the Lab hue angle atan2(b*, a*): yellow ≈ 65-95°, red ≈ 15-50°.
THRESHOLDS = {
    "calcein": {"feature": "a_star", "threshold": -3.0, "positive_if": "below", "borderline": 4.0},
    "xylenol": {"feature": "hue_lab", "threshold": 57.0, "positive_if": "above", "borderline": 5.0},
}

MAX_TUBES = 24
MAX_ASPECT = 3.5       # liquid cores in the reference set: h/w ≤ 2.64 (median 1.33)
REFLECTION_DIST = 2.5  # × liquid-core width — see find_liquids()

# Mean liquid colour (a*, b*) of each reference class, from
# reports/tube_pipeline_features.json. Used only for the dye cross-check
# warning: the operator's dye choice always decides the call.
CLASS_CENTRES = {
    "calcein": [(-32.1, 38.5), (7.0, 26.6)],
    "xylenol": [(-0.6, 40.2), (18.7, 10.2)],
}


def guess_dye(feat: dict) -> str:
    d = {dye: min(np.hypot(feat["a_star"] - a, feat["b_star"] - b) for a, b in cs)
         for dye, cs in CLASS_CENTRES.items()}
    return min(d, key=d.get)


# ------------------------------------------------------------- localisation
def _chroma_hue(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    return hsv[..., 1] * hsv[..., 2] / 255.0, hsv[..., 0] * 2.0


def _same_row(a, b, frac=0.4):
    v_overlap = min(a["y"] + a["h"], b["y"] + b["h"]) - max(a["y"], b["y"])
    return v_overlap >= frac * min(a["h"], b["h"])


def find_liquids(rgb: np.ndarray) -> list[dict]:
    """Return one entry per tube: {'box': (x1,y1,x2,y2), 'mask': bool HxW}."""
    h, w = rgb.shape[:2]
    chroma, hue = _chroma_hue(rgb)
    val = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].astype(np.float32)
    warm = (hue < 180) | (hue > 300)  # all tube readouts are warm/green hues
    if warm.sum() < 50:
        return []
    peak = float(np.percentile(chroma[warm], 99.5))
    cand = ((chroma > max(30.0, 0.35 * peak)) & warm).astype(np.uint8)
    k = max(3, int(round(min(h, w) / 150)) | 1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lbl, st, ce = cv2.connectedComponentsWithStats(cand)
    if n <= 1:
        return []
    biggest = st[1:, cv2.CC_STAT_AREA].max()
    blobs = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < max(20, 0.12 * biggest):
            continue
        # Liquid core first: split off a touching reflection, keep the most
        # vivid part. Position, width and vividness are measured on the core,
        # so a liquid merged with its reflection doesn't look twice as wide.
        blob = _split_reflection(lbl == i, chroma)
        core = _saturated_core(blob, chroma)
        ys, xs = np.nonzero(core)
        if len(xs) < 8:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        if (y1 - y0) > MAX_ASPECT * (x1 - x0) or (x1 - x0) > MAX_ASPECT * (y1 - y0):
            continue  # thin streak: tinted tube wall / rim highlight, not liquid
        blobs.append({"blob": blob, "core": core, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                      "cx": float(xs.mean()), "cy": float(ys.mean()),
                      "chroma": float(chroma[core].mean()), "val": float(val[core].mean())})

    # Reflection / split-liquid pruning: a less vivid blob at the same height
    # within REFLECTION_DIST liquid-core widths of a more vivid one is that
    # tube's reflection (or a fragment of the same liquid). The more vivid
    # blob — the liquid — sets the scale. Neighbouring tubes sit ≥ ~5 core
    # widths apart.
    blobs.sort(key=lambda b: -b["chroma"])
    kept: list[dict] = []
    for b in blobs:
        if not any(_same_row(b, k_) and abs(b["cx"] - k_["cx"]) < REFLECTION_DIST * k_["w"] for k_ in kept):
            kept.append(b)

    # Shadow pruning: the dark cast shadow beside a tube (Calcein photos on
    # cloth) is coloured but much dimmer than the lit liquid next to it.
    kept = [b for b in kept if not any(
        o is not b and _same_row(b, o) and abs(b["cx"] - o["cx"]) < 3.0 * min(b["w"], o["w"])
        and b["val"] < 0.75 * o["val"] for o in kept)]
    kept = sorted(kept, key=lambda b: b["cx"])[:MAX_TUBES]

    out = []
    for b in kept:
        ys, xs = np.nonzero(b["blob"])
        out.append({"box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
                    "mask": b["core"]})
    return out


# ------------------------------------------------------------- features
def liquid_colour(rgb: np.ndarray, mask: np.ndarray) -> dict:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[mask].astype(np.float32)
    L, a, b = np.median(lab, axis=0)
    a_s, b_s = float(a) - 128.0, float(b) - 128.0
    return {"L": float(L), "a_star": a_s, "b_star": b_s,
            "hue_lab": float(np.degrees(np.arctan2(b_s, a_s)) % 360),
            "chroma_lab": float(np.hypot(a_s, b_s)),
            "rgb": [float(v) for v in np.median(rgb[mask], axis=0)], "n_pixels": int(mask.sum())}


def call(feat: dict, dye: str) -> tuple[str, float]:
    """Return (result, margin). result ∈ positive / negative / borderline."""
    t = THRESHOLDS[dye]
    v = feat[t["feature"]]
    margin = (t["threshold"] - v) if t["positive_if"] == "below" else (v - t["threshold"])
    if abs(margin) < t["borderline"]:
        return "borderline", margin
    return ("positive" if margin > 0 else "negative"), margin


# ------------------------------------------------------------- pipeline
def render_overlay(rgb: np.ndarray, tubes: list[dict]) -> np.ndarray:
    img = rgb.copy()
    s = max(1.0, max(img.shape[:2]) / 900)
    colours = {"positive": (0, 170, 0), "negative": (220, 0, 0), "borderline": (255, 140, 0)}
    for i, t in enumerate(tubes):
        col = colours[t["result"]]
        cnts, _ = cv2.findContours(t["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), max(1, int(s)))
        x1, y1, x2, y2 = t["box"]
        pad = int(6 * s)
        cv2.rectangle(img, (x1 - pad, y1 - pad), (x2 + pad, y2 + pad), col, max(2, int(2 * s)))
        label = f"#{i + 1} {t['result'][:3].upper()}"
        fs = 0.45 * s
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, int(s)))
        ty = y2 + pad + th + int(6 * s)
        cv2.rectangle(img, (x1 - pad, ty - th - int(4 * s)), (x1 - pad + tw + int(6 * s), ty + int(4 * s)), (255, 255, 255), -1)
        cv2.putText(img, label, (x1 - pad + int(3 * s), ty), cv2.FONT_HERSHEY_SIMPLEX, fs, col, max(1, int(s)))
    return img


def _sideways(liquids: list[dict]) -> bool:
    """Tubes lying sideways (photo rotated 90°): each tube's liquid and its
    reflection, and the tubes themselves, line up vertically instead of
    horizontally."""
    if len(liquids) < 2:
        return False
    cx = [(t["box"][0] + t["box"][2]) / 2 for t in liquids]
    cy = [(t["box"][1] + t["box"][3]) / 2 for t in liquids]
    return float(np.ptp(cy)) > 1.5 * float(np.ptp(cx))


def analyze(rgb: np.ndarray, dye: str) -> dict:
    if dye not in DYES:
        raise ValueError(f"dye must be one of {list(DYES)}")
    work, _ = resize_longest(rgb, WORK_LONGEST)
    norm = normalise(work)        # denoise + white balance + exposure → used to FIND liquids
    colour_img = normalise(work, do_denoise=False)  # no denoise → used to MEASURE colour (thin liquids stay pure)
    liquids = find_liquids(norm)
    rotated = False
    if _sideways(liquids):
        norm = cv2.rotate(norm, cv2.ROTATE_90_CLOCKWISE)
        colour_img = cv2.rotate(colour_img, cv2.ROTATE_90_CLOCKWISE)
        liquids = find_liquids(norm)
        rotated = True
    tubes = []
    for t in liquids:
        if t["mask"].sum() < 8:
            continue
        f = liquid_colour(colour_img, t["mask"])
        res, margin = call(f, dye)
        tubes.append({**t, "features": f, "result": res, "margin": float(margin)})
    if not tubes:
        return {"ok": False, "error": "No tube liquid found. Is the liquid visible and in focus?",
                "dye": dye, "warnings": exposure_check(work)}
    warnings = exposure_check(work)
    other = [t for t in tubes if guess_dye(t["features"]) != dye]
    if len(other) >= max(1, round(len(tubes) * 2 / 3)):
        alt = next(k for k in DYES if k != dye)
        warnings.append(f"{len(other)} of {len(tubes)} tube colour(s) look more like {DYES[alt]['name']} than "
                        f"{DYES[dye]['name']}. Please confirm the dye selection.")
    if rotated:
        warnings.append("Tubes looked sideways, so the photo was rotated 90° for analysis.")
    if any(t["result"] == "borderline" for t in tubes):
        warnings.append("Some tubes are borderline — confirm by eye or repeat the reading.")
    out = {
        "ok": True, "dye": dye,
        "tubes": [{"index": i + 1, "box": t["box"], "result": t["result"], "margin": round(t["margin"], 2),
                   "rgb": [int(round(c)) for c in t["features"]["rgb"]],
                   "looks_like": guess_dye(t["features"]),
                   **{k: round(v, 2) for k, v in t["features"].items() if isinstance(v, float)}}
                  for i, t in enumerate(tubes)],
        "positive": sum(t["result"] == "positive" for t in tubes),
        "negative": sum(t["result"] == "negative" for t in tubes),
        "borderline": sum(t["result"] == "borderline" for t in tubes),
        "warnings": warnings,
        "rotated": rotated,
        "dye_name": DYES[dye]["name"],
        "dye_check": "agrees" if len(other) < max(1, round(len(tubes) * 2 / 3)) else "disagrees",
        "overlay": render_overlay(colour_img, tubes),
    }
    t = THRESHOLDS[dye]
    out["plot"], out["plot_data"] = intensity_plot(dye, out["tubes"], t["threshold"], t["borderline"])
    out["plot_grouped"] = intensity_plot_grouped(dye, out["tubes"], t["threshold"], t["borderline"])
    return out
