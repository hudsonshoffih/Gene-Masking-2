"""Stage 1: is the uploaded image a PAPER (petri-dish, blue/violet discs) or a
TUBE (Calcein / Xylenol Orange) assay?

Three interpretable cues, all independent of image size, and (after grey-world
white balance) of lighting colour and background:

1. **Warm vividness (main cue).**  Tube liquids are vivid green / yellow /
   gold / red; nothing on a paper-assay photo is a vivid warm colour. We take
   the 99.9th-percentile chroma of warm-hued pixels. Reference set: paper
   <= 28, tubes >= 49.
2. **Dye hue.**  The paper assay reads out in blue/violet; both tube assays
   read out in green / yellow / gold / red. We look only at clearly coloured
   pixels (chroma above a floor) and measure what fraction are blue-violet.
3. **Dish shape** (positive-only).  A large round petri dish seen from above.

Each cue gives a score in [-1, 1] (+ = paper). They are combined with fixed
weights; |score| < UNCERTAIN_BAND is reported as "uncertain" so the dashboard
can ask the operator instead of guessing.
"""
from __future__ import annotations

import cv2
import numpy as np

WORK_SIZE = 512          # longest side after downscaling
CHROMA_MIN = 25          # S*V/255 — ignore grey/white/black pixels
VIVID_PCT = 2.0          # use the top 2% most chromatic pixels
COOL_HUE = (180, 300)    # degrees: blue → violet
W_VIVID, W_HUE, W_DISH = 0.55, 0.30, 0.15
WARM_PEAK_MID, WARM_PEAK_SPAN = 38.0, 12.0  # warm chroma peak: paper ≤28 | tube ≥49
PEAK_PCT = 99.9          # percentile used for the vividness peaks
UNCERTAIN_BAND = 0.25
NO_READOUT_CHROMA = 15.0  # paper discs peak ≥ 24, tube liquids ≥ 44


def _resize(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = WORK_SIZE / max(h, w)
    return cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def hue_cue(rgb: np.ndarray) -> dict:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0] * 2.0
    chroma = hsv[..., 1] * hsv[..., 2] / 255.0
    # Only the most vivid pixels: the readout (liquid / discs), not the bench.
    thr = max(CHROMA_MIN, float(np.percentile(chroma, 100 - VIVID_PCT)))
    sel = chroma >= thr
    n = int(sel.sum())
    if n < 50:
        return {"cool_frac": None, "coloured_px": n, "score": 0.0}
    hs, w = hue[sel], chroma[sel]  # weight by chroma so vivid pixels count more
    cool = float(w[(hs >= COOL_HUE[0]) & (hs <= COOL_HUE[1])].sum() / w.sum())
    # map cool_frac 0..1 → score -1..1, centred at 0.5
    return {"cool_frac": cool, "coloured_px": n, "score": float(np.clip((cool - 0.5) * 2.0, -1, 1))}


from core.preprocess import white_balance as normalise  # noqa: E402  (kept for old imports)
from core.preprocess import normalise as _normalise_full  # noqa: E402


def vivid_cue(rgb: np.ndarray) -> dict:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue = hsv[..., 0] * 2.0
    chroma = hsv[..., 1] * hsv[..., 2] / 255.0
    # Grey-scale opening: a pixel keeps its chroma only if its 3x3 neighbours
    # are vivid too. Dye fills patches; sensor-noise speckle is isolated.
    chroma = cv2.morphologyEx(chroma, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    warm = (hue < COOL_HUE[0]) | (hue > COOL_HUE[1])
    # Top 0.1% — tubes photographed from far away may cover < 0.5% of the frame.
    peak = float(np.percentile(chroma[warm], PEAK_PCT)) if warm.sum() > 50 else 0.0
    cool_peak = float(np.percentile(chroma[~warm], PEAK_PCT)) if (~warm).sum() > 50 else 0.0
    return {"warm_peak": peak, "cool_peak": cool_peak,
            "score": float(np.clip((WARM_PEAK_MID - peak) / WARM_PEAK_SPAN, -1, 1))}


def dish_cue(rgb: np.ndarray) -> dict:
    """Positive-only evidence: a large circle with edges along most of its
    outline (top-down petri dish). Tilted dishes are ellipses and score low,
    so absence of a circle is NOT treated as evidence for 'tube'."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (9, 9), 2)
    h, w = gray.shape
    m = min(h, w)
    circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=m / 8,
                               param1=60, param2=30,
                               minRadius=int(m * 0.25), maxRadius=int(m * 0.55))
    best = 0.0
    if circles is not None:
        edges = cv2.dilate(cv2.Canny(gray, 30, 90), np.ones((5, 5), np.uint8))
        t = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        for x, y, r in circles[0][:10]:
            px = (x + r * np.cos(t)).astype(int); py = (y + r * np.sin(t)).astype(int)
            ok = (px >= 0) & (py >= 0) & (px < w) & (py < h)
            if ok.mean() < 0.7:
                continue
            best = max(best, float((edges[py[ok], px[ok]] > 0).sum() / len(t)))
    score = float(np.clip((best - 0.6) / 0.3, 0.0, 1.0))  # 0 below 60% support → 1 at 90%
    return {"edge_support": best, "score": score}


def classify_format(rgb: np.ndarray) -> dict:
    """Return {'format': 'paper'|'tube'|'uncertain', 'confidence', 'score', 'cues'}."""
    small = _normalise_full(_resize(rgb), flatten=False)  # denoise + white balance + exposure
    vc, hc, dc = vivid_cue(small), hue_cue(small), dish_cue(small)
    score = W_VIVID * vc["score"] + W_HUE * hc["score"] + W_DISH * dc["score"]
    reason = None
    if max(vc["warm_peak"], vc["cool_peak"]) < NO_READOUT_CHROMA:
        fmt, reason = "uncertain", "No coloured readout found (blank, too dark, or not an assay photo)."
    elif abs(score) < UNCERTAIN_BAND:
        fmt, reason = "uncertain", "Cues disagree; please choose paper or tube."
    else:
        fmt = "paper" if score > 0 else "tube"
    return {
        "format": fmt,
        "score": float(score),
        "confidence": float(min(1.0, abs(score))),
        "reason": reason,
        "cues": {"vivid": vc, "hue": hc, "dish": dc},
    }
