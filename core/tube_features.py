"""Colour features for a single-tube crop (Calcein / Xylenol Orange assays).

The liquid sits in the conical tip of the tube, so we look for the most
saturated, reasonably bright blob in the lower part of the crop. The coloured
reflection/shadow that often appears beside the tube is rejected by preferring
the blob nearest the tube's horizontal centre.
"""
from __future__ import annotations

import cv2
import numpy as np

# Classes in fixed order — used by the report, rules and dashboard.
TUBE_CLASSES = [
    "calcein_positive",   # greenish
    "calcein_negative",   # golden
    "xylenol_positive",   # pale yellow
    "xylenol_negative",   # light blood red
]


def _tube_center_x(rgb: np.ndarray) -> int:
    """Estimate the tube's x-centre: the tube body is the brightest,
    least-saturated vertical band in the upper half of the crop."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    top = hsv[: rgb.shape[0] // 2]
    # whiteness = bright and unsaturated
    score = (top[..., 2] / 255.0) * (1.0 - top[..., 1] / 255.0)
    col = score.mean(axis=0)
    col = np.convolve(col, np.ones(7) / 7, mode="same")
    return int(np.argmax(col))


def liquid_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a uint8 mask (255 = liquid) for a single-tube RGB crop."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(np.float32), hsv[..., 2].astype(np.float32)

    # Adaptive saturation threshold: background is either dark cloth or grey
    # paper, both much less saturated than the dye.
    s_thr = max(50.0, np.percentile(s, 70))
    cand = ((s >= s_thr) & (v >= 70)).astype(np.uint8) * 255
    cand[: int(h * 0.40)] = 0  # liquid is in the lower part of the tube

    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lbl, stats, cents = cv2.connectedComponentsWithStats(cand)
    if n <= 1:
        return np.zeros((h, w), np.uint8)

    cx = _tube_center_x(rgb)
    best, best_score = 0, -1e9
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 8:
            continue
        dist = abs(cents[i][0] - cx) / w
        mean_s = s[lbl == i].mean()
        score = mean_s / 255.0 + 0.002 * area - 2.0 * dist
        if score > best_score:
            best, best_score = i, score
    if best == 0:
        return np.zeros((h, w), np.uint8)
    # Chroma (S×V) rather than raw saturation: dark shadows on the bench are
    # highly saturated but dim, while the lit liquid is both.
    chroma = s * v / 255.0
    blob = _split_reflection(lbl == best, chroma)
    return _saturated_core(blob, chroma).astype(np.uint8) * 255


def _saturated_core(blob: np.ndarray, s: np.ndarray, keep: float = 0.5) -> np.ndarray:
    """Keep the most saturated `keep` fraction of the blob, then its largest
    connected piece. Reflections share the liquid's hue but are paler, so this
    removes them without needing a perfect geometric split."""
    if blob.sum() < 16:
        return blob
    thr = np.quantile(s[blob], 1.0 - keep)
    core = (blob & (s >= thr)).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(core)
    if n <= 1:
        return blob
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return lbl == i


def _split_reflection(blob: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The coloured reflection on the bench often touches the liquid and forms
    one blob with two lobes side by side. Split at the deepest valley of the
    column profile and keep the more saturated lobe (the real liquid)."""
    cols = blob.sum(axis=0).astype(np.float32)
    xs = np.nonzero(cols)[0]
    if len(xs) < 10:
        return blob
    x0, x1 = xs[0], xs[-1]
    prof = np.convolve(cols[x0 : x1 + 1], np.ones(3) / 3, mode="same")
    n = len(prof)
    best_v, best_x = None, None
    for x in range(int(n * 0.2), int(n * 0.8)):
        left, right = prof[:x].max(), prof[x + 1 :].max()
        ratio = prof[x] / min(left, right)
        if ratio < 0.6 and (best_v is None or ratio < best_v):
            best_v, best_x = ratio, x
    if best_x is None:
        return blob
    cut = x0 + best_x
    left = blob.copy(); left[:, cut:] = False
    right = blob.copy(); right[:, :cut] = False
    if left.sum() < 8 or right.sum() < 8:
        return blob
    return left if s[left].mean() >= s[right].mean() else right


def extract_features(rgb: np.ndarray, mask: np.ndarray | None = None) -> dict | None:
    """Mean colour of the liquid in Lab (OpenCV 0-255 scale), HSV and RGB,
    plus hue as an angle (degrees, 0-360) which is robust for red wrap-around."""
    if mask is None:
        mask = liquid_mask(rgb)
    sel = mask > 0
    if sel.sum() < 8:
        return None

    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[sel].astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[sel].astype(np.float32)
    px = rgb[sel].astype(np.float32)

    # circular mean of hue (OpenCV hue is 0-179 → degrees ×2)
    ang = np.deg2rad(hsv[:, 0] * 2.0)
    hue_deg = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)

    L, a, b = np.median(lab, axis=0)
    return {
        "L": float(L), "a": float(a), "b": float(b),
        "a_star": float(a) - 128.0, "b_star": float(b) - 128.0,
        "hue_deg": hue_deg,
        "sat": float(np.median(hsv[:, 1])),
        "val": float(np.median(hsv[:, 2])),
        "rgb": [float(x) for x in np.median(px, axis=0)],
        "n_pixels": int(sel.sum()),
    }
