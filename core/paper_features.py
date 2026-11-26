"""Colour features for one paper disc, given its bounding box.

Discs are textured paper; we sample an inner ellipse (60% of the box) to
avoid the dish rim and shadows, after grey-world white balance of the whole
image so lighting colour doesn't move the threshold.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.format_classifier import normalise as _normalise_small


def white_balance(rgb: np.ndarray) -> np.ndarray:
    """Grey-world white balance + brightness stretch at full resolution."""
    return _normalise_small(rgb)


def disc_features(rgb_wb: np.ndarray, box) -> dict | None:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = rgb_wb.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    crop = rgb_wb[y1:y2, x1:x2]
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.ellipse(m, ((x2 - x1) // 2, (y2 - y1) // 2), (max(1, int((x2 - x1) * 0.3)), max(1, int((y2 - y1) * 0.3))),
                0, 0, 360, 255, -1)
    sel = m > 0
    # float Lab (a*, b* in true CIE units) — 8-bit Lab rounds a* to whole
    # numbers, too coarse for the ~2-unit gap between the closest discs.
    lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[sel]
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[sel].astype(np.float32)
    L, a, b = np.median(lab, axis=0)
    return {"L": float(L) * 2.55, "a_star": float(a), "b_star": float(b),
            "sat": float(np.median(hsv[:, 1])),
            "rgb": [int(v) for v in np.median(crop[sel], axis=0)]}
