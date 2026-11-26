"""Realistic phone-photo perturbations, used by the robustness test suite and
the dashboard's "stress test" view. All take and return RGB uint8."""
from __future__ import annotations

import cv2
import numpy as np


def _edge_fill(rgb):
    e = np.concatenate([rgb[:3].reshape(-1, 3), rgb[-3:].reshape(-1, 3), rgb[:, :3].reshape(-1, 3), rgb[:, -3:].reshape(-1, 3)])
    return tuple(int(v) for v in np.median(e, axis=0))


def gain(rgb, g, b=0):
    return cv2.convertScaleAbs(rgb, alpha=g, beta=b)


def colour_cast(rgb, r, g, b):
    return np.clip(rgb.astype(np.float32) * np.array([r, g, b], np.float32), 0, 255).astype(np.uint8)


def uneven_light(rgb, strength=0.5):
    h, w = rgb.shape[:2]
    ramp = np.linspace(1.0 - strength, 1.0 + strength * 0.3, w, dtype=np.float32)[None, :, None]
    return np.clip(rgb.astype(np.float32) * ramp, 0, 255).astype(np.uint8)


def shadow(rgb, darkness=0.55):
    h, w = rgb.shape[:2]
    m = np.ones((h, w), np.float32)
    pts = np.array([[0, int(h * .55)], [int(w * .6), 0], [int(w * .85), 0], [0, int(h * .95)]], np.int32)
    cv2.fillPoly(m, [pts], darkness)
    m = cv2.GaussianBlur(m, (0, 0), max(3, w / 60))
    return np.clip(rgb.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)


def zoom_out(rgb, f=0.45):
    """Subject occupies only f of the frame (photo taken from further away)."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
    canvas = np.empty_like(rgb); canvas[:] = _edge_fill(rgb)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def zoom_in(rgb, f=0.75):
    """Closer photo: subject fills more of the frame. We crop away empty
    margin above and below (never cutting the subject) and scale up uniformly
    by 1/f."""
    h, w = rgb.shape[:2]
    ch = int(h * f); y = (h - ch) // 2
    crop = rgb[y:y + ch]   # top/bottom margin only: racks and dishes span the width
    return cv2.resize(crop, (int(w / f), int(ch / f)), interpolation=cv2.INTER_CUBIC)


def rotate(rgb, deg):
    if deg % 90 == 0:
        k = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        return cv2.rotate(rgb, k[deg % 360]) if deg % 360 else rgb
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(rgb, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def tilt(rgb, amount=0.18):
    """Camera tilted away from top-down: top edge shrinks (keystone)."""
    h, w = rgb.shape[:2]
    d = w * amount / 2
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[d, h * amount * .3], [w - d, h * amount * .3], [w, h], [0, h]])
    return cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h), borderMode=cv2.BORDER_REPLICATE)


def blur(rgb, k=0.008):
    s = max(1.0, max(rgb.shape[:2]) * k)
    return cv2.GaussianBlur(rgb, (0, 0), s)


def noise(rgb, sigma=12, seed=0):
    n = np.random.default_rng(seed).normal(0, sigma, rgb.shape)
    return np.clip(rgb.astype(np.float32) + n, 0, 255).astype(np.uint8)


def jpeg(rgb, q=35):
    return cv2.cvtColor(cv2.imdecode(cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                                  [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1), cv2.COLOR_BGR2RGB)


def low_res(rgb, longest=480):
    h, w = rgb.shape[:2]
    s = longest / max(h, w)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb


CONDITIONS = {
    "clean": lambda x: x,
    # lighting
    "dim": lambda x: gain(x, 0.5, -5),
    "bright": lambda x: gain(x, 1.2, 15),
    "overexposed (retake)": lambda x: gain(x, 1.35, 25),
    "warm (tungsten)": lambda x: colour_cast(x, 1.18, 1.0, 0.72),
    "cool (daylight)": lambda x: colour_cast(x, 0.85, 0.97, 1.18),
    "uneven light": lambda x: uneven_light(x, 0.5),
    "shadow": lambda x: shadow(x, 0.55),
    # zoom / angle
    "zoom out": lambda x: zoom_out(x, 0.45),
    "zoom in": lambda x: zoom_in(x, 0.75),
    "rotate 15°": lambda x: rotate(x, 15),
    "rotate 90°": lambda x: rotate(x, 90),
    "tilted camera": lambda x: tilt(x, 0.2),
    "low resolution": lambda x: low_res(x, 480),
    # image quality
    "blur": lambda x: blur(x),
    "noise": lambda x: noise(x),
    "jpeg q35": lambda x: jpeg(x, 35),
    # worst case
    "dim + warm + tilt": lambda x: tilt(colour_cast(gain(x, 0.6), 1.15, 1.0, 0.78), 0.15),
}
