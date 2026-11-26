"""Shared photo normalisation, applied before every pipeline so that phone
photos taken under different lighting, exposure and sensor noise look alike.

0. (see normalise) flat-field – evens out shadows / one-sided light;
1. denoise      – median filter sized to the image (removes the coloured
                  speckle that sensor noise / heavy JPEG adds, which would
                  otherwise look like vivid dye pixels);
2. white balance – grey-world: scale R, G, B so the scene averages to grey.
                  Benches, cloth, paper and tube plastic are near-neutral and
                  fill most of the frame, so this cancels tungsten / daylight
                  casts;
3. exposure     – stretch so the 99.5th-percentile brightness sits at 235
                  (gain limited to 0.7–3×), cancelling dim / bright shots
                  without blowing out a small subject.
"""
from __future__ import annotations

import cv2
import numpy as np


NOISY_SIGMA = 2.0   # estimated sensor-noise σ: normal photos ≤ 1.6, noisy ≥ 2.2


def noise_sigma(rgb: np.ndarray) -> float:
    """Immerkær (1996) fast noise-σ estimate on the grey image at ≤ 800 px."""
    small, _ = resize_longest(rgb, 800)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    return float(np.sqrt(np.pi / 2) * np.abs(cv2.filter2D(g, -1, k))[1:-1, 1:-1].mean() / 6)


def denoise(rgb: np.ndarray) -> np.ndarray:
    m = max(rgb.shape[:2])
    if m < 300:          # thumbnails / crops: a median would erase small features
        return rgb
    out = cv2.medianBlur(rgb, 3 if m < 900 else 5)
    if noise_sigma(rgb) > NOISY_SIGMA:   # only for genuinely noisy photos —
        d = max(9, int(m / 80)) | 1      # it would soften small, zoomed-out subjects
        out = cv2.bilateralFilter(out, d, 60, d)
    return out


def flatten_illumination(rgb: np.ndarray) -> np.ndarray:
    """Flat-field correction for uneven light / cast shadows: divide by a
    heavily blurred brightness map (sigma ≈ 1/12 of the image) so the
    background has even brightness. Objects (tubes, discs) are much smaller
    than the blur, so their own contrast and colour ratios are preserved."""
    h, w = rgb.shape[:2]
    if max(h, w) < 300:
        return rgb
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1.0
    small, s = resize_longest(lum, 256)
    illum = cv2.GaussianBlur(small, (0, 0), max(small.shape) / 12)
    illum = cv2.resize(illum, (w, h), interpolation=cv2.INTER_LINEAR)
    gain = np.clip(float(np.median(illum)) / illum, 0.5, 2.5)
    return np.clip(rgb.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def white_balance(rgb: np.ndarray) -> np.ndarray:
    f = rgb.astype(np.float32) + 1.0
    means = f.reshape(-1, 3).mean(0)
    f *= means.mean() / means
    # Exposure: anchor on the brightest real objects (99.5th pct — tube
    # plastic, paper) rather than the 97th, which lands on the background
    # when the subject is small in frame and would blow the subject out.
    v = f.max(axis=2)
    gain = 235.0 / max(float(np.percentile(v, 99.5)), 1.0)
    f *= float(np.clip(gain, 0.7, 3.0))
    return np.clip(f, 0, 255).astype(np.uint8)


def normalise(rgb: np.ndarray, do_denoise: bool = True, flatten: bool = True) -> np.ndarray:
    x = denoise(rgb) if do_denoise else rgb
    if flatten:
        x = flatten_illumination(x)
    return white_balance(x)


def resize_longest(rgb: np.ndarray, longest: int) -> tuple[np.ndarray, float]:
    """Downscale (never upscale) so the longest side is `longest`. Returns
    the image and the scale factor applied."""
    h, w = rgb.shape[:2]
    s = min(1.0, longest / max(h, w))
    if s == 1.0:
        return rgb, 1.0
    return cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA), s


OVEREXPOSED_WHITE_FRAC = 0.35   # well-exposed photos: ≤ 2 % pure white; washed out: 60-97 %
UNDEREXPOSED_P97 = 45            # 97th-percentile brightness below this = too dark to read
BLUR_SHARPNESS = 6.0             # 99.5th pct |Laplacian| at 800 px: sharp ≥ 8, heavy blur ≤ 4


def exposure_check(rgb: np.ndarray) -> list[str]:
    """Photo-quality problems (exposure, blur) as human-readable warnings."""
    small, _ = resize_longest(rgb, 640)
    white = float((small.min(axis=2) >= 245).mean())
    p97 = float(np.percentile(small.max(axis=2), 97))
    out = []
    if white > OVEREXPOSED_WHITE_FRAC:
        out.append(f"Photo is overexposed ({white:.0%} of it is pure white), so colours are washed out. "
                   "Retake with less light or lower exposure.")
    if p97 < UNDEREXPOSED_P97:
        out.append("Photo is very dark. Retake with more light.")
    if noise_sigma(rgb) > NOISY_SIGMA:
        out.append("Photo is grainy (low light / high ISO). Results may be unreliable; add light and retake.")
    if sharpness(rgb) < BLUR_SHARPNESS:
        out.append("Photo looks blurry (out of focus or camera shake). Tap to focus and retake.")
    return out


def sharpness(rgb: np.ndarray) -> float:
    """Edge strength after exposure correction (so dim ≠ blurry)."""
    small, _ = resize_longest(rgb, 800)
    g = cv2.cvtColor(white_balance(small), cv2.COLOR_RGB2GRAY)
    return float(np.percentile(np.abs(cv2.Laplacian(g, cv2.CV_32F)), 99.5))
