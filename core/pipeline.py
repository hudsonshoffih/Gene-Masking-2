"""Single entry point for the whole workflow — used by the dashboard and,
later, by an API / mobile backend.

    upload → Stage 1 (paper | tube | uncertain)
           → paper  : YOLO disc detector + a* threshold
           → tube   : liquid finder + per-dye threshold (operator picks dye)

Everything returned is JSON-serialisable except the `overlay` image (RGB
ndarray), which callers can encode as PNG.
"""
from __future__ import annotations

import io
import time

import numpy as np
from PIL import Image, ImageOps

try:  # iPhone HEIC photos
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

from core import paper_pipeline, tube_pipeline
from core.format_classifier import classify_format

VERSION = "0.4.0-testing"


def load_image(data: bytes) -> np.ndarray:
    """Decode an uploaded file to RGB, applying the phone's EXIF rotation."""
    im = Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)
    return np.array(im.convert("RGB"))


def run(rgb: np.ndarray, format_override: str | None = None, dye: str | None = None,
        expected_discs: int | None = 8) -> dict:
    """
    format_override: None (auto) | "paper" | "tube"
    dye:             required for tube analysis: "calcein" | "xylenol"
    """
    t0 = time.time()
    stage1 = classify_format(rgb)
    fmt = format_override or stage1["format"]
    out = {"version": VERSION, "stage1": {k: v for k, v in stage1.items() if k != "cues"},
           "stage1_cues": stage1["cues"], "format": fmt,
           "format_source": "operator" if format_override else "auto"}

    if fmt == "uncertain":
        out.update(ok=False, needs="format",
                   error=stage1.get("reason") or "Could not tell paper from tube — please choose.")
    elif fmt == "tube" and not dye:
        out.update(ok=False, needs="dye", error="Tube assay: please choose the dye (Calcein or Xylenol Orange).")
    elif fmt == "tube":
        out["result"] = tube_pipeline.analyze(rgb, dye)
        out["ok"] = out["result"]["ok"]
    else:
        out["result"] = paper_pipeline.analyze(rgb, expected_discs=expected_discs)
        out["ok"] = out["result"]["ok"]

    if format_override and stage1["format"] not in ("uncertain", format_override):
        out.setdefault("notes", []).append(
            f"Operator chose {format_override}; automatic check suggested {stage1['format']}.")
    out["seconds"] = round(time.time() - t0, 2)
    return out


def to_json(result: dict) -> dict:
    """Strip images / numpy types for logging or an API response."""
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k not in ("overlay", "plot", "plot_grouped", "mask", "color_mask")}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return None
        return o
    return clean(result)
