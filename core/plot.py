"""Per-sample colorimetric intensity plot.

One point per sample (reaction zone or tube) in the same order as the overlay
numbering; y = the colour value the decision is based on, with the decision
threshold drawn as a line and the indeterminate ('unclear') band shaded.
Returned as an RGB numpy image plus the plotted data (JSON-friendly).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULT_COLOURS = {"positive": "#1f9d55", "negative": "#c0392b", "borderline": "#e67e22"}

# feature, axis label, which side is positive, words for each side
SPECS = {
    "paper": {"feature": "a_star", "ylabel": "Disc colour value (CIELAB a*)",
              "pos_side": "below", "pos_word": "blue (positive)", "neg_word": "violet (negative)",
              "noun": "Disc", "title": "Paper disc test"},
    "calcein": {"feature": "a_star", "ylabel": "Liquid colour value (CIELAB a*)",
                "pos_side": "below", "pos_word": "green (positive)", "neg_word": "golden (negative)",
                "noun": "Tube", "title": "Calcein tube test"},
    "xylenol": {"feature": "hue_lab", "ylabel": "Liquid hue angle h_ab (°)",
                "pos_side": "above", "pos_word": "pale yellow (positive)", "neg_word": "red (negative)",
                "noun": "Tube", "title": "Xylenol Orange tube test"},
}


def intensity_plot(kind: str, samples: list[dict], threshold: float, band: float) -> tuple[np.ndarray, dict]:
    """kind: 'paper' | 'calcein' | 'xylenol'; samples: dicts with 'index', 'result' and the feature."""
    spec = SPECS[kind]
    f = spec["feature"]
    idx = [s["index"] for s in samples]
    vals = [float(s[f]) for s in samples]
    res = [s["result"] for s in samples]

    lo = min(vals + [threshold - band]); hi = max(vals + [threshold + band])
    pad = max(1.0, 0.15 * (hi - lo))
    y0, y1 = lo - pad, hi + pad

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=150)
    # positive / negative regions
    if spec["pos_side"] == "below":
        pos_rng, neg_rng = (y0, threshold - band), (threshold + band, y1)
    else:
        pos_rng, neg_rng = (threshold + band, y1), (y0, threshold - band)
    ax.axhspan(*pos_rng, color=RESULT_COLOURS["positive"], alpha=0.08, lw=0)
    ax.axhspan(*neg_rng, color=RESULT_COLOURS["negative"], alpha=0.08, lw=0)
    ax.axhspan(threshold - band, threshold + band, color=RESULT_COLOURS["borderline"], alpha=0.18, lw=0,
               label=f"unclear band (±{band:g})")
    ax.axhline(threshold, color="#555", ls="--", lw=1.2, label=f"threshold ({threshold:g})")

    # samples are independent → points only, no connecting line
    for i, v, r in zip(idx, vals, res):
        ax.scatter(i, v, s=70, color=RESULT_COLOURS[r], edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(f"{v:.1f}", (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)

    # side labels
    ax.text(1.01, np.mean(pos_rng), spec["pos_word"], transform=ax.get_yaxis_transform(), va="center",
            fontsize=8, color=RESULT_COLOURS["positive"])
    ax.text(1.01, np.mean(neg_rng), spec["neg_word"], transform=ax.get_yaxis_transform(), va="center",
            fontsize=8, color=RESULT_COLOURS["negative"])

    ax.set_xlim(0.4, max(idx) + 0.6 if idx else 1.6)
    ax.set_ylim(y0, y1)
    ax.set_xticks(idx)
    ax.set_xticklabels([str(i) for i in idx])
    ax.set_xlabel(f"{spec['noun']} number")
    ax.set_ylabel(spec["ylabel"])
    ax.set_title(f"{spec['title']} — colour reading per {spec['noun'].lower()}", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)

    data = {"feature": f, "threshold": threshold, "band": band, "positive_side": spec["pos_side"],
            "samples": [{"index": i, "value": round(v, 2), "result": r} for i, v, r in zip(idx, vals, res)]}
    return img, data


# ------------------------------------------------------------------ grouped ("classic") style
# Readout colours per test: (positive word, positive colour, negative word, negative colour)
CLASSIC = {
    "paper": ("BLUE", "#1f6fd1", "VIOLET", "#8e44ad", "Blue vs Violet"),
    "calcein": ("GREEN", "#2e9e44", "GOLDEN", "#b8860b", "Green vs Golden"),
    "xylenol": ("YELLOW", "#f0a500", "PINK / RED", "#8e1b6b", "Yellow vs Pink"),
}
CLASSIC_FILL = {"paper": ("#dbe8fb", "#efe3f7"), "calcein": ("#e3f4e6", "#f7efd8"),
                "xylenol": ("#fdf1d6", "#fbe8f0")}
BORDER_COL = "#e67e22"


def intensity_plot_grouped(kind: str, samples: list[dict], threshold: float, band: float) -> np.ndarray:
    """Intensity plot in the 'grouped' style: samples re-ordered positives first,
    then unclear, then negatives; values joined by a line; solid fixed-threshold
    line; shaded positive/negative zones; boxed value labels; zone labels.
    X tick labels keep each sample's original number (as on the marked photo)."""
    spec = SPECS[kind]
    f = spec["feature"]
    pos_w, pos_c, neg_w, neg_c, vs = CLASSIC[kind]
    pos_fill, neg_fill = CLASSIC_FILL[kind]
    noun = spec["noun"]

    key = {"positive": 0, "borderline": 1, "negative": 2}
    sign = 1 if spec["pos_side"] == "below" else -1   # sort each group from 'most positive' outward
    ordered = sorted(samples, key=lambda s: (key[s["result"]], sign * float(s[f])))
    vals = [float(s[f]) for s in ordered]
    res = [s["result"] for s in ordered]
    x = list(range(1, len(ordered) + 1))

    lo = min(vals + [threshold - band]); hi = max(vals + [threshold + band])
    span = max(hi - lo, 2.0)
    y0, y1 = lo - 0.12 * span, hi + 0.42 * span   # head-room: value boxes + zone-label strip

    unit = "°" if f == "hue_lab" else ""
    pos_rel = "<" if spec["pos_side"] == "below" else ">"
    neg_rel = "≥" if spec["pos_side"] == "below" else "≤"

    fig, ax = plt.subplots(figsize=(8.2, 5.3), dpi=170)
    if spec["pos_side"] == "below":
        ax.axhspan(y0, threshold, color=pos_fill, alpha=0.75, lw=0,
                   label=f"Positive zone ({pos_rel} {threshold:g}{unit})")
        ax.axhspan(threshold, y1, color=neg_fill, alpha=0.75, lw=0,
                   label=f"Negative zone ({neg_rel} {threshold:g}{unit})")
    else:
        ax.axhspan(threshold, y1, color=pos_fill, alpha=0.75, lw=0,
                   label=f"Positive zone ({pos_rel} {threshold:g}{unit})")
        ax.axhspan(y0, threshold, color=neg_fill, alpha=0.75, lw=0,
                   label=f"Negative zone ({neg_rel} {threshold:g}{unit})")
    ax.axhspan(threshold - band, threshold + band, facecolor="none", edgecolor=BORDER_COL, hatch="///",
               lw=0, alpha=0.35, label=f"Unclear band (±{band:g}{unit})")
    ax.axhline(threshold, color="#e8312f", lw=2.6, label=f"Threshold: {threshold:g}{unit} (fixed)", zorder=2)

    ax.plot(x, vals, color="#1a1aff", lw=2.4, zorder=3)
    colour_of = {"positive": pos_c, "negative": neg_c, "borderline": BORDER_COL}
    for xi, v, r in zip(x, vals, res):
        c = colour_of[r]
        ax.scatter(xi, v, s=120, color="#ffd21f" if r == "positive" and kind == "xylenol" else c,
                   edgecolor=c, linewidth=2, zorder=4)
        ax.annotate(f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 12), ha="center",
                    fontsize=10, fontweight="bold", color=c, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=c, lw=1.6))

    # separators between groups + zone labels
    n_pos = res.count("positive"); n_bl = res.count("borderline"); n_neg = res.count("negative")
    for cut in {n_pos, n_pos + n_bl}:
        if 0 < cut < len(x):
            ax.axvline(cut + 0.5, color="#9a9a9a", ls="--", lw=2, alpha=0.8, zorder=1)
    # zone labels sit in a reserved strip at the top, so they never cover a data point
    label_y = neg_label_y = y1 - 0.09 * (y1 - y0)
    if n_pos:
        # anchored to the inside left edge so a one-sample group never pushes the box off the plot
        ax.text(0.62, label_y, f"{pos_w} (Positive)", ha="left", va="center", fontsize=11,
                fontweight="bold", color=pos_c, zorder=5,
                bbox=dict(boxstyle="round,pad=0.45", fc=pos_fill, ec="#333", lw=1, alpha=0.95))
    if n_neg:
        ax.text(len(x) + 0.38, neg_label_y, f"{neg_w} (Negative)", ha="right", va="center",
                fontsize=11, fontweight="bold", color=neg_c, zorder=5,
                bbox=dict(boxstyle="round,pad=0.45", fc=neg_fill, ec="#333", lw=1, alpha=0.95))

    ax.set_xlim(0.5, len(x) + 0.5)
    ax.set_ylim(y0, y1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n(#{s['index']})" for i, s in zip(x, ordered)], fontsize=9)
    feat_name = {"a_star": "Mean LAB a* value", "hue_lab": "Mean LAB hue angle h_ab (°)"}[f]
    ax.set_ylabel(feat_name, fontsize=12, fontweight="bold")
    order_txt = f"{pos_w.split()[0].title()} first, then {neg_w.split()[0].title()}"
    ax.set_xlabel(f"{noun} index ({order_txt}; #original {noun.lower()} number)", fontsize=11, fontweight="bold")
    ax.set_title(f"Intensity Plot — Fixed Threshold: {threshold:g}{unit} ({vs})", fontsize=13, fontweight="bold",
                 pad=10)
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img
