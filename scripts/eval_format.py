"""Phase 2: evaluate Stage 1 (paper vs tube) on every available image plus
stress-tested variants. Writes reports/format_eval.csv and prints a summary."""
import csv, glob, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.format_classifier import classify_format


def load(f):
    return cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)


def stress(rgb):
    """Yield (name, image) variants simulating different phones / lighting."""
    h, w = rgb.shape[:2]
    yield "original", rgb
    yield "rot90", cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    yield "small_30pct", cv2.resize(rgb, (int(w * .3), int(h * .3)), interpolation=cv2.INTER_AREA)
    yield "dark", cv2.convertScaleAbs(rgb, alpha=0.6, beta=-10)
    yield "bright", cv2.convertScaleAbs(rgb, alpha=1.25, beta=25)
    yield "jpeg_q40", cv2.imdecode(cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 40])[1], 1)
    warm = rgb.astype(np.float32) * np.array([1.12, 1.0, 0.85]); yield "warm_light", np.clip(warm, 0, 255).astype(np.uint8)
    cool = rgb.astype(np.float32) * np.array([0.88, 1.0, 1.12]); yield "cool_light", np.clip(cool, 0, 255).astype(np.uint8)
    yield "tight_crop", rgb[int(h * .15):int(h * .85), int(w * .15):int(w * .85)]


sets = {
    "paper (real)": ([f for f in sorted(glob.glob(str(ROOT / "data/paper/*.jpg")))], "paper"),
    "tube crop (real)": (sorted(glob.glob(str(ROOT / "data/tube/*/*.jpg"))), "tube"),
    "tube rack (composite)": (sorted(glob.glob(str(ROOT / "data/tube_composites/*.jpg"))), "tube"),
}

rows = []
for set_name, (files, truth) in sets.items():
    for f in files:
        for var, img in stress(load(f)):
            r = classify_format(img)
            c = r["cues"]
            rows.append({"set": set_name, "file": Path(f).name, "variant": var, "truth": truth,
                         "pred": r["format"], "score": round(r["score"], 3),
                         "cool_frac": None if c["hue"]["cool_frac"] is None else round(c["hue"]["cool_frac"], 3),
                         "dish": round(c["dish"]["edge_support"], 2), "warm_peak": round(c["vivid"]["warm_peak"], 1)})

out = ROOT / "reports/format_eval.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

print(f"{'set':24s} {'variant':12s}  correct  uncertain  WRONG")
for s in sets:
    for v in dict.fromkeys(r["variant"] for r in rows):
        rr = [r for r in rows if r["set"] == s and r["variant"] == v]
        ok = sum(r["pred"] == r["truth"] for r in rr); un = sum(r["pred"] == "uncertain" for r in rr)
        print(f"{s:24s} {v:12s}  {ok:3d}/{len(rr):<3d}  {un:5d}     {len(rr) - ok - un:3d}")
tot = len(rows); ok = sum(r["pred"] == r["truth"] for r in rows); un = sum(r["pred"] == "uncertain" for r in rows)
print(f"\nTOTAL {ok}/{tot} correct, {un} uncertain (sent to operator), {tot - ok - un} WRONG")
for r in rows:
    if r["pred"] not in (r["truth"], "uncertain"):
        print("  WRONG:", r["set"], r["file"][:30], r["variant"], "→", r["pred"], "score", r["score"], "cool", r["cool_frac"], "dish", r["dish"], "warm_peak", r["warm_peak"])
