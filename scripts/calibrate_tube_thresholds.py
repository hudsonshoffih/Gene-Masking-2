"""Phase 3: measure the decision features with the full tube pipeline on the 39
reference crops, show the per-dye gaps, and run leave-one-out on the
threshold. Then score end-to-end on the composite racks."""
import glob, json, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.tube_pipeline import THRESHOLDS, analyze, call, find_liquids, liquid_colour
from core.preprocess import normalise

feats = {"calcein": [], "xylenol": []}
for f in sorted(glob.glob(str(ROOT / "data/tube/*/*.jpg"))):
    label = Path(f).parent.name; dye = label.split("_")[0]
    rgb = normalise(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB))
    found = find_liquids(rgb)
    if len(found) != 1:
        print(f"!! {Path(f).name}: found {len(found)} liquids")
    if not found: continue
    ft = liquid_colour(rgb, found[0]["mask"])
    feats[dye].append({"file": Path(f).name, "truth": label.split("_")[1], **ft})

for dye, rows in feats.items():
    t = THRESHOLDS[dye]; k = t["feature"]
    pos = sorted(r[k] for r in rows if r["truth"] == "positive"); neg = sorted(r[k] for r in rows if r["truth"] == "negative")
    print(f"\n{dye}: feature {k}  positive [{pos[0]:.1f} … {pos[-1]:.1f}]  negative [{neg[0]:.1f} … {neg[-1]:.1f}]  "
          f"threshold {t['threshold']} ({'pos below' if t['positive_if'] == 'below' else 'pos above'}), borderline ±{t['borderline']}")
    # leave-one-out: re-derive threshold as gap midpoint without the held-out image
    loo_ok = 0
    for i, r in enumerate(rows):
        rest = [x for j, x in enumerate(rows) if j != i]
        P = [x[k] for x in rest if x["truth"] == "positive"]; N = [x[k] for x in rest if x["truth"] == "negative"]
        thr = (max(P) + min(N)) / 2 if t["positive_if"] == "below" else (min(P) + max(N)) / 2
        pred = "positive" if ((r[k] < thr) if t["positive_if"] == "below" else (r[k] > thr)) else "negative"
        loo_ok += pred == r["truth"]
    calls = [(r["file"], r["truth"], *call(r, dye)) for r in rows]
    wrong = [c for c in calls if c[2] not in (c[1], "borderline")]
    border = [c for c in calls if c[2] == "borderline"]
    print(f"   fixed-threshold calls: {sum(c[2] == c[1] for c in calls)}/{len(rows)} correct, "
          f"{len(border)} borderline, {len(wrong)} wrong;  leave-one-out: {loo_ok}/{len(rows)}")
    for c in border + wrong: print("   ", c[0], "truth", c[1], "→", c[2], f"(margin {c[3]:+.1f})")

json.dump(feats, open(ROOT / "reports/tube_pipeline_features.json", "w"), indent=1)

# End-to-end on composites
man = json.load(open(ROOT / "data/tube_composites/manifest.json"))
tot = ok = bl = bad = 0
for e in man:
    rgb = cv2.cvtColor(cv2.imread(str(ROOT / "data/tube_composites" / e["file"])), cv2.COLOR_BGR2RGB)
    r = analyze(rgb, e["dye"])
    truth = [t["label"].split("_")[1] for t in sorted(e["tubes"], key=lambda t: t["box"][0])]
    pred = [t["result"] for t in r["tubes"]] if r["ok"] else []
    if len(pred) != len(truth):
        print("count mismatch", e["file"]); bad += len(truth); tot += len(truth); continue
    for p, t in zip(pred, truth):
        tot += 1; ok += p == t; bl += p == "borderline"; bad += p not in (t, "borderline")
print(f"\nComposite racks end-to-end: {ok}/{tot} correct, {bl} borderline, {bad} wrong")
