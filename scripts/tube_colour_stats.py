"""Phase 1: extract liquid colour features for every unique tube image and
measure how separable the four classes are. Writes reports/tube_features.csv."""
import csv, glob, sys
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.tube_features import TUBE_CLASSES, extract_features

rows = []
for c in TUBE_CLASSES:
    for f in sorted(glob.glob(str(ROOT / f"data/tube/{c}/*.jpg"))):
        rgb = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        ft = extract_features(rgb)
        if ft is None:
            print("NO LIQUID FOUND:", f); continue
        bg = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:15].reshape(-1, 3).mean(0)  # top strip ≈ background
        rows.append({"file": Path(f).name, "label": c, **{k: ft[k] for k in ("L","a_star","b_star","hue_deg","sat","val")}, "bg_L": float(bg[0])})

out = ROOT / "reports/tube_features.csv"
with open(out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

print(f"{'class':18s} n   L        a*       b*       hue°     sat      bg_L")
for c in TUBE_CLASSES:
    r = [x for x in rows if x["label"] == c]
    def ms(k): v=np.array([x[k] for x in r]); return f"{v.mean():5.1f}±{v.std():4.1f}"
    print(f"{c:18s} {len(r):2d}  " + "  ".join(ms(k) for k in ("L","a_star","b_star","hue_deg","sat","bg_L")))

# Leave-one-out nearest-centroid in (a*, b*) — a quick separability check
X = np.array([[x["a_star"], x["b_star"]] for x in rows]); y = np.array([x["label"] for x in rows])
wrong = []
for i in range(len(X)):
    m = np.ones(len(X), bool); m[i] = False
    cents = {c: X[m & (y == c)].mean(0) for c in TUBE_CLASSES}
    pred = min(cents, key=lambda c: np.linalg.norm(X[i] - cents[c]))
    if pred != y[i]: wrong.append((rows[i]["file"], y[i], pred))
print(f"\nLOO nearest-centroid on (a*, b*): {len(X)-len(wrong)}/{len(X)} correct")
for w_ in wrong: print("  miss:", w_)
