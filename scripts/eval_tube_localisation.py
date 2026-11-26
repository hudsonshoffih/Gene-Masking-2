"""Phase 3: how many tubes does find_liquids() find per composite rack vs the
ground-truth boxes in data/tube_composites/manifest.json?"""
import cv2, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.tube_pipeline import find_liquids
from core.preprocess import normalise

man = json.load(open(ROOT / "data/tube_composites/manifest.json"))
exact = tp = fp = fn = 0
for e in man:
    rgb = normalise(cv2.cvtColor(cv2.imread(str(ROOT / "data/tube_composites" / e["file"])), cv2.COLOR_BGR2RGB))
    found = find_liquids(rgb); boxes = [t["box"] for t in e["tubes"]]
    hits = [0] * len(boxes); extra = 0
    for f in found:
        ys, xs = f["mask"].nonzero(); cx, cy = xs.mean(), ys.mean()
        k = [i for i, b in enumerate(boxes) if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]]
        if k: hits[k[0]] += 1
        else: extra += 1
    t = sum(h >= 1 for h in hits); dup = sum(max(0, h - 1) for h in hits)
    tp += t; fn += len(boxes) - t; fp += extra + dup
    ok = t == len(boxes) and extra + dup == 0; exact += ok
    print(f"{e['file']:22s} gt {len(boxes)}  found {len(found)}  {'OK' if ok else f'missed {len(boxes)-t}, extra {extra}, dup {dup}'}")
print(f"\nracks exactly right: {exact}/{len(man)}   tubes found {tp}/{tp+fn}   false/duplicate {fp}")
