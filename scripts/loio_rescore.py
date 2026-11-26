"""Re-score the leave-one-image-out fold models (runs/loio/fold*/run/weights/last.pt,
trained by loio_disc_detector.py) with the CURRENT paper pipeline:
normalisation + 2-scale detection + duplicate removal + float-Lab threshold.

A detection counts as finding a disc when its centre lies inside that disc's
labelled box (what matters for reading the colour); --iou reports the
stricter IoU ≥ 0.5 criterion as well. Also runs every photo-condition from
core/augment.py on the held-out photo. Writes reports/paper_loio.json.
"""
import glob, json, sys
from pathlib import Path

import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import core.paper_pipeline as pp
from core.augment import CONDITIONS
from core.preprocess import normalise

folds = sorted(glob.glob(str(ROOT / "runs/loio/fold*")))


def gt_for(img_name):
    lf = next(Path(p) for p in glob.glob(str(ROOT / "model/*/labels" / (Path(img_name).stem + ".txt"))))
    return lf


def score(img, gts, model):
    pp._model.cache_clear()
    orig = pp._model
    pp._model = lambda: model  # use the fold's model
    try:
        dets = pp.detect_discs(img)
        discs = pp.classify_discs(img, [d["box"] for d in dets], normalise(img, do_denoise=False))
    finally:
        pp._model = orig
    found, correct, border, extra, iou_ok = set(), 0, 0, 0, 0
    for d in discs:
        cx, cy = (d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2
        hit = [j for j, g in enumerate(gts) if g["box"][0] <= cx <= g["box"][2] and g["box"][1] <= cy <= g["box"][3]]
        if not hit or hit[0] in found:
            extra += 1; continue
        j = hit[0]; found.add(j)
        iou_ok += pp.iou(d["box"], gts[j]["box"]) >= 0.5
        correct += d["result"] == gts[j]["truth"]; border += d["result"] == "borderline"
    return {"gt": len(gts), "found": len(found), "extra": extra, "correct": correct,
            "borderline": border, "wrong": len(found) - correct - border, "iou50": iou_ok}


GEOMETRIC = {"zoom out", "zoom in", "rotate 15°", "rotate 90°", "tilted camera", "low resolution",
             "dim + warm + tilt"}
results = []
for fd in folds:
    test = glob.glob(fd + "/val/images/*.jpg")[0]
    model = YOLO(fd + "/run/weights/last.pt")
    base = cv2.cvtColor(cv2.imread(test), cv2.COLOR_BGR2RGB); H, W = base.shape[:2]
    gts = []
    for line in open(gt_for(test)):
        p = line.split()
        if len(p) < 5: continue
        x, y, w, h = map(float, p[1:5])
        gts.append({"box": ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H),
                    "truth": "positive" if int(p[0]) == 1 else "negative"})
    clean = score(base, gts, model)
    per_cond = {}
    for cn, fn in CONDITIONS.items():
        if cn in GEOMETRIC:  # discs move → labelled boxes no longer valid
            continue
        img = fn(base)
        per_cond[cn] = score(img, gts, model)
    r = {"image": Path(test).name, **clean, "conditions": per_cond}
    print(f"{Path(test).name[:28]:30s} found {clean['found']}/{clean['gt']}  extra {clean['extra']}  "
          f"correct {clean['correct']}  borderline {clean['borderline']}  wrong {clean['wrong']}  (IoU≥.5: {clean['iou50']})",
          flush=True)
    results.append(r)

json.dump(results, open(ROOT / "reports/paper_loio.json", "w"), indent=1)
S = lambda k: sum(r[k] for r in results)
print(f"\nUNSEEN PHOTOS (clean): discs found {S('found')}/{S('gt')}, extra boxes {S('extra')}, "
      f"correct {S('correct')}, borderline {S('borderline')}, wrong {S('wrong')}")
agg = {}
for r in results:
    for cn, v in r["conditions"].items():
        a = agg.setdefault(cn, {"gt": 0, "found": 0, "correct": 0, "borderline": 0, "wrong": 0, "extra": 0})
        for k in a: a[k] += v[k]
print("\nper condition (lighting / quality conditions; geometric ones are covered by robustness.py counts):")
for cn, a in agg.items():
    print(f"  {cn:22s} found {a['found']}/{a['gt']}  correct {a['correct']}  borderline {a['borderline']}  wrong {a['wrong']}  extra {a['extra']}")
