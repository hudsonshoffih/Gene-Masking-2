"""Leave-one-image-out check for the disc detector: train on 6 labelled images,
test on the 7th, for each of the 7. Gives an honest estimate of how YOLO +
threshold does on a photo it has never seen. Writes reports/paper_loio.json.
"""
import glob, json, shutil, sys
from pathlib import Path

import cv2, numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.paper_pipeline import classify_discs, iou, select_relative

SRC = ROOT / "data/paper_yolo"
WORK = ROOT / "runs/loio"
imgs = sorted(glob.glob(str(SRC / "*/images/*.jpg")))


def gt_for(img_path):
    lab = Path(img_path.replace("/images/", "/labels/")).with_suffix(".txt")
    orig = next(Path(p) for p in glob.glob(str(ROOT / "model/*/labels" / lab.name)))
    H, W = cv2.imread(img_path).shape[:2]
    out = []
    for line in open(orig):
        p = line.split()
        if len(p) < 5: continue
        x, y, w, h = map(float, p[1:5])
        out.append({"box": ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H),
                    "truth": "positive" if int(p[0]) == 1 else "negative"})
    return out


results = []
for k, test in enumerate(imgs):
    d = WORK / f"fold{k}"
    if d.exists(): shutil.rmtree(d)
    for s in ("train", "val"):
        (d / s / "images").mkdir(parents=True); (d / s / "labels").mkdir(parents=True)
    for im in imgs:
        s = "val" if im == test else "train"
        shutil.copy(im, d / s / "images")
        shutil.copy(im.replace("/images/", "/labels/").replace(".jpg", ".txt"), d / s / "labels")
    (d / "data.yaml").write_text(f"path: {d}\ntrain: train/images\nval: val/images\nnc: 1\nnames: ['disc']\n")
    YOLO(str(ROOT / "model/weights/yolov8n.pt")).train(
        data=str(d / "data.yaml"), epochs=150, patience=0, close_mosaic=30, imgsz=640, batch=4, device="mps", workers=0, seed=0,
        degrees=20, perspective=0.0005, scale=0.5, translate=0.15, fliplr=0.5, flipud=0.5,
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.4, project=str(d), name="run", exist_ok=True, verbose=False, plots=False)
    model = YOLO(str(d / "run/weights/last.pt"))
    rgb = cv2.cvtColor(cv2.imread(test), cv2.COLOR_BGR2RGB)
    det = model.predict(rgb, conf=0.01, iou=0.5, verbose=False, device="mps")[0]
    boxes = [d["box"] for d in select_relative(
        [{"box": tuple(map(float, b)), "conf": float(c)} for b, c in zip(det.boxes.xyxy.cpu().numpy(), det.boxes.conf.cpu().numpy())])]
    discs = classify_discs(rgb, boxes)
    gts = gt_for(test)
    matched, correct, border = set(), 0, 0
    for dsc in discs:
        ious = [iou(dsc["box"], g["box"]) for g in gts]
        j = int(np.argmax(ious)) if ious else -1
        if j >= 0 and ious[j] >= 0.5 and j not in matched:
            matched.add(j); correct += dsc["result"] == gts[j]["truth"]; border += dsc["result"] == "borderline"
    r = {"image": Path(test).name, "gt": len(gts), "detected": len(discs), "matched": len(matched),
         "false_pos": len(discs) - len(matched), "colour_correct": correct, "borderline": border}
    print("FOLD", k, r, flush=True)
    results.append(r)

json.dump(results, open(ROOT / "reports/paper_loio.json", "w"), indent=1)
G = sum(r["gt"] for r in results)
print(f"\nLOIO: discs found {sum(r['matched'] for r in results)}/{G}, false positives {sum(r['false_pos'] for r in results)}, "
      f"colour correct {sum(r['colour_correct'] for r in results)}/{G}, borderline {sum(r['borderline'] for r in results)}")
