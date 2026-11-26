"""Phase 4: end-to-end robustness under lighting / zoom / angle / quality
changes. For every image × condition it runs the full flow the dashboard runs
(Stage 1 format → pipeline) and checks the final positive/negative counts
against ground truth.

  paper : the 7 Roboflow-labelled photos (note: also used to train the disc
          detector, so paper numbers are optimistic — see LOIO for unseen photos)
  tube  : the 24 composite racks (manifest.json)

A result is
  correct   – format right, and #positive/#negative equal the truth
  flagged   – not wrong, but the dashboard would ask the operator to check
              (format 'uncertain', borderline items that account for the gap,
              or a photo-quality warning: overexposed / dark / blurry / grainy)
  WRONG     – a confident answer that disagrees with the truth
Writes reports/robustness.csv; prints a table.
"""
import csv, glob, json, sys, time
from collections import defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from core.augment import CONDITIONS
from core.format_classifier import classify_format
from core import paper_pipeline, tube_pipeline


def load(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


cases = []
for lf in sorted(glob.glob(str(ROOT / "model/*/labels/*.txt"))):
    rows = [l.split() for l in open(lf) if len(l.split()) >= 5]
    pos = sum(int(r[0]) == 1 for r in rows)
    cases.append({"kind": "paper", "file": lf.replace("/labels/", "/images/").replace(".txt", ".jpg"),
                  "pos": pos, "neg": len(rows) - pos, "dye": None})
for e in json.load(open(ROOT / "data/tube_composites/manifest.json")):
    pos = sum(t["label"].endswith("positive") for t in e["tubes"])
    cases.append({"kind": "tube", "file": str(ROOT / "data/tube_composites" / e["file"]),
                  "pos": pos, "neg": len(e["tubes"]) - pos, "dye": e["dye"]})

only = sys.argv[1:]  # optional: restrict to some condition names
rows = []
t0 = time.time()
for c in cases:
    base = load(c["file"])
    for name, fn in CONDITIONS.items():
        if only and name not in only:
            continue
        img = fn(base)
        fmt = classify_format(img)
        status, detail = None, ""
        if fmt["format"] == "uncertain":
            status, detail = "flagged", "format uncertain"
        elif fmt["format"] != c["kind"]:
            status, detail = "WRONG", f"format → {fmt['format']}"
        else:
            r = paper_pipeline.analyze(img, expected_discs=None) if c["kind"] == "paper" else tube_pipeline.analyze(img, c["dye"])
            if not r["ok"]:
                q = [w for w in r.get("warnings", []) if any(k in w for k in ("overexposed", "very dark", "blurry", "grainy"))]
                status, detail = ("flagged" if q else "WRONG"), r["error"]
            else:
                p, n, b = r["positive"], r["negative"], r["borderline"]
                detail = f"+{p} -{n} ?{b} (truth +{c['pos']} -{c['neg']})"
                quality = [w for w in r.get("warnings", []) if any(k in w for k in ("overexposed", "very dark", "blurry", "grainy"))]
                if p == c["pos"] and n == c["neg"] and b == 0:
                    status = "correct"
                elif quality:
                    status, detail = "flagged", detail + " | " + quality[0][:40]
                elif b > 0 and p <= c["pos"] and n <= c["neg"] and p + n + b == c["pos"] + c["neg"]:
                    status = "flagged"
                else:
                    status = "WRONG"
        rows.append({"kind": c["kind"], "file": Path(c["file"]).name, "condition": name, "status": status, "detail": detail})

with open(ROOT / "reports/robustness.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

agg = defaultdict(lambda: defaultdict(int))
for r in rows:
    agg[(r["condition"], r["kind"])][r["status"]] += 1
conds = list(dict.fromkeys(r["condition"] for r in rows))
print(f"{'condition':20s} | {'paper  ok/flag/WRONG':22s} | {'tube  ok/flag/WRONG':22s}")
for cn in conds:
    cells = []
    for k in ("paper", "tube"):
        a = agg[(cn, k)]; n = sum(a.values())
        cells.append(f"{a['correct']:3d} / {a['flagged']:2d} / {a['WRONG']:2d}  (n={n})")
    print(f"{cn:20s} | {cells[0]:22s} | {cells[1]:22s}")
tot = defaultdict(int)
for r in rows: tot[r["status"]] += 1
print(f"\nTOTAL correct {tot['correct']}, flagged {tot['flagged']}, WRONG {tot['WRONG']} of {len(rows)}   ({time.time()-t0:.0f}s)")
for r in rows:
    if r["status"] == "WRONG":
        print("  WRONG", r["kind"], r["file"][:28], "|", r["condition"], "|", r["detail"])
