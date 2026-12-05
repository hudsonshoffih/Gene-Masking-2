# Gene-Masking: assay photo reader (testing build)

Reads a phone photo of a colorimetric assay and calls each sample **positive / negative**:

| Assay | Readout | Positive | Negative |
|---|---|---|---|
| **Paper** (petri dish, 8 discs) | disc colour | blue | violet |
| **Tube**, Calcein | liquid colour | greenish | golden |
| **Tube**, Xylenol Orange | liquid colour | pale yellow | light blood red |

```
photo ─► Stage 1: paper or tube? ─┬─► paper: YOLO disc detector ─► a* threshold
                                  └─► tube : operator picks dye ─► liquid finder ─► per-dye threshold
          + photo-quality checks (overexposed / dark / blurry / grainy) on every image
```

## Run the dashboard

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Open http://localhost:8501, upload photos (JPG / PNG / HEIC) or pick a bundled example. For tubes, choose the dye in the sidebar.

Tabs:
* **Check a photo**: the result in plain words (test name, POSITIVE / NEGATIVE / UNCLEAR, colour seen, colour key), a marked photo, a per-sample **colour chart** (value vs. threshold and unclear band), downloads, and a ✍️ feedback box that saves the photo and your verdict to `logs/` (this builds the real-world test set). Technical numbers are under *Advanced settings → Show technical details*.
* **How to take a good photo**: photo tips and what each colour means.
* **Testing tools**: stress test (one photo under 18 simulated lighting / zoom / angle conditions), accuracy numbers, how it works.

## Use from code (for a future API / mobile backend)

```python
from core.pipeline import load_image, run, to_json
res = run(load_image(open("photo.jpg", "rb").read()), dye="calcein")   # format auto-detected
print(to_json(res))   # JSON-safe; res["result"]["overlay"] is an RGB numpy image
```

## Layout

| Path | What |
|---|---|
| `app.py` | Streamlit testing dashboard |
| `core/pipeline.py` | Single entry point: load → Stage 1 → paper / tube |
| `core/format_classifier.py` | Stage 1: paper vs tube (colour + dish-shape rules) |
| `core/preprocess.py` | Flat-field, adaptive denoise, white balance, exposure; photo-quality checks |
| `core/paper_pipeline.py` | Paper: YOLO disc detector (2 scales) + float-Lab a\* threshold |
| `core/tube_pipeline.py` | Tube: liquid finder (reflection / shadow / wall rejection, auto-rotate) + per-dye rules |
| `core/paper_legacy.py` | The original notebook pipeline, kept for comparison only |
| `core/plot.py` | Per-sample colorimetric intensity plot (decision value vs. threshold) |
| `core/augment.py` | Simulated phone conditions (used by tests and the Stress tab) |
| `model/weights/disc_detector.pt` | Disc detector, retrained from the Roboflow labels in `model/` |
| `data/tube/` | 39 unique tube reference crops (deduplicated from the Drive folders) |
| `data/tube_composites/` | 24 multi-tube test racks built from the crops (+ `manifest.json` ground truth) |
| `scripts/` | Evaluation, calibration and training scripts |
| `reports/` | Phase 1–4 reports, figures, evaluation CSVs |

## Re-run the evaluations

```bash
.venv/bin/python scripts/eval_format.py               # Stage 1 paper/tube, 639 cases
```

```bash
.venv/bin/python scripts/calibrate_tube_thresholds.py # tube thresholds + racks end-to-end
```

```bash
.venv/bin/python scripts/robustness.py                # full pipeline × 18 photo conditions (~4 min)
```

```bash
.venv/bin/python scripts/train_disc_detector.py       # retrain the paper disc detector (~5 min on Apple GPU)
```

## Known limits (why this is still a testing build)

* Tube rules are calibrated on **39 unique crops** (the Drive folders contained 258 files, 85% duplicates). Multi-tube photos are tested on composites, **not real rack photos yet**.
* The paper detector is trained on **7 labelled photos**.
* Both are reasons to collect real photos through the dashboard's feedback box before going to production / mobile.
