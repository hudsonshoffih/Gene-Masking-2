# Phase 4 report: robustness and testing dashboard

*Gene-Masking, 24 Nov 2026. Question asked: "Will it still work with photos taken under different lighting, angles, and zoom? Optimise it."*

## TL;DR

* **Before optimisation it did not hold up.** Across 18 simulated phone-photo conditions, **182 of 527** photo variants got a wrong answer, mostly tubes under coloured light, rotation, noise and zoom.
* **After:** **523 correct, 28 flagged for the operator, 7 wrong out of 558 (1.3%).** 4 of the 7 are the deliberately extreme "overexposed" case.
* **Stage 1 (paper or tube):** 1,204/1,207 correct, 3 sent to the operator, **0 wrong** under all conditions.
* **Paper on photos the detector never saw** (leave-one-image-out, 7 folds): **52/52 discs found, 51 correct, 1 borderline, 0 wrong.** The same holds under dim, bright, warm, cool, uneven and shadow lighting. Blur, noise and heavy JPEG miss 2–7 discs but still call **0 wrongly**.
* **Dashboard:** `streamlit run app.py`, with Analyse, Stress test, Reference tests and How it works tabs, plus a feedback box that logs real photos and verdicts for the next round.

## 1. Test method

`core/augment.py` simulates 18 phone-photo conditions, and `scripts/robustness.py` runs the **full flow** (Stage 1 → pipeline) on every photo × condition and compares the final positive/negative counts with ground truth:
* 7 labelled paper photos (Roboflow labels)
* 24 multi-tube racks (composites with known tubes)

A result is **correct** if the counts match, **flagged** if the dashboard asks the operator (format uncertain, borderline items, or a photo-quality warning), and **wrong** if it gives a confident wrong answer.

## 2. Before vs after (wrong answers per condition, paper + tube)

| Condition | Before | After: correct / flagged / **wrong** |
|---|---|---|
| clean | 0 | 31 / 0 / **0** |
| dim | 15 | 30 / 1 / **0** |
| bright (+20%) | — | 26 / 4 / **1** |
| overexposed (washed out) | 13 | 20 / 7 / **4** |
| warm light (tungsten) | 27 | 31 / 0 / **0** |
| cool light (daylight) | 19 | 31 / 0 / **0** |
| uneven light | 6 | 30 / 1 / **0** |
| shadow across photo | 9 | 31 / 0 / **0** |
| zoom out (subject 45% of frame) | 9 | 28 / 2 / **1** |
| zoom in | 10\* | 31 / 0 / **0** |
| rotate 15° | 2 | 30 / 0 / **1** |
| rotate 90° | 15 | 31 / 0 / **0** |
| tilted camera | 1 | 31 / 0 / **0** |
| low resolution (480 px) | 1 | 31 / 0 / **0** |
| blur | 3 | 27 / 4 / **0** |
| sensor noise | 20 | 24 / 7 / **0** |
| JPEG q35 | 3 | 30 / 1 / **0** |
| dim + warm + tilt | 29 | 30 / 1 / **0** |
| **Total** | **182 / 527** | **523 / 28 / 7 of 558** |

\*The original zoom-in test also cut the outer tubes out of frame. It now crops only empty margin, since a tube that isn't in the photo can't be read.

## 3. What was changed, and why

| Problem found | Fix | Where |
|---|---|---|
| Tube colours shift under tungsten or daylight | **Grey-world white balance** before measuring, then recalibrated thresholds. The Xylenol gap *widened* from 14° to 23° | `core/preprocess.py` |
| Dim / bright photos changed tube counts | **Exposure normalisation** anchored on the brightest real objects (99.5th percentile, gain 0.7–3×) | `preprocess.white_balance` |
| Zoomed-out photos: the exposure stretch blew out small tubes | Same anchor fix (the old 97th percentile landed on the background) | ″ |
| Shadows / one-sided light: tubes in shade missed | **Flat-field correction** divides out the slowly varying illumination | `preprocess.flatten_illumination` |
| Sensor noise looked like vivid dye → paper called "tube" | Median filter; **adaptive bilateral** only when measured noise σ > 2; vividness measured only on solid colour patches | `preprocess.denoise`, `format_classifier.vivid_cue` |
| Zoomed out: tubes < 0.5% of frame → called "paper" | Vividness peak taken from the top 0.1% of pixels instead of the top 0.5% | `format_classifier` |
| Rotated 90°: reflection logic assumed upright tubes | EXIF rotation applied on upload, plus **auto-rotate** when tubes line up vertically | `pipeline.load_image`, `tube_pipeline._sideways` |
| Cool light: tinted tube walls counted as tubes | Reject long thin streaks (liquid h/w ≤ 2.64 in all references; cut-off 3.5) | `tube_pipeline.MAX_ASPECT` |
| Reflection rule only just passed in clean images | Measure each blob's **liquid core** first; the more vivid blob sets the scale | `tube_pipeline.find_liquids` |
| Paper: warm light / zoom-out / blur → missed discs | White balance before YOLO + **detection at 2 sizes** (640 and 1024) | `paper_pipeline.detect_discs` |
| Paper colour gap only ±1 unit; 8-bit Lab too coarse | **Float Lab**; threshold re-centred to a\* = 0.25, borderline ±0.6. Holds under every lighting condition | `paper_features`, `paper_pipeline` |
| YOLO "best" checkpoint picked on 2 images → under-trained | Train 150 epochs, use the final weights, remove duplicate boxes | `scripts/train_disc_detector.py` |
| Some photos are simply unreadable | **Quality warnings** instead of guessing: overexposed (> 35% pure white), very dark, blurry (sharpness < 6), grainy (noise σ > 2) | `preprocess.exposure_check` |

Every reference check still passes after all changes: Stage 1 639/639; tube crops 39/39; racks 24/24 localisation and 118/118 calls.

## 4. Remaining weaknesses (honest list)

1. **Severe overexposure** (washed-out Xylenol photos): 4 wrong. Calcein-on-dark-cloth photos rarely trip the "> 35% pure white" rule, so overexposed Calcein can slip through.
2. **Zoom-out / rotate 15° / bright:** 1 wrong each, all on tightly packed Xylenol racks where a reflection sits near the next tube.
3. **Paper robustness table uses training photos.** On unseen photos (TL;DR) the colour calls stay at 0 wrong; heavy blur/noise can *miss* discs, which the disc-count and quality warnings surface.
4. Tube racks are **composites**. Real rack photos (glare, labels, racks, gloves) are the biggest untested risk.

## 5. Dashboard

```bash
.venv/bin/streamlit run app.py
```

* **Analyse:** upload one or many photos (JPG / PNG / HEIC; phone rotation applied). The sidebar holds assay type (auto / paper / tube), **dye** (asked for whenever a tube photo is detected), and expected disc count. Each result shows the overlay, a per-item table with the rule used, warnings, PNG/JSON download, and a **feedback box** that saves the photo and the operator's verdict to `logs/`.
* **Stress test:** runs a chosen photo through all 18 conditions and shows which ones change the answer.
* **Reference tests:** the latest robustness and leave-one-image-out numbers.
* **How it works:** the workflow and its known limits.

Verified in the browser preview:
* Paper example `polA Sensitivity` → 8 discs, +4 / −4, matching the labels.
* Calcein rack without a dye → asks for the dye; with Calcein → 7 tubes, +5 / −2, correct.
* Stress test on a paper photo → same answer under 17/18 conditions, noise flagged.
* No server errors.
