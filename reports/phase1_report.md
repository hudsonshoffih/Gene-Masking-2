# Phase 1 report: data and baseline

*Gene-Masking: tube (Calcein / Xylenol Orange) + paper pipelines, 24 Nov 2026*

## TL;DR

1. **The tube data is 85% duplicates.** 258 files hold only **39 unique images** (Calcein +10 / −7, Xylenol +16 / −6).
2. **Positive vs negative is easy *once the dye is known*.** The Lab a\* value alone separates them perfectly within each dye.
3. **Telling the two dyes apart by colour is the hard part.** Calcein-negative (golden) and Xylenol-positive (pale yellow) overlap. Colour alone gets 35/39 on the 4-class problem.
4. **The existing paper pipeline has a detection bug.** It always reports "8 slots" but places duplicate circles and misses discs. Against your own Roboflow labels it gets **24/35 matched slots right (69%)**, and **21 of 56 detections don't sit on any labelled disc.**

---

## 1. Tube reference data

| Class | Files on Drive | Unique (md5) | Expected colour |
|---|---|---|---|
| Calcein positive | 79 | **10** | greenish |
| Calcein negative | 79 (1 failed to download) | **7** | golden |
| Xylenol Orange positive | 52 | **16** | pale yellow |
| Xylenol Orange negative | 48 | **6** | light blood red |

* All images are **single-tube crops, about 124 × 70 px**, not full photos. Stage 1 (paper vs tube) and tube localisation have no full-photo tube examples yet.
* Deduplicated set: `data/tube/<class>/`, with `data/tube/manifest.json` mapping each image back to its Drive file.
* No image appears in two classes (checked with exact hashes and near-duplicate hashing).

## 2. Liquid segmentation

`core/tube_features.py → liquid_mask()` finds the liquid in the tube tip: the most saturated blob in the lower 60% of the crop, then the brightest, most coloured core of that blob.
Two artefacts needed handling:

* **Bench reflection** beside the tube (same hue, paler). Removed by keeping the high-chroma core.
* **Dark brown shadow** beside Calcein tubes (more saturated but dim). Fixed by ranking pixels on chroma = S × V, not on saturation.

![liquid masks](figures/tube_liquid_masks.jpg)
*Magenta outline = pixels used for colour. Rows: Calcein +, Calcein −, Xylenol +, Xylenol −. All 39 land on the liquid.*

## 3. Colour separability

![colour scatter](figures/tube_colour_scatter.png)

| Class | a\* (green ↔ red) | b\* (blue ↔ yellow) | L |
|---|---|---|---|
| Calcein + | −31.4 ± 8.2 | 38.5 ± 7.4 | 177 |
| Calcein − | +6.7 ± 1.0 | 28.4 ± 1.8 | 144 |
| Xylenol + | −0.9 ± 3.1 | 37.1 ± 8.9 | 185 |
| Xylenol − | +18.8 ± 5.4 | 10.5 ± 2.6 | 155 |

**Within a known dye (the clinically relevant call):**

| Dye | Positive a\* range | Negative a\* range | Margin |
|---|---|---|---|
| Calcein | −38 … −11 | +5 … +8 | **16**: very safe |
| Xylenol | −3 … +8 | +13 … +24.5 | **5**: works, but tight |

**All four classes from colour only:** leave-one-out nearest centroid gets 35/39. Every miss is a **dye mix-up** (yellowish Xylenol+ vs golden Calcein−), never a positive/negative mix-up within the right dye:

* `xylenol_positive_07`, `_09`, `_16` → predicted Calcein−. **Please check `_09` and `_16`**: they look pinkish-orange, so they may be mid-reaction or mislabelled.
* `calcein_positive_03` (a\* −11, yellow-green) → predicted Xylenol+.

**Confound warning (right-hand plot):** every Calcein photo is on dark cloth and every Xylenol photo on light grey paper. A trained model would learn "dark background = Calcein", which would break as soon as the setup changes. I have *not* used background as a feature.

## 4. Paper pipeline (existing notebook)

Ported to `core/paper_pipeline.py → analyze(rgb)` with the same logic as the notebook, but without Colab I/O. It runs on all 8 paper images.
Scored against the YOLO labels already in `model/*/labels` (class 0 = negative, 1 = positive per `data.yaml`):

| Image | Labelled +/− | Pipeline +/− |
|---|---|---|
| ompA-Sensitivity | 5 / 3 | 4 / 4 |
| polA-Sensitivity | 4 / 4 | 6 / 2 |
| polA-Specificity | 1 / 7 | 3 / 5 |
| porA-sensitivity | 5 / 3 | 4 / 4 |
| porA-specificity | 1 / 7 | 1 / 7 |
| Positive-Negative | 2 / 2 | 5 / 3 |
| ompA-Specificity | 1 / 7 | 5 / 3 |

![paper vs ground truth](figures/paper_vs_ground_truth.jpg)
*Boxes = your Roboflow labels (blue GT+, violet GT−). Yellow circles = notebook's detections.*

The **root cause is slot detection, not colour**:
* Hough picks up several overlapping circles on one disc and misses others. `fill_missing_slots` then pads the count to 8, so "8 detected" always looks successful.
* Dishes shot at an angle are ellipses, which breaks the "ring of 8 at equal angles" assumption.
* The same happens on the full-resolution photo: duplicates on two discs, three discs missed.

  ![full-res](figures/paper_fullres_overlay.jpg)

The colour logic is also fragile: K-means always produces two groups, so an all-positive or all-negative dish is guaranteed to be wrong.

## 5. Small fixes done in the repo

* `src/main.py`: imports fixed (`mark_utils`, `colour_analysis`).
* **Still open in `src/main.py`:** it treats `cls == 0` as positive, but `data.yaml` says class 0 = **negative**. Labels are inverted wherever that script runs. `model/best.pt` is also not in the repo.

## 6. Recommendations for Phase 2–3 (need your decision)

1. **Dye selection.** Have the operator pick the assay (Calcein / Xylenol) in the dashboard, and use the colour-based dye guess only as a cross-check warning. The operator always knows which assay they ran, and it removes the one ambiguous step.
2. **Paper slot detection.** Replace Hough with the YOLO model you already labelled for (`best.pt`), since the labels are good. If you can share `best.pt`, I'll plug it in; otherwise I can retrain it on the 7 labelled images (small, but the discs are visually simple).
3. **Paper classification.** Replace K-means with a fixed a\* threshold calibrated on the 56 labelled discs.
4. **Data request.** 3–5 **full photos** of tubes (as they'd be uploaded), and ideally a few Calcein tubes on a light background and Xylenol on a dark one.
