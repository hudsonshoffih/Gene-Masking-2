# Phase 2 report: Stage 1, paper or tube

*Gene-Masking, 24 Nov 2026. Decision carried in from Phase 1: **the operator picks the dye** (Calcein / Xylenol) for tube images.*

## TL;DR

* `core/format_classifier.py → classify_format(rgb)` returns `paper` / `tube` / `uncertain`, plus a confidence score, the reason when uncertain, and every cue value.
* **639 / 639 correct, 0 uncertain** across 71 reference images × 9 stress variants (rotation, 30% scale, dark, bright, JPEG q40, warm light, cool light, tight crop).
* Blank or black images return `uncertain` ("No coloured readout found") instead of a guess.
* No model training was used. It is three explainable colour/shape rules, which fits the very small dataset.
* **Main caveat:** there are still no real full photos of tubes. The tube "rack" images are composites built from the crops, so please send 3–5 real phone photos to confirm.

## How it decides

The image is first resized to 512 px on its longest side. It then goes through **grey-world white balance and a brightness stretch**, so warm or cool room lighting and dark or bright exposure don't shift colours.

| Cue | Physical idea | Weight | Reference values |
|---|---|---|---|
| **Warm vividness** (main) | Tube liquids are *vivid* green / yellow / gold / red. Nothing on a paper-assay photo is a vivid warm colour. | 0.55 | Peak warm chroma: paper **18–31**, tubes **44–148** |
| **Dye hue** | Among the top 2% most coloured pixels, what share is blue/violet (paper readout)? | 0.30 | Mostly > 0.85 on paper, < 0.5 on tubes |
| **Dish shape** | A large circle with edges along > 60% of its outline (dish seen from above). Positive evidence only. | 0.15 | Only the top-down paper photo triggers it. Tilted dishes are ellipses. |

A score between −0.25 and +0.25 returns **`uncertain`**, and the dashboard will ask the operator instead of guessing.

![scores](figures/format_scores.png)

The closest any image comes to the uncertain band is a score of **0.35** (one tube composite at "jpeg_q40") and **0.41** (one paper photo).

## What changed along the way (and why)

| Attempt | Result | Problem |
|---|---|---|
| Hue share + strict Hough dish | 465 / 639, 54 wrong | Colour casts flipped the hue cue; Hough "found dishes" in tube photos. |
| + white balance, dish cue positive-only | 419 / 639, 19 wrong | The dark cloth behind Calcein tubes turned bluish after white balance and dominated. |
| + only the top 2% most vivid pixels | 589 / 639, 1 wrong | Some paper photos and Calcein racks overlapped at a blue/violet share of 0.5–0.7. |
| **+ warm vividness cue** | **639 / 639, 0 wrong** | — |

## Files

* `core/format_classifier.py`: Stage 1 classifier
* `scripts/make_tube_composites.py`: builds 24 multi-tube "rack" test images (3–8 tubes, rotated, rescaled, re-lit, JPEG-compressed) in `data/tube_composites/`, with tube boxes in `manifest.json` for Phase 3
* `scripts/eval_format.py`: the evaluation above; writes `reports/format_eval.csv`

## Limits to be aware of

1. **Thresholds are set on the same images they're tested on.** The wide gap (31 vs 44 on the main cue) makes overfitting unlikely to matter, but only new photos can prove it.
2. **No real full tube photos yet.** Real photos may include coloured labels, gloves, or racks. A **red or yellow rack or glove in a paper photo** could push it toward "tube"; the dashboard override button is the safety net.
3. A pure noise image is called "tube". That's acceptable for a testing dashboard.

## Next: Phase 3 (tube pipeline)

* Find each tube in a full photo (the composites' `manifest.json` provides the ground-truth boxes) → liquid mask (`core/tube_features.py`, already done) → a\* threshold per dye.
* Thresholds come from Phase 1: Calcein positive if a\* < −2 (margin 16); Xylenol uses a\* and b\* together (positive a\* ≤ 8, negative ≥ 13).
* Paper side: replace the Hough slot detection with your YOLO `best.pt` (or retrain it), and K-means with a fixed threshold.
