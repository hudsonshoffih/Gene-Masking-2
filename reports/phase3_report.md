# Phase 3 report: tube pipeline and new paper pipeline

*Gene-Masking, 24 Nov 2026. Decisions carried in: the operator picks the dye; paper discs are found by a YOLO model retrained from your Roboflow labels.*

## TL;DR

| | Result |
|---|---|
| **Tube: finding tubes** (24 multi-tube racks, 118 tubes) | **24/24 racks exactly right**, 118/118 tubes, 0 extras |
| **Tube: calls** (39 real crops) | Calcein **17/17**; Xylenol **21/22 + 1 borderline**; 0 wrong. Leave-one-out 39/39 |
| **Tube: end to end** (racks) | **118/118** correct |
| **Paper: colour threshold** (52 labelled discs) | a\* = 0 separates all 52; leave-one-image-out **51/52** (old K-means: 24/35 matched) |
| **Paper: detector + threshold** (leave-one-image-out, final Phase 4 pipeline) | **52/52 discs found, 51 correct, 1 borderline, 0 wrong** |

## 1. Tube pipeline: `core/tube_pipeline.py → analyze(rgb, dye)`

**Finding each tube's liquid** in a single crop or a photo of several tubes:
1. Candidate pixels are vivid (chroma > 35% of the image's peak) and warm/green-hued, since every tube readout is.
2. **Reflection rule:** two blobs at the same height whose centres are closer than 1.6 × the narrower blob's width belong to one tube; the more vivid one is kept. A blob cut off by the image edge doesn't set the width.
3. **Shadow rule:** a blob beside another at the same height with < 75% of its brightness is the cast shadow (Calcein-on-cloth photos), so it's dropped.
4. For each remaining blob, the vivid core gives the liquid colour, measured as the median Lab value.

How each fix moved the rack score:

| Version | Racks exactly right | Problem fixed next |
|---|---|---|
| Candidates + "2 × wider blob" rule | 15/24 (11 tubes missed) | A merged liquid + reflection is twice as wide and swallowed the next tube |
| "1.6 × narrower blob" | 17/24 (8 extras) | Brown shadows beside Calcein tubes counted as tubes |
| + shadow rule | 24/24 | Two single crops found 2 liquids (reflection cut off by the crop edge) |
| + edge-blob width rule | **24/24, and every crop = 1 liquid** | — |

**Calls**, from the operator's dye choice:

| Dye | Feature | Positive | Negative | Rule | Borderline band |
|---|---|---|---|---|---|
| Calcein | a\* | −43 … −10 | +6 … +8 | positive if a\* < −3 | ±4 |
| Xylenol Orange | Lab hue angle | 62° … 96° | 17° … 48° | positive if hue > 57° | ±5° |

For Xylenol I switched from a\* to the **hue angle** atan2(b\*, a\*), because yellow vs red differs in both a\* and b\*; the margin grows from 5 to about 14°.
Only `xylenol_positive_09` comes out *borderline* (61.9°). It's the pinkish tube flagged in Phase 1. Please check that label.

**Dye cross-check (warning only):** if ≥ ⅔ of tubes are closer to the other dye's reference colours, the result says *"…look more like Xylenol Orange than Calcein. Please confirm the dye selection."*

| Test | Result |
|---|---|
| Rack, correct dye selected → no warning | 23/24 |
| Rack, **wrong** dye selected → warning shown | 23/24 |
| Single crop, correct dye → false warning | 4/39 (the same yellowish tubes as in Phase 1) |

![tube overlays](figures/tube_rack_overlays.jpg)
*Magenta = pixels measured. Box colour = call (green POS, red NEG, orange borderline).*

## 2. Paper pipeline: `core/paper_pipeline.py → analyze(rgb)`

The old notebook pipeline now lives in `core/paper_legacy.py`, kept for comparison only.

1. **YOLO disc detector**, a single class "disc". Colour is *not* learned by YOLO, which makes better use of only 7 labelled photos. It's retrained from your labels by `scripts/train_disc_detector.py` → `model/weights/disc_detector.pt`.
2. **Grey-world white balance**, then the median Lab a\* of each disc's inner ellipse.
3. **Fixed threshold a\* = 0** (blue < 0 < violet), with a ±1.5 borderline band. No K-means, so all-positive or all-negative dishes work.
4. Discs are numbered clockwise from 12 o'clock. If the count isn't 8, a warning says so.

Threshold evidence (52 labelled discs, white-balanced a\*):

| | Range | Mean |
|---|---|---|
| Positive (blue) | −8 … −1 | −4.6 |
| Negative (violet) | +1 … +9 | +5.0 |

Leave-one-image-out (threshold re-derived without the test image): **51/52**. The single miss is a positive at a\* = −1, which now falls in the borderline band.
Your notebook's unused `THRESHOLD = 130` equals a\* ≈ +2, so close.

**Disc detector on unseen photos** (`scripts/loio_disc_detector.py` trains 7 models, each without one photo; `scripts/loio_rescore.py` scores them with the final pipeline):

| Held-out photo | Discs found | Correct | Borderline | Wrong |
|---|---|---|---|---|
| ompA-Sensitivity | 8/8 | 8 | 0 | 0 |
| polA-Sensitivity | 8/8 | 8 | 0 | 0 |
| polA-Specificity | 8/8 | 8 | 0 | 0 |
| porA-sensitivity | 8/8 | 7 | 1 | 0 |
| porA-specificity | 8/8 | 8 | 0 | 0 |
| Positive-Negative | 4/4 | 4 | 0 | 0 |
| ompA-Specificity | 8/8 | 8 | 0 | 0 |

Training lessons (applied in Phase 4): "best.pt" was chosen on only 2 validation photos and stopped at epoch 36, which left the detector under-confident. The final model trains 150 epochs, uses the last weights, and removes duplicate boxes.
Note: the paper threshold was refined in Phase 4 to **a\* = 0.25 (float Lab), borderline ±0.6**, after flat-field + white balance.

## 3. Files added or changed in Phase 3

| File | Purpose |
|---|---|
| `core/tube_pipeline.py` | Tube localisation + per-dye call + overlay + dye cross-check |
| `core/paper_pipeline.py` | New paper pipeline (YOLO + threshold) |
| `core/paper_features.py` | White balance + disc colour features |
| `core/paper_legacy.py` | Old notebook pipeline, for comparison |
| `scripts/train_disc_detector.py` | Retrains the disc detector |
| `scripts/loio_disc_detector.py` | Honest leave-one-image-out check of detector + threshold |
| `scripts/eval_tube_localisation.py`, `scripts/calibrate_tube_thresholds.py` | Tube evaluations |
| `model/weights/disc_detector.pt` | Trained detector (6 MB) |
