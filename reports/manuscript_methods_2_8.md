# Manuscript text: image analysis (replaces Section 2.8)

*Written from the current code (`core/`, commit f6baeed) and re-verified evaluation outputs, 28 Nov 2026.*
*Items in **[square brackets]** are facts only the authors can confirm. Fill them in or delete them.*

---

## 2.8 Image acquisition and data processing

### 2.8.1 Image acquisition and datasets

Images of the paper-based LAMP device, comprising multiple reaction zones within a petri dish, and of LAMP reaction tubes containing either calcein or xylenol orange (XO) as the colorimetric indicator, were acquired in JPG, PNG or HEIC format using a smartphone camera **[integrated into the portable heating device; camera model and native resolution]**. The paper-device dataset consisted of seven images containing 52 reaction zones (19 amplification-positive and 33 amplification-negative). Each zone was annotated with a bounding box and a positive/negative label assigned by visual endpoint reading **[Roboflow annotation tool]**. The tube dataset initially consisted of 258 single-tube images. After byte-identical duplicates were removed by MD5 hashing, 39 unique images remained (calcein: 10 positive, 7 negative; XO: 16 positive, 6 negative). Each was labelled by visual endpoint reading (calcein: green, positive; golden, negative; XO: pale yellow, positive; red, negative). Because the tube images showed one tube each, 24 multi-tube test images containing 118 tubes were generated to evaluate tube localisation. Each image contained 3–8 randomly selected tubes of a single indicator, placed side by side on a background sampled from the image borders, and was then randomly rotated (±8°), adjusted in brightness and contrast, and re-encoded as JPEG (quality 70–95).

### 2.8.2 Image-analysis software

Images were analysed with a custom pipeline written in Python 3.11 using OpenCV 4.10, NumPy 1.26, PyTorch 2.10 and Ultralytics 8.4 (YOLOv8) (Bradski 2000; Jocher et al., 2023). Each image was decoded, corrected for its EXIF orientation tag and converted to the RGB colour space. Each image was then processed in four stages: (i) photometric normalisation and image-quality assessment, (ii) automatic discrimination between the paper-device and tube formats, (iii) format-specific localisation of the reaction zones or tube liquids, and (iv) colorimetric classification of each localised sample. All decision rules were deterministic and used fixed parameters; the only trained component was the reaction-zone detector (Section 2.8.5).

### 2.8.3 Photometric normalisation and image-quality assessment

To reduce the influence of ambient lighting, exposure and sensor noise, all images were normalised before analysis. Sensor noise was first estimated from the greyscale image *I*<sub>g</sub> (downscaled to ≤ 800 px) using the method of Immerkær (1996):

σ̂ = √(π/2) · (1/6) · mean( | *I*<sub>g</sub> ∗ *K* | ),  *K* = [[1, −2, 1], [−2, 4, −2], [1, −2, 1]]  (1)

A median filter (3 × 3 for images < 900 px, otherwise 5 × 5) was applied to every image of ≥ 300 px (smaller close-up crops were not filtered, to preserve fine structure), and an edge-preserving bilateral filter (Tomasi and Manduchi 1998) was added only when σ̂ > 2.0. Non-uniform illumination and cast shadows were corrected by flat-field normalisation:

*I*<sub>flat</sub>(*x*, *y*) = *I*(*x*, *y*) · clip( median(*L̃*) / *L̃*(*x*, *y*), 0.5, 2.5 )  (2)

where *L̃* is the luminance smoothed with a Gaussian kernel whose standard deviation is one-twelfth of the image size. Colour casts from tungsten or daylight illumination were removed by grey-world white balancing (Buchsbaum 1980), scaling each channel *c* ∈ {R, G, B} so that the channel means were equal:

*I*′<sub>c</sub> = *I*<sub>c</sub> · μ̄ / μ<sub>c</sub>  (3)

Exposure was then normalised with a global gain anchored on the brightest scene objects (e.g. white paper or tube plastic) rather than the background:

*g* = clip( 235 / *P*<sub>99.5</sub>( max<sub>c</sub> *I*′<sub>c</sub> ), 0.7, 3.0 )  (4)

where *P*<sub>k</sub> denotes the *k*-th percentile. Image quality was assessed simultaneously. An image was flagged as overexposed when > 35% of its pixels were saturated in all channels (≥ 245), as underexposed when *P*<sub>97</sub> of the maximum channel value was < 45, as grainy when σ̂ > 2.0, and as blurred when *P*<sub>99.5</sub> of the absolute Laplacian response of the normalised greyscale image was < 6.0. Flagged images were not rejected. Instead, the flag was reported with the result so the operator could retake the photograph or confirm the reading by eye.

### 2.8.4 Automatic discrimination of assay format

Each image was assigned to the paper-device or tube format using three colorimetric and geometric cues computed on the denoised, white-balanced and exposure-normalised image (512 px; no flat-field correction). For each pixel, chroma was defined from the HSV representation as *C* = *S*·*V*/255. (i) **Warm vividness**: tube readouts are vivid green, yellow, gold or red, whereas the paper readout is pale blue or violet. After a 3 × 3 grey-scale morphological opening, which suppresses isolated noise pixels, the 99.9th-percentile chroma of warm-hued pixels (hue < 180° or > 300°) was mapped to *s*<sub>v</sub> = clip((38 − *P*<sub>99.9</sub>(*C*<sub>warm</sub>))/12, −1, 1). (ii) **Readout hue**: among the 2% most chromatic pixels, the chroma-weighted fraction *f*<sub>cool</sub> with hue between 180° and 300° (blue–violet) gave *s*<sub>h</sub> = clip(2(*f*<sub>cool</sub> − 0.5), −1, 1). (iii) **Dish geometry**: circles were detected with the circular Hough transform (Duda and Hart 1972). The fraction *e* of each circle's perimeter supported by Canny edges (Canny 1986) gave *s*<sub>d</sub> = clip((*e* − 0.6)/0.3, 0, 1). This cue could only add evidence for the paper format, because petri dishes imaged at an angle appear elliptical. The cues were combined as

*S* = 0.55 *s*<sub>v</sub> + 0.30 *s*<sub>h</sub> + 0.15 *s*<sub>d</sub>  (5)

Images with *S* > 0.25 were assigned to the paper format and images with *S* < −0.25 to the tube format. Images with |*S*| ≤ 0.25, or without any coloured readout (both warm and cool chroma peaks < 15), were reported as indeterminate, and the operator was asked to specify the format. For tube images, the indicator (calcein or XO) was always specified by the operator.

### 2.8.5 Analysis of the paper-based device

Reaction zones were localised with a YOLOv8n object detector (Redmon et al., 2016; Jocher et al., 2023) initialised with COCO-pretrained weights (Lin et al., 2014). The detector was fine-tuned on the annotated paper-device images with all reaction zones merged into a single class, so that localisation was learned independently of zone colour. Training used five images, with two held out for validation, for 150 epochs (input size 640 px, batch size 4) with geometric and photometric augmentation (rotation ±20°, perspective, scaling ±50%, translation ±15%, horizontal and vertical flips, HSV jitter and mosaic); the final-epoch weights were retained. At inference, the normalised image (longest side ≤ 2048 px) was processed at two input scales (640 and 1024 px) to retain small zones in distant photographs. Detections with confidence ≥ max(0.25, 0.4 × the highest confidence in the image) were kept, and any box whose intersection with a more confident box exceeded 40% of its own area was discarded as a duplicate.

The colour of each zone was measured within a central ellipse spanning 60% of the box width and height, which excludes the dish rim and edge shadows. Pixels were converted to CIELAB (CIE 2004) in 32-bit floating point, avoiding the quantisation of 8-bit encoding near the class boundary. The median red–green coordinate *ã* of each zone was compared with a fixed threshold τ = 0.25 and an indeterminate band δ = 0.6:

zone = positive (blue) if *ã* < τ − δ;  negative (violet) if *ã* > τ + δ;  indeterminate otherwise  (6)

τ was placed midway between the closest positive (*ã* = −0.92) and negative (*ã* = +1.45) zones of the annotated set. Zones were numbered clockwise from the 12 o'clock position around their common centroid.

### 2.8.6 Analysis of reaction tubes

Tube liquids were localised on the normalised image (longest side ≤ 1600 px) by colour segmentation. Candidate pixels were warm- or green-hued (hue < 180° or > 300°) with chroma *C* > max(30, 0.35 *P*<sub>99.5</sub>(*C*<sub>warm</sub>)). After morphological opening, connected components smaller than 12% of the largest component were discarded. Each component was then reduced to its liquid core. A coloured reflection touching the liquid was separated at the deepest minimum of the column-wise pixel profile (when that minimum fell below 60% of the adjacent maxima), and the most chromatic 50% of the remaining pixels formed the core. Cores more than 3.5 times taller than wide (or wider than tall) were rejected as tinted tube walls. Three further rules removed spurious regions. A less chromatic core within 2.5 core widths of a more chromatic core at the same height was assigned to a bench reflection. A core within 3 widths of another at the same height but with < 75% of its brightness was assigned to a cast shadow. If the remaining cores were aligned vertically rather than horizontally (vertical range > 1.5 × horizontal range), the image was rotated by 90° and the analysis repeated.

The colour of each tube was measured as the median CIELAB value of its liquid core, taken from the normalised image without median filtering (OpenCV 8-bit encoding; *a*\* = *a* − 128, *b*\* = *b* − 128). Indicator-specific rules were applied:

calcein: positive (green) if *a*\* < −3, negative (golden) if *a*\* > −3, indeterminate if |*a*\* + 3| ≤ 4  (7)

XO: positive (pale yellow) if *h*<sub>ab</sub> > 57°, negative (red) if *h*<sub>ab</sub> < 57°, indeterminate if |*h*<sub>ab</sub> − 57°| ≤ 5°,  *h*<sub>ab</sub> = atan2(*b*\*, *a*\*)  (8)

The hue angle *h*<sub>ab</sub> was used for XO because its yellow and red end-points differ in both *a*\* and *b*\*. As a consistency check, each tube was assigned to the nearest indicator by Euclidean distance in the (*a*\*, *b*\*) plane to the class centroids of the reference set (calcein: (−32.1, 38.5) and (7.0, 26.6); XO: (−0.6, 40.2) and (18.7, 10.2)). If at least two-thirds of the tubes in an image were closer to the other indicator, a warning was issued while the operator-selected indicator was retained.

### 2.8.7 Colorimetric readout

For every sample the pipeline reports the class (positive, negative or indeterminate) together with the underlying continuous colorimetric value (*ã* for paper zones, *a*\* for calcein, *h*<sub>ab</sub> for XO) and its signed distance from the decision threshold, so that the strength of each colour change can be compared quantitatively between samples. These values were also displayed as a per-sample colorimetric plot, in which each sample (numbered as in the annotated image) was plotted against its decision value together with the decision threshold and the indeterminate band (Figure X). Indeterminate samples and quality-flagged images were reported as inconclusive and referred for visual confirmation, rather than being forced into a class.

---

## 2.9 Validation of the image-analysis pipeline

Pipeline output was compared with the visual ground-truth labels. Indeterminate calls were counted as inconclusive (not as correct). Sensitivity and specificity were computed per sample (reaction zone or tube).

**Calibration and leave-one-out testing of the colour rules.** For each indicator, the tube thresholds were placed inside the gap between the positive and negative classes of the 39 reference tube images. They were then tested by leave-one-out: the threshold was re-derived from all images except one and applied to the held-out image.

**Generalisation of the paper-device detector.** Seven-fold leave-one-image-out cross-validation was performed: seven detectors were each trained with one annotated image withheld (same training settings), and each was evaluated on its withheld image. A zone was counted as localised when the centre of a detection fell within its annotated box; overlap at IoU ≥ 0.5 was also recorded.

**Format discrimination.** The format classifier was evaluated on all 71 reference images (8 paper-device photographs, 39 single-tube images and 24 multi-tube images) under 9 and 17 perturbation conditions (639 and 1,207 test images, respectively).

**Robustness to acquisition conditions.** Smartphone variability was simulated with 18 perturbations: reduced exposure (gain 0.5), increased exposure (gain 1.2, +15), overexposure (gain 1.35, +25), tungsten cast (channel gains 1.18/1.00/0.72), daylight cast (0.85/0.97/1.18), a linear illumination gradient (0.5–1.15), a cast shadow (55% attenuation), zoom-out (sample occupying 45% of the frame), zoom-in (1.33×), rotation by 15° and 90°, keystone tilt, downsampling to 480 px, Gaussian blur (σ = 0.8% of the image size), Gaussian noise (σ = 12), JPEG compression (quality 35), and a combination of reduced exposure, tungsten cast and tilt. The complete pipeline (format discrimination followed by format-specific analysis) was run on every combination of the 7 paper and 24 multi-tube images with each condition (558 tests). A test was scored correct when the numbers of positive and negative samples matched the ground truth. It was scored as flagged when the operator was asked to intervene (indeterminate format, indeterminate samples or an image-quality warning), and as incorrect otherwise. The same paper images were used to train the final detector, so robustness to lighting and image quality was additionally assessed on the withheld images of the cross-validation folds.

**Comparison with the previous method.** The previous pipeline (Hough circle detection with *k*-means classification of the zone colour; Likas et al., 2003) was evaluated on the same annotated paper images.

**Processing time** was measured on **[workstation: Apple M2, arm64]** as the median of five runs per image, excluding one-time model loading.

---

## 3.x Results (draft, numbers verified against current outputs)

**Format discrimination.** The format classifier assigned all 639 images to the correct format (71 reference images × 9 conditions). Under 17 perturbation conditions it was correct for 1,204 of 1,207 images; the remaining three were returned as indeterminate, with no image assigned to the wrong format.

**Paper device.** In leave-one-image-out cross-validation, the detector localised all 52 reaction zones (52/52) with no spurious detections. 51 zones were classified correctly and one positive zone was returned as indeterminate (*ã* within the indeterminate band); no zone was misclassified. This corresponds to a sensitivity of 94.7% (18/19; 100% of determinate calls) and a specificity of 100% (33/33). On the withheld images, classification remained free of errors under reduced and increased exposure, tungsten and daylight casts, uneven illumination and cast shadows. Under blur, sensor noise and JPEG compression, 47, 45 and 50 of the 52 zones were localised, respectively, with no misclassification of the localised zones. The previous Hough/*k*-means pipeline classified 24 of the 35 zones it matched (68.6%), and 21 of its 56 detections did not correspond to an annotated zone.

**Tubes.** All reference tubes were classified correctly: calcein 17/17 (positive *a*\* −36 to −9; negative *a*\* +4 to +6) and XO 22/22 (positive *h*<sub>ab</sub> 73.6–100.1°; negative 16.3–47.7°). Leave-one-out testing gave 39/39. In the 24 multi-tube images, all 118 tubes were localised, with no spurious detections, and all were classified correctly. **[State clearly that the multi-tube images were synthesised from single-tube images.]**

**Robustness.** Across 558 end-to-end tests, the pipeline returned the correct result in 523 (93.7%), requested operator confirmation in 28 (5.0%) and returned an incorrect result in 7 (1.3%). Four of the seven errors occurred under deliberate overexposure of XO tubes, and one each under increased exposure, zoom-out and 15° rotation, all in closely spaced XO tubes. An earlier version of the pipeline without photometric normalisation and image-quality assessment produced 182 errors in 527 comparable tests (34.5%).

**Processing time.** The median processing time per image, including generation of the annotated image and the colorimetric plot, was 0.37 s (paper, 512 × 512 px), 0.46 s (paper, 960 × 1280 px) and 0.53 s (multi-tube image, 2139 × 1256 px).

---

## Limitations to state in the Discussion

1. Small datasets: 7 annotated paper-device images (52 zones) and 39 unique tube images; the 258 supplied tube images contained 219 duplicates.
2. Multi-tube performance was measured on synthesised images; photographs of physical tube racks (glare, labels, racks, gloves) remain to be evaluated.
3. Thresholds were set on images from a single acquisition setup; cross-device smartphone validation has not been performed. Camera variability was simulated (Section 2.9).
4. Ground truth is visual endpoint reading, not a reference molecular assay **[unless gel/real-time confirmation is available; if so, state it]**.
5. The paper-device robustness table uses the detector's training images; unseen-image robustness is reported separately (cross-validation).

## References (check details against your reference manager)

- Bradski G. (2000) The OpenCV Library. *Dr. Dobb's Journal of Software Tools* 25(11):120–125.
- Buchsbaum G. (1980) A spatial processor model for object colour perception. *Journal of the Franklin Institute* 310(1):1–26.
- Canny J. (1986) A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 8(6):679–698.
- CIE (2004) *Colorimetry*, 3rd ed. Publication CIE 15:2004. Commission Internationale de l'Éclairage, Vienna.
- Duda R.O., Hart P.E. (1972) Use of the Hough transformation to detect lines and curves in pictures. *Communications of the ACM* 15(1):11–15.
- Immerkær J. (1996) Fast noise variance estimation. *Computer Vision and Image Understanding* 64(2):300–302.
- Jocher G., Chaurasia A., Qiu J. (2023) Ultralytics YOLOv8 (software), version 8. https://github.com/ultralytics/ultralytics
- Likas A., Vlassis N., Verbeek J.J. (2003) The global k-means clustering algorithm. *Pattern Recognition* 36(2):451–461. *(only if the comparison with the previous method is kept)*
- Lin T.-Y. et al. (2014) Microsoft COCO: Common objects in context. *ECCV 2014*, LNCS 8693:740–755.
- Priye A. et al. (2018): keep your existing citation if the smartphone-readout context is retained.
- Redmon J., Divvala S., Girshick R., Farhadi A. (2016) You only look once: Unified, real-time object detection. *CVPR 2016*:779–788.
- Tomasi C., Manduchi R. (1998) Bilateral filtering for gray and color images. *ICCV 1998*:839–846.

---

## Corrections needed in *Gene_Masking_Technical_Documentation2.pdf*

| Where | Says | Current code / verified result |
|---|---|---|
| Abstract; §1 step 4; Fig. 1; §4.2; §5.2; §7.3 | The backend returns a **per-sample intensity plot** | **Now implemented** (`core/plot.py`, added 28 Nov 2026): x = sample number (clockwise discs / left-to-right tubes), y = decision value (paper *ã*, Calcein *a*\*, XO *h*<sub>ab</sub>), dashed threshold, shaded indeterminate band, points coloured by call. Returned as `plot` (image) and `plot_data` (JSON); shown and downloadable in the dashboard. These sections of the PDF are now correct. |
| Table 2, Xylenol Orange row | 21/22 (95.5%) + 1 borderline; Sens 93.8% | **22/22 (100%), 0 borderline**; Sens 100% (16/16), Spec 100% (6/6). Positive *h*<sub>ab</sub> 73.6–100.1°, negative 16.3–47.7° (after the Phase 4 photometric normalisation) |
| Table 2, Stage 1 "18 variants" row | 1,207 images, 18 variants | 1,207 = 71 images × **17** conditions (the 18th, "overexposed", was added later) |
| Table 2, Stage 1 rows | "71 base" | 71 = **8** paper photos + 39 tube crops + 24 synthetic racks |
| §6.2 / Abstract | ~0.43 s per image (total benchmark time ÷ 558) | Median per image on Apple M2, model loaded, including overlay and plot: **0.37 s** (paper 512 px), **0.46 s** (paper 960 × 1280), **0.53 s** (tube rack 2139 × 1256). State the hardware. |
| §6.3 | Robustness on 7 paper dishes | These 7 images were also the detector's **training** images. Say so, and cite the cross-validation result for unseen images (0 misclassifications under all lighting/quality conditions). |
| §6.1, multi-tube row | "Synthetic Racks" | Correct. Keep stating explicitly that they are built from single-tube crops. |
| §4.2 decision rule | positive if *a*\* < −0.35; negative if > +0.85 | Correct (τ = 0.25, δ = 0.6). |
| Everything else checked (normalisation formulas, Stage 1 weights, detector training/inference, tube localisation rules, thresholds, cross-check centroids, quality gates) | | Matches the code. |
