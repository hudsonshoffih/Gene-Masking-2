"""Build the two documentation PDFs from the current code and evaluation outputs.

  reports/Gene_Masking_Technical_Documentation_v3.pdf
  reports/Manuscript_Section_2.8_Image_Analysis.pdf

Figures are expected in reports/pdf_build/ (architecture diagram + example
overlays/charts). Robustness numbers are read from reports/robustness.csv.
"""
import csv
from collections import defaultdict
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports/pdf_build"
FONTS = Path("/System/Library/Fonts/Supplemental")

for name, file in [("TNR", "Times New Roman.ttf"), ("TNR-B", "Times New Roman Bold.ttf"),
                   ("TNR-I", "Times New Roman Italic.ttf"), ("TNR-BI", "Times New Roman Bold Italic.ttf"),
                   ("AR", "Arial.ttf"), ("AR-B", "Arial Bold.ttf"), ("AR-I", "Arial Italic.ttf"),
                   ("AR-BI", "Arial Bold Italic.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("TNR", normal="TNR", bold="TNR-B", italic="TNR-I", boldItalic="TNR-BI")
pdfmetrics.registerFontFamily("AR", normal="AR", bold="AR-B", italic="AR-I", boldItalic="AR-BI")

INK = colors.HexColor("#1b1f2a")
ACCENT = colors.HexColor("#3b4f8f")
RULE = colors.HexColor("#c9cfdc")
HEAD_BG = colors.HexColor("#e9edf6")
PLACEHOLDER = "#fff1a8"


def styles(family: str, base: float):
    b = family + "-B"
    return {
        "title": ParagraphStyle("title", fontName=b, fontSize=base + 8, leading=base + 12, textColor=INK,
                                alignment=TA_LEFT, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", fontName=family, fontSize=base - 0.5, leading=base + 3,
                                   textColor=colors.HexColor("#5a6170"), spaceAfter=10),
        "h1": ParagraphStyle("h1", fontName=b, fontSize=base + 3, leading=base + 6, textColor=ACCENT,
                             spaceBefore=12, spaceAfter=5),
        "h2": ParagraphStyle("h2", fontName=b, fontSize=base + 1, leading=base + 4, textColor=INK,
                             spaceBefore=8, spaceAfter=3),
        "body": ParagraphStyle("body", fontName=family, fontSize=base, leading=base * 1.38, textColor=INK,
                               alignment=TA_JUSTIFY, spaceAfter=5),
        "bullet": ParagraphStyle("bullet", fontName=family, fontSize=base, leading=base * 1.35, textColor=INK,
                                 leftIndent=14, bulletIndent=4, spaceAfter=2.5, alignment=TA_LEFT),
        "eq": ParagraphStyle("eq", fontName=family, fontSize=base, leading=base * 1.4, alignment=TA_CENTER),
        "eqno": ParagraphStyle("eqno", fontName=family, fontSize=base, leading=base * 1.4, alignment=TA_LEFT),
        "cap": ParagraphStyle("cap", fontName=family + "-I", fontSize=base - 1.2, leading=(base - 1.2) * 1.3,
                              textColor=colors.HexColor("#444a57"), alignment=TA_JUSTIFY, spaceBefore=3,
                              spaceAfter=9),
        "cell": ParagraphStyle("cell", fontName=family, fontSize=base - 1.4, leading=(base - 1.4) * 1.25,
                               textColor=INK),
        "cellb": ParagraphStyle("cellb", fontName=b, fontSize=base - 1.4, leading=(base - 1.4) * 1.25,
                                textColor=INK),
        "ref": ParagraphStyle("ref", fontName=family, fontSize=base - 1, leading=(base - 1) * 1.3, leftIndent=12,
                              firstLineIndent=-12, spaceAfter=2.5, alignment=TA_LEFT),
        "note": ParagraphStyle("note", fontName=family + "-I", fontSize=base - 1, leading=(base - 1) * 1.3,
                               textColor=colors.HexColor("#5a6170"), spaceAfter=6),
    }


def ph(text: str) -> str:
    """Highlight an item the authors must confirm."""
    return f'<font backColor="{PLACEHOLDER}">[{text}]</font>'


def table(rows, widths, S, header=True, zebra=True, align_right_cols=()):
    data = [[Paragraph(str(c), S["cellb" if (header and i == 0) else "cell"]) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, 0), 0.8, ACCENT),
          ("LINEABOVE", (0, 0), (-1, 0), 0.8, ACCENT), ("LINEBELOW", (0, -1), (-1, -1), 0.8, ACCENT),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f8fb")))
    for c in align_right_cols:
        st.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
    t.setStyle(TableStyle(st))
    return t


def equation(expr: str, number: int, S, width):
    t = Table([[Paragraph(expr, S["eq"]), Paragraph(f"({number})", S["eqno"])]],
              colWidths=[width - 14 * mm, 14 * mm])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
    return t


def fig(path, width, caption, S, max_h=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    w = width; h = w * ih / iw
    if max_h and h > max_h:
        h = max_h; w = h * iw / ih
    return KeepTogether([Image(str(path), width=w, height=h), Paragraph(caption, S["cap"])])


def fig_pair(p1, p2, width, caption, S):
    from reportlab.lib.utils import ImageReader
    cells = []
    for p in (p1, p2):
        iw, ih = ImageReader(str(p)).getSize()
        w = width / 2 - 3 * mm
        cells.append(Image(str(p), width=w, height=w * ih / iw))
    t = Table([cells], colWidths=[width / 2, width / 2])
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (0, 0), (-1, -1), "CENTER")]))
    return KeepTogether([t, Paragraph(caption, S["cap"])])


def footer_factory(label, family):
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(family, 8)
        canvas.setFillColor(colors.HexColor("#7a8090"))
        canvas.drawString(20 * mm, 12 * mm, label)
        canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"Page {doc.page}")
        canvas.setStrokeColor(RULE); canvas.setLineWidth(0.5)
        canvas.line(20 * mm, 16 * mm, A4[0] - 20 * mm, 16 * mm)
        canvas.restoreState()
    return footer


def robustness_rows():
    rows = list(csv.DictReader(open(ROOT / "reports/robustness.csv")))
    agg = defaultdict(lambda: defaultdict(int))
    order = []
    for r in rows:
        if r["condition"] not in order:
            order.append(r["condition"])
        agg[r["condition"]][r["status"]] += 1
    return order, agg, len(rows)


# =====================================================================================
#  1. Technical documentation (v3)
# =====================================================================================
def build_techdoc():
    S = styles("AR", 9.6)
    out = ROOT / "reports/Gene_Masking_Technical_Documentation_v3.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=22 * mm, title="Gene-Masking: Backend Model and Inference Pipeline Reference",
                            author="Gene-Masking project")
    W = A4[0] - 40 * mm
    P = lambda t: Paragraph(t, S["body"])
    B = lambda t: Paragraph(t, S["bullet"], bulletText="•")
    s = []

    s += [Paragraph("Gene-Masking: Backend Model and Inference Pipeline Reference", S["title"]),
          Paragraph("Technical documentation · version 3 · 28 November 2026 · supersedes version 2 "
                    "(corrections listed in Appendix A)", S["subtitle"])]

    s += [Paragraph("Abstract", S["h1"]), P(
        "We present the Gene-Masking backend, a modular, local computer-vision inference pipeline that processes "
        "smartphone photographs of colorimetric LAMP assays and outputs structured positive, negative or indeterminate "
        "(borderline) classifications together with an annotated overlay, a per-sample colorimetric intensity plot and "
        "image-quality warnings. The pipeline decodes uploaded images (JPG, PNG, HEIC or WEBP) with automatic EXIF "
        "orientation correction, applies deterministic photometric normalisation, and routes each image through a "
        "training-free Stage 1 format classifier that combines three weighted colorimetric and geometric cues (warm "
        "vividness, readout hue and dish shape). Images classified as paper assays are processed by a single-class "
        "YOLOv8n disc detector (6.26 MB) at two inference scales (640 and 1024 px) with duplicate suppression, followed "
        "by 32-bit floating-point CIELAB <i>a</i>* thresholding over the inner 60% ellipse of each disc. Images "
        "classified as tube assays (with an operator-selected dye: calcein or xylenol orange) are processed by a "
        "deterministic chroma-core liquid-segmentation pipeline that isolates each liquid while pruning bench "
        "reflections, cast shadows and tube-wall streaks, auto-rotates sideways racks by 90°, and classifies each tube "
        "with calibrated CIELAB rules (<i>a</i>* for calcein; hue angle <i>h</i><sub>ab</sub> for xylenol orange) and "
        "an (<i>a</i>*, <i>b</i>*) centroid dye cross-check. For both formats the backend returns a per-sample "
        "intensity plot of the measured decision value against the calibrated threshold and indeterminate band. "
        "Across 558 end-to-end robustness tests spanning 18 simulated smartphone and lighting conditions, the pipeline "
        "returned 93.7% correct results (523/558), 5.0% operator-flagged results (28/558) and 1.3% errors (7/558). "
        "Median processing time on an Apple M2 workstation was 0.37–0.53 s per image.")]

    # ---------------------------------------------------------------- 1
    s += [Paragraph("1. Pipeline Architecture and Processing Flow", S["h1"]),
          P("The backend executes a sequential, JSON-serialisable inference workflow (Figure 1):"),
          B("<b>Image decoding and orientation:</b> decodes JPG, PNG, HEIC or WEBP bytes to RGB and applies EXIF "
            "orientation transposition."),
          B("<b>Stage 1 format routing:</b> classifies the image as paper, tube or indeterminate. If indeterminate "
            "(and no manual override is given), the pipeline abstains and requests the format from the operator."),
          B("<b>Dye requirement check:</b> for tube images without a selected dye (calcein or xylenol orange), the "
            "pipeline pauses and prompts the operator."),
          B("<b>Assay-specific inference and visualisation:</b> dispatches to the paper or tube branch and returns "
            "per-sample classifications, counts, quality warnings, an annotated RGB overlay and a per-sample "
            "colorimetric intensity plot (image and data)."),
          Spacer(1, 4),
          fig(FIG / "fig1_architecture.png", W * 0.86,
              "Figure 1. End-to-end backend inference architecture. S is the Stage 1 format score; τ and δ denote "
              "the decision threshold and the half-width of the indeterminate band.", S, max_h=150 * mm)]

    # ---------------------------------------------------------------- 2
    s += [Paragraph("2. Photometric Normalisation and Quality Gates", S["h1"]),
          P("Both assay branches apply a deterministic normalisation stack to suppress ambient colour casts, uneven "
            "shadows, exposure variation and sensor noise:"),
          B("<b>Adaptive denoising.</b> Skipped for small crops (max(<i>H</i>, <i>W</i>) &lt; 300 px). A median "
            "filter is applied (3 × 3 if max(<i>H</i>, <i>W</i>) &lt; 900 px, otherwise 5 × 5). Sensor noise is "
            "estimated with Immerkær's (1996) operator on the greyscale image downscaled to ≤ 800 px:"),
          equation("σ<sub>n</sub> = √(π/2) · (1/6) · mean( | <i>I</i><sub>gray</sub> * <i>K</i> | ),   "
                   "<i>K</i> = [[1, −2, 1], [−2, 4, −2], [1, −2, 1]]", 1, S, W),
          Paragraph("Only when σ<sub>n</sub> &gt; 2.0 is a bilateral filter added (<i>d</i> = max(9, floor(max(<i>H</i>, <i>W</i>)/80)) "
                    "rounded to odd, σ<sub>colour</sub> = 60).", S["bullet"]),
          B("<b>Flat-field illumination correction.</b> Skipped if max(<i>H</i>, <i>W</i>) &lt; 300 px. Greyscale "
            "luminance <i>L</i> = gray(<i>I</i>) + 1 is downscaled to 256 px, smoothed with a Gaussian "
            "(σ = max(<i>H</i>′, <i>W</i>′)/12) to give <i>L̃</i>, upscaled bilinearly, and used to rescale the image:"),
          equation("<i>I</i><sub>flat</sub> = clip( <i>I</i> · clip( median(<i>L̃</i>) / <i>L̃</i>, 0.5, 2.5 ), 0, 255 )",
                   2, S, W),
          B("<b>Grey-world white balance and exposure stretch.</b> Channel means are equalised and exposure is "
            "anchored on the 99.5th percentile of the per-pixel maximum channel (bright plastic or paper rather than "
            "background):"),
          equation("<i>f</i><sub>c</sub> = (<i>I</i><sub>c</sub> + 1) · μ<sub>avg</sub> / μ<sub>c</sub>,    "
                   "<i>g</i> = clip( 235 / max(<i>P</i><sub>99.5</sub>(max<sub>c</sub> <i>f</i><sub>c</sub>), 1), 0.7, 3.0 ),"
                   "    <i>I</i><sub>wb</sub> = clip(<i>g</i> · <i>f</i>, 0, 255)", 3, S, W),
          B("<b>Photo-quality gates.</b> Overexposure when the fraction of pixels with min<sub>c</sub> "
            "<i>I</i><sub>c</sub> ≥ 245 exceeds 0.35 (at 640 px); underexposure when <i>P</i><sub>97</sub>(max<sub>c</sub> "
            "<i>I</i><sub>c</sub>) &lt; 45; graininess when σ<sub>n</sub> &gt; 2.0; blur when <i>P</i><sub>99.5</sub>(|Laplacian(gray(<i>I</i>"
            "<sub>wb</sub>))|) &lt; 6.0 (at 800 px). Gates produce warnings; they do not reject the image (Section 7.2).")]

    # ---------------------------------------------------------------- 3
    s += [Paragraph("3. Stage 1: Assay Format Classification", S["h1"]),
          P("The format classifier resizes the input to a longest side of 512 px, applies denoising, white balance and "
            "exposure stretch (without flat-field correction), and combines three interpretable cues in [−1, 1] "
            "(positive = paper, negative = tube). HSV chroma is <i>C</i> = <i>S</i>·<i>V</i>/255."),
          B("<b>Warm vividness (<i>w</i><sub>1</sub> = 0.55).</b> After a 3 × 3 grey-scale morphological opening of "
            "<i>C</i> (suppressing isolated noise speckles), the 99.9th percentile over warm/green hues "
            "(<i>H</i> &lt; 180° or <i>H</i> &gt; 300°) gives <i>s</i><sub>vivid</sub> = clip((38 − "
            "<i>P</i><sub>99.9</sub>(<i>C</i><sub>warm</sub>))/12, −1, 1)."),
          B("<b>Readout hue (<i>w</i><sub>2</sub> = 0.30).</b> Among vivid pixels (<i>C</i> ≥ max(25, "
            "<i>P</i><sub>98</sub>(<i>C</i>))), the chroma-weighted fraction <i>f</i><sub>cool</sub> with "
            "180° ≤ <i>H</i> ≤ 300° gives <i>s</i><sub>hue</sub> = clip(2(<i>f</i><sub>cool</sub> − 0.5), −1, 1)."),
          B("<b>Dish shape (<i>w</i><sub>3</sub> = 0.15, positive only).</b> Circular Hough transform (dp = 1.5, "
            "<i>r</i> from 0.25<i>m</i> to 0.55<i>m</i>) on the blurred greyscale image; dilated (5 × 5) Canny edge support "
            "<i>e</i> along 240 perimeter samples (≥ 70% in bounds) gives <i>s</i><sub>dish</sub> = "
            "clip((<i>e</i> − 0.6)/0.3, 0, 1)."),
          equation("<i>S</i> = 0.55 <i>s</i><sub>vivid</sub> + 0.30 <i>s</i><sub>hue</sub> + 0.15 <i>s</i><sub>dish</sub>",
                   4, S, W),
          P("<b>Decision rule.</b> The classifier returns <i>indeterminate</i> if max(<i>P</i><sub>99.9</sub>(<i>C</i>"
            "<sub>warm</sub>), <i>P</i><sub>99.9</sub>(<i>C</i><sub>cool</sub>)) &lt; 15 (no coloured readout) or "
            "|<i>S</i>| &lt; 0.25; otherwise it routes to paper (<i>S</i> &gt; 0) or tube (<i>S</i> &lt; 0).")]

    # ---------------------------------------------------------------- 4
    s += [Paragraph("4. Paper Assay Model", S["h1"]), Paragraph("4.1 Disc detection", S["h2"]),
          P("<b>Model and training.</b> YOLOv8n (6.26 MB), fine-tuned from COCO-pretrained weights on a single merged "
            "class (<i>disc</i>) so that the detector learns zone geometry independently of zone colour. Training: "
            "5 annotated images (2 for validation), 150 epochs, input 640 px, batch 4, close_mosaic = 30, patience = 0, "
            "seed 0, with geometric and photometric augmentation (rotation ±20°, perspective 0.0005, scale ±50%, "
            "translation ±15%, horizontal/vertical flips 0.5, HSV jitter, mosaic 1.0). Final-epoch weights are kept, "
            "because 'best' checkpoints chosen on a two-image validation split stopped prematurely (epoch 36)."),
          P("<b>Multi-scale inference and duplicate suppression.</b> Input is capped at a longest side of 2048 px and "
            "normalised (Section 2). Inference runs at 640 and 1024 px (conf = 0.01, IoU = 0.5). Boxes with confidence "
            "≥ max(0.25, 0.4 × top confidence) are kept, and a box is removed as a duplicate when its intersection with "
            "a more confident box exceeds 40% of the smaller box."),
          Paragraph("4.2 Colour classification and intensity plot", S["h2"]),
          P("Colour is measured on the normalised image without median filtering (flat-field, white balance, "
            "exposure). For each box an inner ellipse (semi-axes 0.3<i>w</i>, 0.3<i>h</i>) excludes dish rims and edge "
            "shadows. Pixels are converted to 32-bit floating-point CIELAB, avoiding 8-bit quantisation across the "
            "narrow class boundary, and the median <i>ã</i> is thresholded (τ = 0.25, δ = 0.6):"),
          equation("positive (blue) if <i>ã</i> &lt; −0.35;   negative (violet) if <i>ã</i> &gt; +0.85;   "
                   "indeterminate if |<i>ã</i> − 0.25| ≤ 0.6", 5, S, W),
          P("Discs are numbered clockwise from 12 o'clock around their centroid. The backend returns a per-disc "
            "intensity plot (Figure 2) showing the measured <i>ã</i> of each numbered disc against the threshold and "
            "indeterminate band; the plotted values are also returned as data (<i>plot_data</i>)."),
          fig_pair(FIG / "ex_paper_overlay.jpg", FIG / "ex_paper_plot.png", W,
                   "Figure 2. Paper assay output for an eight-zone device: annotated overlay (left; blue = positive, "
                   "violet = negative) and per-disc intensity plot (right; dashed line = threshold τ = 0.25, shaded "
                   "band = indeterminate zone ±0.6). Result: 4 positive, 4 negative, in agreement with the annotation.",
                   S)]

    # ---------------------------------------------------------------- 5
    s += [Paragraph("5. Tube Assay Model", S["h1"]), Paragraph("5.1 Liquid localisation", S["h2"]),
          P("Input is capped at a longest side of 1600 px. Localisation operates on the denoised, normalised image:"),
          B("<b>Candidate mask:</b> warm/green hues (<i>H</i> &lt; 180° or <i>H</i> &gt; 300°) with chroma <i>C</i> &gt; "
            "max(30, 0.35 <i>P</i><sub>99.5</sub>(<i>C</i><sub>warm</sub>)); morphological opening (<i>k</i> = "
            "max(3, round(min(<i>H</i>, <i>W</i>)/150)), odd); components with area ≥ max(20, 0.12 <i>A</i><sub>max</sub>)."),
          B("<b>Reflection splitting and core extraction:</b> touching liquid-and-reflection lobes are split at the "
            "deepest valley of the column-sum profile when it falls below 0.6 × the smaller adjacent peak, keeping the "
            "higher-chroma lobe; the core is the largest connected component of the top 50% chroma pixels. Cores with "
            "aspect ratio &gt; 3.5 are rejected as tinted tube-wall streaks."),
          B("<b>Inter-blob pruning:</b> a less vivid core at the same height (vertical overlap ≥ 40%) within 2.5 core "
            "widths of a more vivid core is a reflection; a core within 3.0 × the smaller width of another whose "
            "brightness <i>V</i> &lt; 0.75 <i>V</i><sub>other</sub> is a cast shadow."),
          B("<b>Auto-rotation:</b> if ≥ 2 cores align vertically (ptp(<i>c</i><sub>y</sub>) &gt; 1.5 · "
            "ptp(<i>c</i><sub>x</sub>)), the image is rotated 90° clockwise and localisation is repeated. Output is "
            "capped at 24 tubes, numbered left to right."),
          Paragraph("5.2 Per-dye classification, intensity plot and cross-check", S["h2"]),
          P("Colour is measured on the normalised image without median filtering, as the median CIELAB value inside "
            "each core (OpenCV 8-bit encoding: <i>a</i>* = <i>a</i><sub>8-bit</sub> − 128, <i>b</i>* = "
            "<i>b</i><sub>8-bit</sub> − 128; <i>h</i><sub>ab</sub> = atan2(<i>b</i>*, <i>a</i>*) mod 360°)."),
          table([["Dye", "Decision feature", "Positive rule", "Negative rule", "Indeterminate band",
                  "Reference range (positive / negative)"],
                 ["Calcein", "<i>a</i>*", "<i>a</i>* &lt; −3.0 (green)", "<i>a</i>* &gt; −3.0 (golden)",
                  "±4.0 ([−7.0, +1.0])", "−36.0 … −9.0  /  +4.0 … +6.0"],
                 ["Xylenol Orange", "<i>h</i><sub>ab</sub>", "<i>h</i><sub>ab</sub> &gt; 57.0° (pale yellow)",
                  "<i>h</i><sub>ab</sub> &lt; 57.0° (red)", "±5.0° ([52.0°, 62.0°])", "73.6° … 100.1°  /  16.3° … 47.7°"]],
                [24 * mm, 20 * mm, 30 * mm, 28 * mm, 30 * mm, W - 132 * mm], S),
          Paragraph("Table 1. Per-dye CIELAB classification thresholds and the observed ranges in the 39 reference tube "
                    "images after photometric normalisation.", S["cap"]),
          P("<b>Intensity plot and dye cross-check.</b> The backend returns a per-tube intensity plot of the decision "
            "feature (<i>a</i>* for calcein, <i>h</i><sub>ab</sub> for xylenol orange) across tubes 1…<i>N</i> with the "
            "dye-specific threshold and indeterminate band (Figure 3). It also computes, for each tube, the nearest "
            "reference class centre in the (<i>a</i>*, <i>b</i>*) plane (calcein: (−32.1, 38.5), (7.0, 26.6); xylenol "
            "orange: (−0.6, 40.2), (18.7, 10.2)). If ≥ 2/3 of tubes are closer to the other dye, a confirmation warning "
            "is emitted while the operator's dye selection is kept."),
          fig_pair(FIG / "ex_xylenol_overlay.jpg", FIG / "ex_xylenol_plot.png", W,
                   "Figure 3. Tube assay output for a six-tube xylenol orange image: annotated overlay (left; magenta "
                   "outline = measured liquid core, green box = positive, red box = negative) and per-tube intensity plot "
                   "of the hue angle (right; threshold 57°, indeterminate band ±5°). Result: 1 positive, 5 negative, in "
                   "agreement with the ground truth.", S)]

    # ---------------------------------------------------------------- 6
    order, agg, n_rob = robustness_rows()
    s += [Paragraph("6. Validation Results, Processing Time and Robustness", S["h1"]),
          Paragraph("6.1 Comparison against manual and visual ground truth", S["h2"]),
          P("Automated classifications were compared with human-annotated ground truth (bounding boxes and "
            "positive/negative labels for paper zones; visual class labels for tube images). Indeterminate calls are "
            "counted as not correct; sensitivity is also given for determinate calls only."),
          table([["Evaluation", "Sample size", "Accuracy / agreement", "Sensitivity / specificity", "Notes"],
                 ["Stage 1 format classifier (9 conditions)", "639 images (71 × 9)", "639/639 (100%)", "—",
                  "0 indeterminate, 0 wrong. 71 = 8 paper photos + 39 tube images + 24 synthetic racks"],
                 ["Stage 1 format classifier (17 conditions)", "1,207 images (71 × 17)", "1,204/1,207 (99.75%)", "—",
                  "3 indeterminate (abstained), 0 wrong"],
                 ["Paper assay, 7-fold leave-one-image-out", "7 dishes, 52 zones (19+, 33−)",
                  "52/52 localised; 51/52 (98.1%)", "94.7% (18/19; 100% of determinate) / 100% (33/33)",
                  "1 positive indeterminate (porA-sensitivity); 0 wrong; 0 spurious detections"],
                 ["Legacy paper baseline (Hough + k-means)", "7 dishes", "24/35 matched (68.6%)", "—",
                  "21/56 detections not on an annotated zone"],
                 ["Tube images, calcein", "17 unique (10+, 7−)", "17/17 (100%)", "100% (10/10) / 100% (7/7)",
                  "0 indeterminate, 0 wrong; leave-one-out 17/17"],
                 ["Tube images, xylenol orange", "22 unique (16+, 6−)", "22/22 (100%)", "100% (16/16) / 100% (6/6)",
                  "0 indeterminate, 0 wrong; leave-one-out 22/22"],
                 ["Multi-tube synthetic racks", "24 images, 118 tubes", "24/24 images; 118/118 (100%)",
                  "100% / 100%", "Built from single-tube images; 0 missed, 0 extra, 0 wrong"]],
                [38 * mm, 28 * mm, 30 * mm, 33 * mm, W - 129 * mm], S),
          Paragraph("Table 2. Quantitative validation against ground-truth labels (current pipeline).", S["cap"]),
          Paragraph("6.2 Processing time", S["h2"]),
          P("Median of five runs per image on an Apple M2 (arm64, MPS) workstation with the model already loaded, "
            "including the annotated overlay and intensity plot:"),
          table([["Image", "Size (px)", "Median time"],
                 ["Paper dish", "512 × 512", "0.37 s"], ["Paper dish", "960 × 1280", "0.46 s"],
                 ["Multi-tube rack", "2139 × 1256", "0.53 s"]], [60 * mm, 40 * mm, 30 * mm], S),
          Spacer(1, 6),
          Paragraph("6.3 Performance under lighting and simulated camera variations", S["h2"]),
          P(f"End-to-end robustness was evaluated on {n_rob} test cases (7 paper dishes + 24 tube racks × 18 simulated "
            "conditions). A case is <i>correct</i> when the positive and negative counts match the ground truth, "
            "<i>flagged</i> when the operator is asked to intervene (indeterminate format, indeterminate samples or a "
            "quality warning), and <i>wrong</i> otherwise.")]
    rows = [["Condition", "Correct", "Flagged", "Wrong"]]
    tot = defaultdict(int)
    for c in order:
        a = agg[c]; rows.append([c, a["correct"], a["flagged"], a["WRONG"]])
        for k in ("correct", "flagged", "WRONG"):
            tot[k] += a[k]
    rows.append(["<b>Total</b>", f"<b>{tot['correct']} ({tot['correct'] / n_rob:.1%})</b>",
                 f"<b>{tot['flagged']} ({tot['flagged'] / n_rob:.1%})</b>", f"<b>{tot['WRONG']} ({tot['WRONG'] / n_rob:.1%})</b>"])
    s += [table(rows, [60 * mm, 30 * mm, 30 * mm, 30 * mm], S, align_right_cols=(1, 2, 3)),
          Paragraph("Table 3. End-to-end robustness per condition (31 images each). An earlier version without "
                    "photometric normalisation and quality gates produced 182/527 wrong results (34.5%).", S["cap"]),
          P("<b>Remaining errors (7/558):</b> 4 under deliberate overexposure (washed-out xylenol orange) and 1 each "
            "under +20% exposure, 45% zoom-out and 15° rotation, all on closely spaced xylenol orange tubes."),
          P("<b>Unseen paper images.</b> The seven paper dishes in Table 3 were also the detector's training images. On "
            "the withheld images of the cross-validation folds, no zone was misclassified under any lighting or quality "
            "condition; blur, sensor noise and JPEG (q35) reduced localisation to 47, 45 and 50 of 52 zones respectively."),
          P("<b>Camera hardware note:</b> cross-device smartphone testing has not yet been performed; camera variability "
            "was simulated through 18 photometric, resolution (down to 480 px), compression and geometric perturbations "
            "together with EXIF/HEIC decoding.")]

    # ---------------------------------------------------------------- 7
    s += [Paragraph("7. Image Acquisition, Quality Handling and Deployment Status", S["h1"]),
          Paragraph("7.1 Recommended image-acquisition guidelines", S["h2"]),
          B("<b>Lighting:</b> even, bright illumination (near a window or under a white lamp); avoid direct sunlight or "
            "flash glare."),
          B("<b>Background:</b> plain white or light-grey surface; avoid coloured or patterned backgrounds."),
          B("<b>Positioning:</b> tubes upright in a single row with the liquid visible; the whole dish or all tubes "
            "inside the frame."),
          B("<b>Distance and focus:</b> 20–40 cm, tap to focus."),
          B("<b>Resolution and formats:</b> JPG, PNG, HEIC and WEBP; images are downscaled to a longest side of 2048 px "
            "(paper) or 1600 px (tubes) and remain readable down to 480 px."),
          Paragraph("7.2 Image-quality handling (warnings, not rejection)", S["h2"]),
          P("Blurred, grainy, under- or overexposed images are not rejected; the quality gates append human-readable "
            "warnings and processing continues so that the operator can verify the overlay and intensity plot. A hard "
            "failure (ok = false) is returned only when no paper discs or no tube liquid can be localised, or when Stage 1 "
            "abstains and no manual format override is given."),
          Paragraph("7.3 Outputs, hosting and integration", S["h2"]),
          B("<b>Outputs:</b> per-sample index, call, CIELAB values (<i>a</i>*, <i>b</i>*, <i>L</i>, and <i>h</i><sub>ab</sub> "
            "for tubes), signed margin, measured RGB swatch, counts, warnings, annotated overlay (image), intensity plot "
            "(image) and plot data (JSON)."),
          B("<b>Hosting:</b> runs locally on a workstation (CPU, Apple MPS or CUDA); not yet deployed to a server."),
          B("<b>Interfaces:</b> a Streamlit testing dashboard (port 8501) with plain-language results, colour key, "
            "intensity plot, downloads and operator feedback logging; and a single-call Python entry point "
            "(<i>core.pipeline.run</i>) returning a JSON-serialisable dictionary."),
          B("<b>Mobile integration:</b> a REST API (e.g. FastAPI) and Flutter client are not yet implemented; the entry "
            "point is ready to be wrapped by an endpoint that accepts image bytes and optional dye/format parameters."),
          B("<b>Authentication:</b> none in the current local testing build.")]

    # ---------------------------------------------------------------- 8
    s += [Paragraph("8. Known Limitations", S["h1"]),
          B("Small datasets: 7 annotated paper images (52 zones) and 39 unique tube images (258 supplied, 219 duplicates)."),
          B("Multi-tube performance is measured on synthesised images; photographs of real racks remain to be evaluated."),
          B("Thresholds come from a single acquisition setup; cross-device validation is pending."),
          B("Ground truth is visual endpoint reading.")]

    # ---------------------------------------------------------------- Appendix
    s += [Paragraph("Appendix A. Changes from version 2", S["h1"]),
          table([["Section", "Version 2", "Version 3 (current code)"],
                 ["Abstract, §1, Fig. 1, §4.2, §5.2, §7.3", "Intensity plot described but not implemented",
                  "Implemented (core/plot.py) and shown in Figures 2–3"],
                 ["Table 2, xylenol orange", "21/22 (95.5%) + 1 borderline; sensitivity 93.8%",
                  "22/22 (100%), 0 borderline; sensitivity 100%"],
                 ["Table 2, Stage 1", "1,207 images over 18 variants; '71 base'",
                  "1,207 = 71 × 17 conditions; 71 = 8 paper + 39 tube + 24 racks"],
                 ["Abstract, §6.2", "~0.43 s per image (benchmark total ÷ 558)",
                  "Median 0.37–0.53 s per image, hardware stated, including plot"],
                 ["§6.3", "Paper robustness without caveat",
                  "States that paper images were training images; adds unseen-image result"],
                 ["Table 1", "Thresholds only", "Adds observed reference ranges after normalisation"],
                 ["§8", "—", "Known limitations added"]],
                [40 * mm, 60 * mm, W - 100 * mm], S)]

    doc.build(s, onFirstPage=footer_factory("Gene-Masking · Technical documentation v3", "AR"),
              onLaterPages=footer_factory("Gene-Masking · Technical documentation v3", "AR"))
    return out


# =====================================================================================
#  2. Manuscript section 2.8 (+ 2.9, results draft, limitations, references)
# =====================================================================================
def build_manuscript():
    S = styles("TNR", 11)
    out = ROOT / "reports/Manuscript_Section_2.8_Image_Analysis.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=25 * mm, rightMargin=25 * mm, topMargin=22 * mm,
                            bottomMargin=24 * mm, title="Section 2.8 Image acquisition and data processing (revised)")
    W = A4[0] - 50 * mm
    P = lambda t: Paragraph(t, S["body"])
    s = [Paragraph("2.8 Image acquisition and data processing", S["title"]),
         Paragraph("Revised manuscript text for the current Gene-Masking pipeline · 28 November 2026. "
                   f'Highlighted items {ph("like this")} must be confirmed or completed by the authors.', S["subtitle"])]

    s += [Paragraph("2.8.1 Image acquisition and datasets", S["h2"]), P(
        "Images of the paper-based LAMP device, comprising multiple reaction zones within a petri dish, and of LAMP "
        "reaction tubes containing either calcein or xylenol orange (XO) as the colorimetric indicator, were acquired in "
        f"JPG, PNG or HEIC format using a smartphone camera {ph('integrated into the portable heating device; camera model and native resolution')}. "
        "The paper-device dataset consisted of seven images containing 52 reaction zones (19 amplification-positive and "
        "33 amplification-negative). Each zone was annotated with a bounding box and a positive/negative label assigned by "
        f"visual endpoint reading {ph('annotation tool, e.g. Roboflow')}. The tube dataset initially consisted of 258 "
        "single-tube images. After byte-identical duplicates were removed by MD5 hashing, 39 unique images remained "
        "(calcein: 10 positive, 7 negative; XO: 16 positive, 6 negative). Each was labelled by visual endpoint reading "
        "(calcein: green, positive; golden, negative; XO: pale yellow, positive; red, negative). Because the tube images "
        "showed one tube each, 24 multi-tube test images containing 118 tubes were generated to evaluate tube "
        "localisation. Each image contained 3–8 randomly selected tubes of a single indicator, placed side by side on a "
        "background sampled from the image borders, and was then randomly rotated (±8°), adjusted in brightness and "
        "contrast, and re-encoded as JPEG (quality 70–95).")]

    s += [Paragraph("2.8.2 Image-analysis software", S["h2"]), P(
        "Images were analysed with a custom pipeline written in Python 3.11 using OpenCV 4.10, NumPy 1.26, PyTorch 2.10 "
        "and Ultralytics 8.4 (YOLOv8) (Bradski 2000; Jocher et al., 2023). Each image was decoded, corrected for its EXIF "
        "orientation tag and converted to the RGB colour space. Each image was then processed in four stages: (i) "
        "photometric normalisation and image-quality assessment, (ii) automatic discrimination between the paper-device "
        "and tube formats, (iii) format-specific localisation of the reaction zones or tube liquids, and (iv) "
        "colorimetric classification of each localised sample. All decision rules were deterministic and used fixed "
        "parameters; the only trained component was the reaction-zone detector (Section 2.8.5).")]

    s += [Paragraph("2.8.3 Photometric normalisation and image-quality assessment", S["h2"]),
          P("To reduce the influence of ambient lighting, exposure and sensor noise, all images were normalised before "
            "analysis. Sensor noise was first estimated from the greyscale image <i>I</i><sub>g</sub> (downscaled to "
            "≤ 800 px) using the method of Immerkær (1996):"),
          equation("σ<sub>n</sub> = √(π/2) · (1/6) · mean( | <i>I</i><sub>g</sub> * <i>K</i> | ),   "
                   "<i>K</i> = [[1, −2, 1], [−2, 4, −2], [1, −2, 1]]", 1, S, W),
          P("A median filter (3 × 3 for images &lt; 900 px, otherwise 5 × 5) was applied to every image of ≥ 300 px "
            "(smaller close-up crops were not filtered, to preserve fine structure), and an edge-preserving bilateral "
            "filter (Tomasi and Manduchi 1998) was added only when σ<sub>n</sub> &gt; 2.0. Non-uniform illumination and cast "
            "shadows were corrected by flat-field normalisation:"),
          equation("<i>I</i><sub>flat</sub>(<i>x</i>, <i>y</i>) = <i>I</i>(<i>x</i>, <i>y</i>) · clip( median(<i>L̃</i>) / "
                   "<i>L̃</i>(<i>x</i>, <i>y</i>), 0.5, 2.5 )", 2, S, W),
          P("where <i>L̃</i> is the luminance smoothed with a Gaussian kernel whose standard deviation is one-twelfth of "
            "the image size. Colour casts from tungsten or daylight illumination were removed by grey-world white "
            "balancing (Buchsbaum 1980), scaling each channel <i>c</i> (R, G or B) so that the channel means were equal:"),
          equation("<i>I</i>′<sub>c</sub> = <i>I</i><sub>c</sub> · μ<sub>avg</sub> / μ<sub>c</sub>", 3, S, W),
          P("Exposure was then normalised with a global gain anchored on the brightest scene objects (e.g. white paper "
            "or tube plastic) rather than the background:"),
          equation("<i>g</i> = clip( 235 / <i>P</i><sub>99.5</sub>( max<sub>c</sub> <i>I</i>′<sub>c</sub> ), 0.7, 3.0 )",
                   4, S, W),
          P("where <i>P</i><sub>k</sub> denotes the <i>k</i>-th percentile. Image quality was assessed simultaneously. An "
            "image was flagged as overexposed when &gt; 35% of its pixels were saturated in all channels (≥ 245), as "
            "underexposed when <i>P</i><sub>97</sub> of the maximum channel value was &lt; 45, as grainy when σ<sub>n</sub> &gt; 2.0, "
            "and as blurred when <i>P</i><sub>99.5</sub> of the absolute Laplacian response of the normalised greyscale "
            "image was &lt; 6.0. Flagged images were not rejected. Instead, the flag was reported with the result so "
            "the operator could retake the photograph or confirm the reading by eye.")]

    s += [Paragraph("2.8.4 Automatic discrimination of assay format", S["h2"]),
          P("Each image was assigned to the paper-device or tube format using three colorimetric and geometric cues "
            "computed on the denoised, white-balanced and exposure-normalised image (512 px; no flat-field correction). "
            "For each pixel, chroma was defined from the HSV representation as <i>C</i> = <i>S</i>·<i>V</i>/255. "
            "(i) <i>Warm vividness</i>: tube readouts are vivid green, yellow, gold or red, whereas the paper readout is "
            "pale blue or violet. After a 3 × 3 grey-scale morphological opening, which suppresses isolated noise pixels, "
            "the 99.9th-percentile chroma of warm-hued pixels (hue &lt; 180° or &gt; 300°) was mapped to "
            "<i>s</i><sub>v</sub> = clip((38 − <i>P</i><sub>99.9</sub>(<i>C</i><sub>warm</sub>))/12, −1, 1). "
            "(ii) <i>Readout hue</i>: among the 2% most chromatic pixels, the chroma-weighted fraction "
            "<i>f</i><sub>cool</sub> with hue between 180° and 300° (blue–violet) gave <i>s</i><sub>h</sub> = "
            "clip(2(<i>f</i><sub>cool</sub> − 0.5), −1, 1). (iii) <i>Dish geometry</i>: circles were detected with the "
            "circular Hough transform (Duda and Hart 1972). The fraction <i>e</i> of each circle's perimeter supported by "
            "Canny edges (Canny 1986) gave <i>s</i><sub>d</sub> = clip((<i>e</i> − 0.6)/0.3, 0, 1). This cue could only "
            "add evidence for the paper format, because petri dishes imaged at an angle appear elliptical. The cues were "
            "combined as"),
          equation("<i>S</i> = 0.55 <i>s</i><sub>v</sub> + 0.30 <i>s</i><sub>h</sub> + 0.15 <i>s</i><sub>d</sub>", 5, S, W),
          P("Images with <i>S</i> &gt; 0.25 were assigned to the paper format and images with <i>S</i> &lt; −0.25 to the "
            "tube format. Images with |<i>S</i>| ≤ 0.25, or without any coloured readout (both warm and cool chroma peaks "
            "&lt; 15), were reported as indeterminate, and the operator was asked to specify the format. For tube images, "
            "the indicator (calcein or XO) was always specified by the operator.")]

    s += [Paragraph("2.8.5 Analysis of the paper-based device", S["h2"]),
          P("Reaction zones were localised with a YOLOv8n object detector (Redmon et al., 2016; Jocher et al., 2023) "
            "initialised with COCO-pretrained weights (Lin et al., 2014). The detector was fine-tuned on the annotated "
            "paper-device images with all reaction zones merged into a single class, so that localisation was learned "
            "independently of zone colour. Training used five images, with two held out for validation, for 150 epochs "
            "(input size 640 px, batch size 4) with geometric and photometric augmentation (rotation ±20°, perspective, "
            "scaling ±50%, translation ±15%, horizontal and vertical flips, HSV jitter and mosaic); the final-epoch "
            "weights were retained. At inference, the normalised image (longest side ≤ 2048 px) was processed at two "
            "input scales (640 and 1024 px) to retain small zones in distant photographs. Detections with confidence "
            "≥ max(0.25, 0.4 × the highest confidence in the image) were kept, and any box whose intersection with a "
            "more confident box exceeded 40% of its own area was discarded as a duplicate."),
          P("The colour of each zone was measured within a central ellipse spanning 60% of the box width and height, "
            "which excludes the dish rim and edge shadows. Pixels were converted to CIELAB (CIE 2004) in 32-bit floating "
            "point, avoiding the quantisation of 8-bit encoding near the class boundary. The median red–green coordinate "
            "<i>ã</i> of each zone was compared with a fixed threshold τ = 0.25 and an indeterminate band δ = 0.6:"),
          equation("zone = positive (blue) if <i>ã</i> &lt; τ − δ;   negative (violet) if <i>ã</i> &gt; τ + δ;   "
                   "indeterminate otherwise", 6, S, W),
          P("τ was placed midway between the closest positive (<i>ã</i> = −0.92) and negative (<i>ã</i> = +1.45) zones "
            "of the annotated set. Zones were numbered clockwise from the 12 o'clock position around their common "
            "centroid.")]

    s += [Paragraph("2.8.6 Analysis of reaction tubes", S["h2"]),
          P("Tube liquids were localised on the normalised image (longest side ≤ 1600 px) by colour segmentation. "
            "Candidate pixels were warm- or green-hued (hue &lt; 180° or &gt; 300°) with chroma <i>C</i> &gt; max(30, "
            "0.35 <i>P</i><sub>99.5</sub>(<i>C</i><sub>warm</sub>)). After morphological opening, connected components "
            "smaller than 12% of the largest component were discarded. Each component was then reduced to its liquid "
            "core. A coloured reflection touching the liquid was separated at the deepest minimum of the column-wise "
            "pixel profile (when that minimum fell below 60% of the adjacent maxima), and the most chromatic 50% of the "
            "remaining pixels formed the core. Cores more than 3.5 times taller than wide (or wider than tall) were "
            "rejected as tinted tube walls. Three further rules removed spurious regions. A less chromatic core within "
            "2.5 core widths of a more chromatic core at the same height was assigned to a bench reflection. A core "
            "within 3 widths of another at the same height but with &lt; 75% of its brightness was assigned to a cast "
            "shadow. If the remaining cores were aligned vertically rather than horizontally (vertical range &gt; 1.5 × "
            "horizontal range), the image was rotated by 90° and the analysis repeated."),
          P("The colour of each tube was measured as the median CIELAB value of its liquid core, taken from the "
            "normalised image without median filtering (OpenCV 8-bit encoding; <i>a</i>* = <i>a</i> − 128, "
            "<i>b</i>* = <i>b</i> − 128). Indicator-specific rules were applied:"),
          equation("calcein:  positive (green) if <i>a</i>* &lt; −3;  negative (golden) if <i>a</i>* &gt; −3;<br/>"
                   "indeterminate if |<i>a</i>* + 3| ≤ 4", 7, S, W),
          equation("XO:  positive (pale yellow) if <i>h</i><sub>ab</sub> &gt; 57°;  negative (red) if "
                   "<i>h</i><sub>ab</sub> &lt; 57°;<br/>indeterminate if |<i>h</i><sub>ab</sub> − 57°| ≤ 5°,  "
                   "with <i>h</i><sub>ab</sub> = atan2(<i>b</i>*, <i>a</i>*)", 8, S, W),
          P("The hue angle <i>h</i><sub>ab</sub> was used for XO because its yellow and red end-points differ in both "
            "<i>a</i>* and <i>b</i>*. As a consistency check, each tube was assigned to the nearest indicator by "
            "Euclidean distance in the (<i>a</i>*, <i>b</i>*) plane to the class centroids of the reference set "
            "(calcein: (−32.1, 38.5) and (7.0, 26.6); XO: (−0.6, 40.2) and (18.7, 10.2)). If at least two-thirds of the "
            "tubes in an image were closer to the other indicator, a warning was issued while the operator-selected "
            "indicator was retained.")]

    s += [Paragraph("2.8.7 Colorimetric readout", S["h2"]), P(
        "For every sample the pipeline reports the class (positive, negative or indeterminate) together with the "
        "underlying continuous colorimetric value (<i>ã</i> for paper zones, <i>a</i>* for calcein, <i>h</i><sub>ab</sub> "
        "for XO) and its signed distance from the decision threshold, so that the strength of each colour change can be "
        "compared quantitatively between samples. These values were also displayed as a per-sample colorimetric plot, in "
        "which each sample (numbered as in the annotated image) was plotted against its decision value together with the "
        f"decision threshold and the indeterminate band (Figure {ph('X')}). Indeterminate samples and quality-flagged "
        "images were reported as inconclusive and referred for visual confirmation, rather than being forced into a class."),
          fig_pair(FIG / "ex_paper_plot.png", FIG / "ex_calcein_plot.png", W,
                   f"Figure {ph('X')}. Per-sample colorimetric plots for (left) a paper-based device with eight reaction "
                   "zones (<i>ã</i>; τ = 0.25, indeterminate band ±0.6) and (right) seven calcein tubes (<i>a</i>*; "
                   "τ = −3, band ±4). Green, positive; red, negative; the dashed line marks the decision threshold.", S)]

    # 2.9
    s += [Paragraph("2.9 Validation of the image-analysis pipeline", S["title"].clone("t2", fontSize=15, leading=19,
                                                                                    spaceBefore=12)),
          P("Pipeline output was compared with the visual ground-truth labels. Indeterminate calls were counted as "
            "inconclusive (not as correct). Sensitivity and specificity were computed per sample (reaction zone or tube)."),
          P("<b>Calibration and leave-one-out testing of the colour rules.</b> For each indicator, the tube thresholds "
            "were placed inside the gap between the positive and negative classes of the 39 reference tube images. They "
            "were then tested by leave-one-out: the threshold was re-derived from all images except one and applied to "
            "the held-out image."),
          P("<b>Generalisation of the paper-device detector.</b> Seven-fold leave-one-image-out cross-validation was "
            "performed: seven detectors were each trained with one annotated image withheld (same training settings), "
            "and each was evaluated on its withheld image. A zone was counted as localised when the centre of a "
            "detection fell within its annotated box; overlap at IoU ≥ 0.5 was also recorded."),
          P("<b>Format discrimination.</b> The format classifier was evaluated on all 71 reference images (8 "
            "paper-device photographs, 39 single-tube images and 24 multi-tube images) under 9 and 17 perturbation "
            "conditions (639 and 1,207 test images, respectively)."),
          P("<b>Robustness to acquisition conditions.</b> Smartphone variability was simulated with 18 perturbations: "
            "reduced exposure (gain 0.5), increased exposure (gain 1.2, +15), overexposure (gain 1.35, +25), tungsten "
            "cast (channel gains 1.18/1.00/0.72), daylight cast (0.85/0.97/1.18), a linear illumination gradient "
            "(0.5–1.15), a cast shadow (55% attenuation), zoom-out (sample occupying 45% of the frame), zoom-in (1.33×), "
            "rotation by 15° and 90°, keystone tilt, downsampling to 480 px, Gaussian blur (σ = 0.8% of the image size), "
            "Gaussian noise (σ = 12), JPEG compression (quality 35), and a combination of reduced exposure, tungsten cast "
            "and tilt. The complete pipeline (format discrimination followed by format-specific analysis) was run on "
            "every combination of the 7 paper and 24 multi-tube images with each condition (558 tests). A test was "
            "scored correct when the numbers of positive and negative samples matched the ground truth. It was scored as "
            "flagged when the operator was asked to intervene (indeterminate format, indeterminate samples or an "
            "image-quality warning), and as incorrect otherwise. The same paper images were used to train the final "
            "detector, so robustness to lighting and image quality was additionally assessed on the withheld images of "
            "the cross-validation folds."),
          P("<b>Comparison with the previous method.</b> The previous pipeline (Hough circle detection with "
            "<i>k</i>-means classification of the zone colour; Likas et al., 2003) was evaluated on the same annotated "
            "paper images."),
          P(f"<b>Processing time</b> was measured on {ph('workstation: Apple M2, arm64')} as the median of five runs per "
            "image, excluding one-time model loading.")]

    # Results draft
    s += [Paragraph("Results (draft for Section 3)", S["title"].clone("t3", fontSize=15, leading=19, spaceBefore=12)),
          Paragraph("All numbers below were re-verified against the current code on 28 November 2026.", S["note"]),
          P("<b>Format discrimination.</b> The format classifier assigned all 639 images to the correct format (71 "
            "reference images × 9 conditions). Under 17 perturbation conditions it was correct for 1,204 of 1,207 images; "
            "the remaining three were returned as indeterminate, with no image assigned to the wrong format."),
          P("<b>Paper device.</b> In leave-one-image-out cross-validation, the detector localised all 52 reaction zones "
            "(52/52) with no spurious detections. 51 zones were classified correctly and one positive zone was returned "
            "as indeterminate (<i>ã</i> within the indeterminate band); no zone was misclassified. This corresponds to a "
            "sensitivity of 94.7% (18/19; 100% of determinate calls) and a specificity of 100% (33/33). On the withheld "
            "images, classification remained free of errors under reduced and increased exposure, tungsten and daylight "
            "casts, uneven illumination and cast shadows. Under blur, sensor noise and JPEG compression, 47, 45 and 50 of "
            "the 52 zones were localised, respectively, with no misclassification of the localised zones. The previous "
            "Hough/<i>k</i>-means pipeline classified 24 of the 35 zones it matched (68.6%), and 21 of its 56 detections "
            "did not correspond to an annotated zone."),
          P("<b>Tubes.</b> All reference tubes were classified correctly: calcein 17/17 (positive <i>a</i>* −36 to −9; "
            "negative <i>a</i>* +4 to +6) and XO 22/22 (positive <i>h</i><sub>ab</sub> 73.6–100.1°; negative "
            "16.3–47.7°). Leave-one-out testing gave 39/39. In the 24 multi-tube images, all 118 tubes were localised, "
            "with no spurious detections, and all were classified correctly "
            f"{ph('state clearly that the multi-tube images were synthesised from single-tube images')}."),
          P("<b>Robustness.</b> Across 558 end-to-end tests, the pipeline returned the correct result in 523 (93.7%), "
            "requested operator confirmation in 28 (5.0%) and returned an incorrect result in 7 (1.3%). Four of the seven "
            "errors occurred under deliberate overexposure of XO tubes, and one each under increased exposure, zoom-out "
            "and 15° rotation, all in closely spaced XO tubes. An earlier version of the pipeline without photometric "
            "normalisation and image-quality assessment produced 182 errors in 527 comparable tests (34.5%)."),
          P("<b>Processing time.</b> The median processing time per image, including generation of the annotated image "
            "and the colorimetric plot, was 0.37 s (paper, 512 × 512 px), 0.46 s (paper, 960 × 1280 px) and 0.53 s "
            "(multi-tube image, 2139 × 1256 px).")]

    s += [Paragraph("Limitations (for the Discussion)", S["h2"])]
    for t in ["Small datasets: 7 annotated paper-device images (52 zones) and 39 unique tube images; the 258 supplied "
              "tube images contained 219 duplicates.",
              "Multi-tube performance was measured on synthesised images; photographs of physical tube racks (glare, "
              "labels, racks, gloves) remain to be evaluated.",
              "Thresholds were set on images from a single acquisition setup; cross-device smartphone validation has not "
              "been performed. Camera variability was simulated (Section 2.9).",
              "Ground truth is visual endpoint reading, not a reference molecular assay "
              f"{ph('unless gel / real-time confirmation is available; if so, state it')}.",
              "The paper-device robustness results use the detector's training images; unseen-image robustness is reported "
              "separately (cross-validation)."]:
        s.append(Paragraph(t, S["bullet"], bulletText="•"))

    s += [Paragraph("References", S["h2"]),
          Paragraph("Check details against your reference manager before submission.", S["note"])]
    for r in [
        "Bradski, G. (2000). The OpenCV Library. <i>Dr. Dobb's Journal of Software Tools</i>, 25(11), 120–125.",
        "Buchsbaum, G. (1980). A spatial processor model for object colour perception. <i>Journal of the Franklin "
        "Institute</i>, 310(1), 1–26.",
        "Canny, J. (1986). A computational approach to edge detection. <i>IEEE Transactions on Pattern Analysis and "
        "Machine Intelligence</i>, 8(6), 679–698.",
        "CIE (2004). <i>Colorimetry</i>, 3rd ed. Publication CIE 15:2004. Commission Internationale de l'Éclairage, Vienna.",
        "Duda, R. O., &amp; Hart, P. E. (1972). Use of the Hough transformation to detect lines and curves in pictures. "
        "<i>Communications of the ACM</i>, 15(1), 11–15.",
        "Immerkær, J. (1996). Fast noise variance estimation. <i>Computer Vision and Image Understanding</i>, 64(2), 300–302.",
        "Jocher, G., Chaurasia, A., &amp; Qiu, J. (2023). <i>Ultralytics YOLOv8</i> (version 8) [Computer software]. "
        "https://github.com/ultralytics/ultralytics",
        "Likas, A., Vlassis, N., &amp; Verbeek, J. J. (2003). The global k-means clustering algorithm. <i>Pattern "
        "Recognition</i>, 36(2), 451–461.",
        "Lin, T.-Y., Maire, M., Belongie, S., et al. (2014). Microsoft COCO: Common objects in context. In <i>Computer "
        "Vision – ECCV 2014</i>, LNCS 8693, 740–755.",
        f"Priye, A., et al. (2018). {ph('keep your existing citation if the smartphone-readout context is retained')}",
        "Redmon, J., Divvala, S., Girshick, R., &amp; Farhadi, A. (2016). You only look once: Unified, real-time object "
        "detection. In <i>Proceedings of CVPR 2016</i>, 779–788.",
        "Tomasi, C., &amp; Manduchi, R. (1998). Bilateral filtering for gray and color images. In <i>Proceedings of ICCV "
        "1998</i>, 839–846."]:
        s.append(Paragraph(r, S["ref"]))

    doc.build(s, onFirstPage=footer_factory("Section 2.8 Image acquisition and data processing (revised)", "TNR"),
              onLaterPages=footer_factory("Section 2.8 Image acquisition and data processing (revised)", "TNR"))
    return out


if __name__ == "__main__":
    print(build_techdoc())
    print(build_manuscript())
