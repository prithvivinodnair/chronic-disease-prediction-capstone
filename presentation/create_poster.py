"""
create_poster.py -- Conference poster (40 x 32 in)
================================================================================
Matches Innovation Day reference style:
  - White background, UTA logo top-left
  - Light blue section header bars
  - Larger fonts: title 54pt, headers 28pt, body 18pt
  - Concise bullet points (one sentence per bullet)
  - Real research charts inline
  - 3 sections per column for vertical balance
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

project_root = Path(__file__).resolve().parent.parent
figures = project_root / "reports" / "figures"
poster_dir = project_root / "presentation"
out_path = poster_dir / "final_poster.pptx"

# COLORS
HEADER_BLUE = RGBColor(0x4F, 0x81, 0xBD)
DARK = RGBColor(0x00, 0x00, 0x00)
GRAY = RGBColor(0x59, 0x59, 0x59)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TABLE_HEADER = RGBColor(0x4F, 0x81, 0xBD)
TABLE_ALT = RGBColor(0xDC, 0xE6, 0xF1)
SIG_RED = RGBColor(0xC0, 0x00, 0x00)

# DIMENSIONS (40 x 32 inches)
POSTER_W = 40
POSTER_H = 32

# FONT SIZES (matched to reference)
TITLE_SZ = 60
SUBTITLE_SZ = 32
AUTHORS_SZ = 28
ADVISOR_SZ = 24
SECTION_HEADER_SZ = 30
BODY_SZ = 20
TABLE_SZ = 16
CAPTION_SZ = 14
REF_SZ = 12

prs = Presentation()
prs.slide_width = Inches(POSTER_W)
prs.slide_height = Inches(POSTER_H)
slide = prs.slides.add_slide(prs.slide_layouts[6])

# =============================================================================
# HELPERS
# =============================================================================
def add_rect(left, top, width, height, fill, no_line=True):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                Inches(left), Inches(top),
                                Inches(width), Inches(height))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if no_line:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def add_text(left, top, width, height, paragraphs,
             align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, default_size=BODY_SZ,
             default_color=DARK, default_bold=False, default_italic=False,
             margin_l=0.05, margin_r=0.05):
    """paragraphs = list of paragraphs. Each paragraph = string OR list of (text, opts)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(margin_l)
    tf.margin_right = Inches(margin_r)
    tf.margin_top = Inches(0.05)
    tf.margin_bottom = Inches(0.05)
    tf.vertical_anchor = anchor

    if isinstance(paragraphs, str):
        paragraphs = [paragraphs]

    for i, item in enumerate(paragraphs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(4)
        if isinstance(item, str):
            r = p.add_run()
            r.text = item
            r.font.name = "Calibri"
            r.font.size = Pt(default_size)
            r.font.bold = default_bold
            r.font.italic = default_italic
            r.font.color.rgb = default_color
        else:
            for txt, opts in item:
                r = p.add_run()
                r.text = txt
                r.font.name = opts.get("font", "Calibri")
                r.font.size = Pt(opts.get("size", default_size))
                r.font.bold = opts.get("bold", default_bold)
                r.font.italic = opts.get("italic", default_italic)
                r.font.color.rgb = opts.get("color", default_color)
    return tb


def add_section_header(left, top, width, title, height=0.7):
    """Light blue section header bar."""
    add_rect(left, top, width, height, HEADER_BLUE)
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.1)
    tf.margin_top = Inches(0)
    tf.margin_bottom = Inches(0)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.name = "Calibri"
    r.font.size = Pt(SECTION_HEADER_SZ)
    r.font.bold = True
    r.font.color.rgb = WHITE
    return top + height + 0.15


def add_bullets(left, top, width, height, items, font_size=BODY_SZ,
                line_spacing=1.2):
    """Add a textbox with bullet items. Each item: str or (label, rest)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.08)
    tf.margin_bottom = Inches(0.05)

    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(8)
        p.line_spacing = line_spacing

        r = p.add_run()
        r.text = "•  "
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = DARK

        if isinstance(item, str):
            r = p.add_run()
            r.text = item
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.color.rgb = DARK
        else:
            label, rest = item
            r = p.add_run()
            r.text = label
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.font.bold = True
            r.font.color.rgb = DARK
            if rest:
                r = p.add_run()
                r.text = rest
                r.font.name = "Calibri"
                r.font.size = Pt(font_size)
                r.font.color.rgb = DARK
    return tb


def add_image(path, left, top, width=None, height=None):
    if width is not None and height is not None:
        slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                  width=Inches(width), height=Inches(height))
    elif width is not None:
        slide.shapes.add_picture(str(path), Inches(left), Inches(top),
                                  width=Inches(width))
    else:
        slide.shapes.add_picture(str(path), Inches(left), Inches(top))


def add_table(left, top, width, height, rows, header_row=True,
              col_widths_in=None, font_size=TABLE_SZ, p_value_cols=None):
    n_rows = len(rows)
    n_cols = len(rows[0])
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top),
                                        Inches(width), Inches(height))
    tbl = tbl_shape.table

    if col_widths_in is not None:
        for i, w in enumerate(col_widths_in):
            tbl.columns[i].width = Inches(w)

    for r_idx, row in enumerate(rows):
        for c_idx, cell_val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.08)
            cell.margin_bottom = Inches(0.08)

            if r_idx == 0 and header_row:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TABLE_HEADER
            elif r_idx % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = TABLE_ALT
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE

            tf = cell.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(cell_val)
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            if r_idx == 0 and header_row:
                r.font.bold = True
                r.font.color.rgb = WHITE
            else:
                r.font.color.rgb = DARK
                if (p_value_cols and c_idx in p_value_cols
                        and isinstance(cell_val, str)
                        and cell_val not in ("baseline", "—", "")):
                    try:
                        if cell_val.startswith("<") or float(cell_val) < 0.05:
                            r.font.color.rgb = SIG_RED
                            r.font.bold = True
                    except ValueError:
                        pass
    return tbl_shape


# =============================================================================
# HEADER (TOP BANNER)
# =============================================================================
HEADER_H = 4.2

# UTA Logo - top-left
add_image(poster_dir / "uta_logo.png", 0.5, 0.5, width=5.5)

# Title (large, centered)
add_text(6.5, 0.4, POSTER_W - 13, 1.6,
         [[("Chronic Disease Prediction Using Environmental Factors",
            {"size": TITLE_SZ, "bold": True, "color": DARK})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Group / Course
add_text(6.5, 2.0, POSTER_W - 13, 0.6,
         [[("Group 2  |  Data Science Capstone — Spring 2026",
            {"size": SUBTITLE_SZ, "italic": True, "color": GRAY})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Authors (large, bold)
add_text(6.5, 2.65, POSTER_W - 13, 0.65,
         [[("Prithvi Vinod Nair  |  Dasaradhi Boddu  |  Venkata Nagasai Sreeram Avasarala",
            {"size": AUTHORS_SZ, "bold": True, "color": DARK})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Faculty Advisor
add_text(6.5, 3.35, POSTER_W - 13, 0.5,
         [[("Faculty Advisor: Dr. Rozsa Zaruba",
            {"size": ADVISOR_SZ, "color": GRAY})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# Horizontal divider
add_rect(0.5, HEADER_H, POSTER_W - 1, 0.06, HEADER_BLUE)

# =============================================================================
# COLUMN GEOMETRY
# =============================================================================
TOP_Y = HEADER_H + 0.4
COL_GAP = 0.45
LEFT_X = 0.5
COL_W = (POSTER_W - 1.0 - 2 * COL_GAP) / 3
MID_X = LEFT_X + COL_W + COL_GAP
RIGHT_X = MID_X + COL_W + COL_GAP

FOOTER_Y = POSTER_H - 0.7
CONTENT_BOTTOM = FOOTER_Y - 0.3
TOTAL_CONTENT_H = CONTENT_BOTTOM - TOP_Y  # ~26.4

# Per column: 3 sections.
# Section header: 0.7" + 0.15" gap = 0.85" total per section header
# Section gap between sections: 0.3"
# Content per section = (TOTAL_CONTENT_H - 3*0.85 - 2*0.3) / 3
SECTION_CONTENT_H = (TOTAL_CONTENT_H - 3 * 0.85 - 2 * 0.3) / 3  # ≈ 7.45"
SECTION_GAP = 0.3

# =============================================================================
# LEFT COLUMN
# =============================================================================
y = TOP_Y

# -- 1. EXECUTIVE SUMMARY --
y = add_section_header(LEFT_X, y, COL_W, "Executive Summary")
add_bullets(LEFT_X, y, COL_W, SECTION_CONTENT_H, [
    ("Goal: ", "Test whether regional environmental data improves chronic disease prediction beyond individual factors."),
    ("Data: ", "14,245 Texas BRFSS 2022 respondents linked to EPA, Census ACS, and USDA county-level datasets."),
    ("Method: ", "Nested model design (M1→M4) with 3 algorithms, 5-fold CV, paired bootstrap (5,000 resamples)."),
    ("Headline: ", "PM2.5 + ozone significantly improve CVD prediction (XGBoost, ΔPR-AUC = +0.025, p < 0.0001)."),
    ("Diabetes: ", "No environmental layer improves prediction. Individual factors dominate."),
    ("Parsimony: ", "SHAP-selected 11–18 features match or beat the full 31-feature model."),
], font_size=BODY_SZ)
y += SECTION_CONTENT_H + SECTION_GAP

# -- 2. BACKGROUND & MOTIVATION --
y = add_section_header(LEFT_X, y, COL_W, "Background & Motivation")
add_bullets(LEFT_X, y, COL_W, SECTION_CONTENT_H, [
    ("Disease burden: ", "CVD causes ~695,000 U.S. deaths/year; ~38.4 million Americans have diabetes."),
    ("Existing models: ", "Use only individual factors (Framingham, ASCVD, ADA Risk Test). Ignore where you live."),
    ("Open question: ", "Does air quality, neighborhood income, and food access add predictive value?"),
    ("Why it matters: ", "If yes → geo-targeted public-health screening becomes feasible."),
    ("Research challenge: ", "Environment and lifestyle are entangled. Wealthy areas have cleaner air AND healthier residents."),
    ("Our approach: ", "Strict nested design + paired statistical tests to isolate the marginal contribution of each data layer."),
], font_size=BODY_SZ)
y += SECTION_CONTENT_H + SECTION_GAP

# -- 3. METHODOLOGY --
y = add_section_header(LEFT_X, y, COL_W, "Methodology")
add_bullets(LEFT_X, y, COL_W, SECTION_CONTENT_H, [
    ("Nested design: ", "M1 ⊂ M2 ⊂ M3 ⊂ M4. Each tier strictly adds features to the previous."),
    ("Algorithms: ", "Logistic Regression, Random Forest, XGBoost — same 3 across all tiers."),
    ("Imputation: ", "MICE-PMM = statistical fill-in for missing alcohol & BMI using similar respondents."),
    ("Class imbalance: ", "Diabetes 16.7%, CVD 9.3%. Handled via class_weight='balanced' & scale_pos_weight."),
    ("Threshold: ", "F1-optimal (better than Youden's J for imbalanced screening)."),
    ("Tuning: ", "Optuna (30 trials) for XGBoost only — pilot showed LR/RF were already near-optimal."),
], font_size=BODY_SZ)


# =============================================================================
# MIDDLE COLUMN
# =============================================================================
y = TOP_Y

# -- 1. DATA SOURCES --
y = add_section_header(MID_X, y, COL_W, "Data Sources")
add_table(MID_X, y, COL_W, 3.0,
          rows=[
              ["Source", "Records", "Variables Added", "Tier"],
              ["BRFSS 2022", "14,245 TX respondents", "21 individual factors", "M1"],
              ["EPA AQS 2022", "254 TX counties", "PM2.5, ozone", "M2"],
              ["Census ACS 2022", "254 TX counties", "Income, poverty, etc.", "M3"],
              ["USDA Food Atlas", "254 TX counties", "Food deserts, access", "M4"],
          ],
          col_widths_in=[2.7, 3.0, 3.8, 1.5], font_size=18)
y += 3.15

content_left_h = SECTION_CONTENT_H - 3.15
add_bullets(MID_X, y, COL_W, content_left_h, [
    ("Outcomes: ", "Diabetes (16.7% positive) and CVD (9.3% positive), self-reported."),
    ("Linkage: ", "All 4 sources merged via 25 BRFSS sampling regions (no county FIPS in public BRFSS)."),
    ("Aggregation: ", "County data → region using population-weighted means."),
    ("Alcohol correction: ", "1.5× multiplier (Stockwell et al., 2004) for non-zero drinks/month."),
], font_size=BODY_SZ)
y += content_left_h + SECTION_GAP

# -- 2. GEOGRAPHIC LINKAGE LIMITATION --
y = add_section_header(MID_X, y, COL_W, "Geographic Linkage Limitation")
img_h = 5.0
add_image(figures / "poster_granularity.png", MID_X, y, width=COL_W, height=img_h)
y += img_h + 0.1
add_bullets(MID_X, y, COL_W, SECTION_CONTENT_H - img_h - 0.1, [
    ("The bottleneck: ", "Public BRFSS lacks county codes — only 25 sampling regions exist."),
    ("Result: ", "PM2.5 has only 25 unique values across 14,245 respondents (range 8.4–10.5 µg/m³)."),
    ("Implication: ", "True environmental effects likely larger; finer resolution would amplify them."),
], font_size=BODY_SZ)
y += SECTION_CONTENT_H - img_h - 0.1 + SECTION_GAP

# -- 3. STATISTICAL VALIDATION --
y = add_section_header(MID_X, y, COL_W, "Statistical Validation")
add_bullets(MID_X, y, COL_W, SECTION_CONTENT_H, [
    ("PR-AUC (primary metric): ", "Precision-Recall AUC. Better than AUC-ROC for imbalanced data because it focuses on minority-class performance."),
    ("Random baseline = prevalence: ", "Diabetes = 0.167, CVD = 0.093. Models must clear this floor."),
    ("Paired bootstrap: ", "5,000 resamples on test predictions to compute p-value for ΔPR-AUC between tiers."),
    ("Sensitivity tests: ", "Alcohol 1.0×/1.5×/2.0× (mathematical invariance) and feature drop. Findings robust."),
    ("Lift over baseline: ", "PR-AUC ÷ baseline tells how many times better than random the model is."),
], font_size=BODY_SZ)


# =============================================================================
# RIGHT COLUMN
# =============================================================================
y = TOP_Y

# -- 1. RESULTS --
y = add_section_header(RIGHT_X, y, COL_W, "Results")

add_text(RIGHT_X, y, COL_W, 0.5,
         [[("PR-AUC across nested models (XGBoost), with paired-bootstrap p-values vs M1:",
            {"size": CAPTION_SZ, "italic": True, "color": GRAY})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
y += 0.5

add_table(RIGHT_X, y, COL_W, 3.2,
          rows=[
              ["Model", "Feats", "Diabetes", "p (vs M1)", "CVD", "p (vs M1)"],
              ["M1: Individual",      "21", "0.4754", "baseline",  "0.3266", "baseline"],
              ["M2: + EPA",           "23", "0.4787", "0.109",     "0.3508", "<0.0001"],
              ["M3: + Census ACS",    "29", "0.4763", "0.346",     "0.3429", "0.045"],
              ["M4: + USDA",          "31", "0.4780", "0.346",     "0.3404", "0.010"],
          ],
          col_widths_in=[3.5, 1.3, 1.7, 1.7, 1.7, 1.7], font_size=18,
          p_value_cols=[3, 5])
y += 3.3

add_text(RIGHT_X, y, COL_W, 0.4,
         [[("Red bold = p < 0.05.  Random baseline: Diabetes = 0.167, CVD = 0.093.",
            {"size": CAPTION_SZ, "italic": True, "color": GRAY})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
y += 0.5

# Progression chart
chart_h = SECTION_CONTENT_H - 4.2
add_image(figures / "progression_cvd.png", RIGHT_X, y, width=COL_W, height=chart_h)
y += chart_h + SECTION_GAP

# -- 2. FEATURE IMPORTANCE (SHAP) --
y = add_section_header(RIGHT_X, y, COL_W, "Feature Importance — SHAP")
shap_h = 5.2
add_image(figures / "shap_bar_cvd_M2.png", RIGHT_X, y, width=COL_W, height=shap_h)
y += shap_h + 0.1
add_bullets(RIGHT_X, y, COL_W, SECTION_CONTENT_H - shap_h - 0.1, [
    ("Top drivers: ", "Age, general health, sex, arthritis — all individual-level."),
    ("Environmental: ", "Ozone ranks #17 of 23 features. PM2.5 ranks lower but still contributes."),
    ("Why XGBoost wins: ", "Captures nonlinear interactions (PM2.5 × age, PM2.5 × smoking) that LR/RF miss."),
], font_size=BODY_SZ)
y += SECTION_CONTENT_H - shap_h - 0.1 + SECTION_GAP

# -- 3. CONCLUSIONS & REFERENCES --
y = add_section_header(RIGHT_X, y, COL_W, "Conclusions & References")
conc_h = 4.5
add_bullets(RIGHT_X, y, COL_W, conc_h, [
    ("PM2.5 helps CVD: ", "+2.5 pp PR-AUC (XGBoost, p < 0.0001). Mechanistically consistent with literature."),
    ("Environment ≠ diabetes: ", "Individual factors dominate; environmental layers add no value."),
    ("Less is more: ", "11–18 SHAP features match or beat the full 31-feature model."),
    ("Granularity ceiling: ", "Real effects likely larger; finer spatial linkage is the next frontier."),
], font_size=BODY_SZ)
y += conc_h

add_text(RIGHT_X, y, COL_W, 0.4,
         [[("References:", {"size": REF_SZ + 2, "bold": True, "color": HEADER_BLUE})]])
y += 0.35
ref_items = [
    "Stockwell T, et al. (2004). Under-reporting of alcohol consumption. Addiction, 99(8): 1024-1033.",
    "Lundberg SM, Lee S-I. (2017). A unified approach to interpreting model predictions. NIPS.",
    "Pope CA, et al. (2009). Air pollution and CVD mortality. Circulation, 109(1).",
    "Akiba T, et al. (2019). Optuna: hyperparameter optimization framework. KDD.",
    "Data: CDC BRFSS 2022, EPA AQS, US Census ACS 2022, USDA Food Atlas.",
]
add_bullets(RIGHT_X, y, COL_W, SECTION_CONTENT_H - conc_h - 0.4,
            ref_items, font_size=REF_SZ)


# =============================================================================
# FOOTER
# =============================================================================
add_rect(0, FOOTER_Y, POSTER_W, 0.7, HEADER_BLUE)
add_text(0, FOOTER_Y, POSTER_W, 0.7,
         [[("2026 UTA Capstone Poster Session  |  ERB 129  |  April 29, 2026",
            {"size": 22, "bold": True, "color": WHITE})]],
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)


# =============================================================================
# SAVE
# =============================================================================
prs.save(out_path)
print(f"\nPoster saved: {out_path}")
print(f"Dimensions: {POSTER_W} x {POSTER_H} inches")
