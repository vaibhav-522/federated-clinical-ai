"""Generate the 5-slide SIH-style pitch deck for FedCare.

Outline (as requested):
  1. Problem + Team Name
  2. Problem Explanation with Solution
  3. Tech Stack
  4. Benefit and Uses
  5. Reference

Usage: .venv\\Scripts\\python.exe scripts\\make_ppt.py
Output: FedCare-SIH-Pitch.pptx (project root)
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "FedCare-SIH-Pitch.pptx"

# ---- palette (mirrors the light-clinical dashboard theme) ----
BG      = RGBColor(0xF4, 0xF7, 0xFB)
PANEL   = RGBColor(0xFF, 0xFF, 0xFF)
INK     = RGBColor(0x0F, 0x17, 0x2A)
MUTED   = RGBColor(0x55, 0x63, 0x7A)
TEAL    = RGBColor(0x0F, 0x76, 0x6E)
CYAN    = RGBColor(0x03, 0x69, 0xA1)
AMBER   = RGBColor(0xB4, 0x53, 0x09)
RED     = RGBColor(0xB9, 0x1C, 0x1C)
GREEN   = RGBColor(0x15, 0x80, 0x3D)
LINE    = RGBColor(0xD7, 0xDE, 0xE9)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)

FONT = "Segoe UI"
W, H = Inches(13.333), Inches(7.5)   # 16:9


def add_bg(slide, color=BG):
    shape = slide.shapes.add_shape(1, 0, 0, W, H)  # 1 = rectangle
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    shape.shadow.inherit = False
    slide.shapes._spTree.remove(shape._element)
    slide.shapes._spTree.insert(2, shape._element)
    return shape


def txbox(slide, x, y, w, h, text, size=18, color=INK, bold=False,
          align=PP_ALIGN.LEFT, font=FONT, anchor=MSO_ANCHOR.TOP,
          line_spacing=1.0):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.runs[0] if p.runs else p.add_run()
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return box


def panel(slide, x, y, w, h, fill=PANEL, line=LINE, radius=True):
    shape = slide.shapes.add_shape(5 if radius else 1, x, y, w, h)  # 5 = rounded rect
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = line
    shape.line.width = Pt(1)
    shape.shadow.inherit = False
    return shape


def chip(slide, x, y, w, text, color=TEAL):
    c = panel(slide, x, y, w, Inches(0.34), fill=color, line=color)
    tf = c.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = PP_ALIGN.CENTER
    r = p.runs[0]
    r.font.size = Pt(12)
    r.font.bold = True
    r.font.color.rgb = WHITE
    r.font.name = FONT
    return c


def header(slide, kicker, title, accent=TEAL):
    txbox(slide, Inches(0.55), Inches(0.32), Inches(12), Inches(0.3),
          kicker.upper(), size=13, color=accent, bold=True)
    txbox(slide, Inches(0.55), Inches(0.62), Inches(12.2), Inches(0.7),
          title, size=30, color=INK, bold=True)
    bar = slide.shapes.add_shape(1, Inches(0.57), Inches(1.32), Inches(1.6), Pt(4))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()
    bar.shadow.inherit = False


def footer(slide, n):
    txbox(slide, Inches(0.55), Inches(7.08), Inches(9), Inches(0.3),
          "FedCare · Privacy-Preserving Federated Early Warning · "
          "Synthetic data — research prototype, not a medical device",
          size=10, color=MUTED)
    txbox(slide, Inches(12.3), Inches(7.08), Inches(0.7), Inches(0.3),
          f"{n}/5", size=11, color=MUTED, align=PP_ALIGN.RIGHT, bold=True)


def bullets(slide, x, y, w, items, size=15, gap=0.52, bullet_color=TEAL):
    for i, (head, body) in enumerate(items):
        yy = y + Inches(gap * i)
        dot = slide.shapes.add_shape(9, x, yy + Inches(0.07), Inches(0.12), Inches(0.12))
        dot.fill.solid()
        dot.fill.fore_color.rgb = bullet_color
        dot.line.fill.background()
        dot.shadow.inherit = False
        box = slide.shapes.add_textbox(x + Inches(0.24), yy - Inches(0.05), w, Inches(0.5))
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r1 = p.add_run(); r1.text = head
        r1.font.size = Pt(size); r1.font.bold = True
        r1.font.color.rgb = INK; r1.font.name = FONT
        if body:
            r2 = p.add_run(); r2.text = "  " + body
            r2.font.size = Pt(size); r2.font.color.rgb = MUTED
            r2.font.name = FONT


def stat_card(slide, x, y, w, h, value, label, color=TEAL, sub=None):
    panel(slide, x, y, w, h)
    txbox(slide, x + Inches(0.16), y + Inches(0.08), w - Inches(0.28), Inches(0.48),
          value, size=27, color=color, bold=True)
    txbox(slide, x + Inches(0.16), y + Inches(0.54), w - Inches(0.28), Inches(0.3),
          label, size=11.5, color=INK, bold=True)
    if sub:
        txbox(slide, x + Inches(0.16), y + Inches(0.80), w - Inches(0.28), Inches(0.3),
              sub, size=10, color=MUTED)


# =====================================================================
prs = Presentation()
prs.slide_width, prs.slide_height = W, H
blank = prs.slide_layouts[6]

# ---------- Slide 1: SIH-style title + WHAT IT IS + Team ----------
s = prs.slides.add_slide(blank)
add_bg(s)
band = s.shapes.add_shape(1, 0, 0, W, Inches(0.18))
band.fill.solid(); band.fill.fore_color.rgb = TEAL
band.line.fill.background(); band.shadow.inherit = False

txbox(s, Inches(0.8), Inches(1.15), Inches(11.8), Inches(0.4),
      "SMART INDIA HACKATHON 2026 · PROTOTYPE PITCH", size=15, color=CYAN, bold=True)
txbox(s, Inches(0.8), Inches(1.6), Inches(11.8), Inches(1.4),
      "FedCare", size=66, color=INK, bold=True)
txbox(s, Inches(0.8), Inches(2.75), Inches(11.6), Inches(1.0),
      "Privacy-Preserving Multimodal Federated Early-Warning AI\nAcross 3 Hospitals", size=26, color=TEAL, bold=True, line_spacing=1.15)

panel(s, Inches(0.8), Inches(4.1), Inches(7.4), Inches(2.2))
txbox(s, Inches(1.05), Inches(4.3), Inches(6.9), Inches(0.35),
      "WHAT IT IS", size=12.5, color=AMBER, bold=True)
txbox(s, Inches(1.05), Inches(4.65), Inches(6.95), Inches(1.6),
      "A working end-to-end system that trains a deterioration-prediction\nmodel on 3 hospitals' data WITHOUT moving patient records —\nFlower federated learning · LSTM+CNN multimodal fusion ·\nSHAP/occlusion explanations · role-based access & audit.",
      size=15, color=INK, line_spacing=1.25)

stat_card(s, Inches(8.55), Inches(4.1), Inches(1.9), Inches(1.05), "3", "hospitals", TEAL, "simulated sites")
stat_card(s, Inches(10.6), Inches(4.1), Inches(1.9), Inches(1.05), "0", "records shared", GREEN, "model weights only")
stat_card(s, Inches(8.55), Inches(5.25), Inches(1.9), Inches(1.05), "0.998", "pooled AUROC", CYAN, "federated model")
stat_card(s, Inches(10.6), Inches(5.25), Inches(1.9), Inches(1.05), "+4.2 h", "lead vs MEWS", AMBER, "median, federated")

txbox(s, Inches(0.8), Inches(6.7), Inches(11.8), Inches(0.4),
      "Team: FedCare  ·  Stack: Python · PyTorch · Flower · FastAPI · SHAP  ·  "
      "All data synthetic & de-identified", size=13, color=MUTED)
footer(s, 1)

# ---------- Slide 2: Problem Explanation with Solution ----------
s = prs.slides.add_slide(blank)
add_bg(s)
header(s, "Problem Explained", "Why early warning fails — and how FedCare answers it", TEAL)

panel(s, Inches(0.55), Inches(1.65), Inches(6.0), Inches(4.9))
txbox(s, Inches(0.85), Inches(1.9), Inches(5.5), Inches(0.4),
      "WHY EARLY WARNING FAILS TODAY", size=13, color=RED, bold=True)
bullets(s, Inches(0.85), Inches(2.4), Inches(5.4), [
    ("Siloed data.", "Patient records can't cross hospital\nboundaries — privacy law & trust."),
    ("Small-site models.", "One hospital's data is too small &\nbiased to generalize."),
    ("Late detection.", "MEWS/EWS fires hours into\ndeterioration, often too late."),
    ("Black-box alerts.", "Clinicians distrust scores with no\nper-patient explanation."),
    ("Centralization risk.", "Pooling data = single breach target\nfor thousands of records."),
], size=14, gap=0.78, bullet_color=RED)

panel(s, Inches(6.85), Inches(1.65), Inches(5.95), Inches(4.9))
txbox(s, Inches(7.15), Inches(1.9), Inches(5.4), Inches(0.4),
      "OUR SOLUTION — FEDCARE", size=13, color=TEAL, bold=True)
bullets(s, Inches(7.15), Inches(2.4), Inches(5.35), [
    ("Federated learning.", "Only signed model updates travel;\nraw data stays on-site."),
    ("Multimodal fusion.", "Vitals + labs + ECG strips + notes\nin one risk score."),
    ("Earlier alerts.", "Learns pre-event patterns that\nprecede MEWS crossing."),
    ("Explainable.", "Log-odds SHAP/occlusion rationale\nfor every alert."),
    ("Audited & RBAC.", "Role-based API keys, HMAC-signed\nupdates, full audit log."),
], size=14, gap=0.78, bullet_color=TEAL)

footer(s, 2)

# ---------- Slide 3: Tech Stack ----------
s = prs.slides.add_slide(blank)
add_bg(s)
header(s, "Tech Stack", "Python · PyTorch · Flower · FastAPI · SHAP + multimodal deep learning", CYAN)

panel(s, Inches(0.55), Inches(1.65), Inches(12.2), Inches(2.7))
txbox(s, Inches(0.85), Inches(1.9), Inches(11.5), Inches(0.35),
      "OPEN-SOURCE FEDERATED STACK", size=13, color=TEAL, bold=True)
bullets(s, Inches(0.85), Inches(2.25), Inches(11.2), [
    ("Python + Flower", "Federated orchestration: Flower FedAvg server aggregates 10 rounds across 3 clients."),
    ("PyTorch", "Multimodal fusion: LSTM + 1-D CNN + MLP, MC-dropout uncertainty on the risk logit."),
    ("FastAPI", "Serving layer: patient scoring, SHAP ranking, RBAC keys, immutable audit log."),
    ("SHAP", "Explainability: per-feature log-odds deltas, occlusion, red-flag phrase citations."),
], size=14, gap=0.7, bullet_color=TEAL)

panel(s, Inches(0.55), Inches(4.45), Inches(12.2), Inches(2.2))
txbox(s, Inches(0.85), Inches(4.7), Inches(11.5), Inches(0.35),
      "SECURITY & DATA PLUMBING", size=13, color=RED, bold=True)
bullets(s, Inches(0.85), Inches(5.0), Inches(11.2), [
    ("HMAC-SHA256", "Every federated update is signed & verified (30/30 updates verified)."),
    ("Per-site keys", "Each hospital signs with its own derived key — one site cannot forge another's update."),
    ("RBAC", "Role keys: clinician / researcher / admin with per-request audit trail."),
    ("Differential privacy", "Client-side clip + Gaussian noise with (ε,δ) accounting, configurable per run."),
], size=14, gap=0.55, bullet_color=RED)

footer(s, 3)

# ---------- Slide 4: Benefit and Uses ----------
s = prs.slides.add_slide(blank)
add_bg(s)
header(s, "Benefit & Uses", "Earlier care without surrendering data", GREEN)

panel(s, Inches(0.55), Inches(1.65), Inches(6.0), Inches(3.9))
txbox(s, Inches(0.85), Inches(1.9), Inches(5.5), Inches(0.4),
      "BENEFITS", size=13, color=GREEN, bold=True)
bullets(s, Inches(0.85), Inches(2.4), Inches(5.4), [
    ("Earlier intervention (+4.2 h)", "Median federated lead vs MEWS — local alerts fired −0.3 h (too late)."),
    ("Privacy preserved", "0 raw records shared; 5.85 MB total traffic, model weights only."),
    ("Comparable performance", "Federated pooled AUROC 0.998 ≈ centralized 0.999 without pooling a single record."),
    ("Clinician trust", "SHAP/occlusion explanations on every alert — not a black box."),
], size=14, gap=0.85, bullet_color=GREEN)

panel(s, Inches(6.85), Inches(1.65), Inches(5.95), Inches(3.4))
txbox(s, Inches(7.15), Inches(1.9), Inches(5.4), Inches(0.4),
      "WHERE IT IS USED", size=13, color=CYAN, bold=True)
bullets(s, Inches(7.15), Inches(2.4), Inches(5.35), [
    ("Early warning", "Deterioration prediction from vitals + labs + ECG + notes before MEWS fires."),
    ("Small hospitals", "Small-site hospitals inherit pooled-quality model while keeping data custody."),
    ("Research prototype", "Synthetic 3-site dataset (740 patients) — swap in real EHR connectors next."),
], size=14, gap=0.85, bullet_color=CYAN)

footer(s, 4)

# ---------- Slide 5: Reference ----------
s = prs.slides.add_slide(blank)
add_bg(s)
header(s, "Reference", "Citations & provenance", AMBER)

panel(s, Inches(0.55), Inches(1.65), Inches(12.2), Inches(5.2))
txbox(s, Inches(0.85), Inches(1.9), Inches(11.5), Inches(0.4),
      "KEY REFERENCES", size=13, color=AMBER, bold=True)
bullets(s, Inches(0.85), Inches(2.4), Inches(11.2), [
    ("FedCare", "Privacy-Preserving Federated Early Warning — Smart India Hackathon 2026 prototype."),
    ("Flower", "Decentralized federated learning framework (server + client, FedAvg over 10 rounds)."),
    ("PyTorch", "Multimodal fusion: LSTM + 1-D CNN + MLP, MC-dropout uncertainty on risk logit."),
    ("FastAPI", "Serving, RBAC, audit logging and SHAP-driven alert ranking."),
    ("SHAP", "Explainability: per-feature log-odds deltas, occlusion curves, red-flag citations."),
    ("MEWS", "Medical Early Warning Score — late-detection baseline the federated model beat (+4.2 h)."),
], size=14, gap=0.8, bullet_color=AMBER)

footer(s, 5)

prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides._sldIdLst)} slides)")
