"""Step 8: Generate 16:9 Executive Presentation Slide Deck (PPTX) for 8-Minute Demo."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DELIVERABLES_DIR, FIGURES_DIR, RESULTS_DIR

NAVY = RGBColor(0x1B, 0x36, 0x5D)
TEAL = RGBColor(0x00, 0x80, 0x80)
CORAL = RGBColor(0xD9, 0x53, 0x4F)
AMBER = RGBColor(0xE6, 0x7E, 0x22)
DARK = RGBColor(0x22, 0x2B, 0x35)
MUTED = RGBColor(0x5D, 0x6D, 0x7E)
LIGHT_BG = RGBColor(0xF4, 0xF7, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BORDER = RGBColor(0xD6, 0xDF, 0xE8)


def add_header(slide, title: str, tag: str, page_num: int) -> None:
    # Top navy bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.88))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Teal accent strip
    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0.88), Inches(13.333), Inches(0.06))
    strip.fill.solid()
    strip.fill.fore_color.rgb = TEAL
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.14), Inches(9.5), Inches(0.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = "Calibri"
    p.font.size = Pt(23)
    p.font.bold = True
    p.font.color.rgb = WHITE

    # Segment / time badge on top right
    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.1), Inches(0.2), Inches(2.8), Inches(0.46))
    badge.fill.solid()
    badge.fill.fore_color.rgb = TEAL
    badge.line.fill.background()
    btf = badge.text_frame
    bp = btf.paragraphs[0]
    bp.text = tag
    bp.alignment = PP_ALIGN.CENTER
    bp.font.name = "Calibri"
    bp.font.size = Pt(11.5)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.5), Inches(7.12), Inches(11.5), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = "NTUST Industrial Management — Graduate AI Final Project | Option 4: Neuro-Symbolic JSSP (Taillard & Demirkol)"
    fp.font.name = "Calibri"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    pg = slide.shapes.add_textbox(Inches(12.2), Inches(7.12), Inches(0.7), Inches(0.3))
    pp = pg.text_frame.paragraphs[0]
    pp.text = f"{page_num} / 10"
    pp.alignment = PP_ALIGN.RIGHT
    pp.font.name = "Calibri"
    pp.font.size = Pt(9.5)
    pp.font.bold = True
    pp.font.color.rgb = NAVY


def add_card(slide, left, top, width, height, title: str, bullets: list[str], accent=NAVY, font_size=13.5):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1.0)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.38))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = accent
    hdr.line.fill.background()
    htf = hdr.text_frame
    hp = htf.paragraphs[0]
    hp.text = "  " + title
    hp.font.name = "Calibri"
    hp.font.size = Pt(13)
    hp.font.bold = True
    hp.font.color.rgb = WHITE

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.44), Inches(width - 0.30), Inches(height - 0.52))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {b}"
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK
        p.space_after = Pt(5)


def add_kpi_box(slide, left, top, width, height, value: str, label: str, sub: str, accent=TEAL):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(2.0)

    tb = slide.shapes.add_textbox(Inches(left + 0.1), Inches(top + 0.08), Inches(width - 0.2), Inches(height - 0.12))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.alignment = PP_ALIGN.CENTER
    p1.font.name = "Calibri"
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.text = label
    p2.alignment = PP_ALIGN.CENTER
    p2.font.name = "Calibri"
    p2.font.size = Pt(11.5)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    p3 = tf.add_paragraph()
    p3.text = sub
    p3.alignment = PP_ALIGN.CENTER
    p3.font.name = "Calibri"
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = MUTED


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=11):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            tbl.columns[i].width = Inches(cw)

    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Calibri"
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        is_ours = "NS-GNN-CP" in str(row[0])
        bg = RGBColor(0xE3, 0xF5, 0xF5) if is_ours else (WHITE if r_idx % 2 == 0 else LIGHT_BG)
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.CENTER
            p.font.name = "Calibri"
            p.font.size = Pt(font_size)
            p.font.bold = is_ours or (c_idx == 0)
            p.font.color.rgb = TEAL if is_ours else DARK


def main() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.35), Inches(13.333), Inches(0.10))
    accent_bar.fill.solid()
    accent_bar.fill.fore_color.rgb = TEAL
    accent_bar.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.8), Inches(1.15), Inches(11.7), Inches(3.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = "OPTION 4  |  NEURO-SYMBOLIC AI IN INDUSTRIAL MANAGEMENT"
    p0.font.name = "Calibri"
    p0.font.size = Pt(14)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(0x64, 0xD8, 0xCB)
    p0.space_after = Pt(12)

    p1 = tf.add_paragraph()
    p1.text = "Neuro-Symbolic Job Shop Scheduling (JSSP)"
    p1.font.name = "Calibri"
    p1.font.size = Pt(40)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(8)

    p2 = tf.add_paragraph()
    p2.text = "Coupling Heterogeneous Disjunctive Attention GNNs with OR-Tools CP-SAT\nfor 100%-Feasible, High-Speed Manufacturing Scheduling"
    p2.font.name = "Calibri"
    p2.font.size = Pt(20)
    p2.font.color.rgb = RGBColor(0xD6, 0xE4, 0xF0)
    p2.space_after = Pt(18)

    p3 = tf.add_paragraph()
    p3.text = "Benchmarks: Taillard (80 instances) & Demirkol (80 instances)  |  NTUST Department of Industrial Management"
    p3.font.name = "Calibri"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(0xA9, 0xC4, 0xDE)

    meta = s1.shapes.add_textbox(Inches(0.8), Inches(5.7), Inches(11.7), Inches(1.3))
    mtf = meta.text_frame
    mtf.word_wrap = True
    mp1 = mtf.paragraphs[0]
    mp1.text = "Group [XX]   |   Member 1 (Lead/OR)  •  Member 2 (Data/EDA)  •  Member 3 (AI/GNN & Demo)  •  Member 4 (Eval/Viz)"
    mp1.font.name = "Calibri"
    mp1.font.size = Pt(14)
    mp1.font.bold = True
    mp1.font.color.rgb = WHITE
    mp1.space_after = Pt(6)

    mp2 = mtf.add_paragraph()
    mp2.text = "8-Minute Presentation & Live System Demo  |  Strictly Reproducible PyTorch + OR-Tools Pipeline"
    mp2.font.name = "Calibri"
    mp2.font.size = Pt(12.5)
    mp2.font.color.rgb = RGBColor(0xA9, 0xC4, 0xDE)

    # =========================================================================
    # SLIDE 2: PROBLEM & OPERATIONAL FORMULATION (Seg 1, 0:00–1:00)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "1. Industrial Problem & Mathematical Formulation", "Seg 1 • 1.5m (M1)", 2)

    add_card(
        s2, 0.5, 1.15, 6.0, 2.8,
        "High-Mix Low-Volume Manufacturing Stakes",
        [
            "Precision CNC & semiconductor job shops route J jobs across M machines with unique operation sequences.",
            "NP-Hard combinatorial explosion: 100×20 JSSP has 2,000 operations and 99,000 disjunctive pairs.",
            "Pure Deep Learning often violates hard shop-floor precedence or capacity constraints.",
            "Pure Exact Solvers (CP-SAT / MILP) frequently stall under strict 1–5s real-time rescheduling SLAs.",
        ],
        accent=NAVY, font_size=12.5,
    )
    add_card(
        s2, 6.8, 1.15, 6.0, 2.8,
        "Mathematical Optimization & Economic Objective",
        [
            "Decision Variables: Start time S_{j,k} ≥ 0 for each operation O_{j,k} (processing time p_{j,k}, machine m_{j,k}).",
            "Conjunctive Precedence: S_{j,k+1} ≥ S_{j,k} + p_{j,k}  (strict job routing order).",
            "Disjunctive Machine Capacity: NoOverlap on every machine m ∈ {1..M} (zero collisions).",
            "Primary Objective: Minimize Makespan C_max = max_{j,k}(S_{j,k} + p_{j,k}).",
            "Economic Cost ($): ($850/hr × C_max) + ($45/hr × Total Machine Idle Time).",
        ],
        accent=TEAL, font_size=12.2,
    )

    add_kpi_box(s2, 0.5, 4.25, 2.9, 1.45, "160", "Benchmark Instances", "80 Taillard + 80 Demirkol", NAVY)
    add_kpi_box(s2, 3.65, 4.25, 2.9, 1.45, "225 – 2,000", "Operations / Schedule", "15×15 up to 100×20 scale", TEAL)
    add_kpi_box(s2, 6.8, 4.25, 2.9, 1.45, "100.0%", "Feasibility Requirement", "Zero hard-constraint violations", NAVY)
    add_kpi_box(s2, 9.95, 4.25, 2.85, 1.45, "1s – 5s", "Industrial SLA Budget", "Real-time MES rescheduling", CORAL)

    note = s2.shapes.add_textbox(Inches(0.5), Inches(6.0), Inches(12.3), Inches(0.9))
    np1 = note.text_frame.paragraphs[0]
    np1.text = "Core Goal: Combine Graph Neural Network structural intuition with OR-Tools CP-SAT symbolic exactness to slash makespan, boost machine utilization, and accelerate solver convergence without ever sacrificing feasibility."
    np1.font.name = "Calibri"
    np1.font.size = Pt(13)
    np1.font.bold = True
    np1.font.color.rgb = NAVY

    # =========================================================================
    # SLIDE 3: DATASET & EDA INSIGHTS (Seg 1, 1:00–1:30)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "2. Dataset Analysis & Zero-Leakage Experimental Design", "Seg 1 • 1.5m (M2)", 3)

    s3.shapes.add_picture(str(FIGURES_DIR / "fig1_eda_distributions.png"), Inches(0.45), Inches(1.1), width=Inches(12.4))

    add_card(
        s3, 0.45, 5.15, 6.1, 1.85,
        "Critical EDA Discovery: Three Distinct Regimes",
        [
            "Taillard (ta01–80): p ∈ [1, 99], random routing, 85% proven optimal.",
            "Demirkol Random (dmu01–40): 2× wider scale p ∈ [1, 200], 85% proven optimal.",
            "Demirkol Clustered (dmu41–80): 100% two-stage bottleneck clustering — only 2.5% proven optimal!",
        ],
        accent=CORAL, font_size=11.5,
    )
    add_card(
        s3, 6.75, 5.15, 6.1, 1.85,
        "Leak-Free Stratified Splits & Scale-Invariant Features",
        [
            "Exact 60/20/20 stratified split across ALL sizes & regimes: Train=96 (+144 synthetic), Val=32, Test=32.",
            "12 leak-free, scale-invariant disjunctive graph features (normalized duration, head/tail LBs, load ratios, ranks).",
            "Severe critical-path class imbalance (~9.4% critical ops) handled via weighted BCE + AUROC/F1 metrics.",
        ],
        accent=TEAL, font_size=11.5,
    )

    # =========================================================================
    # SLIDE 4: BASELINES & HDA-GNN ARCHITECTURE (Seg 2, 1:30–2:30)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "3. Classical Baselines vs. HDA-GNN Architecture", "Seg 2 • 2.0m (M2/M3)", 4)

    add_card(
        s4, 0.45, 1.12, 4.0, 5.8,
        "Phase 1: Classical Baselines",
        [
            "5 Active-Decoded Priority Dispatching Rules (Giffler-Thompson): FIFO, SPT, LPT, MOR, MWKR.",
            "Fast (<10ms) and 100% feasible, but myopic: MWKR averages 31.1% optimality gap on test.",
            "Standalone OR-Tools CP-SAT (8 workers): Exact symbolic solver using AddNoOverlap + precedence.",
            "Strong on 15×15, but hits combinatorial wall on 30×20–100×20 under 1–2s budgets (16.5%–18.9% gap).",
        ],
        accent=AMBER, font_size=12.5,
    )
    add_card(
        s4, 4.65, 1.12, 8.2, 3.05,
        "HDA-GNN: Heterogeneous Disjunctive Attention GNN (Selected: d=128, L=6)",
        [
            "Models exact JSSP Disjunctive Graph G = (V, C⁺ ∪ C⁻ ∪ D) with 3 specialized message channels:",
            "  1. Forward & Backward Conjunctive Channels (C⁺, C⁻): propagate earliest-start & remaining-work tails along jobs.",
            "  2. Disjunctive Machine-Clique Multi-Head Attention (D): exact all-pairs self-attention per machine in (B·M, J, d).",
            "  3. Global Shop-Floor Context Gating: mean+max pooling informs every operation of plant congestion.",
            "Dual Heads + Multi-Task Loss: Smooth-L1 start time + Same-Machine Pairwise Ranking Loss + Weighted Critical-Path BCE.",
        ],
        accent=NAVY, font_size=12.0,
    )
    add_card(
        s4, 4.65, 4.35, 8.2, 2.57,
        "Held-Out Test ML Metrics (n=32 Untouched Instances, RTX 4060)",
        [
            "Same-Machine Pairwise Ordering Accuracy: 90.30% overall (93.07% Taillard | 87.53% Demirkol).",
            "Normalized Start-Time MAE: 0.0653 (RMSE 0.0862) | Critical-Path AUROC: 0.682.",
            "Zero-Shot Cross-Distribution Transfer (Train TA → Test DMU): 86.63% PairAcc (only -0.9% drop!).",
            "GPU Inference Speed: ~21.6 ms per schedule — negligible overhead within 1–5s budgets.",
        ],
        accent=TEAL, font_size=12.0,
    )

    # =========================================================================
    # SLIDE 5: 3-STAGE NEURO-SYMBOLIC COUPLING & TRAINING (Seg 2, 2:30–3:30)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "4. Three-Stage Neuro-Symbolic Coupling (NS-GNN-CP) & Tuning", "Seg 2 • 2.0m (M3)", 5)

    # Pipeline visual boxes across top
    stages = [
        ("Stage 1: HDA-GNN\nActive Warm-Start", "Predicts (ŝ, b̂) in ~22ms;\nGiffler-Thompson builds\n100% feasible S⁽⁰⁾.", NAVY),
        ("Stage 2: Neural-Guided\nCritical-Block Search", "N5/N1 disjunctive swaps\nsteered by GNN pairwise\nmargins + disagreement kicks.", TEAL),
        ("Stage 3: CP-SAT Exact\nBottleneck Polish", "Warm-starts CP-SAT on\ntop critical machines;\ncertifies 100% feasibility.", CORAL),
    ]
    for i, (st_t, st_b, col) in enumerate(stages):
        left = 0.45 + i * 4.25
        box = s5.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.1), Inches(3.85), Inches(1.48))
        box.fill.solid()
        box.fill.fore_color.rgb = col
        box.line.fill.background()
        tf = box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = st_t
        p.alignment = PP_ALIGN.CENTER
        p.font.name = "Calibri"
        p.font.size = Pt(13.5)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.space_after = Pt(4)
        p2 = tf.add_paragraph()
        p2.text = st_b
        p2.alignment = PP_ALIGN.CENTER
        p2.font.name = "Calibri"
        p2.font.size = Pt(11)
        p2.font.color.rgb = RGBColor(0xEE, 0xF5, 0xFA)
        if i < 2:
            arr = s5.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + 3.92), Inches(1.65), Inches(0.28), Inches(0.36))
            arr.fill.solid()
            arr.fill.fore_color.rgb = MUTED
            arr.line.fill.background()

    s5.shapes.add_picture(str(FIGURES_DIR / "fig2_training_and_sweep.png"), Inches(0.55), Inches(2.72), width=Inches(12.2))

    # =========================================================================
    # SLIDE 6: LIVE SYSTEM DEMO WALKTHROUGH (Seg 3, 3:30–6:00 — 2.5 mins!)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "5. Live System Demo: Real-Time Neuro-Symbolic Scheduler", "Seg 3 • 2.5m LIVE (M3)", 6)

    add_card(
        s6, 0.5, 1.15, 6.0, 5.75,
        "Live Walkthrough Checklist (streamlit run app/demo_app.py)",
        [
            "Step 1 (0:00–0:35): Select held-out large instance ta70 (50×20, 1,000 ops, BKS=2,995) & set 2.0s SLA budget.",
            "Step 2 (0:35–1:15): Execute live pipeline — HDA-GNN predicts bottleneck scores on RTX 4060 (~22ms), followed by side-by-side MWKR vs CP-SAT vs NS-GNN-CP.",
            "Step 3 (1:15–1:55): Inspect interactive Plotly Gantt charts — hover operations to verify zero overlaps, critical-path highlighting (red borders), and makespan compression.",
            "Step 4 (1:55–2:30): Toggle live stress scenario 'Bottleneck Machine +30% Slowdown' under 1.0s SLA — observe real-time recovery & annualized USD cost savings!",
        ],
        accent=TEAL, font_size=13.0,
    )
    add_card(
        s6, 6.8, 1.15, 6.0, 2.7,
        "Guaranteed Operational Guardrails in Demo UI",
        [
            "Automated hard-constraint verifier runs on every generated schedule (precedence + NoOverlap = 100% PASS).",
            "Real-time economic KPI translator converts makespan & machine idle minutes into $/shift and $/year ROI.",
            "Supports all 160 Taillard & Demirkol instances with instant zero-shot stress injection.",
        ],
        accent=NAVY, font_size=12.5,
    )
    add_kpi_box(s6, 6.8, 4.1, 2.85, 1.35, "~22 ms", "GNN GPU Inference", "RTX 4060 Disjunctive Graph", TEAL)
    add_kpi_box(s6, 9.95, 4.1, 2.85, 1.35, "100% OK", "Hard Feasibility", "Verified every run", NAVY)
    add_kpi_box(s6, 6.8, 5.6, 6.0, 1.3, "[ SWITCH SCREEN TO LIVE STREAMLIT APP ]", "Command: streamlit run app/demo_app.py", "Interactive Gantt + Stress-Test Simulator", CORAL)

    # =========================================================================
    # SLIDE 7: HEAD-TO-HEAD TEST BENCHMARKS & ABLATIONS (Seg 4, 6:00–6:45)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "6. Experimental Results: Held-Out Test Benchmarks & Ablations", "Seg 4 • 1.5m (M4)", 7)

    s7.shapes.add_picture(str(FIGURES_DIR / "fig3_benchmark_comparison.png"), Inches(0.45), Inches(1.06), width=Inches(12.4))

    headers = ["Method (Test n=32)", "Budget", "Gap to BKS", "Median Gap", "Util (%)", "Daily Cost", "Feasible", "vs NS-GNN-CP (Wilcoxon)"]
    rows = [
        ["SPT (Classical Rule)", "0.01s", "68.20%", "67.78%", "45.98%", "$123,923", "100%", "32–0 wins (p < 1e-6)"],
        ["MWKR (Best Classical)", "0.01s", "31.11%", "29.60%", "59.63%", "$89,585", "100%", "32–0 wins (p = 4.0e-7)"],
        ["GNN-MultiActive (Pure AI)", "0.08s", "27.22%", "26.63%", "61.51%", "$86,151", "100%", "32–0 wins (p = 2.3e-10)"],
        ["NS-GNN-Hint (Ablation 1)", "2.0s", "18.23%", "16.77%", "65.86%", "$78,973", "100%", "29–3 wins (p = 2.1e-6)"],
        ["CP-SAT Standalone", "2.0s", "16.51%", "15.07%", "66.83%", "$77,080", "100%", "26–6 wins (p = 7.6e-5)"],
        ["SymCB-CP (No-GNN Abl.)", "2.0s", "14.38%", "11.73%", "68.20%", "$74,798", "100%", "20–12 wins (p = 0.049)"],
        ["NS-GNN-CP (Ours)", "2.0s", "13.70%", "10.95%", "68.62%", "$73,861", "100%", "Best Overall (-$3,219/d vs CP)"],
    ]
    add_styled_table(s7, 0.45, 4.92, 12.4, 2.08, headers, rows, col_widths=[2.55, 0.78, 1.15, 1.15, 0.95, 1.25, 0.95, 3.62], font_size=10.2)

    # =========================================================================
    # SLIDE 8: ANYTIME CONVERGENCE & SOLVER SPEEDUP (Seg 4, 6:45–7:15)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "7. Solver Speedup & Shop-Floor Gantt Compression", "Seg 4 • 1.5m (M4)", 8)

    s8.shapes.add_picture(str(FIGURES_DIR / "fig4_anytime_and_gantt.png"), Inches(0.45), Inches(1.1), width=Inches(12.4))

    add_kpi_box(s8, 0.5, 5.45, 2.9, 1.45, "> 2.5×", "Avg Solver Speedup", "NS(2s)=13.70% beats CP(5s)=13.85%", TEAL)
    add_kpi_box(s8, 3.65, 5.45, 2.9, 1.45, "6× – 12×", "Large-Scale Speedup", "On ta80 (100×20) & dmu80 (50×20)", NAVY)
    add_kpi_box(s8, 6.8, 5.45, 2.9, 1.45, "2.66% Gap", "ta80 (2,000 ops, 12s)", "vs 6.62% standalone CP-SAT (-60%)", CORAL)
    add_kpi_box(s8, 9.95, 5.45, 2.85, 1.45, "+2.48 pp", "Util Gain at 1.0s SLA", "68.00% vs 65.52% CP-SAT(1s)", AMBER)

    # =========================================================================
    # SLIDE 9: STRESS TESTS & ECONOMIC ROI (Seg 4, 7:15–7:30)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "8. Shop-Floor Stress Tests & Economic ROI Sensitivity", "Seg 4 • 1.5m (M4)", 9)

    s9.shapes.add_picture(str(FIGURES_DIR / "fig5_stress_and_roi.png"), Inches(0.45), Inches(1.15), width=Inches(12.4))

    add_card(
        s9, 0.45, 5.0, 4.0, 1.95,
        "Stochastic Noise (σ = 20%)",
        [
            "NS-GNN-CP P95 worst-case makespan (5,260) stays below CP-SAT's mean (5,263).",
            "Beats MWKR P95 (5,825) by -564 units.",
        ],
        accent=TEAL, font_size=11.5,
    )
    add_card(
        s9, 4.65, 5.0, 4.0, 1.95,
        "Disruption Recovery (1–2s SLA)",
        [
            "+40% Bottleneck Slowdown (1s): saves $4,116/event vs CP-SAT, $10,773 vs MWKR.",
            "+20% Rush Order Surge (2s): cuts makespan by -210 vs CP-SAT (+2.68 pp util).",
        ],
        accent=CORAL, font_size=11.5,
    )
    add_card(
        s9, 8.85, 5.0, 4.0, 1.95,
        "Compelling Payback & ROI",
        [
            "Baseline ($850/hr, $45/hr): $865k/yr saved vs CP-SAT; $4.08M/yr vs MWKR.",
            "Even at 10% conservative plant capture, payback on $25k GPU server is < 4 months!",
        ],
        accent=NAVY, font_size=11.5,
    )

    # =========================================================================
    # SLIDE 10: MANAGERIAL RECOMMENDATIONS & LIMITATIONS (Seg 5, 7:30–8:00)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "9. Managerial Takeaways, Limitations & Deployment Roadmap", "Seg 5 • 0.5m (M1)", 10)

    add_card(
        s10, 0.5, 1.15, 6.0, 3.0,
        "Actionable MES / APS Deployment Roadmap",
        [
            "Phase A (Months 1–2, Shadow Mode): Run NS-GNN-CP alongside existing ERP/MWKR dispatchers; log savings & train planners.",
            "Phase B (Months 3–4, Human-in-the-Loop): Deploy Streamlit/API schedule advisor for daily shift release & 1s disruption recovery.",
            "Phase C (Month 5+, Closed-Loop Edge): Retrain HDA-GNN quarterly on factory logs; auto-switch to pure CP-SAT on tiny (<200 op) cells.",
        ],
        accent=TEAL, font_size=12.2,
    )
    add_card(
        s10, 6.8, 1.15, 6.0, 3.0,
        "Honest Limitations & Model Guardrails",
        [
            "Solver Crossover: On small/medium shops (e.g., ta50) with >4s budgets, standalone CP-SAT CDCL can overtake NS-GNN-CP.",
            "Two-Stage Bottlenecks: DMU clustered gaps remain ~28% at 2s; deeper message passing or RL fine-tuning is a strong next step.",
            "Static JSSP Assumptions: Deterministic processing times, zero setup times, single machine per op — extend to Flexible JSSP (FJSSP).",
        ],
        accent=CORAL, font_size=12.2,
    )

    banner = s10.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.5), Inches(4.45), Inches(12.3), Inches(2.35))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.fill.background()
    btf = banner.text_frame
    btf.word_wrap = True
    bp0 = btf.paragraphs[0]
    bp0.text = "EXECUTIVE TAKEAWAY FOR OPERATIONS MANAGERS"
    bp0.alignment = PP_ALIGN.CENTER
    bp0.font.name = "Calibri"
    bp0.font.size = Pt(14)
    bp0.font.bold = True
    bp0.font.color.rgb = RGBColor(0x64, 0xD8, 0xCB)
    bp0.space_after = Pt(8)

    bp1 = btf.add_paragraph()
    bp1.text = (
        "Neuro-Symbolic Scheduling (HDA-GNN + CP-SAT) bridges the gap between fast myopic heuristics and slow exact solvers:\n"
        "100% hard-constraint feasibility  •  13.70% vs 16.51% (CP-SAT) & 31.11% (MWKR) gap  •  2.5×–12× solver speedup  •  < 4-month ROI."
    )
    bp1.alignment = PP_ALIGN.CENTER
    bp1.font.name = "Calibri"
    bp1.font.size = Pt(16.5)
    bp1.font.bold = True
    bp1.font.color.rgb = WHITE
    bp1.space_after = Pt(10)

    bp2 = btf.add_paragraph()
    bp2.text = "Thank You!   |   Questions & Discussion   |   Full Code & Reproducibility Package Included"
    bp2.alignment = PP_ALIGN.CENTER
    bp2.font.name = "Calibri"
    bp2.font.size = Pt(13)
    bp2.font.color.rgb = RGBColor(0xA9, 0xC4, 0xDE)

    out_path = DELIVERABLES_DIR / "Option4_NeuroSymbolic_JSSP_Slides.pptx"
    prs.save(out_path)
    print(f"Presentation saved to {out_path} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
