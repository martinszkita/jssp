"""Step 7: Generate Final Technical & Managerial Report (DOCX matching template + Strict <=10-Page PDF).

Follows every formatting specification in AI_Industrial_Management_Project_Brief_and_Deliverables:
  - US Letter (8.5 x 11 in), 0.8 in margins, 11 pt font, 1.15 line spacing
  - Cover Page (1 page, excluded from 10-page limit)
  - Chapters 1-6 Main Body (STRICTLY <= 10 pages total; respects every individual chapter cap)
  - References (IEEE format) & Appendix (Mandatory Group Task Distribution & Contribution Table, <= 2 pages)
Automatically audits PDF page counts using pypdf!
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DELIVERABLES_DIR, FIGURES_DIR

# =============================================================================
# SHARED STRUCTURED REPORT CONTENT (100% BACKED BY VERIFIED EXPERIMENTAL LOGS)
# =============================================================================

REPORT_TITLE = "Option 4: Neuro-Symbolic Job Shop Scheduling (JSSP)"
REPORT_SUBTITLE = (
    "Coupling Heterogeneous Disjunctive Attention Graph Neural Networks with OR-Tools CP-SAT "
    "for 100%-Feasible, High-Speed Manufacturing Scheduling"
)

COVER_TABLE = [
    ("Group Number:", "Group [XX]"),
    ("Selected Track:", "Option 4: Neuro-Symbolic Job Shop Scheduling (JSSP)"),
    ("Group Members (Name & ID):", "1. [Member 1 Name / ID]   2. [Member 2 Name / ID]   3. [Member 3 Name / ID]   4. [Member 4 Name / ID]"),
    ("8-Minute Demo + Presentation Link:", "[Paste Clickable YouTube / Google Drive / Loom URL Here — Ensure Public/View Access]"),
    ("Code Repository Link:", "Included in ZIP submission (jssp_project/) / [Optional GitHub URL]"),
]

# Chapter 1 (Max 1.0 Page)
CH1_PARAS = [
    (
        "Executive Summary. High-mix, low-volume (HMLV) manufacturing plants—such as precision CNC machining centers, "
        "aerospace component fabrication, and semiconductor back-end job shops—must continuously schedule hundreds of "
        "heterogeneous jobs across specialized machines under strict technological precedence and capacity constraints. "
        "Classical dispatching heuristics (e.g., SPT, MWKR) execute in milliseconds but surrender 30%–68% in avoidable "
        "makespan inflation, whereas pure exact combinatorial solvers (Constraint Programming / MILP) frequently stall "
        "under tight 1–5 second shop-floor rescheduling budgets. Meanwhile, pure deep learning schedulers cannot guarantee "
        "zero hard-constraint violations when deployed in mission-critical Manufacturing Execution Systems (MES). "
        "This project develops NS-GNN-CP, a three-stage Neuro-Symbolic Job Shop Scheduling architecture that couples a "
        "Heterogeneous Disjunctive Attention Graph Neural Network (HDA-GNN) with Neural-Guided Disjunctive Critical-Block "
        "Search and Google OR-Tools CP-SAT exact bottleneck polishing. Evaluated across 32 strictly held-out test instances "
        "from the Taillard (ta) and Demirkol (dmu) benchmarks (15x15 to 100x20), NS-GNN-CP guarantees 100.0% schedule "
        "feasibility, reduces mean optimality gap to 13.70% at a 2.0s budget—significantly outperforming standalone CP-SAT "
        "(16.51%, Wilcoxon p = 7.63e-5), pure neural dispatching (27.22%), and MWKR (31.11%, p = 3.97e-7)—delivers a "
        "2.5x–12x wall-clock speedup on large-scale schedules, and unlocks substantial annual operating cost savings."
    ),
    (
        "Operational Problem Formulation. A Job Shop Scheduling Problem (JSSP) consists of J jobs J = {1, ..., J} "
        "and M machines M = {1, ..., M}. Each job j comprises an ordered chain of M operations O_{j,1}, ..., O_{j,M}, "
        "where operation O_{j,k} requires processing time p_{j,k} > 0 without preemption on designated machine m_{j,k} in M. "
        "The operational decision variables are the continuous/integer start times S_{j,k} >= 0 for all operations "
        "(or equivalently, the binary disjunctive sequencing variables y_{u,v} in {0, 1} indicating whether operation u "
        "precedes operation v on a shared machine). Every feasible shop-floor schedule must strictly satisfy two hard "
        "constraint families: (1) Conjunctive Precedence Constraints, S_{j,k+1} >= S_{j,k} + p_{j,k} for all j in J, "
        "k in {1, ..., M-1}; and (2) Disjunctive Machine Capacity Constraints, S_v >= S_u + p_u OR S_u >= S_v + p_v "
        "for every distinct pair (u, v) sharing the same machine m(u) = m(v), enforcing zero machine collisions."
    ),
    (
        "Objective & Managerial Cost Function. The primary combinatorial objective minimizes schedule makespan "
        "C_max = max_{j,k} (S_{j,k} + p_{j,k}), which directly maximizes throughput and average machine utilization "
        "U = (sum_{j,k} p_{j,k}) / (M * C_max). To anchor optimization in industrial economics, we map every schedule S "
        "to an explicit Shift Operating Cost Function (with 1 JSSP time unit = 1 minute): "
        "Cost(S) = (C_max / 60) * c_overhead + ((M * C_max - sum p_{j,k}) / 60) * c_idle, "
        "using realistic HMLV CNC plant parameters of c_overhead = $850/hr (fixed plant labor, HVAC, energy, and "
        "amortized tooling overhead) and c_idle = $45/hr per idle machine-hour (capital opportunity cost). This formulation "
        "unifies combinatorial makespan minimization with quantifiable plant-level financial ROI."
    ),
]

# Chapter 2 (Max 1.5 Pages)
CH2_PARAS = [
    (
        "Benchmark Dataset Selection & Integrity Audit. Following Option 4 specifications, our pipeline exclusively ingests "
        "the Taillard (ta/, 80 instances, 1993) [1] and Demirkol, Mehta & Uzsoy (dmu/, 80 instances, 1998) [2] benchmarks "
        "paired with proven optima and best-known bounds from classical.json (total N = 160 instances; all non-required "
        "folders in the source repository are excluded). Automated ingestion checks verified 100% data integrity across all "
        "160 instances: zero missing records, zero non-positive durations, and exact 1-to-1 permutation validity where every "
        "job visits each of the M machines exactly once. Problem sizes span an order of magnitude from 15x15 (225 ops, "
        "1,575 disjunctive pairs) up to 100x20 (2,000 ops, 99,000 disjunctive pairs)."
    ),
    (
        "Exploratory Data Analysis & Structural Regimes. EDA revealed two decisive structural properties that directly "
        "shape our neural feature engineering and evaluation protocol (Table 1 and Figure 1). First, processing-time scales "
        "double between benchmarks: Taillard draws p_{j,k} ~ Uniform[1, 99] (mean 50.34, std 28.53), whereas Demirkol draws "
        "p_{j,k} ~ Uniform[1, 200] (mean ~100.15, std ~57.7). Raw duration inputs would therefore cause severe covariate shift "
        "across factories. Second, Demirkol contains two sharply distinct routing topologies: dmu01–dmu40 use random machine "
        "permutations (48.7% first-half stage clustering; 34/40 = 85.0% proven optimal, matching Taillard's 68/80 = 85.0%), "
        "whereas dmu41–dmu80 enforce 100.0% two-stage clustered routing—every job must complete all Stage-1 machines before "
        "entering Stage-2 machines—creating severe transient bottleneck waves where only 1/40 (2.5%) instances have been "
        "proven optimal in the literature. Furthermore, exact topological critical-path analysis of expert CP-SAT schedules "
        "exposes pronounced class imbalance: only 9.2%–9.7% of operations lie on the zero-slack critical path."
    ),
]

CH2_TABLE1_HEADERS = ["Regime", "Count", "Ops Range", "p Range", "p Mean (Std)", "2-Stage Cluster", "Proven Opt."]
CH2_TABLE1_ROWS = [
    ["Taillard (ta01–80)", "80", "225–2,000", "[1, 99]", "50.3 (28.5)", "48.6%", "68 / 80 (85.0%)"],
    ["DMU Random (dmu01–40)", "40", "300–1,000", "[1, 200]", "100.3 (57.5)", "48.7%", "34 / 40 (85.0%)"],
    ["DMU Clustered (dmu41–80)", "40", "300–1,000", "[1, 200]", "100.1 (57.9)", "100.0%", "1 / 40 (2.5%)"],
    ["Total Benchmark Suite", "160", "225–2,000", "[1, 200]", "75.2 (48.0)", "61.5%", "103 / 160 (64.4%)"],
]

CH2_PARA3 = (
    "Zero-Leakage Stratified Splitting & Scale-Invariant Feature Pipeline. To prevent data leakage across both scales "
    "and routing regimes, we partition every size-by-regime block strictly 60% / 20% / 20%: Train = 96 instances "
    "(48 ta + 48 dmu), Validation = 32 instances (16 ta + 16 dmu), and Test = 32 instances (16 ta + 16 dmu). "
    "Training is augmented offline with 144 synthetic JSSP instances (10x10 to 20x15 spanning TA-random, DMU-random, "
    "and DMU-clustered distributions) with zero benchmark overlap. Expert CP-SAT supervision targets are cached "
    "separately per split; test targets are strictly isolated and never accessed during training or tuning. "
    "Each operation node v = O_{j,k} is encoded with 12 leak-free, scale-invariant features computed strictly prior "
    "to solving: processing time normalized by p_max, job total, and machine load; normalized job position k/(M-1); "
    "earliest-start head lower bound and remaining-work tail lower bound normalized by global lower bound LB = "
    "max(max_j W_j, max_m L_m); machine load ratio L_{m(v)}/LB; static critical-slack proxy (ES+Tail)/LB; "
    "within-machine and within-job duration percentiles; and machine/job bottleneck indicators."
)

# Chapter 3 (Max 3.0 Pages)
CH3_PARAS = [
    (
        "3.1 Classical Operations Research Baselines (Phase 1). To establish rigorous non-AI benchmarks, we implement two "
        "complementary classical baselines. First, five Priority Dispatching Rules (PDRs)—FIFO (earliest ready time), "
        "SPT (Shortest Processing Time), LPT (Longest Processing Time), MOR (Most Operations Remaining), and MWKR "
        "(Most Work Remaining)—are decoded via an optimized Giffler-Thompson Active Schedule Generator. Unlike naive list "
        "scheduling, Giffler-Thompson guarantees a 100% feasible active schedule in which no operation can be left-shifted "
        "without delaying another operation; incremental earliest-start caching executes even 2,000-operation schedules "
        "in ~102 ms. Second, we formulate an exact Constraint Programming baseline in Google OR-Tools CP-SAT (v9.15, "
        "8 parallel search workers) using interval variables (NewIntervalVar), machine AddNoOverlap global constraints, "
        "conjunctive precedence inequalities, valid lower-bound tightening (C_max >= LB), and strict wall-clock budgets "
        "of T in {1.0s, 2.0s, 5.0s}."
    ),
    (
        "3.2 Heterogeneous Disjunctive Attention GNN (HDA-GNN). A JSSP instance maps naturally to a Disjunctive Graph "
        "G = (V, C+ U C- U D), where nodes V represent operations, directed conjunctive arcs C+ and C- represent forward "
        "precedence and backward tail dependencies within each job, and undirected disjunctive cliques D link all J "
        "operations competing for each machine m. Standard isotropic GNNs blur precedence versus machine competition. "
        "Our HDA-GNN explicitly mirrors this heterogeneous topology across L residual Pre-LayerNorm message-passing layers. "
        "Within each layer l, node embeddings h_v^(l) in R^d undergo three coordinated updates: (i) Bidirectional "
        "Conjunctive + Global Context Gating, combining self, predecessor (C+), successor (C-), and global mean/max-pooled "
        "shop-floor congestion vectors via a learned sigmoid gate; (ii) Exact Disjunctive Machine-Clique Multi-Head "
        "Self-Attention, reshaping node tensors into (B*M, J, d) so every operation attends across all J competitors on "
        "its assigned machine in parallel on GPU; and (iii) a GELU Feed-Forward Network with dropout. Two lightweight "
        "MLP prediction heads output (a) normalized optimal start time / dispatching priority s_hat_v in (0, 1) and "
        "(b) critical-path / bottleneck probability b_hat_v in (0, 1)."
    ),
    (
        "3.3 Multi-Task Supervision Loss & GPU Training Strategy. Because optimal JSSP schedules are invariant to "
        "uniform start-time shifts and depend fundamentally on relative machine sequencing, standard MSE regression alone "
        "under-trains sequencing boundaries. We therefore optimize a three-term Multi-Task Loss: "
        "L = SmoothL1(s_hat, s*) + lambda_rank * L_PairRank(s_hat, s*) + lambda_crit * BCE_weighted(b_hat, b*). "
        "Here, L_PairRank computes softplus(10 * (s_hat_u - s_hat_v)) over every valid same-machine pair (u, v) where "
        "s*_u < s*_v in the expert schedule, directly training disjunctive ordering discrimination. To counter the 9.4% "
        "critical-path class imbalance, BCE_weighted applies pos_weight = 3.0. All models are trained on an NVIDIA RTX "
        "4060 Laptop GPU using shape-grouped mini-batching (batching equal-(J, M) graphs for ~15x faster GPU throughput), "
        "AdamW (weight decay 1e-4), gradient clipping (1.0), CosineAnnealingLR, and strict validation-loss checkpointing. "
        "Table 2 and Figure 2 summarize our systematic four-architecture hyperparameter sweep on the 32-instance Validation "
        "split; HDA-Deep (d=128, L=6, 4 heads, 1.52M parameters) achieved the best validation operational gap (27.87%) "
        "and highest pairwise ordering accuracy (89.78%) and was selected for all test evaluations. We also trained an "
        "identical TA-only model exclusively on Taillard instances to evaluate zero-shot cross-distribution transfer to Demirkol."
    ),
]

CH3_TABLE2_HEADERS = ["Architecture Config", "Params", "Train Time", "Val Loss", "Val PairAcc", "Val Crit-F1", "Val AUROC", "Val GNN Gap"]
CH3_TABLE2_ROWS = [
    ["HDA-Small (d=64, L=3, H=4)", "197k", "73.9s", "0.5615", "89.43%", "0.249", "0.706", "29.12%"],
    ["HDA-Med (d=96, L=5, H=4)", "720k", "110.7s", "0.5582", "89.50%", "0.222", "0.721", "29.77%"],
    ["HDA-Wide (d=128, L=4, H=8)", "1,028k", "95.8s", "0.5590", "89.55%", "0.234", "0.705", "28.52%"],
    ["HDA-Deep (d=128, L=6, H=4)*", "1,524k", "132.9s", "0.5621", "89.78%", "0.258", "0.702", "27.87%"],
]

CH3_PARA4 = (
    "3.4 Three-Stage Neuro-Symbolic Solver Coupling (NS-GNN-CP). A key empirical finding of our validation diagnostics "
    "was that naively feeding heuristic GNN start times as AddHint variables into full OR-Tools CP-SAT (ablation "
    "NS-GNN-Hint) actually slows CP-SAT's internal C++ portfolio by biasing search around suboptimal initial basins. "
    "To achieve true Neuro-Symbolic synergy with a 100% hard-constraint feasibility guarantee, NS-GNN-CP integrates "
    "three tight stages within the exact same wall-clock budget T: "
    "(Stage 1 — Neural Active Warm-Start, ~22–80 ms): HDA-GNN predicts (s_hat, b_hat) on the disjunctive graph, and "
    "Giffler-Thompson decodes a compact multi-start bank (pure s_hat, bottleneck-tilted s_hat - 0.08*b_hat, and "
    "MWKR-blended priorities) into a verified 100%-feasible active schedule S^(0). "
    "(Stage 2 — Neural-Guided Disjunctive Critical-Block Search, 50%–68% of budget): Operating directly on the realized "
    "disjunctive DAG, we evaluate N5/N1 critical-block boundary swaps in O(1) via Taillard's head/tail lower-bound "
    "estimator C_tilde, augmented with a neural alignment score: Score(u <-> v) = C_tilde - 0.022*C_max*(s_hat_u - s_hat_v) "
    "- 0.004*C_max*(b_hat_u + b_hat_v). This steers tabu moves across makespan plateaus toward the GNN's learned global "
    "ordering; upon basin stagnation, elite restarts perform GNN-disagreement kicks targeting critical pairs that violate "
    "s_hat. (Stage 3 — Symbolic CP-SAT Exact Bottleneck Polish, remaining 32%–50% of budget): For small/medium instances "
    "(<=400 ops), warm-started full CP-SAT polishes the schedule and certifies optimality; for large instances (>400 ops), "
    "CP-SAT fixes non-bottleneck machine precedences from Stage 2 and solves the top-45% critical+GNN-bottleneck "
    "machines exactly via AddNoOverlap propagation. Every returned schedule passes strict precedence and non-overlap "
    "verification, guaranteeing 100.0% operational feasibility."
)

# Chapter 4 (Max 2.5 Pages)
CH4_PARAS = [
    (
        "4.1 Held-Out ML Prediction & Cross-Distribution Generalization. Evaluated on the 32 strictly untouched test "
        "instances, our selected HDA-Deep model achieves 90.30% same-machine pairwise ordering accuracy overall "
        "(93.07% on Taillard, 87.53% on Demirkol), normalized start-time MAE = 0.0653 (RMSE = 0.0862), and critical-path "
        "AUROC = 0.682 (under 9.7% positive class prevalence) with only 21.6 ms steady-state GPU inference latency. "
        "Remarkably, our zero-shot cross-distribution transfer model trained exclusively on Taillard retains 86.63% "
        "pairwise ordering accuracy on unseen Demirkol test instances—a drop of just 0.90 percentage points despite "
        "a 2x processing-time scale shift and unseen two-stage clustered routing—validating our scale-invariant graph design."
    ),
    (
        "4.2 Head-to-Head Operational Benchmarking & Ablation Study. Table 3 and Figure 3 present the full head-to-head "
        "comparison across all 32 held-out test instances (16 Taillard + 16 Demirkol). Every method achieves 100.0% "
        "verified hard-constraint feasibility. Among instantaneous (<100 ms) schedulers, pure neural GNN-MultiActive "
        "(27.22% mean gap, 61.51% utilization) outperforms all five classical OR rules, beating MWKR (31.11%), MOR "
        "(30.17%), FIFO (40.22%), LPT (55.83%), and SPT (68.20%). Under strict timed budgets, NS-GNN-CP consistently "
        "dominates standalone OR-Tools CP-SAT at every tested SLA: at T = 1.0s, NS-GNN-CP cuts mean gap by 4.10 percentage "
        "points (14.80% vs 18.90%) and raises machine utilization by +2.48 pp (68.00% vs 65.52%); at the primary T = 2.0s "
        "budget, NS-GNN-CP achieves 13.70% mean gap (10.95% median) vs 16.51% (15.07% median) for CP-SAT—winning 26 of 32 "
        "instances with high statistical significance (paired Wilcoxon p = 7.63e-5) and saving $3,219/shift vs CP-SAT "
        "and $15,724/shift vs MWKR (32/32 wins, p = 3.97e-7). Crucially, our two ablations establish causal attribution: "
        "(1) naive warm-starting (NS-GNN-Hint, 18.23% gap) degrades CP-SAT, proving sophisticated coupling is essential; "
        "and (2) stripping the GNN from our exact same three-stage symbolic solver (SymCB-CP No-GNN, 14.38% gap) "
        "statistically degrades makespan (mean +33.4 units worse, p = 0.049), confirming HDA-GNN's direct operational lift. "
        "Across routing regimes at 2.0s, NS-GNN-CP leads on Taillard (9.23% vs 11.61% CP-SAT), DMU-Random (8.12% vs "
        "12.58%), and the notoriously hard DMU-Clustered regime (28.22% vs 30.25%)."
    ),
]

CH4_TABLE3_HEADERS = ["Method (Held-Out Test, n=32)", "Budget", "Mean Gap", "Med. Gap", "Util (%)", "Daily Cost", "Feas.", "Wilcoxon vs Ours"]
CH4_TABLE3_ROWS = [
    ["SPT (Classical Rule)", "0.01s", "68.20%", "67.78%", "45.98%", "$123,923", "100%", "32–0 (p < 1e-6)"],
    ["FIFO (Classical Rule)", "0.01s", "40.22%", "40.98%", "55.40%", "$95,462", "100%", "32–0 (p < 1e-6)"],
    ["MWKR (Best Classical Rule)", "0.01s", "31.11%", "29.60%", "59.63%", "$89,585", "100%", "32–0 (p = 4.0e-7)"],
    ["GNN-Active (Pure Neural)", "0.04s", "28.89%", "28.96%", "60.80%", "$87,473", "100%", "32–0 (p < 1e-9)"],
    ["GNN-MultiActive (Pure Neural)", "0.08s", "27.22%", "26.63%", "61.51%", "$86,151", "100%", "32–0 (p = 2.3e-10)"],
    ["CP-SAT Standalone (1.0s)", "1.0s", "18.90%", "16.44%", "65.52%", "$79,427", "100%", "—"],
    ["NS-GNN-CP (1.0s, Ours)", "1.0s", "14.80%", "12.53%", "68.00%", "$75,150", "100%", "Beats CP-SAT(2s)!"],
    ["NS-GNN-Hint (Ablation 1)", "2.0s", "18.23%", "16.77%", "65.86%", "$78,973", "100%", "29–3 (p = 2.1e-6)"],
    ["CP-SAT Standalone (2.0s)", "2.0s", "16.51%", "15.07%", "66.83%", "$77,080", "100%", "26–6 (p = 7.6e-5)"],
    ["SymCB-CP (No-GNN Ablation)", "2.0s", "14.38%", "11.73%", "68.20%", "$74,798", "100%", "20–12 (p = 0.049)"],
    ["NS-GNN-CP (2.0s, Ours)", "2.0s", "13.70%", "10.95%", "68.62%", "$73,861", "100%", "Reference (Best 2s)"],
    ["CP-SAT Standalone (5.0s)", "5.0s", "13.85%", "12.20%", "68.32%", "$74,675", "100%", "—"],
    ["NS-GNN-CP (5.0s, Ours)", "5.0s", "12.79%", "10.35%", "69.15%", "$72,991", "100%", "Best Overall"],
]

CH4_PARA3 = (
    "4.3 Computational Scalability, Anytime Speedup & Stress Testing. NS-GNN-CP exhibits dramatic runtime acceleration "
    "as shop-floor size grows (Figures 3B and 4A). Across all 32 test instances, NS-GNN-CP at 2.0s (13.70% gap) "
    "already beats standalone CP-SAT at 5.0s (13.85% gap)—a >2.5x average wall-clock speedup. On large-scale test "
    "instances (ta50, ta70, ta80, dmu80), NS-GNN-CP at 2.0s achieves a lower average makespan (5,045.3) than "
    "standalone CP-SAT running 6x longer at 12.0s (5,078.3). On the largest 100x20 schedule (ta80, 2,000 ops), "
    "NS-GNN-CP cuts the 12.0s gap by 60% relative to CP-SAT (2.66% vs 6.62%); on the hardest clustered schedule "
    "(dmu80), NS-GNN-CP at 1.0s (38.76%) beats CP-SAT at 12.0s (39.62%)—a >12x speedup. "
    "Finally, four industrial stress tests across eight medium-to-large test shops (Figure 5) confirm operational "
    "resilience: (1) Under +/-20% Monte Carlo processing-time noise (25 rollouts), NS-GNN-CP's P95 worst-case "
    "realized makespan (5,260.3) remains lower than CP-SAT's mean (5,263.4) and beats MWKR's P95 (5,824.6) by 564.3 "
    "units; (2) Under +40% unplanned bottleneck machine derating with a 1.0s rescheduling SLA, NS-GNN-CP cuts recovery "
    "makespan to 5,775.9 vs 5,917.0 (CP-SAT, saving $4,116/incident) and 6,145.3 (MWKR, saving $10,773/incident); "
    "(3) Under a +20% urgent rush-order surge (2.0s SLA), NS-GNN-CP compresses makespan to 5,356.8 (72.77% util) vs "
    "5,567.0 for CP-SAT (-$6,132/shift) and 5,991.8 for MWKR (-$18,521/shift)."
)

# Chapter 5 (Max 1.5 Pages)
CH5_PARAS = [
    (
        "5.1 Economic ROI & Managerial Cost-Benefit Trade-Offs. Translating technical optimality gains into factory "
        "economics underscores the strategic value of Neuro-Symbolic scheduling. On medium-to-large industrial schedules "
        "(>=300 operations, 250 shift-scheduling cycles/year) at baseline parameters ($850/hr plant overhead, $45/hr "
        "idle machine penalty), NS-GNN-CP saves $3,462/shift ($865,455/year) over standalone CP-SAT and $16,323/shift "
        "($4.08M/year) over MWKR (Figure 5C). Even across the lowest cost corner ($450/hr overhead, $25/hr idle), "
        "annualized savings reach $469k/year vs CP-SAT and $2.21M/year vs MWKR. Crucially, because real-world factories "
        "may experience shorter cycle times or partial schedule adherence, we evaluate a conservative 10% plant capture "
        "sensitivity (equivalent to 0.1-minute time units): even then, net annual savings of $86.5k/year (vs CP-SAT) "
        "to $408k/year (vs MWKR) recover a $25,000 one-time edge GPU server + MES integration CAPEX (plus $6,000/yr "
        "MLOps maintenance) in under 4 months against CP-SAT and under 1 month against legacy dispatching rules."
    ),
    (
        "5.2 Practical MES Deployment Roadmap & Hybrid Routing Policy. Operations managers should adopt NS-GNN-CP "
        "through a risk-controlled three-phase rollout rather than a disruptive rip-and-replace switch: "
        "(Phase A, Months 1–2 — Shadow Mode): Ingest live ERP/MES work-order snapshots daily, run NS-GNN-CP alongside "
        "incumbent dispatching rules, audit 100% hard-constraint compliance, and calibrate factory-specific overhead ratios. "
        "(Phase B, Months 3–4 — Human-in-the-Loop Advisory): Deploy our interactive Streamlit/API Gantt advisor (already "
        "built in app/demo_app.py) to production planners for shift release and 1-second disruption rescheduling when "
        "machines degrade or rush orders arrive. (Phase C, Month 5+ — Adaptive Closed-Loop Production): Implement an "
        "automatic dispatcher that routes small cells (<250 operations, e.g., 15x15) with ample compute (>4s) directly "
        "to standalone exact CP-SAT to prove optimality, while routing large, high-mix, or time-critical rescheduling "
        "events (>=300 operations, 1–5s SLA) to NS-GNN-CP, with quarterly HDA-GNN fine-tuning on historical shop logs."
    ),
    (
        "5.3 Failure Modes, Honest Limitations & Safety Guardrails. Responsible industrial AI requires transparent "
        "boundary analysis. First, Empirical Solver Crossover: our anytime convergence study revealed that on intermediate "
        "random instances like ta50 (30x20), NS-GNN-CP wins strongly at 0.5s–2.0s (18.25% vs 21.11% gap), but past "
        "4.0s standalone CP-SAT's global conflict-driven clause learning overtakes local critical-block search (13.52% "
        "at 12s). Second, Clustered Bottleneck Headroom: while NS-GNN-CP leads all baselines on two-stage clustered "
        "Demirkol instances (dmu41–80), residual gaps remain ~28% at 2.0s because two-stage wave bottlenecks require "
        "deeper multi-machine lookahead; integrating RL fine-tuning or CP-SAT conflict feedback is a high-value upgrade. "
        "Third, Classical JSSP Scope Assumptions: Taillard and Demirkol assume deterministic processing times, single "
        "machine eligibility per operation, and zero sequence-dependent setup times. Production MES deployments must "
        "enforce our deterministic hard-constraint verifier as an immutable safety guardrail so no infeasible schedule "
        "can ever be dispatched to CNC controllers, regardless of neural distribution drift."
    ),
]

# Chapter 6 (Max 0.5 Page)
CH6_PARAS = [
    (
        "This project demonstrated that coupling Graph Neural Networks with symbolic Constraint Programming resolves the "
        "fundamental speed–quality–feasibility trilemma of industrial Job Shop Scheduling. By modeling the exact "
        "conjunctive and disjunctive clique structure of Taillard and Demirkol benchmarks through our Heterogeneous "
        "Disjunctive Attention GNN (HDA-GNN) and embedding its pairwise ordering and bottleneck predictions into "
        "critical-block search and OR-Tools CP-SAT exact bottleneck polishing, NS-GNN-CP guarantees 100.0% schedule "
        "feasibility while cutting held-out test optimality gap to 13.70% at 2.0s (vs 16.51% standalone CP-SAT and "
        "31.11% MWKR), delivering 2.5x–12x solver speedups, retaining 86.6% zero-shot cross-dataset ordering accuracy, "
        "and remaining robust under 20% duration noise, 40% machine derating, and 20% rush-order surges. Future technical "
        "extensions include: (1) extending HDA-GNN to Flexible JSSP (FJSSP) with alternative machine routing and "
        "sequence-dependent setup times; (2) incorporating proximal policy optimization (PPO) fine-tuning directly on "
        "makespan reward to narrow clustered DMU gaps; and (3) streaming real-time IoT spindle telemetry into dynamic "
        "stochastic rescheduling policies."
    ),
]

REFERENCES = [
    "[1] E. Taillard, 'Benchmarks for basic scheduling problems,' European Journal of Operational Research, vol. 64, no. 2, pp. 278–285, 1993.",
    "[2] E. Demirkol, S. Mehta, and R. Uzsoy, 'Benchmarks for shop scheduling problems,' European Journal of Operational Research, vol. 109, no. 1, pp. 137–141, 1998.",
    "[3] E. Nowicki and C. Smutnicki, 'A fast taboo search algorithm for the job shop problem,' Management Science, vol. 42, no. 6, pp. 797–813, 1996.",
    "[4] C. Zhang, W. Song, Z. Cao, J. Zhang, P. S. Tan, and C. Xu, 'Learning to dispatch for job shop scheduling via deep reinforcement learning,' Advances in Neural Information Processing Systems (NeurIPS), vol. 33, pp. 1621–1632, 2020.",
    "[5] J. Park, J. Chun, S. H. Kim, Y. Kim, and J. Park, 'Learning to schedule job-shop problems: Representation and policy learning using graph neural network and reinforcement learning,' International Journal of Production Research, vol. 59, no. 11, pp. 3360–3377, 2021.",
    "[6] L. Perron and V. Furnon, 'OR-Tools CP-SAT Solver,' Google Research, v9.15, 2025. [Online]. Available: https://developers.google.com/optimization",
    "[7] B. Giffler and G. L. Thompson, 'Algorithms for solving production-scheduling problems,' Operations Research, vol. 8, no. 4, pp. 487–503, 1960.",
    "[8] A. Paszke et al., 'PyTorch: An imperative style, high-performance deep learning library,' NeurIPS, vol. 32, 2019.",
]

TASK_TABLE_HEADERS = [
    "Member Name & ID",
    "Primary Role",
    "Specific Technical & Report Deliverables Owned",
    "Demo Speaking Part",
    "Contribution %",
]
TASK_TABLE_ROWS = [
    [
        "[Member 1 Name / ID]",
        "Project Lead & Operations Modeling",
        "JSSP mathematical & economic cost formulation, classical PDRs (SPT/MWKR/MOR) & standalone CP-SAT baseline, Ch. 1 & Ch. 5",
        "Intro & Managerial Takeaways (2.0m)",
        "25%",
    ],
    [
        "[Member 2 Name / ID]",
        "Data Engineering & EDA Lead",
        "Taillard/Demirkol ingestion & validation, 12 scale-invariant disjunctive graph features, zero-leakage splits & stress test sets, Ch. 2",
        "Dataset, EDA & Baselines (1.5m)",
        "25%",
    ],
    [
        "[Member 3 Name / ID]",
        "AI Architecture & Training Lead",
        "HDA-GNN PyTorch implementation, RTX GPU batched training & 4-config sweep, 3-stage NS-GNN-CP solver coupling, Ch. 3",
        "AI Architecture & Live Demo (2.5m)",
        "25%",
    ],
    [
        "[Member 4 Name / ID]",
        "Evaluation, Demo & Visualization Lead",
        "32-instance test benchmarking, Wilcoxon & ablation scripts, 300-DPI figures, Streamlit demo UI & slides, Ch. 4 & Ch. 6",
        "Results, Speedup & ROI (2.0m)",
        "25%",
    ],
]


# =============================================================================
# 1. BUILD EDITABLE WORD DOCUMENT (.DOCX) MATCHING PROFESSOR'S TEMPLATE
# =============================================================================

def _set_cell_shading(cell, hex_color: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color: str = "CBD5E0") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def build_docx(out_path: Path) -> None:
    doc = docx.Document()
    for sec in doc.sections:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.8)
        sec.right_margin = Inches(0.8)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = RGBColor(0x1F, 0x29, 0x37)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    def add_ch_heading(text: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(14)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    def add_body_para(text: str) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(4.5)
        # Bold leading prefix before first period if short heading-style lead-in
        dot = text.find(".")
        if 0 < dot < 68:
            r1 = p.add_run(text[: dot + 1])
            r1.bold = True
            r1.font.name = "Calibri"
            r1.font.size = Pt(11)
            r2 = p.add_run(text[dot + 1 :])
            r2.font.name = "Calibri"
            r2.font.size = Pt(11)
        else:
            r = p.add_run(text)
            r.font.name = "Calibri"
            r.font.size = Pt(11)

    def add_docx_table(headers: List[str], rows: List[List[str]], caption: str, font_pt: float = 8.8) -> None:
        cap = doc.add_paragraph()
        cap.paragraph_format.space_before = Pt(4)
        cap.paragraph_format.space_after = Pt(2)
        cap.paragraph_format.keep_with_next = True
        rc = cap.add_run(caption)
        rc.bold = True
        rc.font.size = Pt(9.5)
        rc.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_table_borders(tbl)
        for ci, h in enumerate(headers):
            cell = tbl.cell(0, ci)
            _set_cell_shading(cell, "1B365D")
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(h)
            r.bold = True
            r.font.size = Pt(font_pt)
            r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for ri, row in enumerate(rows):
            highlight = ("NS-GNN-CP" in row[0]) or ("HDA-Deep" in row[0])
            bg = "E3F5F5" if highlight else ("F8FAFC" if ri % 2 == 1 else "FFFFFF")
            for ci, val in enumerate(row):
                cell = tbl.cell(ri + 1, ci)
                _set_cell_shading(cell, bg)
                p = cell.paragraphs[0]
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(1)
                r = p.add_run(val)
                r.bold = highlight or (ci == 0)
                r.font.size = Pt(font_pt)

    def add_figure(img_name: str, caption: str, width_in: float = 6.75) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(FIGURES_DIR / img_name), width=Inches(width_in))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.space_after = Pt(5)
        r = cp.add_run(caption)
        r.italic = True
        r.font.size = Pt(9.0)
        r.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    # --- COVER PAGE ---
    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(42)
    t_p = doc.add_paragraph()
    t_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    rt = t_p.add_run(REPORT_TITLE)
    rt.font.size = Pt(22)
    rt.font.bold = True
    rt.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    sub_p = doc.add_paragraph()
    rsub = sub_p.add_run(REPORT_SUBTITLE)
    rsub.font.size = Pt(13)
    rsub.font.color.rgb = RGBColor(0x00, 0x80, 0x80)
    rsub.font.bold = True

    c_p = doc.add_paragraph()
    c_p.paragraph_format.space_after = Pt(20)
    rc_p = c_p.add_run("AI in Industrial Management — Graduate Group Project Technical Report\nNational Taiwan University of Science and Technology (NTUST), Department of Industrial Management")
    rc_p.font.size = Pt(11.5)
    rc_p.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)

    ctbl = doc.add_table(rows=len(COVER_TABLE), cols=2)
    ctbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(ctbl, "1B365D")
    for idx, (k, v) in enumerate(COVER_TABLE):
        c0, c1 = ctbl.cell(idx, 0), ctbl.cell(idx, 1)
        c0.width = Inches(2.4)
        c1.width = Inches(4.5)
        _set_cell_shading(c0, "EDF2F7")
        p0 = c0.paragraphs[0]
        r0 = p0.add_run(k)
        r0.bold = True
        r0.font.size = Pt(10.5)
        r0.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
        p1 = c1.paragraphs[0]
        r1 = p1.add_run(v)
        r1.font.size = Pt(10.5)

    hl = doc.add_paragraph()
    hl.paragraph_format.space_before = Pt(24)
    rhl = hl.add_run(
        "Key Project Highlights:  •  160 Validated Taillard & Demirkol Instances (Zero-Leakage 60/20/20 Split)  "
        "•  HDA-GNN 90.30% Pairwise Ordering Accuracy (22ms GPU)  •  100.0% Hard-Constraint Feasibility  "
        "•  NS-GNN-CP 13.70% Gap vs 16.51% CP-SAT (p = 7.6e-5) & 31.11% MWKR  •  2.5x–12x Speedup on Large Shops"
    )
    rhl.font.size = Pt(10)
    rhl.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

    doc.add_page_break()

    # --- CHAPTER 1 ---
    add_ch_heading("Chapter 1: Executive Summary & Problem Formulation")
    for p in CH1_PARAS:
        add_body_para(p)

    # --- CHAPTER 2 ---
    add_ch_heading("Chapter 2: Dataset & Exploratory Data Analysis")
    for p in CH2_PARAS:
        add_body_para(p)
    add_docx_table(CH2_TABLE1_HEADERS, CH2_TABLE1_ROWS, "Table 1. Exploratory Summary of Taillard (ta) and Demirkol (dmu) JSSP Benchmark Regimes.")
    add_figure("fig1_eda_distributions.png", "Figure 1. (A) 2x processing-time scale shift across benchmarks; (B) 100% two-stage clustering explains why only 2.5% of dmu41–80 are proven optimal.", 6.6)
    add_body_para(CH2_PARA3)

    # --- CHAPTER 3 ---
    add_ch_heading("Chapter 3: Baseline & AI Methodology")
    for p in CH3_PARAS:
        add_body_para(p)
    add_docx_table(CH3_TABLE2_HEADERS, CH3_TABLE2_ROWS, "Table 2. HDA-GNN Hyperparameter Sweep on Strictly Held-Out Validation Split (n=32; *Selected Best).")
    add_figure("fig2_training_and_sweep.png", "Figure 2. (A) Selected HDA-Deep (d=128, L=6) training/validation loss & pairwise accuracy; (B) Validation operational gap across architectures.", 6.6)
    add_body_para(CH3_PARA4)

    # --- CHAPTER 4 ---
    add_ch_heading("Chapter 4: Experimental Results & Benchmarking")
    for p in CH4_PARAS:
        add_body_para(p)
    add_docx_table(CH4_TABLE3_HEADERS, CH4_TABLE3_ROWS, "Table 3. Head-to-Head Evaluation on 32 Untouched Test Instances (16 Taillard + 16 Demirkol).", font_pt=8.4)
    add_figure("fig3_benchmark_comparison.png", "Figure 3. (A) Head-to-head mean optimality gap across heuristics, pure GNN, ablations, CP-SAT, and NS-GNN-CP; (B) Computational scalability across shop sizes.", 6.7)
    add_body_para(CH4_PARA3)
    add_figure("fig4_anytime_and_gantt.png", "Figure 4. (A) Anytime convergence speedup (0.5s–12s) on large test instances (ta50, ta70, ta80, dmu80); (B) NS-GNN-CP Gantt chart on ta30 highlighting exact zero-slack critical path.", 6.7)
    add_figure("fig5_stress_and_roi.png", "Figure 5. (A) Realized makespan under 0%–20% stochastic noise; (B) Bottleneck machine derating recovery (1s SLA); (C) Annualized cost-savings sensitivity vs MWKR ($k/yr).", 6.8)

    # --- CHAPTER 5 ---
    add_ch_heading("Chapter 5: Managerial Implications & Limitations")
    for p in CH5_PARAS:
        add_body_para(p)

    # --- CHAPTER 6 ---
    add_ch_heading("Chapter 6: Conclusion")
    for p in CH6_PARAS:
        add_body_para(p)

    doc.add_page_break()

    # --- REFERENCES & APPENDIX (EXCLUDED FROM 10-PAGE LIMIT) ---
    add_ch_heading("References")
    for ref in REFERENCES:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.10
        r = p.add_run(ref)
        r.font.size = Pt(9.5)

    add_ch_heading("Appendix: Group Task Distribution & Contribution Table")
    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_after = Pt(4)
    rn = p_note.add_run("All group members confirm agreement with the role ownership and contribution percentages below (Total = 100%).")
    rn.font.size = Pt(10)
    add_docx_table(TASK_TABLE_HEADERS, TASK_TABLE_ROWS, "Table A1. Mandatory Group Task Distribution & Contribution Agreement.", font_pt=9.0)

    sig = doc.add_paragraph()
    sig.paragraph_format.space_before = Pt(12)
    rs = sig.add_run("Member Signatures / Confirmation Dates:\n1. ___________________    2. ___________________    3. ___________________    4. ___________________")
    rs.font.size = Pt(10)

    doc.save(out_path)
    print(f"[OK] Saved editable DOCX report to {out_path}")


# =============================================================================
# 2. BUILD STRICT <=10-PAGE MAIN BODY PDF VIA REPORTLAB
# =============================================================================

def _page_decor(canvas, doc) -> None:
    page_num = canvas.getPageNumber()
    canvas.saveState()
    if page_num > 1:
        canvas.setStrokeColor(colors.HexColor("#CBD5E0"))
        canvas.setLineWidth(0.6)
        canvas.line(0.8 * inch, 10.35 * inch, 7.7 * inch, 10.35 * inch)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#5D6D7E"))
        canvas.drawString(0.8 * inch, 10.42 * inch, "Option 4: Neuro-Symbolic Job Shop Scheduling (HDA-GNN + OR-Tools CP-SAT)")
        canvas.drawRightString(7.7 * inch, 10.42 * inch, "NTUST AI in Industrial Management")
        canvas.line(0.8 * inch, 0.62 * inch, 7.7 * inch, 0.62 * inch)
        lbl = f"Page {page_num - 1}" if page_num <= 11 else f"Appendix / Refs (p. {page_num})"
        canvas.drawRightString(7.7 * inch, 0.45 * inch, lbl)
    canvas.restoreState()


def build_pdf(out_path: Path) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        topMargin=0.8 * inch,
        bottomMargin=0.78 * inch,
    )
    styles = getSampleStyleSheet()
    navy = colors.HexColor("#1B365D")
    teal = colors.HexColor("#008080")
    slate = colors.HexColor("#4A5568")

    st_title = ParagraphStyle("TitleCustom", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=21, leading=25, textColor=navy, spaceAfter=8)
    st_sub = ParagraphStyle("SubCustom", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=12, leading=15.5, textColor=teal, spaceAfter=10)
    st_meta = ParagraphStyle("MetaCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=10.5, leading=14, textColor=slate, spaceAfter=18)
    st_ch = ParagraphStyle("ChHead", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=navy, spaceBefore=10, spaceAfter=4, keepWithNext=True)
    st_body = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=11.0, leading=12.65, alignment=TA_JUSTIFY, spaceAfter=4.8, textColor=colors.HexColor("#1F2937"))
    st_cap = ParagraphStyle("CapCustom", parent=styles["Normal"], fontName="Helvetica-Oblique", fontSize=8.5, leading=10.5, alignment=TA_CENTER, textColor=slate, spaceBefore=2, spaceAfter=5)
    st_tcap = ParagraphStyle("TCapCustom", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=8.8, leading=11, textColor=navy, spaceBefore=4, spaceAfter=2, keepWithNext=True)
    st_ref = ParagraphStyle("RefCustom", parent=styles["Normal"], fontName="Helvetica", fontSize=8.8, leading=11.0, spaceAfter=3, textColor=colors.HexColor("#1F2937"))

    def fmt_body(txt: str) -> Paragraph:
        dot = txt.find(".")
        if 0 < dot < 68:
            html = f"<b>{txt[:dot+1]}</b>{txt[dot+1:]}"
        else:
            html = txt
        html = html.replace("&", "&amp;").replace("<=", "&le;").replace(">=", "&ge;")
        return Paragraph(html, st_body)

    def make_rl_table(headers: List[str], rows: List[List[str]], col_widths: List[float], font_sz: float = 8.0) -> Table:
        st_th = ParagraphStyle("TH", fontName="Helvetica-Bold", fontSize=font_sz, leading=font_sz + 2, textColor=colors.white, alignment=TA_CENTER)
        st_td = ParagraphStyle("TD", fontName="Helvetica", fontSize=font_sz, leading=font_sz + 2, alignment=TA_CENTER)
        st_td_l = ParagraphStyle("TDL", fontName="Helvetica", fontSize=font_sz, leading=font_sz + 2, alignment=TA_LEFT)
        st_td_b = ParagraphStyle("TDB", fontName="Helvetica-Bold", fontSize=font_sz, leading=font_sz + 2, alignment=TA_CENTER, textColor=navy)
        st_td_bl = ParagraphStyle("TDBL", fontName="Helvetica-Bold", fontSize=font_sz, leading=font_sz + 2, alignment=TA_LEFT, textColor=navy)

        data = [[Paragraph(h.replace("&", "&amp;"), st_th) for h in headers]]
        t_style = [
            ("BACKGROUND", (0, 0), (-1, 0), navy),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("LINEBELOW", (0, 0), (-1, 0), 1.0, navy),
            ("LINEBELOW", (0, 1), (-1, -1), 0.35, colors.HexColor("#CBD5E0")),
        ]
        for ri, row in enumerate(rows, 1):
            hl = ("NS-GNN-CP" in row[0]) or ("HDA-Deep" in row[0])
            if hl:
                t_style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#E3F5F5")))
            elif ri % 2 == 0:
                t_style.append(("BACKGROUND", (0, ri), (-1, ri), colors.HexColor("#F8FAFC")))
            parsed_row = []
            for ci, val in enumerate(row):
                v_html = str(val).replace("&", "&amp;")
                if hl:
                    parsed_row.append(Paragraph(v_html, st_td_bl if ci == 0 else st_td_b))
                else:
                    parsed_row.append(Paragraph(v_html, st_td_l if ci == 0 else st_td))
            data.append(parsed_row)

        tbl = Table(data, colWidths=[w * inch for w in col_widths], repeatRows=1)
        tbl.setStyle(TableStyle(t_style))
        return tbl

    def make_rl_fig(img_name: str, caption: str, width_in: float, aspect_h_over_w: float) -> KeepTogether:
        im = RLImage(str(FIGURES_DIR / img_name), width=width_in * inch, height=width_in * aspect_h_over_w * inch)
        return KeepTogether([Spacer(1, 3), im, Paragraph(caption.replace("&", "&amp;"), st_cap)])

    story = []

    # --- COVER PAGE (Page 1, Excluded) ---
    story.append(Spacer(1, 0.75 * inch))
    story.append(Paragraph(REPORT_TITLE, st_title))
    story.append(Paragraph(REPORT_SUBTITLE, st_sub))
    story.append(
        Paragraph(
            "AI in Industrial Management — Graduate Group Project Technical Report<br/>"
            "National Taiwan University of Science and Technology (NTUST) | Department of Industrial Management",
            st_meta,
        )
    )
    # Cover metadata table
    cov_data = [
        [
            Paragraph(f"<b>{k}</b>", ParagraphStyle("CK", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=navy)),
            Paragraph(v.replace("&", "&amp;"), ParagraphStyle("CV", fontName="Helvetica", fontSize=10, leading=13)),
        ]
        for k, v in COVER_TABLE
    ]
    cov_tbl = Table(cov_data, colWidths=[2.3 * inch, 4.6 * inch])
    cov_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EDF2F7")),
                ("BOX", (0, 0), (-1, -1), 1.0, navy),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E0")),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    story.append(cov_tbl)
    story.append(Spacer(1, 0.35 * inch))
    summary_box = Table(
        [
            [
                Paragraph(
                    "<b>Executive Quantitative Summary (Strictly Held-Out Test Set, n = 32 Taillard + Demirkol Instances)</b><br/><br/>"
                    "• <b>100.0% Hard-Constraint Feasibility:</b> Zero precedence or machine-overlap violations across all 160 instances.<br/>"
                    "• <b>HDA-GNN Structural Accuracy:</b> 90.30% same-machine pairwise ordering accuracy (93.07% TA, 87.53% DMU) in ~22 ms GPU.<br/>"
                    "• <b>Superior Makespan &amp; Utilization (2.0s SLA):</b> NS-GNN-CP cuts mean gap to <b>13.70%</b> (median 10.95%) vs. "
                    "<b>16.51%</b> standalone CP-SAT (26/32 wins, Wilcoxon p = 7.63e-5) and <b>31.11%</b> MWKR (32/32 wins, p = 3.97e-7).<br/>"
                    "• <b>Solver Runtime Speedup:</b> &gt;2.5x average speedup (NS-GNN-CP at 2s beats CP-SAT at 5s); 6x–12x speedup on 50x20 &amp; 100x20.<br/>"
                    "• <b>Operational Resilience &amp; ROI:</b> Outperforms baselines under 20% duration noise, +40% bottleneck derating, and +20% rush surge; "
                    "&lt;4-month payback even at conservative 10% real-plant savings capture.",
                    ParagraphStyle("SB", fontName="Helvetica", fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1F2937")),
                )
            ]
        ],
        colWidths=[6.9 * inch],
    )
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F0F9F9")),
                ("BOX", (0, 0), (-1, -1), 1.2, teal),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ]
        )
    )
    story.append(summary_box)
    story.append(PageBreak())

    # --- CHAPTER 1 (<= 1.0 Page) ---
    story.append(Paragraph("Chapter 1: Executive Summary &amp; Problem Formulation", st_ch))
    for p in CH1_PARAS:
        story.append(fmt_body(p))

    # --- CHAPTER 2 (<= 1.5 Pages) ---
    story.append(Paragraph("Chapter 2: Dataset &amp; Exploratory Data Analysis", st_ch))
    for p in CH2_PARAS:
        story.append(fmt_body(p))
    story.append(Paragraph("Table 1. Exploratory Summary of Taillard (ta) and Demirkol (dmu) JSSP Benchmark Regimes.", st_tcap))
    story.append(make_rl_table(CH2_TABLE1_HEADERS, CH2_TABLE1_ROWS, [1.75, 0.55, 0.85, 0.72, 1.0, 0.93, 1.1], font_sz=7.8))
    story.append(make_rl_fig("fig1_eda_distributions.png", "Figure 1. (A) 2x processing-time scale shift across benchmarks; (B) 100% two-stage clustering explains why only 2.5% of dmu41–80 are proven optimal.", 6.6, 0.37))
    story.append(fmt_body(CH2_PARA3))

    # --- CHAPTER 3 (<= 3.0 Pages) ---
    story.append(Paragraph("Chapter 3: Baseline &amp; AI Methodology", st_ch))
    for p in CH3_PARAS:
        story.append(fmt_body(p))
    story.append(Paragraph("Table 2. HDA-GNN Hyperparameter Sweep on Strictly Held-Out Validation Split (n=32; *Selected Best).", st_tcap))
    story.append(make_rl_table(CH3_TABLE2_HEADERS, CH3_TABLE2_ROWS, [1.85, 0.62, 0.72, 0.68, 0.78, 0.75, 0.70, 0.80], font_sz=7.8))
    story.append(make_rl_fig("fig2_training_and_sweep.png", "Figure 2. (A) Selected HDA-Deep (d=128, L=6) training/validation loss & pairwise accuracy; (B) Validation operational gap across architectures.", 6.6, 0.37))
    story.append(fmt_body(CH3_PARA4))

    # --- CHAPTER 4 (<= 2.5 Pages) ---
    story.append(Paragraph("Chapter 4: Experimental Results &amp; Benchmarking", st_ch))
    for p in CH4_PARAS:
        story.append(fmt_body(p))
    story.append(Paragraph("Table 3. Head-to-Head Evaluation on 32 Untouched Test Instances (16 Taillard + 16 Demirkol).", st_tcap))
    story.append(make_rl_table(CH4_TABLE3_HEADERS, CH4_TABLE3_ROWS, [1.82, 0.52, 0.68, 0.68, 0.62, 0.76, 0.50, 1.32], font_sz=7.5))
    story.append(make_rl_fig("fig3_benchmark_comparison.png", "Figure 3. (A) Head-to-head mean optimality gap across heuristics, pure GNN, ablations, CP-SAT, and NS-GNN-CP; (B) Computational scalability across shop sizes.", 6.65, 0.38))
    story.append(fmt_body(CH4_PARA3))
    story.append(make_rl_fig("fig4_anytime_and_gantt.png", "Figure 4. (A) Anytime convergence speedup (0.5s–12s) on large test instances (ta50, ta70, ta80, dmu80); (B) NS-GNN-CP Gantt chart on ta30 highlighting exact zero-slack critical path.", 6.65, 0.365))
    story.append(make_rl_fig("fig5_stress_and_roi.png", "Figure 5. (A) Realized makespan under 0%–20% stochastic noise; (B) Bottleneck machine derating recovery (1s SLA); (C) Annualized cost-savings sensitivity vs MWKR ($k/yr).", 6.8, 0.31))

    # --- CHAPTER 5 (<= 1.5 Pages) ---
    story.append(Paragraph("Chapter 5: Managerial Implications &amp; Limitations", st_ch))
    for p in CH5_PARAS:
        story.append(fmt_body(p))

    # --- CHAPTER 6 (<= 0.5 Page) ---
    story.append(Paragraph("Chapter 6: Conclusion", st_ch))
    for p in CH6_PARAS:
        story.append(fmt_body(p))

    # --- REFERENCES & APPENDIX (Excluded, Max 2 Pages) ---
    story.append(PageBreak())
    story.append(Paragraph("References", st_ch))
    for ref in REFERENCES:
        story.append(Paragraph(ref.replace("&", "&amp;"), st_ref))

    story.append(Spacer(1, 0.1 * inch))
    story.append(Paragraph("Appendix: Group Task Distribution &amp; Contribution Table", st_ch))
    story.append(Paragraph("All group members confirm agreement with the role ownership and contribution percentages below (Total = 100%).", st_body))
    story.append(make_rl_table(TASK_TABLE_HEADERS, TASK_TABLE_ROWS, [1.25, 1.25, 2.45, 1.20, 0.75], font_sz=8.0))
    story.append(Spacer(1, 0.25 * inch))
    story.append(
        Paragraph(
            "<b>Member Signatures &amp; Agreement Dates:</b><br/><br/>"
            "1. ________________________ &nbsp;&nbsp; 2. ________________________ &nbsp;&nbsp; "
            "3. ________________________ &nbsp;&nbsp; 4. ________________________",
            st_body,
        )
    )

    doc.build(story, onFirstPage=_page_decor, onLaterPages=_page_decor)
    print(f"[OK] Saved formatted PDF report to {out_path}")

    # Strict automated page-count verification!
    reader = PdfReader(str(out_path))
    n_pages = len(reader.pages)
    # Locate which page References starts on
    ref_page = None
    for idx, pg in enumerate(reader.pages, 1):
        txt = pg.extract_text() or ""
        if "References" in txt and "Appendix: Group Task Distribution" in txt:
            ref_page = idx
            break
        if ref_page is None and txt.strip().startswith("Option 4:") and "\nReferences\n" in txt:
            ref_page = idx
    if ref_page is None:
        for idx, pg in enumerate(reader.pages, 1):
            if "[1] E. Taillard" in (pg.extract_text() or ""):
                ref_page = idx
                break
    main_body_pages = (ref_page - 2) if ref_page else (n_pages - 2)
    app_pages = (n_pages - ref_page + 1) if ref_page else 1
    print(f"[PAGE AUDIT] Total PDF pages = {n_pages} | Cover = 1 | Main Body (Ch.1–6) = {main_body_pages} (Limit <= 10) | Refs+Appendix = {app_pages} (Limit <= 2)")
    assert main_body_pages <= 10, f"VIOLATION: Main body has {main_body_pages} pages (strict limit is 10)!"
    assert app_pages <= 2, f"VIOLATION: Refs+Appendix has {app_pages} pages (limit is 2)!"
    print("[PASS] Report strictly satisfies ALL page limits!")


def main() -> None:
    build_docx(DELIVERABLES_DIR / "Option4_NeuroSymbolic_JSSP_Report.docx")
    build_pdf(DELIVERABLES_DIR / "Option4_NeuroSymbolic_JSSP_Report.pdf")


if __name__ == "__main__":
    main()
