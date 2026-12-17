# Option 4: Neuro-Symbolic Job Shop Scheduling (HDA-GNN + OR-Tools CP-SAT)

**NTUST Graduate Course Project — AI in Industrial Management**

A reproducible Neuro-Symbolic AI pipeline for the Job Shop Scheduling Problem (JSSP) on the **Taillard (`ta`, 80 instances)** and **Demirkol (`dmu`, 80 instances)** benchmarks. Our flagship architecture (**`NS-GNN-CP`**) couples a **Heterogeneous Disjunctive Attention Graph Neural Network (HDA-GNN)** with **Neural-Guided Disjunctive Critical-Block Search** and **OR-Tools CP-SAT Exact Bottleneck Polish**, guaranteeing **100.0% hard-constraint schedule feasibility** while significantly reducing makespan ($C_{\max}$), improving machine utilization, and accelerating time-to-solution under strict industrial time budgets (1s–5s).

---

## 1. Repository Structure

```text
jssp_project/
├── config.py                            # Global paths, seeds, economic parameters, split indices
├── requirements.txt                     # Python package dependencies
├── src/
│   ├── data_loader.py                   # Validated loader for Taillard (ta/) & Demirkol (dmu/) + classical.json
│   ├── graph_features.py                # Disjunctive graph builder (12 scale-invariant features) & critical-path DP
│   ├── heuristics.py                    # Classical PDRs (FIFO, SPT, LPT, MOR, MWKR) + Giffler-Thompson active decoder + verifier
│   ├── gnn_model.py                     # Heterogeneous Disjunctive Attention GNN (HDA-GNN) + multi-task ranking/BCE loss
│   ├── cp_solver.py                     # Standalone CP-SAT, GNN-Active, NS-GNN-Hint, SymCB-CP (ablation), NS-GNN-CP (flagship)
│   └── metrics.py                       # Makespan, Optimality Gap %, Machine Utilization %, Shop-Floor Operating Cost ($)
├── scripts/
│   ├── 01_eda_and_splits.py             # Dataset validation, EDA summaries, zero-leakage stratified train/val/test split
│   ├── 02_generate_supervision.py       # Expert CP-SAT supervision generation (strictly isolated from test split)
│   ├── 03_train_gnn.py                  # Batched GPU training & 4-config hyperparameter sweep + TA-only transfer model
│   ├── 04_benchmark_and_ablation.py     # Held-out 32-instance test benchmark, ablations, cross-dataset transfer, anytime speedup
│   ├── 05_sensitivity_stress_test.py    # Noise, bottleneck machine derating, +20% rush surge, and ROI sensitivity tests
│   ├── 06_generate_charts.py            # Publication-quality 300-DPI figures for Report & Slides
│   ├── 07_build_report.py               # Automated Technical Report generator (DOCX matching template + strict 10-page PDF)
│   └── 08_build_slides.py               # Automated 8-minute Presentation Slide Deck generator (PPTX)
├── app/
│   └── demo_app.py                      # Interactive Streamlit Live Demo Dashboard (Gantt charts + real-time stress simulator)
├── outputs/                             # Trained checkpoints, CSV logs, 300-DPI charts
└── deliverables/                        # Ready-to-submit Report (PDF & DOCX), Slides (PPTX), 8-Min Script (MD)
```

---

## 2. Dataset Setup

Place the downloaded `jsp-instances-main`(https://github.com/SchedulingLab/jsp-instances) repository in the parent directory (`../jsp-instances-main/jsp-instances-main/`).
Only the following files are used by this project:
- `ta/ta01.txt` – `ta/ta80.txt` (Taillard 1993, 80 instances, 15×15 to 100×20)
- `dmu/dmu01.txt` – `dmu/dmu80.txt` (Demirkol et al. 1998, 80 instances, 20×15 to 50×20, spanning both random and two-stage clustered routing regimes)
- `classical.json` (proven optima and best-known upper/lower bounds)

---

## 3. Environment Installation

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(CUDA-enabled PyTorch is automatically utilized if an NVIDIA GPU is available; CPU execution is also fully supported.)*

---

## 4. Reproducing All Experiments End-to-End

Run the modular pipeline scripts in sequence from the `jssp_project/` directory:

```bash
# Step 1: Dataset validation, EDA tables, and zero-leakage stratified 60/20/20 split manifest
python scripts/01_eda_and_splits.py

# Step 2: Generate expert CP-SAT supervision labels (synthetic + train + val; test kept strictly isolated)
python scripts/02_generate_supervision.py

# Step 3: Train & hyperparameter-tune HDA-GNN + cross-distribution TA-only transfer model
python scripts/03_train_gnn.py

# Step 4: Full held-out Test Set benchmarking (n=32), ablations, cross-dataset transfer & anytime speedup
python scripts/04_benchmark_and_ablation.py

# Step 5: Industrial stress tests (duration noise, bottleneck derating, +20% rush orders, ROI sensitivity)
python scripts/05_sensitivity_stress_test.py

# Step 6: Generate all 300-DPI figures
python scripts/06_generate_charts.py

# Step 7 & 8: Rebuild Report (DOCX + PDF) and Presentation Slide Deck (PPTX)
python scripts/07_build_report.py
python scripts/08_build_slides.py
```

---

## 5. Launching the Interactive Live Demo (2.5-Minute Presentation Walkthrough)

```bash
streamlit run app/demo_app.py
```

The browser dashboard lets you:
1. Select any held-out Taillard or Demirkol test instance (e.g., `ta50`, `ta70`, `ta80`, `dmu80`).
2. Configure strict industrial time budgets (0.5s–10.0s) and factory cost parameters (`$/hr` overhead and machine idle penalty).
3. Inject live shop-floor disruptions (**Bottleneck Machine +30% Slowdown** or **+20% Rush Order Surge**).
4. Compare `SPT`, `MWKR`, `GNN-MultiActive`, `Standalone CP-SAT`, and `NS-GNN-CP` in real time with **interactive Gantt charts** highlighting the exact critical path and GNN-predicted bottleneck probabilities.
