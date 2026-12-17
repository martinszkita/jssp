# 8-Minute Recorded Presentation & Live Demo Speaking Script
**Option 4: Neuro-Symbolic Job Shop Scheduling (HDA-GNN + OR-Tools CP-SAT)**  
*Target Duration: 7 minutes 50 seconds – 8 minutes 10 seconds (strict cap: 8m 30s)*

---

## Speaking Time & Role Allocation (Balanced Across All 4 Members)

| Member | Primary Role | Slides / Demo Segment | Time Budget |
| :--- | :--- | :--- | :---: |
| **Member 1** | Project Lead & Operations Modeling | Slides 1–2 (Intro & Problem) + Slide 10 (Managerial Takeaways) | **2.0 min** (1.5m + 0.5m) |
| **Member 2** | Data Engineering & EDA Lead | Slide 3 (Dataset & EDA) + Slide 4 Left (Classical Baselines) | **1.5 min** |
| **Member 3** | AI Architecture & Training Lead | Slide 4 Right–5 (HDA-GNN & Coupling) + **Slide 6 Live Demo** | **2.5 min** (0.8m + 1.7m) |
| **Member 4** | Evaluation, Demo & Visualization Lead | Slides 7–9 (Test Benchmarks, Speedup, Stress Tests & ROI) | **2.0 min** |
| **Total** | | **Slides 1–10 + Live Streamlit Demo** | **8.0 min** |

*(Tip: Speaking at ~135–145 words/minute keeps delivery crisp, natural, and strictly inside 8:00!)*

---

## Segment 1: Problem & Operational Context (0:00 – 1:30 | 1.5 mins)

### **Member 1 — Slides 1 & 2 (0:00 – 1:00 | ~135 words)**
> *[Slide 1 — Title]*  
> "Good afternoon everyone. We are Group [XX], presenting Option 4: **Neuro-Symbolic Job Shop Scheduling** for high-mix, low-volume manufacturing.
>
> *[Slide 2 — Industrial Problem & Formulation]*  
> In precision CNC and semiconductor fabrication, managers must schedule $J$ jobs across $M$ specialized machines under strict precedence and zero-overlap capacity rules. At industrial scale—such as 100 jobs by 20 machines—there are 2,000 operations and 99,000 disjunctive sequencing pairs.
>
> Classical dispatching rules run in milliseconds but waste massive machine capacity. Pure deep learning models struggle to guarantee 100% shop-floor feasibility, while exact solvers like CP-SAT often stall under strict 1-to-5-second real-time rescheduling limits.
>
> Our objective is to minimize makespan $C_{\max}$—and directly translate every saved minute into factory operating cost: $850 per hour of plant overhead plus $45 per hour of machine idle penalty—while guaranteeing 100% schedule feasibility. Now Member 2 will introduce our benchmark datasets and EDA."

### **Member 2 — Slide 3 (1:00 – 1:30 | ~70 words)**
> *[Slide 3 — Dataset & EDA]*  
> "Thank you. We validated all 160 instances from the **Taillard (80)** and **Demirkol (80)** benchmarks. Our EDA uncovered two critical structural challenges: first, Demirkol processing times span twice the scale of Taillard (`[1, 200]` vs `[1, 99]`); second, `dmu41–80` exhibits **100% two-stage machine clustering**, leaving only 2.5% proven optimal in the literature.
>
> To prevent any data leakage, we built a strict 60/20/20 stratified split across every size and regime—96 train, 32 validation, and 32 untouched test instances—and engineered 12 scale-invariant disjunctive graph features."

---

## Segment 2: Methodology & AI Architecture (1:30 – 3:30 | 2.0 mins)

### **Member 2 — Slide 4 Left (1:30 – 2:30 | ~125 words)**
> *[Slide 4 — Classical Baselines]*  
> "In Phase 1, we implemented five classical dispatching rules—FIFO, SPT, LPT, MOR, and MWKR—all decoded via the Giffler-Thompson active schedule algorithm, alongside standalone **Google OR-Tools CP-SAT** using 8 parallel workers.
>
> Classical rules are instant but leave a 30% to 68% optimality gap. Standalone CP-SAT excels on 15×15 cells, yet slows down rapidly on 30×20 through 100×20 shops under 1-to-2-second operational budgets.
>
> Notice also that only about 9.4% of operations lie on the exact critical path, creating severe class imbalance that our neural architecture explicitly addresses with class-weighted loss. I now hand over to Member 3 to explain our Neuro-Symbolic architecture and run our live system demo."

### **Member 3 — Slide 4 Right & Slide 5 (2:30 – 3:30 | ~135 words)**
> *[Slide 4 Right — HDA-GNN]*  
> "Thanks! To capture the exact disjunctive graph topology, we built a **Heterogeneous Disjunctive Attention GNN (HDA-GNN)** trained on our RTX 4060 GPU. Each layer passes messages along forward and backward job-precedence edges, applies exact multi-head self-attention across every machine clique, and predicts both normalized optimal start times—via pairwise ranking loss—and bottleneck probabilities.
>
> *[Slide 5 — 3-Stage Neuro-Symbolic Coupling]*  
> Hyperparameter tuning selected our 6-layer, 128-dim model, achieving **90.3% same-machine pairwise ordering accuracy** on held-out test instances in just **22 milliseconds**.
>
> Crucially, our flagship **`NS-GNN-CP`** couples AI and symbolic optimization in three stages: Stage 1 decodes HDA-GNN priorities into a feasible active warm-start; Stage 2 runs critical-block disjunctive search steered by GNN pairwise margins; and Stage 3 runs **OR-Tools CP-SAT exact bottleneck polish**—guaranteeing **100% hard-constraint feasibility**. Let's see it live!"

---

## Segment 3: Live System Demo (3:30 – 6:00 | 2.5 mins — *Switch to Streamlit Browser*)

### **Member 3 — Live App Walkthrough (3:30 – 5:10 | ~200 words, + pause for 2s live solve)**
> *[Pre-launch command before recording: `streamlit run app/demo_app.py`]*  
>
> **1. Nominal Large-Scale Test Run (3:30 – 4:15):**  
> "Here is our interactive Neuro-Symbolic Scheduling Dashboard. In the left sidebar, I select the **Held-Out Test Set** and pick **`ta70`**—an unseen 50-job, 20-machine shop floor with 1,000 operations and 24,500 disjunctive pairs. I set a strict **2.0-second** solver budget and click **Run Live Neuro-Symbolic Pipeline**.
>
> *[Click button — wait ~2.5s as live KPIs and Plotly Gantt charts render]*  
>
> Done! Every single solver passed our automated precedence and non-overlap verifier with **100% feasibility**. Look at the top KPI cards: `NS-GNN-CP` drops makespan significantly below both `MWKR` and standalone `CP-SAT`, boosting machine utilization and generating immediate daily and annualized cost savings.
>
> **2. Interactive Gantt & Critical Path Inspection (4:15 – 4:45):**  
> Scrolling down, we compare the classical `MWKR` Gantt chart on the left against our `NS-GNN-CP` schedule on the right. Operations outlined in red mark the exact zero-slack critical path; hovering over any bar displays exact start/end times, zero machine collisions, and the GNN's predicted bottleneck probability.
>
> **3. Live Shop-Floor Disruption Recovery (4:45 – 5:10):**  
> Now let's simulate an unplanned disruption: I switch the scenario to **Bottleneck Machine +30% Slowdown** under an ultra-tight **1.0-second SLA** and re-run. *[Click button]* Within one second, `NS-GNN-CP` re-optimizes the entire 1,000-operation shop around the degraded bottleneck, cleanly outperforming both `MWKR` and standalone `CP-SAT`. Now Member 4 will present our full test-set benchmarks and stress-test findings."

### **Member 4 — Live Benchmark Tab Transition (5:10 – 6:00 | ~100 words)**
> *[Click 'Full Test Benchmark & Stress Results' tab briefly, then switch back to Slide 7]*  
> "Thank you. Before moving back to the slides, notice that this dashboard also exposes our complete 32-instance test benchmark and ROI matrix for plant managers to audit directly. Let's examine the aggregate quantitative evidence across all 32 untouched Taillard and Demirkol test instances."

---

## Segment 4: Experimental Results, Speedup & Stress Tests (6:00 – 7:30 | 1.5 mins)

### **Member 4 — Slides 7, 8 & 9 (6:00 – 7:30 | ~200 words)**
> *[Slide 7 — Benchmarks & Ablations]*  
> "Across all 32 held-out test instances at a 2.0-second budget, **`NS-GNN-CP`** achieves **100% feasibility** and cuts mean optimality gap to **13.70%** (median 10.95%)—beating `MWKR` at 31.11% (32 out of 32 wins), pure `GNN-MultiActive` at 27.22%, and standalone `CP-SAT` at 16.51% (26 out of 32 wins, Wilcoxon $p = 7.6 \times 10^{-5}$).
>
> Our ablations reveal two critical insights: first, naive warm-start hinting (`NS-GNN-Hint`, 18.23%) actually slows CP-SAT's internal heuristics; second, removing the GNN from our exact same symbolic pipeline (`SymCB-CP`, 14.38%) significantly degrades quality ($p = 0.049$), proving the causal value of HDA-GNN guidance. Furthermore, zero-shot cross-dataset transfer from Taillard to Demirkol retains **86.6% pairwise accuracy**.
>
> *[Slide 8 — Anytime Speedup]*  
> In runtime scalability, `NS-GNN-CP` at **2.0 seconds** already surpasses standalone `CP-SAT` at **5.0 seconds**—a **>2.5× average speedup**—and reaches **6× to 12× speedups** on 100×20 `ta80` (2.66% gap at 12s) and 50×20 `dmu80`.
>
> *[Slide 9 — Stress Tests & ROI]*  
> Under 20% processing-time noise, `NS-GNN-CP`'s 95th-percentile worst case stays below CP-SAT's mean. Under +40% bottleneck derating and +20% rush order surges, it saves $4,100 to $6,100 per shift versus CP-SAT. Even with a conservative 10% real-plant capture factor, payback on a $25,000 GPU server is **under 4 months**. Back to Member 1 for managerial takeaways."

---

## Segment 5: Managerial Recommendations & Limitations (7:30 – 8:00 | 0.5 mins)

### **Member 1 — Slide 10 (7:30 – 8:00 | ~75 words)**
> *[Slide 10 — Managerial Takeaways]*  
> "To wrap up, we recommend a three-phase MES rollout: two months in shadow mode, followed by human-in-the-loop shift scheduling, and closed-loop 1-second disruption recovery.
>
> We also note key boundaries: on smaller cells with budgets exceeding 4 seconds, standalone CP-SAT can catch up, so production systems should route small shops to exact CP-SAT and large, time-critical shops to `NS-GNN-CP`. Future extensions include sequence-dependent setups and Flexible JSSP. Thank you!"
