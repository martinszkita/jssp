"""Step 6: Generate Publication-Quality 300-DPI Figures for Report & Presentation Slides."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FIGURES_DIR, MODEL_DIR, RESULTS_DIR, SEED
from src.cp_solver import solve_cpsat_standalone, solve_neuro_symbolic_lns
from src.data_loader import load_benchmark_instances
from src.gnn_model import HeterogeneousDisjunctiveGNN
from src.graph_features import compute_critical_path_labels
from src.heuristics import run_dispatching_rule

# Publication aesthetic styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "navy": "#1B365D",
    "teal": "#008080",
    "coral": "#D9534F",
    "amber": "#E67E22",
    "slate": "#5D6D7E",
    "purple": "#6C3483",
    "green": "#1E8449",
}


def make_fig1_eda() -> None:
    df = pd.read_csv(RESULTS_DIR / "eda_instances.csv")
    all_inst = load_benchmark_instances(families=("ta", "dmu"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Processing-time distributions by regime
    regime_labels = {
        "ta_random": "Taillard (ta01–ta80)\nRandom Routing, p∈[1,99]",
        "dmu_random": "Demirkol (dmu01–40)\nRandom Routing, p∈[1,200]",
        "dmu_clustered": "Demirkol (dmu41–80)\n2-Stage Clustered, p∈[1,200]",
    }
    palette = [COLORS["navy"], COLORS["teal"], COLORS["coral"]]
    for (reg, lbl), col in zip(regime_labels.items(), palette):
        vals = np.concatenate([x.durations.ravel() for x in all_inst if x.regime == reg])
        axes[0].hist(vals, bins=25, density=True, alpha=0.45, color=col, label=lbl, edgecolor="white", linewidth=0.5)
    axes[0].set_title("(A) Processing-Time Scale Shift Across Regimes")
    axes[0].set_xlabel("Operation Processing Time (time units)")
    axes[0].set_ylabel("Probability Density")
    axes[0].legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Problem scale vs Proven Optimality Rate by Regime
    reg_df = pd.read_csv(RESULTS_DIR / "eda_regime_summary.csv")
    reg_df["opt_pct"] = 100.0 * reg_df["proven_opt"] / reg_df["count"]
    reg_df["cluster_pct"] = 100.0 * reg_df["stage_clustering"]
    order = ["ta_random", "dmu_random", "dmu_clustered"]
    reg_df = reg_df.set_index("regime").loc[order].reset_index()

    x = np.arange(len(order))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, reg_df["opt_pct"], width=w, color=COLORS["navy"], label="Proven Optimal in Lit. (%)")
    b2 = axes[1].bar(x + w / 2, reg_df["cluster_pct"], width=w, color=COLORS["coral"], label="2-Stage Machine Clustering (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Taillard\n(n=80)", "DMU Random\n(n=40)", "DMU Clustered\n(n=40)"])
    axes[1].set_ylim(0, 132)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("(B) Structural Hardness & Two-Stage Bottleneck Clustering")
    axes[1].legend(frameon=True, facecolor="white", loc="upper center", ncol=1, fontsize=8.0)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig1_eda_distributions.png")
    plt.close()


def make_fig2_training_and_sweep() -> None:
    hist = pd.read_csv(RESULTS_DIR / "gnn_training_history.csv")
    sweep = pd.read_csv(RESULTS_DIR / "gnn_hyperparam_sweep.csv")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Training & Validation Loss + Val Pairwise Ordering Accuracy
    ax1 = axes[0]
    ax1.plot(hist["epoch"], hist["train_loss"], color=COLORS["navy"], lw=2.0, label="Train Multi-Task Loss")
    ax1.plot(hist["epoch"], hist["val_loss"], color=COLORS["coral"], lw=2.0, linestyle="--", label="Val Multi-Task Loss")
    ax1.set_xlabel("Training Epoch")
    ax1.set_ylabel("Multi-Task Loss", color=COLORS["navy"])
    ax1.set_title("(A) HDA-GNN Learning Curve (Selected Architecture)")
    ax1.grid(alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(hist["epoch"], hist["val_pair_acc_pct"], color=COLORS["teal"], lw=2.0, marker="o", markersize=2.5, label="Val Pairwise Order Acc (%)")
    ax1_r.set_ylabel("Same-Machine Ordering Accuracy (%)", color=COLORS["teal"])

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel B: Hyperparameter Sweep (Val GNN-Active Gap vs Model Size)
    ax2 = axes[1]
    labels = [c.replace(" (", "\n(") for c in sweep["config"]]
    x = np.arange(len(sweep))
    bar_cols = [COLORS["slate"] if g > sweep["val_gnn_active_gap_pct"].min() + 1e-6 else COLORS["teal"] for g in sweep["val_gnn_active_gap_pct"]]
    bars = ax2.bar(x, sweep["val_gnn_active_gap_pct"], color=bar_cols, width=0.52)
    for bar, (_, r) in zip(bars, sweep.iterrows()):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.25,
            f"{h:.2f}%\n({r['num_params']/1000:.0f}k params)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Validation GNN-Active Gap to BKS (%)")
    ax2.set_ylim(0, sweep["val_gnn_active_gap_pct"].max() * 1.25)
    ax2.set_title("(B) Validation Hyperparameter Sweep (Lower = Better)")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig2_training_and_sweep.png")
    plt.close()


def make_fig3_benchmark_comparison() -> None:
    df = pd.read_csv(RESULTS_DIR / "test_benchmark_detailed.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3))

    # Panel A: All methods at T=0 (instant) & T=2.0s primary operational budget
    methods_order = [
        ("FIFO", 0.0, "FIFO (Rule)", COLORS["slate"]),
        ("LPT", 0.0, "LPT (Rule)", COLORS["slate"]),
        ("SPT", 0.0, "SPT (Rule)", COLORS["slate"]),
        ("MOR", 0.0, "MOR (Rule)", COLORS["slate"]),
        ("MWKR", 0.0, "MWKR (Rule)", COLORS["amber"]),
        ("GNN-Active", 0.0, "GNN-Active (Pure AI)", COLORS["purple"]),
        ("GNN-MultiActive", 0.0, "GNN-Multi (Pure AI)", COLORS["purple"]),
        ("CP-SAT", 2.0, "CP-SAT (2s)", COLORS["coral"]),
        ("NS-GNN-Hint", 2.0, "NS-GNN-Hint (2s)", COLORS["navy"]),
        ("SymCB-CP (No GNN)", 2.0, "SymCB-CP No-GNN (2s)", COLORS["amber"]),
        ("NS-GNN-CP", 2.0, "NS-GNN-CP (2s, Ours)", COLORS["teal"]),
    ]

    gaps = []
    lbls = []
    cols = []
    for m, tb, lbl, col in methods_order:
        sub = df[(df["method"] == m) & (np.isclose(df["time_budget"], tb))]
        if len(sub) > 0:
            gaps.append(sub["gap_to_bks_pct"].mean())
            lbls.append(lbl)
            cols.append(col)

    y = np.arange(len(lbls))
    bars = axes[0].barh(y, gaps, color=cols, height=0.65)
    axes[0].invert_yaxis()
    for bar, g in zip(bars, gaps):
        axes[0].text(g + 0.4, bar.get_y() + bar.get_height() / 2, f"{g:.2f}%", va="center", fontsize=8.0, fontweight="bold")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(lbls, fontsize=8.2)
    axes[0].set_xlabel("Mean Optimality Gap to Best-Known Solution (%)")
    axes[0].set_xlim(0, max(gaps) * 1.20)
    axes[0].set_title("(A) Head-to-Head Test Benchmark (n=32 TA+DMU)")
    axes[0].grid(axis="x", alpha=0.25)

    # Panel B: Scalability across problem size (n_ops buckets) at T=2.0s
    df_scale = df.copy()
    size_order = ["15x15", "20x15", "20x20", "30x15", "30x20", "40x15", "40x20", "50x15", "50x20", "100x20"]
    plot_methods = [
        ("MWKR", 0.0, "MWKR (Classical)", COLORS["amber"], "^", "--"),
        ("GNN-MultiActive", 0.0, "GNN-Multi (0.04s)", COLORS["purple"], "s", ":"),
        ("CP-SAT", 2.0, "CP-SAT Standalone (2s)", COLORS["coral"], "o", "-."),
        ("NS-GNN-CP", 2.0, "NS-GNN-CP (2s, Ours)", COLORS["teal"], "D", "-"),
    ]
    for m, tb, lbl, col, mk, ls in plot_methods:
        sub = df_scale[(df_scale["method"] == m) & (np.isclose(df_scale["time_budget"], tb))]
        grp = sub.groupby("size_label")["gap_to_bks_pct"].mean().reindex(size_order)
        axes[1].plot(range(len(size_order)), grp.values, label=lbl, color=col, marker=mk, linestyle=ls, lw=2.0, markersize=5.2)

    axes[1].set_xticks(range(len(size_order)))
    axes[1].set_xticklabels(size_order, rotation=35, ha="right", fontsize=8.0)
    axes[1].set_ylabel("Mean Optimality Gap to BKS (%)")
    axes[1].set_title("(B) Computational Scalability by Shop-Floor Size")
    axes[1].legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.0)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig3_benchmark_comparison.png")
    plt.close()


def make_fig4_anytime_and_gantt() -> None:
    any_df = pd.read_csv(RESULTS_DIR / "anytime_convergence.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # Panel A: Anytime convergence aggregated across large-scale instances (ta50, ta70, ta80, dmu80)
    agg = any_df.groupby(["method", "time_budget"])["gap_to_bks_pct"].mean().reset_index()
    for m, lbl, col, mk in [
        ("CP-SAT", "Standalone CP-SAT", COLORS["coral"], "o"),
        ("NS-GNN-CP", "NS-GNN-CP (Ours)", COLORS["teal"], "D"),
    ]:
        sub = agg[agg["method"] == m].sort_values("time_budget")
        axes[0].plot(sub["time_budget"], sub["gap_to_bks_pct"], label=lbl, color=col, marker=mk, lw=2.3, markersize=6)
        for _, r in sub.iterrows():
            offset = 0.38 if m == "CP-SAT" else -0.58
            axes[0].text(r["time_budget"], r["gap_to_bks_pct"] + offset, f"{r['gap_to_bks_pct']:.1f}%", ha="center", fontsize=7.6, color=col, fontweight="bold")

    axes[0].set_ylim(16.2, 24.8)
    axes[0].set_title("(A) Anytime Convergence on Large-Scale Test Instances")
    axes[0].set_xlabel("Wall-Clock Solver Time Budget (seconds)")
    axes[0].set_ylabel("Mean Optimality Gap to BKS (%)")
    axes[0].set_xticks([0.5, 1.0, 2.0, 4.0, 8.0, 12.0])
    axes[0].legend(frameon=True, facecolor="white", loc="upper right")
    axes[0].grid(alpha=0.25)

    # Panel B: Side-by-side compact Gantt chart comparison on held-out test instance ta30 (20x20)
    all_inst = {x.name: x for x in load_benchmark_instances(families=("ta", "dmu"))}
    inst = all_inst["ta30"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_DIR / "hda_gnn_best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = HeterogeneousDisjunctiveGNN(**cfg).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    res_mwkr = run_dispatching_rule(inst, "MWKR")
    res_ns = solve_neuro_symbolic_lns(inst, model, device, time_limit_sec=2.0, num_workers=8, seed=SEED)
    _, is_crit, _ = compute_critical_path_labels(inst, res_ns.starts)
    crit_2d = is_crit.reshape(inst.n_jobs, inst.n_machines)

    cmap = plt.get_cmap("tab20")
    ax = axes[1]
    for j in range(inst.n_jobs):
        c = cmap(j % 20)
        for k in range(inst.n_machines):
            m = int(inst.machines[j, k])
            s = int(res_ns.starts[j, k])
            p = int(inst.durations[j, k])
            is_c = crit_2d[j, k] > 0.5
            ax.barh(
                m, p, left=s, height=0.72, color=c,
                alpha=0.95 if is_c else 0.58,
                edgecolor="#C0392B" if is_c else "white",
                linewidth=1.1 if is_c else 0.3,
            )
    ax.axvline(res_ns.makespan, color=COLORS["teal"], lw=2.0, linestyle="-", label=f"NS-GNN-CP Cmax={res_ns.makespan}")
    ax.axvline(res_mwkr.makespan, color=COLORS["coral"], lw=2.0, linestyle="--", label=f"MWKR Cmax={res_mwkr.makespan}")
    ax.set_yticks(range(0, inst.n_machines, 2))
    ax.set_yticklabels([f"M{m:02d}" for m in range(0, inst.n_machines, 2)])
    ax.set_xlabel("Shop-Floor Time (minutes)")
    ax.set_ylabel("Machine")
    ax.set_title(f"(B) NS-GNN-CP Schedule on ta30 (20×20, Red = Critical Path)")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)
    ax.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig4_anytime_and_gantt.png")
    plt.close()


def make_fig5_stress_and_roi() -> None:
    df_noise = pd.read_csv(RESULTS_DIR / "stress_processing_noise.csv")
    df_derate = pd.read_csv(RESULTS_DIR / "stress_machine_derating.csv")
    df_roi = pd.read_csv(RESULTS_DIR / "stress_economic_roi.csv")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))

    # Panel A: Stochastic processing-time noise robustness
    grp_n = df_noise.groupby(["method", "noise_sigma_pct"])[["realized_mean_cmax", "realized_p95_cmax"]].mean().reset_index()
    for m, col, mk in [
        ("MWKR", COLORS["amber"], "^"),
        ("CP-SAT (2s)", COLORS["coral"], "o"),
        ("NS-GNN-CP (2s)", COLORS["teal"], "D"),
    ]:
        sub = grp_n[grp_n["method"] == m].sort_values("noise_sigma_pct")
        axes[0].plot(sub["noise_sigma_pct"], sub["realized_mean_cmax"], color=col, marker=mk, lw=2.0, label=f"{m} (Mean)")
        axes[0].fill_between(
            sub["noise_sigma_pct"],
            sub["realized_mean_cmax"],
            sub["realized_p95_cmax"],
            color=col,
            alpha=0.14,
        )
    axes[0].set_title("(A) Stochastic Duration Noise (Mean–P95)")
    axes[0].set_xlabel("Processing-Time Noise σ (%)")
    axes[0].set_ylabel("Realized Makespan (avg)")
    axes[0].legend(frameon=True, facecolor="white", fontsize=7.5, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel B: Bottleneck Machine Derating under 1.0s SLA
    grp_d = df_derate.groupby(["derating_pct", "method"])["makespan"].mean().unstack()
    order_m = ["MWKR", "CP-SAT", "NS-GNN-CP"]
    grp_d = grp_d[[c for c in order_m if c in grp_d.columns]]
    x = np.arange(len(grp_d.index))
    w = 0.25
    for i, (m, col) in enumerate(zip(grp_d.columns, [COLORS["amber"], COLORS["coral"], COLORS["teal"]])):
        bars = axes[1].bar(x + (i - 1) * w, grp_d[m].values, width=w, label=m, color=col)
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 40, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"+{d}% Bottleneck\nSlowdown (1s SLA)" for d in grp_d.index])
    axes[1].set_ylabel("Rescheduled Makespan (avg)")
    axes[1].set_ylim(0, grp_d.values.max() * 1.32)
    axes[1].set_title("(B) Machine Derating Recovery (1.0s SLA)")
    axes[1].legend(frameon=True, facecolor="white", fontsize=7.6, loc="upper center", ncol=3)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Annualized Cost Savings Heatmap (NS-GNN-CP vs MWKR, $k/yr)
    piv = df_roi.pivot(index="overhead_usd_hr", columns="idle_penalty_usd_hr", values="annual_sav_vs_mwkr_usd") / 1000.0
    sns.heatmap(
        piv,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        ax=axes[2],
        cbar_kws={"label": "Annual Savings ($k/yr)"},
        linewidths=0.6,
    )
    axes[2].set_title("(C) Annualized Savings vs MWKR ($k/yr)")
    axes[2].set_xlabel("Machine Idle Penalty ($/hr)")
    axes[2].set_ylabel("Factory Overhead ($/hr)")
    axes[2].invert_yaxis()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig5_stress_and_roi.png")
    plt.close()


def main() -> None:
    print("Generating publication-quality 300-DPI figures...")
    make_fig1_eda()
    print("  [OK] fig1_eda_distributions.png")
    make_fig2_training_and_sweep()
    print("  [OK] fig2_training_and_sweep.png")
    make_fig3_benchmark_comparison()
    print("  [OK] fig3_benchmark_comparison.png")
    make_fig4_anytime_and_gantt()
    print("  [OK] fig4_anytime_and_gantt.png")
    make_fig5_stress_and_roi()
    print("  [OK] fig5_stress_and_roi.png")
    print(f"All figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
