"""Step 5: Industrial Sensitivity Analyses & Shop-Floor Stress Tests.

Conducts four managerial & operational stress tests on held-out test instances:
  1. Stochastic Processing-Time Noise (sigma = 5%, 10%, 20% Monte Carlo rollouts)
  2. Unplanned Bottleneck Machine Derating / Breakdown Recovery (1.0s SLA rescheduling)
  3. High-Mix Demand Surge (+20% Rush Orders injected into medium/large shop floors)
  4. Economic Cost-Ratio & Annualized ROI Sensitivity Matrix (overhead vs idle cost)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import MODEL_DIR, RESULTS_DIR, SCHEDULES_PER_YEAR, SEED
from src.cp_solver import (
    _extract_machine_sequences,
    solve_cpsat_standalone,
    solve_neuro_symbolic_lns,
)
from src.data_loader import JSSPInstance, load_benchmark_instances
from src.gnn_model import HeterogeneousDisjunctiveGNN
from src.heuristics import run_dispatching_rule
from src.metrics import machine_utilization_pct, schedule_operating_cost_usd


def load_trained_model(ckpt_path: Path, device: torch.device) -> HeterogeneousDisjunctiveGNN:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = HeterogeneousDisjunctiveGNN(
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        num_heads=cfg["num_heads"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def simulate_realized_makespan(
    inst: JSSPInstance,
    mach_seqs: List[List[int]],
    realized_durs: np.ndarray,
) -> int:
    """Right-shift simulate exact realized makespan given fixed machine sequences & noisy durations."""
    n_j, n_m = inst.n_jobs, inst.n_machines
    n_ops = n_j * n_m
    flat_p = realized_durs.astype(np.int64).ravel()

    pred = [[] for _ in range(n_ops)]
    succ = [[] for _ in range(n_ops)]
    for j in range(n_j):
        for k in range(n_m - 1):
            u, v = j * n_m + k, j * n_m + k + 1
            succ[u].append(v)
            pred[v].append(u)
    for seq in mach_seqs:
        for i in range(len(seq) - 1):
            u, v = seq[i], seq[i + 1]
            succ[u].append(v)
            pred[v].append(u)

    in_deg = [len(pred[u]) for u in range(n_ops)]
    queue = [u for u in range(n_ops) if in_deg[u] == 0]
    es = np.zeros(n_ops, dtype=np.int64)
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        if pred[u]:
            es[u] = max(es[p] + flat_p[p] for p in pred[u])
        for v in succ[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)
    return int((es + flat_p).max())


def stress_test_processing_noise(
    insts: List[JSSPInstance],
    model: HeterogeneousDisjunctiveGNN,
    device: torch.device,
) -> pd.DataFrame:
    """Stress Test 1: Evaluate planned schedule robustness under +/- 5%, 10%, 20% duration noise."""
    print("\n--- Stress Test 1: Stochastic Processing-Time Noise ---")
    rng = np.random.default_rng(SEED + 101)
    sigmas = [0.0, 0.05, 0.10, 0.20]
    n_mc = 25
    rows = []

    for inst in insts:
        plans = {
            "MWKR": run_dispatching_rule(inst, "MWKR"),
            "CP-SAT (2s)": solve_cpsat_standalone(inst, time_limit_sec=2.0, num_workers=8, seed=SEED),
            "NS-GNN-CP (2s)": solve_neuro_symbolic_lns(inst, model, device, time_limit_sec=2.0, num_workers=8, seed=SEED),
        }
        seqs = {k: _extract_machine_sequences(inst, v.starts) for k, v in plans.items()}

        for sigma in sigmas:
            mc_durs = []
            for _ in range(n_mc if sigma > 0 else 1):
                if sigma == 0:
                    mc_durs.append(inst.durations.copy())
                else:
                    mult = np.clip(rng.normal(1.0, sigma, size=inst.durations.shape), 0.5, 1.8)
                    mc_durs.append(np.maximum(1, np.round(inst.durations * mult).astype(np.int32)))

            for mname, seq in seqs.items():
                realized = [simulate_realized_makespan(inst, seq, d) for d in mc_durs]
                rows.append(
                    {
                        "instance": inst.name,
                        "size_label": f"{inst.n_jobs}x{inst.n_machines}",
                        "method": mname,
                        "noise_sigma_pct": int(round(sigma * 100)),
                        "planned_cmax": int(plans[mname].makespan),
                        "realized_mean_cmax": float(np.mean(realized)),
                        "realized_p95_cmax": float(np.percentile(realized, 95)),
                        "realized_std_cmax": float(np.std(realized)),
                    }
                )
    df = pd.DataFrame(rows)
    print(df.groupby(["noise_sigma_pct", "method"])[["realized_mean_cmax", "realized_p95_cmax"]].mean())
    return df


def stress_test_machine_derating(
    insts: List[JSSPInstance],
    model: HeterogeneousDisjunctiveGNN,
    device: torch.device,
) -> pd.DataFrame:
    """Stress Test 2: Bottleneck machine suffers +25% / +40% slowdown -> 1.0s real-time rescheduling SLA."""
    print("\n--- Stress Test 2: Bottleneck Machine Derating & 1.0s Real-Time Rescheduling ---")
    rows = []
    for inst in insts:
        # Identify highest-load bottleneck machine
        mach_loads = np.zeros(inst.n_machines, dtype=np.int64)
        np.add.at(mach_loads, inst.machines.ravel(), inst.durations.ravel())
        bn_m = int(np.argmax(mach_loads))

        for derate in (0.25, 0.40):
            new_durs = inst.durations.copy()
            mask = inst.machines == bn_m
            new_durs[mask] = np.round(new_durs[mask] * (1.0 + derate)).astype(np.int32)
            stressed = JSSPInstance(
                name=f"{inst.name}_derate{int(derate*100)}",
                family=inst.family,
                n_jobs=inst.n_jobs,
                n_machines=inst.n_machines,
                machines=inst.machines.copy(),
                durations=new_durs,
                regime=inst.regime,
            )
            r_mwkr = run_dispatching_rule(stressed, "MWKR")
            r_cp = solve_cpsat_standalone(stressed, time_limit_sec=1.0, num_workers=8, seed=SEED)
            r_ns = solve_neuro_symbolic_lns(stressed, model, device, time_limit_sec=1.0, num_workers=8, seed=SEED)
            for res in (r_mwkr, r_cp, r_ns):
                rows.append(
                    {
                        "base_instance": inst.name,
                        "size_label": f"{inst.n_jobs}x{inst.n_machines}",
                        "derating_pct": int(round(derate * 100)),
                        "method": res.method,
                        "makespan": int(res.makespan),
                        "util_pct": machine_utilization_pct(stressed, res.makespan),
                        "cost_usd": schedule_operating_cost_usd(stressed, res.makespan)["total_cost_usd"],
                        "feasible": bool(res.feasible),
                    }
                )
    df = pd.DataFrame(rows)
    print(df.groupby(["derating_pct", "method"])[["makespan", "util_pct", "cost_usd"]].mean())
    return df


def stress_test_rush_orders(
    insts: List[JSSPInstance],
    model: HeterogeneousDisjunctiveGNN,
    device: torch.device,
) -> pd.DataFrame:
    """Stress Test 3: +20% urgent rush jobs added dynamically -> 2.0s rescheduling SLA."""
    print("\n--- Stress Test 3: High-Mix Demand Surge (+20% Rush Orders) ---")
    rng = np.random.default_rng(SEED + 202)
    rows = []
    for inst in insts:
        n_rush = max(2, int(round(0.20 * inst.n_jobs)))
        rush_m = np.zeros((n_rush, inst.n_machines), dtype=np.int32)
        p_lo, p_hi = int(inst.durations.min()), int(inst.durations.max())
        rush_d = rng.integers(p_lo, p_hi + 1, size=(n_rush, inst.n_machines), dtype=np.int32)
        for j in range(n_rush):
            rush_m[j] = rng.permutation(inst.n_machines)

        surged = JSSPInstance(
            name=f"{inst.name}_surge20",
            family=inst.family,
            n_jobs=inst.n_jobs + n_rush,
            n_machines=inst.n_machines,
            machines=np.vstack([inst.machines, rush_m]),
            durations=np.vstack([inst.durations, rush_d]),
            regime=inst.regime,
        )
        r_mwkr = run_dispatching_rule(surged, "MWKR")
        r_cp = solve_cpsat_standalone(surged, time_limit_sec=2.0, num_workers=8, seed=SEED)
        r_ns = solve_neuro_symbolic_lns(surged, model, device, time_limit_sec=2.0, num_workers=8, seed=SEED)
        for res in (r_mwkr, r_cp, r_ns):
            rows.append(
                {
                    "base_instance": inst.name,
                    "surged_size": f"{surged.n_jobs}x{surged.n_machines}",
                    "method": res.method,
                    "makespan": int(res.makespan),
                    "util_pct": machine_utilization_pct(surged, res.makespan),
                    "cost_usd": schedule_operating_cost_usd(surged, res.makespan)["total_cost_usd"],
                    "feasible": bool(res.feasible),
                }
            )
    df = pd.DataFrame(rows)
    print(df.groupby("method")[["makespan", "util_pct", "cost_usd"]].mean())
    return df


def economic_roi_sensitivity() -> pd.DataFrame:
    """Stress Test 4: Economic cost-ratio & ROI payback sensitivity matrix using actual test benchmark results."""
    print("\n--- Stress Test 4: Economic Cost-Ratio & Annualized ROI Sensitivity ---")
    bench = pd.read_csv(RESULTS_DIR / "test_benchmark_detailed.csv")
    all_bench = {x.name: x for x in load_benchmark_instances(families=("ta", "dmu"))}

    # Focus on medium/large industrial test instances (>= 300 ops) at 2.0s budget
    sub = bench[(bench["n_ops"] >= 300) & (bench["time_budget"].isin([0.0, 2.0]))]
    inst_names = sorted(sub["instance"].unique())

    overhead_grid = [450.0, 850.0, 1250.0, 1650.0]
    idle_grid = [25.0, 45.0, 75.0, 110.0]
    capex_usd = 25000.0
    annual_opex_usd = 6000.0

    rows = []
    for ov in overhead_grid:
        for idl in idle_grid:
            sav_vs_mwkr = []
            sav_vs_cp = []
            for iname in inst_names:
                inst = all_bench[iname]
                c_ns = int(sub[(sub["instance"] == iname) & (sub["method"] == "NS-GNN-CP")]["makespan"].iloc[0])
                c_cp = int(sub[(sub["instance"] == iname) & (sub["method"] == "CP-SAT")]["makespan"].iloc[0])
                c_mw = int(sub[(sub["instance"] == iname) & (sub["method"] == "MWKR")]["makespan"].iloc[0])

                cost_ns = schedule_operating_cost_usd(inst, c_ns, hourly_overhead=ov, idle_penalty=idl)["total_cost_usd"]
                cost_cp = schedule_operating_cost_usd(inst, c_cp, hourly_overhead=ov, idle_penalty=idl)["total_cost_usd"]
                cost_mw = schedule_operating_cost_usd(inst, c_mw, hourly_overhead=ov, idle_penalty=idl)["total_cost_usd"]
                sav_vs_mwkr.append(cost_mw - cost_ns)
                sav_vs_cp.append(cost_cp - cost_ns)

            ann_sav_mwkr = float(np.mean(sav_vs_mwkr)) * SCHEDULES_PER_YEAR
            ann_sav_cp = float(np.mean(sav_vs_cp)) * SCHEDULES_PER_YEAR
            net_vs_mwkr = ann_sav_mwkr - annual_opex_usd
            net_vs_cp = ann_sav_cp - annual_opex_usd
            payback_vs_mwkr_mo = (capex_usd / net_vs_mwkr * 12.0) if net_vs_mwkr > 0 else float("inf")
            payback_vs_cp_mo = (capex_usd / net_vs_cp * 12.0) if net_vs_cp > 0 else float("inf")

            rows.append(
                {
                    "overhead_usd_hr": ov,
                    "idle_penalty_usd_hr": idl,
                    "daily_sav_vs_mwkr_usd": float(np.mean(sav_vs_mwkr)),
                    "daily_sav_vs_cpsat_usd": float(np.mean(sav_vs_cp)),
                    "annual_sav_vs_mwkr_usd": ann_sav_mwkr,
                    "annual_sav_vs_cpsat_usd": ann_sav_cp,
                    "payback_vs_mwkr_months": payback_vs_mwkr_mo,
                    "payback_vs_cpsat_months": payback_vs_cp_mo,
                }
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    return df


def main() -> None:
    print("=" * 72)
    print("INDUSTRIAL SENSITIVITY & STRESS-TEST SUITE")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(MODEL_DIR / "hda_gnn_best.pt", device)

    all_bench = load_benchmark_instances(families=("ta", "dmu"))
    # Select 8 representative medium-to-large held-out test instances spanning TA & DMU
    target_names = {"ta30", "ta50", "ta70", "ta80", "dmu20", "dmu40", "dmu60", "dmu80"}
    stress_insts = [x for x in all_bench if x.name in target_names]
    print(f"Selected {len(stress_insts)} representative test instances: {[x.name for x in stress_insts]}")

    df_noise = stress_test_processing_noise(stress_insts, model, device)
    df_noise.to_csv(RESULTS_DIR / "stress_processing_noise.csv", index=False)

    df_derate = stress_test_machine_derating(stress_insts, model, device)
    df_derate.to_csv(RESULTS_DIR / "stress_machine_derating.csv", index=False)

    df_rush = stress_test_rush_orders(stress_insts, model, device)
    df_rush.to_csv(RESULTS_DIR / "stress_rush_orders.csv", index=False)

    df_roi = economic_roi_sensitivity()
    df_roi.to_csv(RESULTS_DIR / "stress_economic_roi.csv", index=False)

    print(f"\nAll stress-test results saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
