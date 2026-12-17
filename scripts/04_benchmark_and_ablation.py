"""Step 4: Comprehensive Test-Set Benchmarking, Ablation Study, Cross-Distribution Transfer,
ML Metrics Evaluation, and Anytime Solver Speedup Analysis.

Evaluates strictly on the 32 untouched TEST split instances (16 Taillard + 16 Demirkol).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from ortools.sat.python import cp_model
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import BENCHMARK_TIME_BUDGETS, DATA_CACHE_DIR, MODEL_DIR, RESULTS_DIR, SEED
from src.cp_solver import (
    solve_cpsat_standalone,
    solve_gnn_active,
    solve_neuro_symbolic_hint,
    solve_neuro_symbolic_lns,
    solve_symbolic_cb_ablation,
)
from src.data_loader import JSSPInstance, load_benchmark_instances
from src.gnn_model import HeterogeneousDisjunctiveGNN, graph_to_tensors, predict_graph
from src.graph_features import build_disjunctive_graph
from src.heuristics import (
    ScheduleResult,
    run_all_classical_rules,
    run_dispatching_rule,
    verify_schedule,
)
from src.metrics import evaluate_schedule_kpis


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


def solve_random_lns_ablation(
    inst: JSSPInstance,
    time_limit_sec: float = 2.0,
    num_workers: int = 8,
    seed: int = 42,
    destroy_ratio: float = 0.45,
    subproblem_budget_sec: float = 0.45,
) -> ScheduleResult:
    """Ablation Control: Same LNS + CP-SAT mechanics WITHOUT GNN (MWKR warm-start + uniform random destroy)."""
    t0 = time.perf_counter()
    deadline = t0 + float(time_limit_sec)
    n_j, n_m = inst.n_jobs, inst.n_machines
    n_ops = n_j * n_m

    mwkr = run_dispatching_rule(inst, "MWKR")
    best_starts = mwkr.starts
    best_cmax = mwkr.makespan

    if n_ops <= 250 or (deadline - time.perf_counter()) < 0.35:
        rem = max(0.05, deadline - time.perf_counter())
        res = solve_cpsat_standalone(
            inst, time_limit_sec=rem, num_workers=num_workers, seed=seed,
            hint_starts=best_starts, horizon_override=best_cmax, method_name="MWKR-RandLNS"
        )
        res.runtime_sec = time.perf_counter() - t0
        if res.makespan > best_cmax:
            res.makespan, res.starts = best_cmax, best_starts
        return res

    rng = np.random.default_rng(seed)
    lb = int(inst.theoretical_lb)
    it = 0
    while True:
        rem_total = deadline - time.perf_counter()
        if rem_total < 0.12 or best_cmax <= lb:
            break
        it += 1
        mach_seqs = _extract_machine_sequences(inst, best_starts)
        n_free_m = max(2, min(n_m - 1, int(round(destroy_ratio * n_m))))
        free_machines = set(rng.choice(n_m, size=n_free_m, replace=False).tolist())
        fixed_arcs = []
        for m in range(n_m):
            if m in free_machines:
                continue
            seq = mach_seqs[m]
            for i in range(len(seq) - 1):
                fixed_arcs.append((seq[i], seq[i + 1]))

        step_budget = max(0.08, min(rem_total - 0.03, subproblem_budget_sec))
        sub_model, sub_starts, _ = _build_base_cpsat_model(
            inst=inst, horizon=best_cmax, lower_bound=lb,
            fixed_machine_arcs=fixed_arcs, hint_starts=best_starts,
        )
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = step_budget
        solver.parameters.num_search_workers = int(num_workers)
        solver.parameters.random_seed = int(seed + it)
        sc = solver.Solve(sub_model)
        if sc in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            cand = np.zeros((n_j, n_m), dtype=np.int64)
            for j in range(n_j):
                for k in range(n_m):
                    cand[j, k] = int(solver.Value(sub_starts[(j, k)]))
            ok, cand_cmax, _ = verify_schedule(inst, cand)
            if ok and cand_cmax < best_cmax:
                best_cmax = cand_cmax
                best_starts = cand

    elapsed = time.perf_counter() - t0
    ok, final_cmax, msg = verify_schedule(inst, best_starts)
    return ScheduleResult(
        instance_name=inst.name,
        method="MWKR-RandLNS",
        makespan=final_cmax,
        starts=best_starts,
        runtime_sec=elapsed,
        feasible=ok,
        status="FEASIBLE" if ok else msg,
    )


def evaluate_ml_metrics_on_test(
    model: HeterogeneousDisjunctiveGNN,
    device: torch.device,
    label: str = "HDA-GNN (Full)",
    family_filter: str | None = None,
) -> Dict:
    """Compute held-out ML prediction metrics against isolated test reference schedules."""
    raw = np.load(DATA_CACHE_DIR / "eval_only_test_targets.npz", allow_pickle=True)["records"]
    maes, rmses, pair_accs, infer_ms = [], [], [], []
    y_trues, y_probs = [], []

    for r in raw:
        if family_filter is not None and str(r["family"]) != family_filter:
            continue
        inst = JSSPInstance(
            name=str(r["name"]),
            family=str(r["family"]),
            n_jobs=int(r["n_jobs"]),
            n_machines=int(r["n_machines"]),
            machines=np.asarray(r["machines"], dtype=np.int32),
            durations=np.asarray(r["durations"], dtype=np.int32),
            upper_bound=int(r["bks_ub"]),
        )
        g = build_disjunctive_graph(inst)
        t0 = time.perf_counter()
        p_s, p_c = predict_graph(model, g, device)
        infer_ms.append((time.perf_counter() - t0) * 1000.0)

        t_s = np.asarray(r["norm_starts"], dtype=np.float32)
        t_c = np.asarray(r["is_critical"], dtype=np.float32)

        diff = p_s - t_s
        maes.append(float(np.abs(diff).mean()))
        rmses.append(float(np.sqrt((diff**2).mean())))

        # Pairwise ordering accuracy per machine
        tensors = graph_to_tensors(g, torch.device("cpu"))
        mo = tensors["mach_order"].numpy()
        pm = p_s[mo]
        tm = t_s[mo]
        valid = (tm[:, :, None] - tm[:, None, :]) < -1e-4
        if valid.any():
            acc = ((pm[:, :, None] - pm[:, None, :])[valid] < 0).mean()
            pair_accs.append(float(acc))

        y_trues.append(t_c)
        y_probs.append(p_c)

    yt = np.concatenate(y_trues).astype(np.int32)
    yp = np.concatenate(y_probs)
    return {
        "model": label,
        "subset": family_filter or "all_test",
        "start_mae": float(np.mean(maes)),
        "start_rmse": float(np.mean(rmses)),
        "pair_acc_pct": 100.0 * float(np.mean(pair_accs)),
        "crit_f1": float(f1_score(yt, (yp >= 0.5).astype(np.int32), zero_division=0)),
        "crit_auroc": float(roc_auc_score(yt, yp)),
        "avg_infer_ms": float(np.mean(infer_ms)),
    }


def run_anytime_convergence(
    instances: List[JSSPInstance],
    model: HeterogeneousDisjunctiveGNN,
    device: torch.device,
) -> pd.DataFrame:
    """Measure anytime makespan convergence across budgets [0.5, 1, 2, 4, 8, 12]s for solver speedup."""
    budgets = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    rows = []
    for inst in instances:
        print(f"  [Anytime] {inst.name} ({inst.n_jobs}x{inst.n_machines}, BKS={inst.best_known_ub})")
        for tb in budgets:
            r_cp = solve_cpsat_standalone(inst, time_limit_sec=tb, num_workers=8, seed=SEED)
            r_ns = solve_neuro_symbolic_lns(inst, model, device, time_limit_sec=tb, num_workers=8, seed=SEED)
            for res in (r_cp, r_ns):
                kpi = evaluate_schedule_kpis(inst, res.makespan, res.runtime_sec, res.feasible)
                kpi["method"] = res.method
                kpi["time_budget"] = tb
                rows.append(kpi)
    return pd.DataFrame(rows)


def main() -> None:
    print("=" * 72)
    print("TEST-SET BENCHMARKING, ABLATION & CROSS-DISTRIBUTION GENERALIZATION")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_full = load_trained_model(MODEL_DIR / "hda_gnn_best.pt", device)
    model_ta = load_trained_model(MODEL_DIR / "hda_gnn_ta_only.pt", device)

    all_bench = load_benchmark_instances(families=("ta", "dmu"))
    test_insts = [x for x in all_bench if x.split == "test"]
    print(f"Evaluating on {len(test_insts)} strictly held-out TEST instances (16 TA + 16 DMU)")

    # 1. Held-out ML metrics
    ml_rows = [
        evaluate_ml_metrics_on_test(model_full, device, "HDA-GNN (Full)", None),
        evaluate_ml_metrics_on_test(model_full, device, "HDA-GNN (Full)", "ta"),
        evaluate_ml_metrics_on_test(model_full, device, "HDA-GNN (Full)", "dmu"),
        evaluate_ml_metrics_on_test(model_ta, device, "HDA-GNN (TA-only Transfer)", "ta"),
        evaluate_ml_metrics_on_test(model_ta, device, "HDA-GNN (TA-only Transfer)", "dmu"),
    ]
    ml_df = pd.DataFrame(ml_rows)
    ml_df.to_csv(RESULTS_DIR / "test_ml_metrics.csv", index=False)
    print("\n--- Held-Out Test ML Prediction Metrics ---")
    print(ml_df.to_string(index=False))

    # 2. Main head-to-head benchmark across heuristics, standalone CP-SAT, and Neuro-Symbolic methods
    bench_rows = []
    for idx, inst in enumerate(test_insts, 1):
        print(f"\n[{idx:02d}/{len(test_insts)}] {inst.name} ({inst.n_jobs}x{inst.n_machines}, {inst.regime}, BKS={inst.best_known_ub})")

        # Classical dispatching rules (time budget = 0 / instantaneous)
        rule_results = run_all_classical_rules(inst, rules=("FIFO", "SPT", "LPT", "MOR", "MWKR"))
        for rname, res in rule_results.items():
            kpi = evaluate_schedule_kpis(inst, res.makespan, res.runtime_sec, res.feasible)
            kpi["method"] = rname
            kpi["time_budget"] = 0.0
            kpi["status"] = res.status
            bench_rows.append(kpi)

        # Pure GNN active decoders (instantaneous, no CP-SAT)
        for ms in (False, True):
            res = solve_gnn_active(inst, model_full, device, multi_start=ms, seed=SEED)
            kpi = evaluate_schedule_kpis(inst, res.makespan, res.runtime_sec, res.feasible)
            kpi["method"] = res.method
            kpi["time_budget"] = 0.0
            kpi["status"] = res.status
            bench_rows.append(kpi)

        # Cross-distribution TA-only GNN active decoder on DMU instances
        if inst.family == "dmu":
            res_x = solve_gnn_active(inst, model_ta, device, multi_start=True, seed=SEED)
            kpi_x = evaluate_schedule_kpis(inst, res_x.makespan, res_x.runtime_sec, res_x.feasible)
            kpi_x["method"] = "GNN-MultiActive (TA->DMU)"
            kpi_x["time_budget"] = 0.0
            kpi_x["status"] = res_x.status
            bench_rows.append(kpi_x)

        # Timed symbolic & neuro-symbolic solvers across budgets [1.0, 2.0, 5.0]s
        for tb in BENCHMARK_TIME_BUDGETS:
            r_cp = solve_cpsat_standalone(inst, time_limit_sec=tb, num_workers=8, seed=SEED)
            r_ns = solve_neuro_symbolic_lns(inst, model_full, device, time_limit_sec=tb, num_workers=8, seed=SEED)

            for res in (r_cp, r_ns):
                kpi = evaluate_schedule_kpis(inst, res.makespan, res.runtime_sec, res.feasible)
                kpi["method"] = res.method
                kpi["time_budget"] = tb
                kpi["status"] = res.status
                bench_rows.append(kpi)

            # Ablations at the primary operational time budget (T = 2.0s)
            if abs(tb - 2.0) < 1e-6:
                r_hint = solve_neuro_symbolic_hint(inst, model_full, device, time_limit_sec=tb, num_workers=8, seed=SEED)
                r_sym = solve_symbolic_cb_ablation(inst, time_limit_sec=tb, num_workers=8, seed=SEED)
                for res in (r_hint, r_sym):
                    kpi = evaluate_schedule_kpis(inst, res.makespan, res.runtime_sec, res.feasible)
                    kpi["method"] = res.method
                    kpi["time_budget"] = tb
                    kpi["status"] = res.status
                    bench_rows.append(kpi)

                # Cross-distribution Neuro-Symbolic (TA-only GNN -> DMU test)
                if inst.family == "dmu":
                    r_xns = solve_neuro_symbolic_lns(inst, model_ta, device, time_limit_sec=tb, num_workers=8, seed=SEED)
                    kpi_xns = evaluate_schedule_kpis(inst, r_xns.makespan, r_xns.runtime_sec, r_xns.feasible)
                    kpi_xns["method"] = "NS-GNN-CP (TA->DMU)"
                    kpi_xns["time_budget"] = tb
                    kpi_xns["status"] = r_xns.status
                    bench_rows.append(kpi_xns)

        # Quick progress log at 2.0s budget
        sub2 = [r for r in bench_rows if r["instance"] == inst.name and r["time_budget"] in (0.0, 2.0)]
        by_m = {r["method"]: r["makespan"] for r in sub2}
        print(
            f"    MWKR={by_m['MWKR']} | GNN-Multi={by_m['GNN-MultiActive']} | "
            f"CP-SAT(2s)={by_m['CP-SAT']} | NS-Hint(2s)={by_m['NS-GNN-Hint']} | "
            f"SymCB-CP(2s)={by_m['SymCB-CP (No GNN)']} | NS-GNN-CP(2s)={by_m['NS-GNN-CP']}"
        )

    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(RESULTS_DIR / "test_benchmark_detailed.csv", index=False)

    # Aggregate summary table
    agg = (
        bench_df.groupby(["method", "time_budget"])
        .agg(
            n_instances=("instance", "count"),
            feasible_pct=("feasible", lambda s: 100.0 * s.mean()),
            avg_makespan=("makespan", "mean"),
            avg_gap_bks_pct=("gap_to_bks_pct", "mean"),
            med_gap_bks_pct=("gap_to_bks_pct", "median"),
            avg_util_pct=("machine_util_pct", "mean"),
            avg_runtime_sec=("runtime_sec", "mean"),
            avg_cost_usd=("total_cost_usd", "mean"),
        )
        .reset_index()
        .sort_values(["time_budget", "avg_gap_bks_pct"])
    )
    agg.to_csv(RESULTS_DIR / "test_benchmark_summary.csv", index=False)
    print("\n--- Overall Held-Out Test Benchmark Summary ---")
    print(agg.to_string(index=False))

    # 3. Anytime convergence on 4 challenging large-scale test instances
    large_names = {"ta50", "ta70", "ta80", "dmu80"}
    large_insts = [x for x in test_insts if x.name in large_names]
    print("\n--- Running Anytime Convergence & Speedup Analysis ---")
    anytime_df = run_anytime_convergence(large_insts, model_full, device)
    anytime_df.to_csv(RESULTS_DIR / "anytime_convergence.csv", index=False)
    print("Saved all benchmark, ablation, and anytime convergence logs.")


if __name__ == "__main__":
    main()
