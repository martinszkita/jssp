"""Step 2: Generate Expert CP-SAT Supervision Schedules (Zero-Leakage).

Generates exact/near-optimal reference schedules using OR-Tools CP-SAT for:
  - 160 synthetic training instances (small/medium sizes: 10x10..20x15, solved fast)
  - 96 benchmark TRAIN split instances (ta + dmu)
  - 32 benchmark VAL split instances (ta + dmu)
  - Separately caches 32 benchmark TEST split reference schedules strictly for
    post-hoc ML metric evaluation (MAE, Pairwise Ordering Acc, Critical-Path F1);
    the test cache is NEVER loaded during training or hyperparameter tuning!
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_CACHE_DIR, SEED
from src.data_loader import JSSPInstance, generate_synthetic_instances, load_benchmark_instances
from src.graph_features import compute_critical_path_labels
from src.cp_solver import solve_cpsat_standalone


def _solve_one_worker(args: Tuple[JSSPInstance, float, int]) -> Dict:
    inst, time_limit, workers = args
    res = solve_cpsat_standalone(inst, time_limit_sec=time_limit, num_workers=workers, seed=SEED)
    norm_starts, is_crit, slack_norm = compute_critical_path_labels(inst, res.starts)
    return {
        "name": inst.name,
        "family": inst.family,
        "split": inst.split,
        "regime": inst.regime,
        "n_jobs": inst.n_jobs,
        "n_machines": inst.n_machines,
        "machines": inst.machines,
        "durations": inst.durations,
        "starts": res.starts,
        "makespan": int(res.makespan),
        "bks_ub": int(inst.best_known_ub),
        "status": res.status,
        "runtime_sec": float(res.runtime_sec),
        "norm_starts": norm_starts,
        "is_critical": is_crit,
        "slack_norm": slack_norm,
    }


def _generate_pack(
    instances: List[JSSPInstance],
    out_path: Path,
    base_time_limit: float,
    max_procs: int = 4,
    workers_per_proc: int = 4,
) -> None:
    if out_path.exists():
        print(f"[CACHE HIT] {out_path.name} already exists — skipping regeneration.")
        return

    t0 = time.perf_counter()
    tasks = []
    for inst in instances:
        # Scale solver budget sensibly by instance size for high-quality expert labels
        if inst.n_ops <= 250:
            tl = base_time_limit * 0.6
        elif inst.n_ops <= 600:
            tl = base_time_limit * 1.2
        else:
            tl = base_time_limit * 2.0
        tasks.append((inst, tl, workers_per_proc))

    records: List[Dict] = []
    with ProcessPoolExecutor(max_workers=max_procs) as ex:
        futs = [ex.submit(_solve_one_worker, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            records.append(rec)
            if i % 16 == 0 or i == len(tasks):
                print(
                    f"  [{out_path.stem}] {i}/{len(tasks)} done "
                    f"(latest={rec['name']} Cmax={rec['makespan']} status={rec['status']})"
                )

    records.sort(key=lambda r: r["name"])
    # Save as structured npz (object arrays avoided by indexing flat dicts -> pickle-free except metadata)
    np.savez_compressed(
        out_path,
        records=np.array(records, dtype=object),
    )
    crit_frac = float(np.mean([r["is_critical"].mean() for r in records]))
    elapsed = time.perf_counter() - t0
    print(
        f"Saved {len(records)} expert schedules to {out_path.name} in {elapsed:.1f}s "
        f"(avg critical-path op ratio = {100*crit_frac:.1f}%)"
    )


def main() -> None:
    print("=" * 72)
    print("GENERATING EXPERT CP-SAT SUPERVISION LABELS (ZERO-LEAKAGE)")
    print("=" * 72)

    bench = load_benchmark_instances(families=("ta", "dmu"))
    syn = generate_synthetic_instances(n_instances=144, seed=SEED)

    train_bench = [x for x in bench if x.split == "train"]
    val_bench = [x for x in bench if x.split == "val"]
    test_bench = [x for x in bench if x.split == "test"]

    print(f"Synthetic train augmentation: {len(syn)} instances")
    _generate_pack(syn, DATA_CACHE_DIR / "supervision_synthetic.npz", base_time_limit=1.2, max_procs=4, workers_per_proc=4)

    print(f"\nBenchmark TRAIN split: {len(train_bench)} instances")
    _generate_pack(train_bench, DATA_CACHE_DIR / "supervision_train.npz", base_time_limit=2.5, max_procs=4, workers_per_proc=4)

    print(f"\nBenchmark VAL split: {len(val_bench)} instances")
    _generate_pack(val_bench, DATA_CACHE_DIR / "supervision_val.npz", base_time_limit=2.5, max_procs=4, workers_per_proc=4)

    print(f"\nBenchmark TEST split (ISOLATED post-hoc ML evaluation only!): {len(test_bench)} instances")
    _generate_pack(test_bench, DATA_CACHE_DIR / "eval_only_test_targets.npz", base_time_limit=3.0, max_procs=4, workers_per_proc=4)

    print("\nAll supervision caches generated successfully!")


if __name__ == "__main__":
    main()
