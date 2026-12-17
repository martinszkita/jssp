"""Dataset ingestion, validation, stratified splitting, and synthetic JSSP generation.

Exclusively loads Taillard (ta/, 80 instances) and Demirkol (dmu/, 80 instances)
benchmarks together with ground-truth optima/bounds from classical.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from config import (
    CLASSICAL_JSON,
    DATASET_ROOT,
    SEED,
    TEST_BLOCK_INDICES,
    TRAIN_BLOCK_INDICES,
    VAL_BLOCK_INDICES,
)


@dataclass
class JSSPInstance:
    """Standard Job Shop Scheduling Problem instance."""
    name: str
    family: str              # 'ta', 'dmu', or 'syn'
    n_jobs: int
    n_machines: int
    machines: np.ndarray     # shape (n_jobs, n_machines), int32, 0-indexed machine IDs
    durations: np.ndarray    # shape (n_jobs, n_machines), int32, positive processing times
    optimum: Optional[int] = None
    lower_bound: Optional[int] = None
    upper_bound: Optional[int] = None
    split: str = "unassigned"  # 'train', 'val', 'test', or 'synthetic'
    regime: str = "standard"   # e.g., 'ta_random', 'dmu_random', 'dmu_clustered'

    @property
    def n_ops(self) -> int:
        return self.n_jobs * self.n_machines

    @property
    def best_known_ub(self) -> int:
        if self.optimum is not None:
            return int(self.optimum)
        if self.upper_bound is not None:
            return int(self.upper_bound)
        return int(self.durations.sum())

    @property
    def theoretical_lb(self) -> int:
        """Simple valid lower bound: max(max job total duration, max machine total load)."""
        max_job = int(self.durations.sum(axis=1).max())
        mach_loads = np.zeros(self.n_machines, dtype=np.int64)
        np.add.at(mach_loads, self.machines.ravel(), self.durations.ravel())
        max_mach = int(mach_loads.max())
        simple_lb = max(max_job, max_mach)
        if self.lower_bound is not None:
            return max(simple_lb, int(self.lower_bound))
        if self.optimum is not None:
            return int(self.optimum)
        return simple_lb

    def summary_dict(self) -> Dict:
        mach_loads = np.zeros(self.n_machines, dtype=np.int64)
        np.add.at(mach_loads, self.machines.ravel(), self.durations.ravel())
        job_loads = self.durations.sum(axis=1)
        # Measure routing flow-likeness (correlation between op index and machine ID)
        op_positions = np.broadcast_to(np.arange(self.n_machines), (self.n_jobs, self.n_machines)).ravel()
        corr = float(np.corrcoef(op_positions, self.machines.ravel())[0, 1]) if self.n_machines > 1 else 0.0
        # Measure early-stage machine concentration (DMU 41-80 splits machines into two halves)
        half = self.n_machines // 2
        first_half_in_first_stage = float((self.machines[:, :half] < half).mean()) if half > 0 else 0.5
        return {
            "name": self.name,
            "family": self.family,
            "regime": self.regime,
            "split": self.split,
            "n_jobs": self.n_jobs,
            "n_machines": self.n_machines,
            "n_ops": self.n_ops,
            "size_label": f"{self.n_jobs}x{self.n_machines}",
            "p_min": int(self.durations.min()),
            "p_max": int(self.durations.max()),
            "p_mean": float(self.durations.mean()),
            "p_std": float(self.durations.std()),
            "total_work": int(self.durations.sum()),
            "max_job_load": int(job_loads.max()),
            "max_mach_load": int(mach_loads.max()),
            "mach_load_cv": float(mach_loads.std() / (mach_loads.mean() + 1e-9)),
            "job_load_cv": float(job_loads.std() / (job_loads.mean() + 1e-9)),
            "bottleneck_ratio": float(mach_loads.max() / (job_loads.max() + 1e-9)),
            "stage_clustering": first_half_in_first_stage,
            "routing_corr": corr,
            "optimum": self.optimum,
            "lower_bound": self.lower_bound if self.lower_bound is not None else self.optimum,
            "upper_bound": self.best_known_ub,
            "is_proven_optimal": self.optimum is not None,
        }


def parse_jssp_file(filepath: Path) -> Tuple[int, int, np.ndarray, np.ndarray]:
    """Parse standard OR-Library / Taillard / DMU JSSP text file."""
    lines = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lines.append(stripped)

    header = lines[0].split()
    n_jobs, n_machines = int(header[0]), int(header[1])
    machines = np.zeros((n_jobs, n_machines), dtype=np.int32)
    durations = np.zeros((n_jobs, n_machines), dtype=np.int32)

    if len(lines) - 1 < n_jobs:
        raise ValueError(f"{filepath}: expected {n_jobs} job lines, found {len(lines) - 1}")

    for j in range(n_jobs):
        tokens = [int(x) for x in lines[j + 1].split()]
        if len(tokens) != 2 * n_machines:
            raise ValueError(
                f"{filepath} job {j}: expected {2 * n_machines} integers, got {len(tokens)}"
            )
        for k in range(n_machines):
            machines[j, k] = tokens[2 * k]
            durations[j, k] = tokens[2 * k + 1]

    # Validation checks: every job visits every machine exactly once, all durations > 0
    for j in range(n_jobs):
        if len(set(machines[j].tolist())) != n_machines:
            raise ValueError(f"{filepath} job {j}: duplicate machine assignment detected")
        if machines[j].min() != 0 or machines[j].max() != n_machines - 1:
            raise ValueError(f"{filepath} job {j}: machine IDs not 0..{n_machines - 1}")
    if (durations <= 0).any():
        raise ValueError(f"{filepath}: non-positive processing time found")

    return n_jobs, n_machines, machines, durations


def load_benchmark_instances(
    families: Tuple[str, ...] = ("ta", "dmu"),
    dataset_root: Path = DATASET_ROOT,
    classical_json: Path = CLASSICAL_JSON,
) -> List[JSSPInstance]:
    """Load Taillard and Demirkol benchmark instances with deterministic stratified splits."""
    with open(classical_json, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Filter to selected families only
    selected_meta = [m for m in metadata if m["path"].split("/")[0] in families]

    # Group by (family, size_group_block) — note in DMU, each size has TWO 5-instance regimes
    # (dmu01-40 random routing vs dmu41-80 two-stage clustered routing!).
    # Wait: let's inspect exact block structure by preserving numerical order within (family, regime, size).
    raw_instances: List[JSSPInstance] = []
    for entry in selected_meta:
        family = entry["path"].split("/")[0]
        filepath = dataset_root / entry["path"]
        n_jobs, n_machines, machines, durations = parse_jssp_file(filepath)
        assert n_jobs == entry["jobs"] and n_machines == entry["machines"], (
            f"Dimension mismatch in {entry['name']}"
        )

        idx_num = int("".join(ch for ch in entry["name"] if ch.isdigit()))
        if family == "ta":
            regime = "ta_random"
        elif family == "dmu":
            # Demirkol et al. (1998): dmu01-40 have random machine order (all machines),
            # while dmu41-80 have two-stage (clustered) machine order!
            regime = "dmu_random" if idx_num <= 40 else "dmu_clustered"
        else:
            regime = family

        opt = entry.get("optimum")
        bounds = entry.get("bounds") or {}
        lb = bounds.get("lower", opt)
        ub = bounds.get("upper", opt)

        raw_instances.append(
            JSSPInstance(
                name=entry["name"],
                family=family,
                n_jobs=n_jobs,
                n_machines=n_machines,
                machines=machines,
                durations=durations,
                optimum=opt,
                lower_bound=lb,
                upper_bound=ub,
                regime=regime,
            )
        )

    # Assign stratified splits within each (family, size) 10-instance block
    # For DMU, each (size) has 5 instances in dmu_random (1..40) and 5 in dmu_clustered (41..80):
    # We split each 5-instance (family, regime, size) sub-block into 3 train, 1 val, 1 test (60%/20%/20%)!
    # For TA, each (size) has 10 instances -> 6 train, 2 val, 2 test (60%/20%/20%)!
    grouped: Dict[Tuple[str, str, int, int], List[JSSPInstance]] = {}
    for inst in raw_instances:
        key = (inst.family, inst.regime, inst.n_jobs, inst.n_machines)
        grouped.setdefault(key, []).append(inst)

    for key, group in grouped.items():
        group.sort(key=lambda x: int("".join(ch for ch in x.name if ch.isdigit())))
        n = len(group)
        if n == 10:
            for i, inst in enumerate(group):
                if i in TRAIN_BLOCK_INDICES:
                    inst.split = "train"
                elif i in VAL_BLOCK_INDICES:
                    inst.split = "val"
                else:
                    inst.split = "test"
        elif n == 5:
            # 3 train (0,1,2), 1 val (3), 1 test (4) -> exact 60/20/20 stratified across BOTH DMU regimes!
            for i, inst in enumerate(group):
                if i < 3:
                    inst.split = "train"
                elif i == 3:
                    inst.split = "val"
                else:
                    inst.split = "test"
        else:
            n_tr = max(1, int(round(0.6 * n)))
            n_va = max(1, int(round(0.2 * n)))
            for i, inst in enumerate(group):
                if i < n_tr:
                    inst.split = "train"
                elif i < n_tr + n_va:
                    inst.split = "val"
                else:
                    inst.split = "test"

    raw_instances.sort(
        key=lambda x: (0 if x.family == "ta" else 1, int("".join(ch for ch in x.name if ch.isdigit())))
    )
    return raw_instances


def generate_synthetic_instances(
    n_instances: int = 160,
    seed: int = SEED,
) -> List[JSSPInstance]:
    """Generate diverse synthetic JSSP training instances covering TA-like & DMU-like regimes.

    Used strictly to augment training data (small/medium sizes solved near-optimally by CP-SAT)
    with ZERO overlap with Taillard or Demirkol benchmark instances.
    """
    rng = np.random.default_rng(seed)
    size_choices = [
        (10, 10),
        (12, 10),
        (15, 10),
        (15, 15),
        (20, 10),
        (20, 15),
    ]
    instances: List[JSSPInstance] = []
    for idx in range(n_instances):
        n_jobs, n_machines = size_choices[idx % len(size_choices)]
        mode = idx % 3
        machines = np.zeros((n_jobs, n_machines), dtype=np.int32)
        if mode == 0:
            # Taillard-style: uniform [1, 99], random machine permutation
            regime = "syn_ta_random"
            durations = rng.integers(1, 100, size=(n_jobs, n_machines), dtype=np.int32)
            for j in range(n_jobs):
                machines[j] = rng.permutation(n_machines)
        elif mode == 1:
            # DMU-random-style: uniform [1, 200], random machine permutation
            regime = "syn_dmu_random"
            durations = rng.integers(1, 201, size=(n_jobs, n_machines), dtype=np.int32)
            for j in range(n_jobs):
                machines[j] = rng.permutation(n_machines)
        else:
            # DMU-clustered-style: two-stage machine clusters, uniform [1, 200]
            regime = "syn_dmu_clustered"
            durations = rng.integers(1, 201, size=(n_jobs, n_machines), dtype=np.int32)
            half = n_machines // 2
            stage1 = np.arange(0, half)
            stage2 = np.arange(half, n_machines)
            for j in range(n_jobs):
                machines[j, :half] = rng.permutation(stage1)
                machines[j, half:] = rng.permutation(stage2)

        instances.append(
            JSSPInstance(
                name=f"syn_{idx + 1:03d}",
                family="syn",
                n_jobs=n_jobs,
                n_machines=n_machines,
                machines=machines,
                durations=durations,
                split="synthetic",
                regime=regime,
            )
        )
    return instances
