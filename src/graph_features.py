"""Disjunctive graph feature extraction and exact critical-path label computation.

All input node features are strictly scale-invariant and leak-free (derived solely
from instance topology and processing times prior to scheduling).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from src.data_loader import JSSPInstance


FEATURE_NAMES = [
    "p_norm_max",          # p_{j,k} / max(p)
    "p_norm_job",          # p_{j,k} / sum_k' p_{j,k'}
    "p_norm_mach",         # p_{j,k} / sum_{v in M(v)} p_v
    "op_pos_norm",         # k / (m - 1)
    "head_lb_norm",        # earliest start LB / global_LB
    "tail_lb_norm",        # remaining work incl. self / global_LB
    "mach_load_norm",      # total load on M(v) / global_LB
    "slack_proxy_norm",    # (head_lb + tail_lb) / global_LB  (static criticality)
    "mach_rank_pct",       # duration percentile within same machine
    "job_rank_pct",        # duration percentile within same job
    "mach_bottleneck_idx", # L_{M(v)} / max_m' L_{m'}
    "job_bottleneck_idx",  # W_{J(v)} / max_j' W_{j'}
]
NUM_NODE_FEATURES = len(FEATURE_NAMES)


@dataclass
class DisjunctiveGraphData:
    """Tensor-ready representation of a JSSP disjunctive graph."""
    n_jobs: int
    n_machines: int
    x: np.ndarray            # (N, 12) float32 node features
    job_ids: np.ndarray      # (N,) int64
    op_pos: np.ndarray       # (N,) int64
    machine_ids: np.ndarray  # (N,) int64
    durations: np.ndarray    # (N,) float32
    prev_op: np.ndarray      # (N,) int64 (-1 if first op in job)
    next_op: np.ndarray      # (N,) int64 (-1 if last op in job)
    global_lb: float


def build_disjunctive_graph(inst: JSSPInstance) -> DisjunctiveGraphData:
    """Construct scale-invariant disjunctive graph representation for a JSSP instance."""
    n_j, n_m = inst.n_jobs, inst.n_machines
    n_ops = n_j * n_m

    durations = inst.durations.astype(np.float32)  # (J, M)
    machines = inst.machines.astype(np.int64)      # (J, M)

    p_max = float(durations.max()) + 1e-6
    job_totals = durations.sum(axis=1)             # (J,)
    mach_loads = np.zeros(n_m, dtype=np.float32)
    np.add.at(mach_loads, machines.ravel(), durations.ravel())

    max_job_load = float(job_totals.max()) + 1e-6
    max_mach_load = float(mach_loads.max()) + 1e-6
    global_lb = max(max_job_load, max_mach_load)

    # Cumulative prefix (earliest start LB) and suffix (tail LB including self)
    cum_prefix = np.zeros_like(durations)
    if n_m > 1:
        cum_prefix[:, 1:] = np.cumsum(durations[:, :-1], axis=1)
    cum_suffix = np.cumsum(durations[:, ::-1], axis=1)[:, ::-1]  # includes p_{j,k}

    # Percentile ranks within job and within machine
    job_rank = np.zeros_like(durations)
    for j in range(n_j):
        order = np.argsort(durations[j])
        ranks = np.empty(n_m, dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, n_m)
        job_rank[j] = ranks

    mach_rank_flat = np.zeros(n_ops, dtype=np.float32)
    flat_m = machines.ravel()
    flat_p = durations.ravel()
    for m in range(n_m):
        idx = np.where(flat_m == m)[0]
        order = np.argsort(flat_p[idx])
        ranks = np.empty(len(idx), dtype=np.float32)
        ranks[order] = np.linspace(0.0, 1.0, len(idx)) if len(idx) > 1 else 0.5
        mach_rank_flat[idx] = ranks
    mach_rank = mach_rank_flat.reshape(n_j, n_m)

    # Assemble 12 features
    feats = np.zeros((n_j, n_m, NUM_NODE_FEATURES), dtype=np.float32)
    feats[:, :, 0] = durations / p_max
    feats[:, :, 1] = durations / (job_totals[:, None] + 1e-6)
    feats[:, :, 2] = durations / (mach_loads[machines] + 1e-6)
    feats[:, :, 3] = np.broadcast_to(
        np.linspace(0.0, 1.0, n_m, dtype=np.float32), (n_j, n_m)
    )
    feats[:, :, 4] = cum_prefix / global_lb
    feats[:, :, 5] = cum_suffix / global_lb
    feats[:, :, 6] = mach_loads[machines] / global_lb
    feats[:, :, 7] = (cum_prefix + cum_suffix) / global_lb
    feats[:, :, 8] = mach_rank
    feats[:, :, 9] = job_rank
    feats[:, :, 10] = mach_loads[machines] / max_mach_load
    feats[:, :, 11] = job_totals[:, None] / max_job_load

    # Flattened indices: node id = j * n_m + k
    job_ids = np.repeat(np.arange(n_j, dtype=np.int64), n_m)
    op_pos = np.tile(np.arange(n_m, dtype=np.int64), n_j)
    node_ids = np.arange(n_ops, dtype=np.int64).reshape(n_j, n_m)

    prev_op = np.full((n_j, n_m), -1, dtype=np.int64)
    next_op = np.full((n_j, n_m), -1, dtype=np.int64)
    if n_m > 1:
        prev_op[:, 1:] = node_ids[:, :-1]
        next_op[:, :-1] = node_ids[:, 1:]

    return DisjunctiveGraphData(
        n_jobs=n_j,
        n_machines=n_m,
        x=feats.reshape(n_ops, NUM_NODE_FEATURES),
        job_ids=job_ids,
        op_pos=op_pos,
        machine_ids=flat_m,
        durations=flat_p,
        prev_op=prev_op.ravel(),
        next_op=next_op.ravel(),
        global_lb=global_lb,
    )


def compute_critical_path_labels(
    inst: JSSPInstance,
    starts: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact normalized start times, critical-path mask, and slack for a schedule.

    Given feasible start times (shape J x M), builds the realized schedule DAG
    (job precedence arcs + realized machine sequence arcs) and computes exact
    earliest-start (ES) and latest-start (LS) via topological DP.

    Returns:
        norm_starts: (N,) float32 in [0, 1], start_v / C_max
        is_critical: (N,) float32 in {0.0, 1.0}, 1 if slack == 0 (on critical path)
        slack_norm:  (N,) float32, (LS_v - ES_v) / C_max
    """
    n_j, n_m = inst.n_jobs, inst.n_machines
    n_ops = n_j * n_m
    starts_2d = np.asarray(starts, dtype=np.int64).reshape(n_j, n_m)
    durs_2d = inst.durations.astype(np.int64)
    machs_2d = inst.machines.astype(np.int64)

    ends_2d = starts_2d + durs_2d
    c_max = int(ends_2d.max())

    # Build realized DAG adjacency lists
    succ = [[] for _ in range(n_ops)]
    pred = [[] for _ in range(n_ops)]

    # Job conjunctive arcs
    for j in range(n_j):
        for k in range(n_m - 1):
            u = j * n_m + k
            v = j * n_m + k + 1
            succ[u].append(v)
            pred[v].append(u)

    # Machine realized disjunctive arcs (sorted by start time)
    flat_s = starts_2d.ravel()
    flat_p = durs_2d.ravel()
    flat_m = machs_2d.ravel()
    for m in range(n_m):
        ops = np.where(flat_m == m)[0]
        # Sort by (start_time, end_time, node_id)
        ops_sorted = sorted(ops.tolist(), key=lambda u: (int(flat_s[u]), int(flat_s[u] + flat_p[u]), u))
        for i in range(len(ops_sorted) - 1):
            u, v = ops_sorted[i], ops_sorted[i + 1]
            succ[u].append(v)
            pred[v].append(u)

    # Topological sort (Kahn's algorithm)
    in_deg = [len(pred[u]) for u in range(n_ops)]
    queue = [u for u in range(n_ops) if in_deg[u] == 0]
    topo = []
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        topo.append(u)
        for v in succ[u]:
            in_deg[v] -= 1
            if in_deg[v] == 0:
                queue.append(v)

    assert len(topo) == n_ops, "Cycle detected in schedule DAG (invalid schedule)!"

    # Forward pass: earliest start (ES)
    es = np.zeros(n_ops, dtype=np.int64)
    for u in topo:
        if pred[u]:
            es[u] = max(es[p] + flat_p[p] for p in pred[u])

    actual_cmax = int((es + flat_p).max())
    # Backward pass: latest start (LS)
    ls = np.full(n_ops, actual_cmax, dtype=np.int64) - flat_p
    for u in reversed(topo):
        if succ[u]:
            ls[u] = min(ls[v] for v in succ[u]) - flat_p[u]

    slack = ls - es
    is_critical = (slack == 0).astype(np.float32)
    denom = float(max(actual_cmax, 1))
    norm_starts = (es.astype(np.float32) / denom).clip(0.0, 1.0)
    slack_norm = (slack.astype(np.float32) / denom).clip(0.0, 1.0)

    return norm_starts, is_critical, slack_norm
