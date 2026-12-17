"""Operational, ML, and economic KPI evaluation metrics for JSSP benchmarking."""
from __future__ import annotations

from typing import Dict

import numpy as np

from config import (
    HOURLY_SHOP_OVERHEAD_USD,
    MACHINE_IDLE_PENALTY_USD,
    SCHEDULES_PER_YEAR,
    TIME_UNIT_MINUTES,
)
from src.data_loader import JSSPInstance


def optimality_gap_pct(makespan: int, reference_ub: int) -> float:
    """Relative optimality gap (%) against best-known upper bound / proven optimum."""
    if reference_ub <= 0:
        return 0.0
    return 100.0 * (float(makespan) - float(reference_ub)) / float(reference_ub)


def machine_utilization_pct(inst: JSSPInstance, makespan: int) -> float:
    """Average shop-floor machine utilization (%) = Total Processing Work / (M * C_max)."""
    if makespan <= 0:
        return 0.0
    total_work = float(inst.durations.sum())
    return 100.0 * total_work / (float(inst.n_machines) * float(makespan))


def total_idle_time(inst: JSSPInstance, makespan: int) -> float:
    """Total machine idle time across all machines up to makespan C_max."""
    return max(0.0, float(inst.n_machines) * float(makespan) - float(inst.durations.sum()))


def schedule_operating_cost_usd(
    inst: JSSPInstance,
    makespan: int,
    hourly_overhead: float = HOURLY_SHOP_OVERHEAD_USD,
    idle_penalty: float = MACHINE_IDLE_PENALTY_USD,
    minutes_per_unit: float = TIME_UNIT_MINUTES,
) -> Dict[str, float]:
    """Translate JSSP makespan & machine idle time into shop-floor operating cost (USD).

    Cost(S) = (C_max * minutes_per_unit / 60) * hourly_overhead
              + (Total_Idle * minutes_per_unit / 60) * idle_penalty
    """
    cmax_hours = float(makespan) * minutes_per_unit / 60.0
    idle_hours = total_idle_time(inst, makespan) * minutes_per_unit / 60.0
    overhead_cost = cmax_hours * hourly_overhead
    idle_cost = idle_hours * idle_penalty
    total_cost = overhead_cost + idle_cost
    return {
        "cmax_hours": cmax_hours,
        "idle_hours": idle_hours,
        "overhead_cost_usd": overhead_cost,
        "idle_cost_usd": idle_cost,
        "total_cost_usd": total_cost,
        "annualized_cost_usd": total_cost * SCHEDULES_PER_YEAR,
    }


def evaluate_schedule_kpis(inst: JSSPInstance, makespan: int, runtime_sec: float, feasible: bool) -> Dict:
    """Compute complete operational + economic KPI dictionary for a schedule."""
    gap_ub = optimality_gap_pct(makespan, inst.best_known_ub)
    gap_lb = optimality_gap_pct(makespan, inst.theoretical_lb)
    util = machine_utilization_pct(inst, makespan)
    costs = schedule_operating_cost_usd(inst, makespan)
    return {
        "instance": inst.name,
        "family": inst.family,
        "regime": inst.regime,
        "size_label": f"{inst.n_jobs}x{inst.n_machines}",
        "n_jobs": inst.n_jobs,
        "n_machines": inst.n_machines,
        "n_ops": inst.n_ops,
        "makespan": int(makespan),
        "best_known_ub": int(inst.best_known_ub),
        "theoretical_lb": int(inst.theoretical_lb),
        "gap_to_bks_pct": float(gap_ub),
        "gap_to_lb_pct": float(gap_lb),
        "machine_util_pct": float(util),
        "runtime_sec": float(runtime_sec),
        "feasible": bool(feasible),
        "total_cost_usd": float(costs["total_cost_usd"]),
        "overhead_cost_usd": float(costs["overhead_cost_usd"]),
        "idle_cost_usd": float(costs["idle_cost_usd"]),
    }
