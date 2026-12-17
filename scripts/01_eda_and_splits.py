"""Step 1: Exploratory Data Analysis (EDA) & Zero-Leakage Stratified Split Manifest.

Verifies all 160 benchmark instances (80 Taillard + 80 Demirkol), checks integrity,
analyzes processing-time distributions, machine bottleneck skewness, routing regimes,
and saves the deterministic stratified train/val/test split manifest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import RESULTS_DIR
from src.data_loader import load_benchmark_instances


def main() -> None:
    print("=" * 72)
    print("EXPLORATORY DATA ANALYSIS — TAILLARD (ta) & DEMIRKOL (dmu) JSSP")
    print("=" * 72)

    instances = load_benchmark_instances(families=("ta", "dmu"))
    print(f"Loaded and validated {len(instances)} instances (0 corrupted / 0 invalid).")

    rows = [inst.summary_dict() for inst in instances]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "eda_instances.csv", index=False)

    # Family & regime summary
    summary = (
        df.groupby(["family", "regime"])
        .agg(
            count=("name", "count"),
            n_ops_min=("n_ops", "min"),
            n_ops_max=("n_ops", "max"),
            p_min=("p_min", "min"),
            p_max=("p_max", "max"),
            p_mean=("p_mean", "mean"),
            p_std=("p_std", "mean"),
            mach_load_cv=("mach_load_cv", "mean"),
            bottleneck_ratio=("bottleneck_ratio", "mean"),
            stage_clustering=("stage_clustering", "mean"),
            proven_opt=("is_proven_optimal", "sum"),
        )
        .reset_index()
    )
    print("\n--- Benchmark Regime Summary ---")
    print(summary.to_string(index=False))
    summary.to_csv(RESULTS_DIR / "eda_regime_summary.csv", index=False)

    # Size-by-split matrix
    split_counts = (
        df.groupby(["family", "size_label", "split"])["name"]
        .count()
        .unstack(fill_value=0)
        .reindex(columns=["train", "val", "test"], fill_value=0)
        .reset_index()
    )
    print("\n--- Stratified Split Breakdown (60% Train / 20% Val / 20% Test) ---")
    print(split_counts.to_string(index=False))
    split_counts.to_csv(RESULTS_DIR / "eda_split_breakdown.csv", index=False)

    # Verify strict zero overlap across splits
    train_names = set(df[df["split"] == "train"]["name"])
    val_names = set(df[df["split"] == "val"]["name"])
    test_names = set(df[df["split"] == "test"]["name"])
    assert len(train_names & val_names) == 0
    assert len(train_names & test_names) == 0
    assert len(val_names & test_names) == 0
    assert len(train_names) + len(val_names) + len(test_names) == 160

    manifest = {
        "total_instances": len(instances),
        "families": ["ta", "dmu"],
        "counts": {
            "train": len(train_names),
            "val": len(val_names),
            "test": len(test_names),
        },
        "train": sorted(train_names),
        "val": sorted(val_names),
        "test": sorted(test_names),
    }
    with open(RESULTS_DIR / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"\nVerified strict zero-overlap splits: "
        f"Train={len(train_names)}, Val={len(val_names)}, Test={len(test_names)}"
    )
    print(f"Saved EDA tables & manifest to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
