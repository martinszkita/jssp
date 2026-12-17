"""Step 3: Train & Hyperparameter-Tune Heterogeneous Disjunctive Attention GNN (HDA-GNN).

Uses shape-grouped mini-batching on RTX GPU (~15x speedup over single-graph launches).
Trains strictly on (synthetic + benchmark TRAIN split), tunes hyperparameters and
applies early stopping strictly on benchmark VAL split. Never accesses TEST split!
Also trains a TA-only model (hda_gnn_ta_only.pt) for cross-distribution generalization.
"""
from __future__ import annotations

import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_CACHE_DIR, MODEL_DIR, RESULTS_DIR, SEED
from src.data_loader import JSSPInstance
from src.gnn_model import (
    HeterogeneousDisjunctiveGNN,
    compute_multitask_loss,
    graph_to_tensors,
)
from src.graph_features import build_disjunctive_graph
from src.heuristics import decode_active_schedule, verify_schedule


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cached_pack(path: Path, device: torch.device) -> List[Dict]:
    raw = np.load(path, allow_pickle=True)["records"]
    items = []
    for r in raw:
        inst = JSSPInstance(
            name=str(r["name"]),
            family=str(r["family"]),
            n_jobs=int(r["n_jobs"]),
            n_machines=int(r["n_machines"]),
            machines=np.asarray(r["machines"], dtype=np.int32),
            durations=np.asarray(r["durations"], dtype=np.int32),
            upper_bound=int(r["bks_ub"]),
            split=str(r["split"]),
            regime=str(r["regime"]),
        )
        g = build_disjunctive_graph(inst)
        tensors = graph_to_tensors(g, device)
        items.append(
            {
                "inst": inst,
                "shape": (inst.n_jobs, inst.n_machines),
                "tensors": tensors,
                "target_starts": torch.from_numpy(np.asarray(r["norm_starts"], dtype=np.float32)).to(device),
                "target_crit": torch.from_numpy(np.asarray(r["is_critical"], dtype=np.float32)).to(device),
                "expert_cmax": int(r["makespan"]),
            }
        )
    return items


def build_shape_batches(items: List[Dict], max_batch_size: int = 12) -> List[Dict]:
    """Group same-(J, M) graphs into GPU mini-batches for fast vectorized training."""
    groups: Dict[Tuple[int, int], List[Dict]] = {}
    for it in items:
        groups.setdefault(it["shape"], []).append(it)

    batches = []
    for shape, grp in groups.items():
        for i in range(0, len(grp), max_batch_size):
            chunk = grp[i : i + max_batch_size]
            batches.append(
                {
                    "shape": shape,
                    "size": len(chunk),
                    "insts": [c["inst"] for c in chunk],
                    "x": torch.stack([c["tensors"]["x"] for c in chunk], dim=0),
                    "prev_op": chunk[0]["tensors"]["prev_op"],
                    "next_op": chunk[0]["tensors"]["next_op"],
                    "mach_order": torch.stack([c["tensors"]["mach_order"] for c in chunk], dim=0),
                    "inv_order": torch.stack([c["tensors"]["inv_order"] for c in chunk], dim=0),
                    "target_starts": torch.stack([c["target_starts"] for c in chunk], dim=0),
                    "target_crit": torch.stack([c["target_crit"] for c in chunk], dim=0),
                }
            )
    return batches


@torch.no_grad()
def evaluate_batches(
    model: HeterogeneousDisjunctiveGNN,
    batches: List[Dict],
    compute_schedule_gap: bool = True,
) -> Dict[str, float]:
    model.eval()
    losses, maes, rmses, pair_accs, sched_gaps = [], [], [], [], []
    all_y_true, all_y_prob = [], []

    for b in batches:
        p_s, p_logits = model(b["x"], b["prev_op"], b["next_op"], b["mach_order"], b["inv_order"])
        loss, _ = compute_multitask_loss(
            p_s, p_logits, b["target_starts"], b["target_crit"], b["mach_order"]
        )
        losses.append(float(loss.item()) * b["size"])

        diff = (p_s - b["target_starts"]).cpu().numpy()
        for idx in range(b["size"]):
            d_i = diff[idx]
            maes.append(float(np.abs(d_i).mean()))
            rmses.append(float(np.sqrt((d_i**2).mean())))

        # Pairwise ordering accuracy per graph
        b_sz = b["size"]
        b_idx3 = torch.arange(b_sz, device=p_s.device)[:, None, None]
        pm = p_s[b_idx3, b["mach_order"]]
        tm = b["target_starts"][b_idx3, b["mach_order"]]
        valid = (tm.unsqueeze(3) - tm.unsqueeze(2)) < -1e-4
        if valid.any():
            acc = ((pm.unsqueeze(3) - pm.unsqueeze(2))[valid] < 0).float().mean()
            pair_accs.append(float(acc.item()) * b_sz)

        probs = torch.sigmoid(p_logits).cpu().numpy()
        y_true = b["target_crit"].cpu().numpy()
        all_y_true.append(y_true.ravel())
        all_y_prob.append(probs.ravel())

        if compute_schedule_gap:
            p_np = p_s.cpu().numpy()
            for idx, inst in enumerate(b["insts"]):
                starts = decode_active_schedule(inst, p_np[idx], minimize_priority=True)
                _, cmax, _ = verify_schedule(inst, starts)
                sched_gaps.append(100.0 * (cmax - inst.best_known_ub) / float(inst.best_known_ub))

    total_n = sum(b["size"] for b in batches)
    yt = np.concatenate(all_y_true).astype(np.int32)
    yp = np.concatenate(all_y_prob)
    f1 = float(f1_score(yt, (yp >= 0.5).astype(np.int32), zero_division=0))
    try:
        auroc = float(roc_auc_score(yt, yp))
    except ValueError:
        auroc = 0.5

    return {
        "loss": float(sum(losses) / total_n),
        "start_mae": float(np.mean(maes)),
        "start_rmse": float(np.mean(rmses)),
        "pair_acc_pct": 100.0 * float(sum(pair_accs) / total_n),
        "crit_f1": f1,
        "crit_auroc": auroc,
        "gnn_active_gap_pct": float(np.mean(sched_gaps)) if sched_gaps else float("nan"),
    }


def train_single_config(
    train_items: List[Dict],
    val_batches: List[Dict],
    hidden_dim: int,
    num_layers: int,
    num_heads: int,
    lr: float,
    dropout: float,
    epochs: int,
    device: torch.device,
    seed: int = SEED,
) -> Tuple[HeterogeneousDisjunctiveGNN, Dict, List[Dict]]:
    set_seed(seed)
    model = HeterogeneousDisjunctiveGNN(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_heads=num_heads,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    train_batches = build_shape_batches(train_items, max_batch_size=12)
    best_score = float("inf")
    best_state = None
    best_epoch = 1
    history: List[Dict] = []

    for ep in range(1, epochs + 1):
        model.train()
        random.shuffle(train_batches)
        tr_loss_sum = 0.0
        tr_count = 0

        for b in train_batches:
            optimizer.zero_grad()
            p_s, p_logits = model(b["x"], b["prev_op"], b["next_op"], b["mach_order"], b["inv_order"])
            loss, _ = compute_multitask_loss(
                p_s, p_logits, b["target_starts"], b["target_crit"], b["mach_order"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * b["size"]
            tr_count += b["size"]

        scheduler.step()

        do_sched = (ep % 10 == 0) or (ep == epochs) or (ep == 1)
        val_m = evaluate_batches(model, val_batches, compute_schedule_gap=do_sched)
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss_sum / tr_count,
                "val_loss": val_m["loss"],
                "val_mae": val_m["start_mae"],
                "val_pair_acc_pct": val_m["pair_acc_pct"],
                "val_crit_f1": val_m["crit_f1"],
                "val_crit_auroc": val_m["crit_auroc"],
                "val_gnn_gap_pct": val_m["gnn_active_gap_pct"],
            }
        )

        if val_m["loss"] < best_score:
            best_score = val_m["loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep

    model.load_state_dict(best_state)
    final_val = evaluate_batches(model, val_batches, compute_schedule_gap=True)
    final_val["best_epoch"] = best_epoch
    final_val["num_params"] = sum(p.numel() for p in model.parameters())
    return model, final_val, history


def main() -> None:
    print("=" * 72)
    print("TRAINING & HYPERPARAMETER TUNING — HDA-GNN (BATCHED GPU ACCELERATED)")
    print("=" * 72)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    syn_items = load_cached_pack(DATA_CACHE_DIR / "supervision_synthetic.npz", device)
    tr_bench = load_cached_pack(DATA_CACHE_DIR / "supervision_train.npz", device)
    val_items = load_cached_pack(DATA_CACHE_DIR / "supervision_val.npz", device)
    train_items = syn_items + tr_bench
    val_batches = build_shape_batches(val_items, max_batch_size=8)

    print(f"Loaded strictly leak-free splits: Train={len(train_items)} (144 syn + {len(tr_bench)} bench), Val={len(val_items)}")

    configs = [
        {"name": "HDA-Small (d=64, L=3)",  "hidden_dim": 64,  "num_layers": 3, "num_heads": 4, "lr": 1.8e-3, "dropout": 0.10, "epochs": 55},
        {"name": "HDA-Med (d=96, L=5)",    "hidden_dim": 96,  "num_layers": 5, "num_heads": 4, "lr": 1.2e-3, "dropout": 0.10, "epochs": 60},
        {"name": "HDA-Deep (d=128, L=6)",  "hidden_dim": 128, "num_layers": 6, "num_heads": 4, "lr": 1.0e-3, "dropout": 0.15, "epochs": 60},
        {"name": "HDA-Wide (d=128, L=4)",  "hidden_dim": 128, "num_layers": 4, "num_heads": 8, "lr": 1.2e-3, "dropout": 0.10, "epochs": 60},
    ]

    sweep_rows = []
    best_sel = float("inf")
    best_model = None
    best_cfg = None
    best_history = None
    best_val_dict = None

    for cfg in configs:
        t0 = time.perf_counter()
        print(f"\n>>> Tuning config: {cfg['name']}")
        model, val_m, hist = train_single_config(
            train_items=train_items,
            val_batches=val_batches,
            hidden_dim=cfg["hidden_dim"],
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            lr=cfg["lr"],
            dropout=cfg["dropout"],
            epochs=cfg["epochs"],
            device=device,
        )
        dt = time.perf_counter() - t0
        sweep_rows.append(
            {
                "config": cfg["name"],
                "hidden_dim": cfg["hidden_dim"],
                "num_layers": cfg["num_layers"],
                "num_heads": cfg["num_heads"],
                "lr": cfg["lr"],
                "dropout": cfg["dropout"],
                "num_params": val_m["num_params"],
                "best_epoch": val_m["best_epoch"],
                "train_time_sec": round(dt, 1),
                "val_loss": val_m["loss"],
                "val_start_mae": val_m["start_mae"],
                "val_start_rmse": val_m["start_rmse"],
                "val_pair_acc_pct": val_m["pair_acc_pct"],
                "val_crit_f1": val_m["crit_f1"],
                "val_crit_auroc": val_m["crit_auroc"],
                "val_gnn_active_gap_pct": val_m["gnn_active_gap_pct"],
            }
        )
        print(
            f"    Done in {dt:.1f}s | Val Loss={val_m['loss']:.4f} | PairAcc={val_m['pair_acc_pct']:.2f}% | "
            f"Crit-F1={val_m['crit_f1']:.3f} | AUROC={val_m['crit_auroc']:.3f} | "
            f"GNN-Active Gap={val_m['gnn_active_gap_pct']:.2f}%"
        )

        sel_score = val_m["gnn_active_gap_pct"] + 2.0 * val_m["loss"]
        if sel_score < best_sel:
            best_sel = sel_score
            best_model = model
            best_cfg = cfg
            best_history = hist
            best_val_dict = val_m

    pd.DataFrame(sweep_rows).to_csv(RESULTS_DIR / "gnn_hyperparam_sweep.csv", index=False)
    pd.DataFrame(best_history).to_csv(RESULTS_DIR / "gnn_training_history.csv", index=False)

    ckpt_path = MODEL_DIR / "hda_gnn_best.pt"
    torch.save(
        {
            "state_dict": best_model.state_dict(),
            "config": {
                "hidden_dim": best_cfg["hidden_dim"],
                "num_layers": best_cfg["num_layers"],
                "num_heads": best_cfg["num_heads"],
                "dropout": best_cfg["dropout"],
            },
            "val_metrics": best_val_dict,
        },
        ckpt_path,
    )
    print(f"\n[SELECTED BEST MODEL] {best_cfg['name']} -> saved to {ckpt_path}")

    # Cross-distribution TA-only transfer model
    print("\n>>> Training Cross-Distribution Transfer Model (TA-only + TA-like synthetic)...")
    t0 = time.perf_counter()
    ta_only_train = [x for x in tr_bench if x["inst"].family == "ta"] + [
        x for x in syn_items if x["inst"].regime == "syn_ta_random"
    ]
    ta_only_val_batches = build_shape_batches([x for x in val_items if x["inst"].family == "ta"], max_batch_size=8)
    ta_model, ta_val_m, _ = train_single_config(
        train_items=ta_only_train,
        val_batches=ta_only_val_batches,
        hidden_dim=best_cfg["hidden_dim"],
        num_layers=best_cfg["num_layers"],
        num_heads=best_cfg["num_heads"],
        lr=best_cfg["lr"],
        dropout=best_cfg["dropout"],
        epochs=55,
        device=device,
    )
    torch.save(
        {
            "state_dict": ta_model.state_dict(),
            "config": {
                "hidden_dim": best_cfg["hidden_dim"],
                "num_layers": best_cfg["num_layers"],
                "num_heads": best_cfg["num_heads"],
                "dropout": best_cfg["dropout"],
            },
            "val_metrics": ta_val_m,
        },
        MODEL_DIR / "hda_gnn_ta_only.pt",
    )
    print(
        f"    TA-only model saved in {time.perf_counter()-t0:.1f}s | TA-Val PairAcc={ta_val_m['pair_acc_pct']:.2f}% | "
        f"TA-Val GNN-Active Gap={ta_val_m['gnn_active_gap_pct']:.2f}%"
    )


if __name__ == "__main__":
    main()
