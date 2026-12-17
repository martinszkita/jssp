"""Heterogeneous Disjunctive Attention GNN (HDA-GNN) for Neuro-Symbolic JSSP.

Explicitly models the three structural edge families of the JSSP disjunctive graph:
  1. Forward conjunctive job-precedence edges (C^+)
  2. Backward conjunctive job-tail edges (C^-)
  3. Disjunctive machine-clique competition via Multi-Head Self-Attention (D)
plus global shop-floor context conditioning.

Supports both batched same-shape graph tensors (B, N, D) for fast GPU training
and single-graph (N, D) inference.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.graph_features import DisjunctiveGraphData, NUM_NODE_FEATURES


class DisjunctiveAttentionLayer(nn.Module):
    """One layer of heterogeneous message passing over the JSSP disjunctive graph."""

    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        # Pre-norm for conjunctive + global update
        self.norm_conj = nn.LayerNorm(hidden_dim)
        self.w_self = nn.Linear(hidden_dim, hidden_dim)
        self.w_prev = nn.Linear(hidden_dim, hidden_dim)
        self.w_next = nn.Linear(hidden_dim, hidden_dim)
        self.w_glob = nn.Linear(hidden_dim * 2, hidden_dim)
        self.conj_gate = nn.Linear(hidden_dim * 2, hidden_dim)

        # Disjunctive machine-clique multi-head self-attention
        self.norm_mach = nn.LayerNorm(hidden_dim)
        self.mach_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Feed-forward block
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,          # (B, N, D)
        prev_op: torch.Tensor,    # (N,) int64, -1 for none
        next_op: torch.Tensor,    # (N,) int64, -1 for none
        mach_order: torch.Tensor, # (B, M, J) int64 node indices grouped by machine
        inv_order: torch.Tensor,  # (B, N) int64 inverse permutation back to node order
    ) -> torch.Tensor:
        b_sz, n_ops, d = h.shape
        h_n = self.norm_conj(h)

        # 1. Forward & backward conjunctive messages (zero-padded at index N)
        zero_pad = torch.zeros(b_sz, 1, d, device=h.device, dtype=h.dtype)
        h_pad = torch.cat([h_n, zero_pad], dim=1)  # (B, N+1, D)
        prev_idx = torch.where(prev_op >= 0, prev_op, torch.full_like(prev_op, n_ops))
        next_idx = torch.where(next_op >= 0, next_op, torch.full_like(next_op, n_ops))

        m_prev = self.w_prev(h_pad[:, prev_idx, :])
        m_next = self.w_next(h_pad[:, next_idx, :])
        m_self = self.w_self(h_n)

        # Global shop-floor context (mean + max pooling per graph)
        g_mean = h_n.mean(dim=1, keepdim=True)
        g_max = h_n.max(dim=1, keepdim=True).values
        m_glob = self.w_glob(torch.cat([g_mean, g_max], dim=-1)).expand(b_sz, n_ops, -1)

        conj_raw = F.gelu(m_self + m_prev + m_next + m_glob)
        gate = torch.sigmoid(self.conj_gate(torch.cat([h_n, conj_raw], dim=-1)))
        h = h + self.drop(gate * conj_raw)

        # 2. Exact disjunctive machine-clique Multi-Head Attention across (B*M, J, D)
        _, n_m, n_j = mach_order.shape
        h_m_norm = self.norm_mach(h)
        b_idx3 = torch.arange(b_sz, device=h.device)[:, None, None]
        h_m_in = h_m_norm[b_idx3, mach_order].reshape(b_sz * n_m, n_j, d)
        attn_out, _ = self.mach_attn(h_m_in, h_m_in, h_m_in, need_weights=False)
        attn_flat = attn_out.reshape(b_sz, n_ops, d)
        b_idx2 = torch.arange(b_sz, device=h.device)[:, None]
        h = h + self.drop(attn_flat[b_idx2, inv_order])

        # 3. Position-wise FFN
        h = h + self.ffn(self.norm_ffn(h))
        return h


class HeterogeneousDisjunctiveGNN(nn.Module):
    """Full HDA-GNN model predicting normalized start-times and bottleneck probabilities."""

    def __init__(
        self,
        in_features: int = NUM_NODE_FEATURES,
        hidden_dim: int = 96,
        num_layers: int = 5,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.dropout = dropout

        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.layers = nn.ModuleList(
            [DisjunctiveAttentionLayer(hidden_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )

        self.final_norm = nn.LayerNorm(hidden_dim)

        self.start_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.bottleneck_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,          # (B, N, F) or (N, F)
        prev_op: torch.Tensor,    # (N,)
        next_op: torch.Tensor,    # (N,)
        mach_order: torch.Tensor, # (B, M, J) or (M, J)
        inv_order: torch.Tensor,  # (B, N) or (N,)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        unbatched = x.dim() == 2
        if unbatched:
            x = x.unsqueeze(0)
            mach_order = mach_order.unsqueeze(0)
            inv_order = inv_order.unsqueeze(0)

        h = self.input_proj(x)
        for layer in self.layers:
            h = layer(h, prev_op, next_op, mach_order, inv_order)
        h = self.final_norm(h)
        pred_starts = torch.sigmoid(self.start_head(h).squeeze(-1))
        pred_crit_logits = self.bottleneck_head(h).squeeze(-1)

        if unbatched:
            return pred_starts.squeeze(0), pred_crit_logits.squeeze(0)
        return pred_starts, pred_crit_logits


def graph_to_tensors(
    g: DisjunctiveGraphData,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Convert DisjunctiveGraphData into GPU/CPU tensors including machine-clique gather indices."""
    n_j, n_m = g.n_jobs, g.n_machines
    n_ops = n_j * n_m

    mach_order = np.zeros((n_m, n_j), dtype=np.int64)
    for m in range(n_m):
        ops = np.where(g.machine_ids == m)[0]
        mach_order[m] = ops
    flat_order = mach_order.ravel()
    inv_order = np.empty(n_ops, dtype=np.int64)
    inv_order[flat_order] = np.arange(n_ops, dtype=np.int64)

    return {
        "x": torch.from_numpy(g.x).to(device),
        "prev_op": torch.from_numpy(g.prev_op).to(device),
        "next_op": torch.from_numpy(g.next_op).to(device),
        "mach_order": torch.from_numpy(mach_order).to(device),
        "inv_order": torch.from_numpy(inv_order).to(device),
    }


def compute_multitask_loss(
    pred_starts: torch.Tensor,      # (B, N) or (N,)
    pred_crit_logits: torch.Tensor, # (B, N) or (N,)
    target_starts: torch.Tensor,    # (B, N) or (N,)
    target_crit: torch.Tensor,      # (B, N) or (N,)
    mach_order: torch.Tensor,       # (B, M, J) or (M, J)
    rank_weight: float = 1.0,
    crit_weight: float = 0.4,
    pos_weight: float = 3.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Multi-task loss: Smooth-L1 start regression + Pairwise Machine Ranking + Critical-Path BCE."""
    if pred_starts.dim() == 1:
        pred_starts = pred_starts.unsqueeze(0)
        pred_crit_logits = pred_crit_logits.unsqueeze(0)
        target_starts = target_starts.unsqueeze(0)
        target_crit = target_crit.unsqueeze(0)
        mach_order = mach_order.unsqueeze(0)

    b_sz = pred_starts.shape[0]
    l_reg = F.smooth_l1_loss(pred_starts, target_starts, beta=0.05)

    # Same-machine pairwise ordering loss over (B, M, J, J)
    b_idx3 = torch.arange(b_sz, device=pred_starts.device)[:, None, None]
    p_m = pred_starts[b_idx3, mach_order]    # (B, M, J)
    t_m = target_starts[b_idx3, mach_order]  # (B, M, J)
    diff_pred = p_m.unsqueeze(3) - p_m.unsqueeze(2)
    diff_true = t_m.unsqueeze(3) - t_m.unsqueeze(2)
    valid_mask = diff_true < -1e-4
    if valid_mask.any():
        l_rank = F.softplus(10.0 * diff_pred[valid_mask]).mean()
    else:
        l_rank = torch.tensor(0.0, device=pred_starts.device)

    pw = torch.tensor(pos_weight, device=pred_starts.device, dtype=pred_crit_logits.dtype)
    l_crit = F.binary_cross_entropy_with_logits(pred_crit_logits, target_crit, pos_weight=pw)

    total_loss = l_reg + rank_weight * l_rank + crit_weight * l_crit
    stats = {
        "loss": float(total_loss.item()),
        "l_reg": float(l_reg.item()),
        "l_rank": float(l_rank.item()),
        "l_crit": float(l_crit.item()),
    }
    return total_loss, stats


@torch.no_grad()
def predict_graph(
    model: HeterogeneousDisjunctiveGNN,
    g: DisjunctiveGraphData,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run GNN inference on a single DisjunctiveGraphData -> (pred_starts, pred_bottleneck_probs)."""
    model.eval()
    tensors = graph_to_tensors(g, device)
    p_starts, p_logits = model(
        tensors["x"],
        tensors["prev_op"],
        tensors["next_op"],
        tensors["mach_order"],
        tensors["inv_order"],
    )
    p_crit = torch.sigmoid(p_logits)
    return p_starts.cpu().numpy(), p_crit.cpu().numpy()
