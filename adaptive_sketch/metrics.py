"""Reusable metrics for attention fragility experiments."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Return a lower-triangular causal mask."""
    return torch.tril(torch.ones((seq_len, seq_len), device=device, dtype=torch.bool))


def full_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute causal full attention scores, probabilities, and output."""
    head_dim = q.shape[-1]
    scores = q @ k.T / (float(head_dim) ** 0.5)
    mask = causal_mask(scores.shape[0], scores.device)
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    out = probs @ v
    return scores, probs, out


def top1_flip_rate(true_scores: torch.Tensor, estimated_scores: torch.Tensor) -> float:
    """Return fraction of rows whose estimated top-1 differs from true top-1."""
    return (estimated_scores.argmax(dim=1) != true_scores.argmax(dim=1)).float().mean().item()


def attention_kl(true_scores: torch.Tensor, estimated_scores: torch.Tensor) -> float:
    """Mean KL(softmax(true_scores) || softmax(estimated_scores)) over rows."""
    true_log_probs = F.log_softmax(true_scores, dim=1)
    estimated_log_probs = F.log_softmax(estimated_scores, dim=1)
    true_probs = true_log_probs.exp()
    return (true_probs * (true_log_probs - estimated_log_probs)).sum(dim=1).mean().item()


def output_mse(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """Mean squared error between two attention outputs."""
    return F.mse_loss(actual, expected).item()


def gap_recovered(base_metric: float, full_metric: float, adaptive_metric: float, eps: float = 1e-12) -> float:
    """Percent of the base-to-full quality gap recovered by adaptive scoring."""
    return 100.0 * (base_metric - adaptive_metric) / (base_metric - full_metric + eps)


def attention_replay_metrics(
    true_scores: torch.Tensor,
    true_probs: torch.Tensor,
    true_out: torch.Tensor,
    scores: torch.Tensor,
    v: torch.Tensor,
) -> tuple[float, float, float]:
    """Return top-1 flip, attention KL, and output MSE for replay scores."""
    probs = torch.softmax(scores, dim=-1)
    out = probs @ v
    top1_flip = (scores.argmax(dim=1) != true_scores.argmax(dim=1)).float().mean().item()
    kl = (true_probs * (torch.log(true_probs.clamp_min(1e-12)) - torch.log(probs.clamp_min(1e-12)))).sum(dim=1).mean().item()
    mse = F.mse_loss(out, true_out).item()
    return top1_flip, kl, mse


def bucket_fracs(assigned_topk: torch.Tensor) -> dict[str, float]:
    """Return fraction of rows assigned to each standard bucket width."""
    return {f"frac_k{width}": (assigned_topk == width).float().mean().item() for width in (0, 8, 32, 128, 256)}


def candidate_adjusted_dim(assigned_topk: torch.Tensor, base_dim: int = 512) -> float:
    """Return base sketch dimension plus average assigned candidate width."""
    return float(base_dim) + assigned_topk.float().mean().item()
