"""Reusable fragility and bucket-assignment policies."""

from __future__ import annotations

import math

import torch


def seq_len_bucket(seq_len: int) -> str:
    """Return a coarse sequence-length bucket label."""
    if seq_len <= 128:
        return "<=128"
    if seq_len <= 256:
        return "129-256"
    if seq_len <= 512:
        return "257-512"
    return ">512"


def make_qwen_score_estimates(true_scores: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create base/full score estimates from a deterministic sketch-noise proxy."""
    generator = torch.Generator(device=true_scores.device).manual_seed(seed)
    finite_scores = true_scores.masked_fill(~torch.isfinite(true_scores), 0.0)
    valid = torch.isfinite(true_scores)
    counts = valid.sum(dim=1).clamp_min(1)
    row_mean = finite_scores.sum(dim=1) / counts
    centered = torch.where(valid, finite_scores - row_mean[:, None], torch.zeros_like(finite_scores))
    row_std = torch.sqrt((centered.square().sum(dim=1) / counts).clamp_min(1e-6))
    estimated_noise = (0.08 + 0.20 * row_std).clamp_min(0.02)
    base_noise = torch.randn(true_scores.shape, generator=generator, device=true_scores.device) * estimated_noise[:, None]
    base_noise = base_noise.masked_fill(~valid, 0.0)
    base_scores = true_scores + base_noise
    full_scores = true_scores + base_noise * math.sqrt(512.0 / 1024.0)
    return base_scores, full_scores, estimated_noise


def top_mass(probs: torch.Tensor, k: int) -> torch.Tensor:
    """Return per-row probability mass in the top-k entries."""
    actual_k = min(k, probs.shape[1])
    values = probs.topk(actual_k, dim=1).values
    return values.sum(dim=1)


def fragility_from_base(base_scores: torch.Tensor, estimated_noise: torch.Tensor) -> torch.Tensor:
    """Compute a margin-normalized fragility proxy from base scores."""
    top2 = base_scores.topk(k=min(2, base_scores.shape[1]), dim=1).values
    if top2.shape[1] == 1:
        margin = torch.ones_like(top2[:, 0])
    else:
        margin = top2[:, 0] - top2[:, 1]
    return estimated_noise / (margin.clamp_min(0.0) + 1e-6)


def assign_dynamic_topk(fragility: torch.Tensor, num_keys: int) -> torch.Tensor:
    """Assign row-specific candidate widths from fixed fragility bands."""
    assigned_top_k = torch.zeros_like(fragility, dtype=torch.long)
    assigned_top_k[(fragility >= 0.75) & (fragility < 1.25)] = min(8, num_keys)
    assigned_top_k[(fragility >= 1.25) & (fragility < 2.0)] = min(32, num_keys)
    assigned_top_k[fragility >= 2.0] = min(128, num_keys)
    return assigned_top_k


def assign_distribution_aware_topk(base_scores: torch.Tensor, fragility: torch.Tensor, num_keys: int, mass_threshold: float = 0.80) -> torch.Tensor:
    """Assign candidate widths using fragility plus base probability mass coverage."""
    probs = torch.softmax(base_scores, dim=1)
    top8 = top_mass(probs, 8)
    top32 = top_mass(probs, 32)
    top128 = top_mass(probs, 128)
    assigned = torch.zeros(base_scores.shape[0], dtype=torch.long, device=base_scores.device)
    fragile = fragility >= 0.75
    assigned[fragile & (top8 >= mass_threshold)] = min(8, num_keys)
    assigned[fragile & (assigned == 0) & (top32 >= mass_threshold)] = min(32, num_keys)
    assigned[fragile & (assigned == 0) & (top128 >= mass_threshold)] = min(128, num_keys)
    assigned[fragile & (assigned == 0)] = min(256, num_keys)
    return assigned


def assign_budgeted_bucket_policy(base_scores: torch.Tensor, fragility: torch.Tensor, target_dim: float, base_dim: int = 512) -> torch.Tensor:
    """Greedily assign rows to bucketed prefix widths under a target average budget."""
    widths = (0, 8, 32, 128, 256)
    probs = torch.softmax(base_scores, dim=-1)
    masses = {0: torch.zeros(base_scores.shape[0], device=base_scores.device)}
    for width in widths[1:]:
        masses[width] = top_mass(probs, width)

    upgrades: list[tuple[float, int, int, int]] = []
    for old_k, new_k in zip(widths[:-1], widths[1:]):
        priority = fragility * (masses[new_k] - masses[old_k]) / float(new_k - old_k)
        for row_idx, score in enumerate(priority.tolist()):
            upgrades.append((score, row_idx, old_k, new_k))
    upgrades.sort(reverse=True, key=lambda item: item[0])

    target_total = max(0.0, (target_dim - base_dim) * base_scores.shape[0])
    assigned = torch.zeros(base_scores.shape[0], device=base_scores.device, dtype=torch.long)
    used = 0.0
    for _ in range(len(widths) - 1):
        changed = False
        for _priority, row_idx, old_k, new_k in upgrades:
            if int(assigned[row_idx].item()) != old_k:
                continue
            delta = new_k - old_k
            if used + delta > target_total:
                continue
            assigned[row_idx] = new_k
            used += delta
            changed = True
        if not changed:
            break
    return assigned


def adaptive_scores_from_buckets(base_scores: torch.Tensor, full_scores: torch.Tensor, assigned_topk: torch.Tensor) -> torch.Tensor:
    """Scatter refined full scores into base top-k prefixes selected by bucket width."""
    adaptive = base_scores.clone()
    max_k = min(256, base_scores.shape[1])
    top_idx = base_scores.topk(max_k, dim=1).indices
    for width in (8, 32, 128, 256):
        rows = (assigned_topk == width).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        actual_width = min(width, max_k)
        idx = top_idx[rows, :actual_width]
        adaptive[rows[:, None], idx] = full_scores[rows[:, None], idx]
    return adaptive
