"""PyTorch reference implementations for adaptive sketch refinement."""

from __future__ import annotations

import math

import torch


def fragility_gate_reference(
    top1: torch.Tensor,
    top2: torch.Tensor,
    q_norm: torch.Tensor,
    residual_norm: torch.Tensor,
    threshold: float,
    sketch_dim: int = 512,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a fragility score and refinement mask.

    Args:
        top1: Tensor of shape ``[N]`` with base-sketch top-1 scores.
        top2: Tensor of shape ``[N]`` with base-sketch top-2 scores.
        q_norm: Tensor of shape ``[N]`` with query norms.
        residual_norm: Tensor of shape ``[N]`` with residual norms.
        threshold: Scalar fragility threshold for refinement.
        sketch_dim: Sketch dimension used for the base score estimate.
        eps: Small stabilizer added to the top-1/top-2 margin.

    Returns:
        ``(fragility, refine_mask)`` where ``fragility`` has shape ``[N]`` and
        ``refine_mask`` has shape ``[N]`` with dtype ``torch.bool``.
    """
    margin = top1 - top2
    estimated_noise = q_norm * residual_norm / math.sqrt(float(sketch_dim))
    fragility = estimated_noise / (margin + eps)
    refine_mask = fragility >= threshold
    return fragility, refine_mask



def adaptive_score_combine_reference(
    base_scores_topk: torch.Tensor,
    extra_scores_topk: torch.Tensor,
    refine_mask: torch.Tensor,
) -> torch.Tensor:
    """Combine base and extra sketch scores using a per-row refinement mask.

    Args:
        base_scores_topk: Tensor of shape ``[N, K]`` with base sketch scores.
        extra_scores_topk: Tensor of shape ``[N, K]`` with extra sketch scores.
        refine_mask: Bool tensor of shape ``[N]``. Rows with ``True`` receive
            the extra sketch scores.

    Returns:
        Tensor of shape ``[N, K]``. For row ``n``, the output is
        ``base_scores_topk[n] + extra_scores_topk[n]`` when
        ``refine_mask[n]`` is true, and ``base_scores_topk[n]`` otherwise.
    """
    return torch.where(refine_mask[:, None], base_scores_topk + extra_scores_topk, base_scores_topk)



def adaptive_candidate_mask_refine_reference(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    candidate_refine_mask: torch.Tensor,
) -> torch.Tensor:
    """Gather candidate scores and add extra scores for selected candidates.

    Args:
        base_scores: Tensor of shape ``[N, num_keys]`` with base sketch scores.
        extra_scores: Tensor of shape ``[N, num_keys]`` with extra sketch scores.
        topk_indices: Long tensor of shape ``[N, max_candidates]`` containing
            candidate key indices for each row.
        candidate_refine_mask: Bool tensor of shape ``[N, max_candidates]``.
            Selected candidate slots receive ``base + extra``.

    Returns:
        Tensor of shape ``[N, max_candidates]`` containing gathered base scores,
        with extra scores added where ``candidate_refine_mask`` is true.
    """
    base_topk = base_scores.gather(1, topk_indices)
    extra_topk = extra_scores.gather(1, topk_indices)
    return torch.where(candidate_refine_mask, base_topk + extra_topk, base_topk)



def adaptive_compacted_refine_reference(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    selected_rows: torch.Tensor,
    selected_slots: torch.Tensor,
    selected_keys: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    """Overwrite selected candidate slots with refined scores.

    Args:
        base_scores: Tensor of shape ``[N, num_keys]`` with base sketch scores.
        extra_scores: Tensor of shape ``[N, num_keys]`` with extra sketch scores.
        selected_rows: Integer tensor of shape ``[M]`` with row indices.
        selected_slots: Integer tensor of shape ``[M]`` with output candidate slots.
        selected_keys: Integer tensor of shape ``[M]`` with key indices.
        output: Tensor of shape ``[N, max_candidates]`` already initialized with
            base candidate scores.

    Returns:
        The same ``output`` tensor after overwriting selected positions with
        ``base_scores[n, k] + extra_scores[n, k]``.
    """
    if selected_rows.numel() == 0:
        return output
    output[selected_rows, selected_slots] = (
        base_scores[selected_rows, selected_keys] + extra_scores[selected_rows, selected_keys]
    )
    return output



def adaptive_bucketed_indexed_refine_reference(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    rows_bucket: torch.Tensor,
    k: int,
    output: torch.Tensor,
) -> torch.Tensor:
    """Overwrite a fixed-width bucket using row indices into original tensors.

    Args:
        base_scores: Tensor of shape ``[N, num_keys]`` with base sketch scores.
        extra_scores: Tensor of shape ``[N, num_keys]`` with extra sketch scores.
        topk_indices: Integer tensor of shape ``[N, max_candidates]``.
        rows_bucket: Unique integer row indices of shape ``[B]`` for this bucket.
        k: Candidate width for this bucket. Slots ``0:k`` are refined.
        output: Tensor of shape ``[N, max_candidates]`` already initialized with
            base candidate scores.

    Returns:
        The same ``output`` tensor after overwriting ``rows_bucket`` slots
        ``0:k`` with ``base_scores[n, key] + extra_scores[n, key]``.
    """
    if rows_bucket.numel() == 0 or k == 0:
        return output
    slots = torch.arange(k, device=topk_indices.device)
    keys = topk_indices[rows_bucket[:, None], slots[None, :]]
    output[rows_bucket[:, None], slots[None, :]] = (
        base_scores[rows_bucket[:, None], keys] + extra_scores[rows_bucket[:, None], keys]
    )
    return output



def candidate_softmax_v_reference(
    candidate_scores: torch.Tensor,
    candidate_indices: torch.Tensor,
    v: torch.Tensor,
    assigned_topk: torch.Tensor,
) -> torch.Tensor:
    """Compute candidate-restricted softmax attention output.

    Args:
        candidate_scores: Tensor of shape ``[N, max_candidates]``.
        candidate_indices: Long tensor of shape ``[N, max_candidates]`` with key indices.
        v: Tensor of shape ``[N, num_keys, value_dim]``.
        assigned_topk: Integer tensor of shape ``[N]``. Each row uses slots ``0:k``.

    Returns:
        Tensor of shape ``[N, value_dim]``. Rows with ``k == 0`` return zeros.
    """
    n_rows, _, value_dim = v.shape
    out = torch.zeros((n_rows, value_dim), device=v.device, dtype=v.dtype)
    for row in range(n_rows):
        k = int(assigned_topk[row].item())
        if k <= 0:
            continue
        scores = candidate_scores[row, :k]
        probs = torch.softmax(scores, dim=0)
        values = v[row, candidate_indices[row, :k]]
        out[row] = (probs[:, None] * values).sum(dim=0)
    return out
