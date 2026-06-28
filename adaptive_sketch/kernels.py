"""Triton kernels for the adaptive sketch refinement proof-of-concept."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _fragility_gate_kernel(
    top1_ptr,
    top2_ptr,
    q_norm_ptr,
    residual_norm_ptr,
    fragility_ptr,
    refine_mask_ptr,
    n_elements: tl.constexpr,
    threshold: tl.constexpr,
    sketch_dim: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    top1 = tl.load(top1_ptr + offsets, mask=mask)
    top2 = tl.load(top2_ptr + offsets, mask=mask)
    q_norm = tl.load(q_norm_ptr + offsets, mask=mask)
    residual_norm = tl.load(residual_norm_ptr + offsets, mask=mask)

    margin = top1 - top2
    estimated_noise = q_norm * residual_norm / tl.sqrt(sketch_dim + 0.0)
    fragility = estimated_noise / (margin + eps)
    refine = fragility >= threshold

    tl.store(fragility_ptr + offsets, fragility, mask=mask)
    tl.store(refine_mask_ptr + offsets, refine, mask=mask)


def fragility_gate_triton(
    top1: torch.Tensor,
    top2: torch.Tensor,
    q_norm: torch.Tensor,
    residual_norm: torch.Tensor,
    threshold: float,
    sketch_dim: int = 512,
    eps: float = 1e-6,
    block_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fragility scores and refinement mask with Triton.

    Args:
        top1: CUDA tensor of shape ``[N]`` with base-sketch top-1 scores.
        top2: CUDA tensor of shape ``[N]`` with base-sketch top-2 scores.
        q_norm: CUDA tensor of shape ``[N]`` with query norms.
        residual_norm: CUDA tensor of shape ``[N]`` with residual norms.
        threshold: Scalar fragility threshold for refinement.
        sketch_dim: Sketch dimension used for the base score estimate.
        eps: Small stabilizer added to the top-1/top-2 margin.
        block_size: Number of elements handled by each Triton program.

    Returns:
        ``(fragility, refine_mask)`` where ``fragility`` has shape ``[N]`` and
        ``refine_mask`` has shape ``[N]`` with dtype ``torch.bool``.
    """
    inputs = (top1, top2, q_norm, residual_norm)
    if any(t.ndim != 1 for t in inputs):
        raise ValueError("fragility_gate_triton expects all inputs to have shape [N]")
    if len({t.numel() for t in inputs}) != 1:
        raise ValueError("fragility_gate_triton expects all inputs to have the same length")
    if any(not t.is_cuda for t in inputs):
        raise ValueError("fragility_gate_triton expects CUDA tensors")

    top1 = top1.contiguous()
    top2 = top2.contiguous()
    q_norm = q_norm.contiguous()
    residual_norm = residual_norm.contiguous()

    fragility = torch.empty_like(top1)
    refine_mask = torch.empty(top1.shape, device=top1.device, dtype=torch.bool)

    n_elements = top1.numel()
    grid = (triton.cdiv(n_elements, block_size),)
    _fragility_gate_kernel[grid](
        top1,
        top2,
        q_norm,
        residual_norm,
        fragility,
        refine_mask,
        n_elements,
        threshold,
        sketch_dim,
        eps,
        BLOCK_SIZE=block_size,
    )
    return fragility, refine_mask



@triton.jit
def _adaptive_score_combine_kernel(
    base_scores_ptr,
    extra_scores_ptr,
    refine_mask_ptr,
    output_ptr,
    n_elements: tl.constexpr,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    rows = offsets // n_cols

    base_scores = tl.load(base_scores_ptr + offsets, mask=mask)
    extra_scores = tl.load(extra_scores_ptr + offsets, mask=mask)
    refine = tl.load(refine_mask_ptr + rows, mask=mask, other=0)
    output = tl.where(refine, base_scores + extra_scores, base_scores)

    tl.store(output_ptr + offsets, output, mask=mask)


def adaptive_score_combine_triton(
    base_scores_topk: torch.Tensor,
    extra_scores_topk: torch.Tensor,
    refine_mask: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """Combine base and extra sketch scores with Triton.

    Args:
        base_scores_topk: CUDA tensor of shape ``[N, K]`` with base sketch scores.
        extra_scores_topk: CUDA tensor of shape ``[N, K]`` with extra sketch scores.
        refine_mask: CUDA bool tensor of shape ``[N]``. Rows with ``True``
            receive the extra sketch scores.
        block_size: Number of score elements handled by each Triton program.

    Returns:
        CUDA tensor of shape ``[N, K]``. Rows selected by ``refine_mask`` are
        ``base_scores_topk + extra_scores_topk``; other rows are
        ``base_scores_topk``.
    """
    if base_scores_topk.ndim != 2:
        raise ValueError("adaptive_score_combine_triton expects base_scores_topk shape [N, K]")
    if extra_scores_topk.shape != base_scores_topk.shape:
        raise ValueError("extra_scores_topk must have the same shape as base_scores_topk")
    if refine_mask.shape != (base_scores_topk.shape[0],):
        raise ValueError("refine_mask must have shape [N]")
    if not base_scores_topk.is_cuda or not extra_scores_topk.is_cuda or not refine_mask.is_cuda:
        raise ValueError("adaptive_score_combine_triton expects CUDA tensors")

    base_scores_topk = base_scores_topk.contiguous()
    extra_scores_topk = extra_scores_topk.contiguous()
    refine_mask = refine_mask.contiguous()

    output = torch.empty_like(base_scores_topk)
    n_elements = base_scores_topk.numel()
    n_cols = base_scores_topk.shape[1]
    grid = (triton.cdiv(n_elements, block_size),)
    _adaptive_score_combine_kernel[grid](
        base_scores_topk,
        extra_scores_topk,
        refine_mask,
        output,
        n_elements,
        n_cols,
        BLOCK_SIZE=block_size,
    )
    return output



@triton.jit
def _adaptive_candidate_mask_refine_kernel(
    base_scores_ptr,
    extra_scores_ptr,
    topk_indices_ptr,
    candidate_refine_mask_ptr,
    output_ptr,
    n_elements: tl.constexpr,
    n_keys: tl.constexpr,
    max_candidates: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    rows = offsets // max_candidates

    candidate_idx = tl.load(topk_indices_ptr + offsets, mask=mask, other=0)
    score_offsets = rows * n_keys + candidate_idx
    base_scores = tl.load(base_scores_ptr + score_offsets, mask=mask)
    extra_scores = tl.load(extra_scores_ptr + score_offsets, mask=mask)
    refine = tl.load(candidate_refine_mask_ptr + offsets, mask=mask, other=0)
    output = tl.where(refine, base_scores + extra_scores, base_scores)

    tl.store(output_ptr + offsets, output, mask=mask)


def adaptive_candidate_mask_refine_triton(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    candidate_refine_mask: torch.Tensor,
    block_size: int = 1024,
) -> torch.Tensor:
    """Gather candidate scores and refine selected candidate slots with Triton.

    Args:
        base_scores: CUDA tensor of shape ``[N, num_keys]`` with base sketch scores.
        extra_scores: CUDA tensor of shape ``[N, num_keys]`` with extra sketch scores.
        topk_indices: CUDA integer tensor of shape ``[N, max_candidates]`` with
            candidate key indices.
        candidate_refine_mask: CUDA bool tensor of shape ``[N, max_candidates]``.
            Selected candidate slots receive ``base + extra``.
        block_size: Number of candidate slots handled by each Triton program.

    Returns:
        CUDA tensor of shape ``[N, max_candidates]`` containing gathered base
        scores, with extra scores added where ``candidate_refine_mask`` is true.
    """
    if base_scores.ndim != 2:
        raise ValueError("adaptive_candidate_mask_refine_triton expects base_scores shape [N, num_keys]")
    if extra_scores.shape != base_scores.shape:
        raise ValueError("extra_scores must have the same shape as base_scores")
    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [N, max_candidates]")
    if candidate_refine_mask.shape != topk_indices.shape:
        raise ValueError("candidate_refine_mask must have the same shape as topk_indices")
    if topk_indices.shape[0] != base_scores.shape[0]:
        raise ValueError("topk_indices must have the same row count as base_scores")
    tensors = (base_scores, extra_scores, topk_indices, candidate_refine_mask)
    if any(not t.is_cuda for t in tensors):
        raise ValueError("adaptive_candidate_mask_refine_triton expects CUDA tensors")

    base_scores = base_scores.contiguous()
    extra_scores = extra_scores.contiguous()
    topk_indices = topk_indices.contiguous()
    candidate_refine_mask = candidate_refine_mask.contiguous()

    output = torch.empty(topk_indices.shape, device=base_scores.device, dtype=base_scores.dtype)
    n_elements = topk_indices.numel()
    n_keys = base_scores.shape[1]
    max_candidates = topk_indices.shape[1]
    grid = (triton.cdiv(n_elements, block_size),)
    _adaptive_candidate_mask_refine_kernel[grid](
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
        output,
        n_elements,
        n_keys,
        max_candidates,
        BLOCK_SIZE=block_size,
    )
    return output



@triton.jit
def _adaptive_compacted_refine_kernel(
    base_scores_ptr,
    extra_scores_ptr,
    selected_rows_ptr,
    selected_slots_ptr,
    selected_keys_ptr,
    output_ptr,
    n_selected: tl.constexpr,
    n_keys: tl.constexpr,
    max_candidates: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_selected

    rows = tl.load(selected_rows_ptr + offsets, mask=mask, other=0)
    slots = tl.load(selected_slots_ptr + offsets, mask=mask, other=0)
    keys = tl.load(selected_keys_ptr + offsets, mask=mask, other=0)

    score_offsets = rows * n_keys + keys
    output_offsets = rows * max_candidates + slots
    base_scores = tl.load(base_scores_ptr + score_offsets, mask=mask)
    extra_scores = tl.load(extra_scores_ptr + score_offsets, mask=mask)
    tl.store(output_ptr + output_offsets, base_scores + extra_scores, mask=mask)


def adaptive_compacted_refine_triton(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    selected_rows: torch.Tensor,
    selected_slots: torch.Tensor,
    selected_keys: torch.Tensor,
    output: torch.Tensor,
    block_size: int = 256,
) -> torch.Tensor:
    """Overwrite compacted selected candidate slots with refined scores.

    Args:
        base_scores: CUDA tensor of shape ``[N, num_keys]`` with base sketch scores.
        extra_scores: CUDA tensor of shape ``[N, num_keys]`` with extra sketch scores.
        selected_rows: CUDA integer tensor of shape ``[M]`` with row indices.
        selected_slots: CUDA integer tensor of shape ``[M]`` with output slots.
        selected_keys: CUDA integer tensor of shape ``[M]`` with key indices.
        output: CUDA tensor of shape ``[N, max_candidates]`` already initialized
            with base candidate scores.
        block_size: Number of selected candidates handled by each Triton program.

    Returns:
        The same ``output`` tensor after selected positions are overwritten with
        ``base_scores[n, k] + extra_scores[n, k]``.
    """
    if base_scores.ndim != 2:
        raise ValueError("adaptive_compacted_refine_triton expects base_scores shape [N, num_keys]")
    if extra_scores.shape != base_scores.shape:
        raise ValueError("extra_scores must have the same shape as base_scores")
    if output.ndim != 2:
        raise ValueError("output must have shape [N, max_candidates]")
    if output.shape[0] != base_scores.shape[0]:
        raise ValueError("output must have the same row count as base_scores")
    selected = (selected_rows, selected_slots, selected_keys)
    if any(t.ndim != 1 for t in selected):
        raise ValueError("selected_rows, selected_slots, and selected_keys must have shape [M]")
    if len({t.numel() for t in selected}) != 1:
        raise ValueError("selected_rows, selected_slots, and selected_keys must have the same length")
    tensors = (base_scores, extra_scores, selected_rows, selected_slots, selected_keys, output)
    if any(not t.is_cuda for t in tensors):
        raise ValueError("adaptive_compacted_refine_triton expects CUDA tensors")

    n_selected = selected_rows.numel()
    if n_selected == 0:
        return output

    base_scores = base_scores.contiguous()
    extra_scores = extra_scores.contiguous()
    selected_rows = selected_rows.contiguous()
    selected_slots = selected_slots.contiguous()
    selected_keys = selected_keys.contiguous()

    n_keys = base_scores.shape[1]
    max_candidates = output.shape[1]
    grid = (triton.cdiv(n_selected, block_size),)
    _adaptive_compacted_refine_kernel[grid](
        base_scores,
        extra_scores,
        selected_rows,
        selected_slots,
        selected_keys,
        output,
        n_selected,
        n_keys,
        max_candidates,
        BLOCK_SIZE=block_size,
    )
    return output



@triton.jit
def _adaptive_bucketed_indexed_refine_kernel(
    base_scores_ptr,
    extra_scores_ptr,
    topk_indices_ptr,
    rows_bucket_ptr,
    output_ptr,
    n_bucket_rows: tl.constexpr,
    n_keys: tl.constexpr,
    max_candidates: tl.constexpr,
    K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < (n_bucket_rows * K)
    bucket_rows = offsets // K
    slots = offsets - bucket_rows * K

    rows = tl.load(rows_bucket_ptr + bucket_rows, mask=mask, other=0)
    topk_offsets = rows * max_candidates + slots
    keys = tl.load(topk_indices_ptr + topk_offsets, mask=mask, other=0)

    score_offsets = rows * n_keys + keys
    output_offsets = rows * max_candidates + slots
    base_scores = tl.load(base_scores_ptr + score_offsets, mask=mask)
    extra_scores = tl.load(extra_scores_ptr + score_offsets, mask=mask)
    tl.store(output_ptr + output_offsets, base_scores + extra_scores, mask=mask)


def adaptive_bucketed_indexed_refine_triton(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    rows_bucket: torch.Tensor,
    k: int,
    output: torch.Tensor,
    block_size: int = 256,
) -> torch.Tensor:
    """Refine a fixed-width bucket by indexing original row tensors directly.

    Args:
        base_scores: CUDA tensor of shape ``[N, num_keys]``.
        extra_scores: CUDA tensor of shape ``[N, num_keys]``.
        topk_indices: CUDA integer tensor of shape ``[N, max_candidates]``.
        rows_bucket: CUDA integer tensor of unique row indices with shape ``[B]``.
            Repeated rows are not supported because multiple writes to the same
            output row/slot would be order-dependent.
        k: Candidate width for this bucket. Slots ``0:k`` are refined.
        output: CUDA tensor of shape ``[N, max_candidates]`` initialized with
            base candidate scores.
        block_size: Number of candidate slots handled by each Triton program.

    Returns:
        The same ``output`` tensor after selected bucket slots are overwritten.
    """
    if base_scores.ndim != 2:
        raise ValueError("adaptive_bucketed_indexed_refine_triton expects base_scores shape [N, num_keys]")
    if extra_scores.shape != base_scores.shape:
        raise ValueError("extra_scores must have the same shape as base_scores")
    if topk_indices.ndim != 2:
        raise ValueError("topk_indices must have shape [N, max_candidates]")
    if output.shape != topk_indices.shape:
        raise ValueError("output must have the same shape as topk_indices")
    if topk_indices.shape[0] != base_scores.shape[0]:
        raise ValueError("topk_indices must have the same row count as base_scores")
    if rows_bucket.ndim != 1:
        raise ValueError("rows_bucket must have shape [B]")
    if k < 0 or k > topk_indices.shape[1]:
        raise ValueError("k must be in [0, max_candidates]")
    tensors = (base_scores, extra_scores, topk_indices, rows_bucket, output)
    if any(not t.is_cuda for t in tensors):
        raise ValueError("adaptive_bucketed_indexed_refine_triton expects CUDA tensors")

    n_bucket_rows = rows_bucket.numel()
    if n_bucket_rows == 0 or k == 0:
        return output

    base_scores = base_scores.contiguous()
    extra_scores = extra_scores.contiguous()
    topk_indices = topk_indices.contiguous()
    rows_bucket = rows_bucket.contiguous()

    n_keys = base_scores.shape[1]
    max_candidates = topk_indices.shape[1]
    grid = (triton.cdiv(n_bucket_rows * k, block_size),)
    _adaptive_bucketed_indexed_refine_kernel[grid](
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        output,
        n_bucket_rows,
        n_keys,
        max_candidates,
        K=k,
        BLOCK_SIZE=block_size,
    )
    return output



@triton.jit
def _candidate_softmax_v_kernel(
    candidate_scores_ptr,
    candidate_indices_ptr,
    v_ptr,
    assigned_topk_ptr,
    out_ptr,
    n_keys: tl.constexpr,
    max_candidates: tl.constexpr,
    value_dim: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    dim_offsets = tl.arange(0, BLOCK_D)
    cand_offsets = tl.arange(0, BLOCK_C)
    k = tl.load(assigned_topk_ptr + row)
    cand_mask = cand_offsets < k

    scores = tl.load(
        candidate_scores_ptr + row * max_candidates + cand_offsets,
        mask=cand_mask,
        other=-1.0e20,
    )
    row_max = tl.max(scores, axis=0)
    weights = tl.exp(scores - row_max)
    denom = tl.sum(weights, axis=0)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for c in range(0, BLOCK_C):
        active = c < k
        key = tl.load(candidate_indices_ptr + row * max_candidates + c, mask=active, other=0)
        value = tl.load(
            v_ptr + (row * n_keys + key) * value_dim + dim_offsets,
            mask=active & (dim_offsets < value_dim),
            other=0.0,
        )
        w = tl.sum(tl.where(cand_offsets == c, weights, 0.0), axis=0) / denom
        acc += w * value

    tl.store(out_ptr + row * value_dim + dim_offsets, acc, mask=dim_offsets < value_dim)


def candidate_softmax_v_triton(
    candidate_scores: torch.Tensor,
    candidate_indices: torch.Tensor,
    v: torch.Tensor,
    assigned_topk: torch.Tensor,
) -> torch.Tensor:
    """Compute candidate-restricted softmax V aggregation with Triton.

    Args:
        candidate_scores: CUDA tensor of shape ``[N, max_candidates]``.
        candidate_indices: CUDA integer tensor of shape ``[N, max_candidates]``.
        v: CUDA tensor of shape ``[N, num_keys, value_dim]``.
        assigned_topk: CUDA integer tensor of shape ``[N]``. ``k == 0`` rows return zeros.

    Returns:
        CUDA tensor of shape ``[N, value_dim]``.
    """
    if candidate_scores.ndim != 2:
        raise ValueError("candidate_scores must have shape [N, max_candidates]")
    if candidate_indices.shape != candidate_scores.shape:
        raise ValueError("candidate_indices must have the same shape as candidate_scores")
    if v.ndim != 3:
        raise ValueError("v must have shape [N, num_keys, value_dim]")
    if v.shape[0] != candidate_scores.shape[0]:
        raise ValueError("v and candidate_scores must have the same row count")
    if assigned_topk.shape != (candidate_scores.shape[0],):
        raise ValueError("assigned_topk must have shape [N]")
    tensors = (candidate_scores, candidate_indices, v, assigned_topk)
    if any(not t.is_cuda for t in tensors):
        raise ValueError("candidate_softmax_v_triton expects CUDA tensors")

    candidate_scores = candidate_scores.contiguous()
    candidate_indices = candidate_indices.contiguous()
    v = v.contiguous()
    assigned_topk = assigned_topk.contiguous()
    n_rows, max_candidates = candidate_scores.shape
    n_keys = v.shape[1]
    value_dim = v.shape[2]
    if max_candidates > 256:
        raise ValueError("candidate_softmax_v_triton supports max_candidates <= 256")
    if value_dim > 64:
        raise ValueError("candidate_softmax_v_triton currently supports value_dim <= 64")

    out = torch.empty((n_rows, value_dim), device=v.device, dtype=v.dtype)
    block_c = triton.next_power_of_2(max_candidates)
    block_d = triton.next_power_of_2(value_dim)
    _candidate_softmax_v_kernel[(n_rows,)](
        candidate_scores,
        candidate_indices,
        v,
        assigned_topk,
        out,
        n_keys,
        max_candidates,
        value_dim,
        BLOCK_C=block_c,
        BLOCK_D=block_d,
    )
    return out
