import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import adaptive_compacted_refine_reference

pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import adaptive_compacted_refine_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton compacted refine tests"
)


def make_base_tensors(n_rows=6, n_keys=32, max_candidates=16, seed=0):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    base_scores = torch.randn((n_rows, n_keys), device=device, dtype=torch.float32)
    extra_scores = torch.randn((n_rows, n_keys), device=device, dtype=torch.float32)
    topk_indices = torch.stack([
        torch.randperm(n_keys, device=device)[:max_candidates]
        for _ in range(n_rows)
    ])
    output = base_scores.gather(1, topk_indices).clone()
    return base_scores, extra_scores, topk_indices, output


def selected_from_mask(topk_indices, mask):
    selected_rows, selected_slots = mask.nonzero(as_tuple=True)
    selected_keys = topk_indices[selected_rows, selected_slots]
    return selected_rows, selected_slots, selected_keys


def run_case(mask):
    base_scores, extra_scores, topk_indices, output = make_base_tensors(
        n_rows=mask.shape[0],
        max_candidates=mask.shape[1],
        seed=mask.numel(),
    )
    selected_rows, selected_slots, selected_keys = selected_from_mask(topk_indices, mask)
    expected = adaptive_compacted_refine_reference(
        base_scores,
        extra_scores,
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
    )
    actual = adaptive_compacted_refine_triton(
        base_scores,
        extra_scores,
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
        block_size=16,
    )
    return actual, expected, output, mask


def test_adaptive_compacted_refine_supports_empty_selection():
    device = torch.device("cuda")
    mask = torch.zeros((4, 8), device=device, dtype=torch.bool)
    actual, expected, original_output, _ = run_case(mask)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual, original_output, rtol=1e-6, atol=1e-6)


def test_adaptive_compacted_refine_small_selection():
    device = torch.device("cuda")
    mask = torch.zeros((4, 8), device=device, dtype=torch.bool)
    mask[0, 1] = True
    mask[2, 5] = True
    actual, expected, _, _ = run_case(mask)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_compacted_refine_large_selection():
    device = torch.device("cuda")
    torch.manual_seed(123)
    mask = torch.rand((8, 16), device=device) > 0.25
    actual, expected, _, _ = run_case(mask)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_compacted_refine_repeated_rows_different_slots_and_varied_keys():
    device = torch.device("cuda")
    base_scores = torch.arange(40, device=device, dtype=torch.float32).reshape(4, 10)
    extra_scores = torch.full((4, 10), 0.25, device=device)
    output = torch.full((4, 6), -99.0, device=device)
    selected_rows = torch.tensor([1, 1, 1, 3, 3, 0], device=device, dtype=torch.long)
    selected_slots = torch.tensor([0, 2, 5, 1, 4, 3], device=device, dtype=torch.long)
    selected_keys = torch.tensor([9, 2, 7, 0, 5, 4], device=device, dtype=torch.long)

    expected = adaptive_compacted_refine_reference(
        base_scores,
        extra_scores,
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
    )
    actual = adaptive_compacted_refine_triton(
        base_scores,
        extra_scores,
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
        block_size=4,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_compacted_refine_unselected_positions_remain_unchanged():
    device = torch.device("cuda")
    mask = torch.zeros((5, 12), device=device, dtype=torch.bool)
    mask[0, 0] = True
    mask[1, 7] = True
    mask[4, 11] = True
    actual, _, original_output, selected_mask = run_case(mask)

    torch.testing.assert_close(
        actual[~selected_mask],
        original_output[~selected_mask],
        rtol=1e-6,
        atol=1e-6,
    )
