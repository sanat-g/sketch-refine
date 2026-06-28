import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import adaptive_candidate_mask_refine_reference

pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import adaptive_candidate_mask_refine_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton candidate refine tests"
)


def make_inputs(n_rows, n_keys, max_candidates, seed, mask_mode):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    base_scores = torch.randn((n_rows, n_keys), device=device, dtype=torch.float32)
    extra_scores = torch.randn((n_rows, n_keys), device=device, dtype=torch.float32)
    topk_indices = torch.stack([
        torch.randperm(n_keys, device=device)[:max_candidates]
        for _ in range(n_rows)
    ])

    if mask_mode == "all_false":
        candidate_refine_mask = torch.zeros((n_rows, max_candidates), device=device, dtype=torch.bool)
    elif mask_mode == "all_true":
        candidate_refine_mask = torch.ones((n_rows, max_candidates), device=device, dtype=torch.bool)
    elif mask_mode == "mixed":
        candidate_refine_mask = torch.rand((n_rows, max_candidates), device=device) > 0.5
    else:
        raise ValueError(mask_mode)

    return base_scores, extra_scores, topk_indices, candidate_refine_mask


@pytest.mark.parametrize("max_candidates", [8, 32, 128])
@pytest.mark.parametrize("mask_mode", ["all_false", "all_true", "mixed"])
def test_adaptive_candidate_mask_refine_triton_matches_reference(max_candidates, mask_mode):
    n_rows = 5
    n_keys = 160
    base_scores, extra_scores, topk_indices, candidate_refine_mask = make_inputs(
        n_rows,
        n_keys,
        max_candidates,
        seed=max_candidates + len(mask_mode),
        mask_mode=mask_mode,
    )

    expected = adaptive_candidate_mask_refine_reference(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
    )
    actual = adaptive_candidate_mask_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
        block_size=64,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_candidate_mask_refine_all_false_equals_gathered_base():
    base_scores, extra_scores, topk_indices, candidate_refine_mask = make_inputs(
        n_rows=3,
        n_keys=40,
        max_candidates=8,
        seed=11,
        mask_mode="all_false",
    )

    actual = adaptive_candidate_mask_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
        block_size=16,
    )

    torch.testing.assert_close(actual, base_scores.gather(1, topk_indices), rtol=1e-6, atol=1e-6)


def test_adaptive_candidate_mask_refine_all_true_equals_gathered_base_plus_extra():
    base_scores, extra_scores, topk_indices, candidate_refine_mask = make_inputs(
        n_rows=3,
        n_keys=40,
        max_candidates=8,
        seed=17,
        mask_mode="all_true",
    )

    actual = adaptive_candidate_mask_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
        block_size=16,
    )

    expected = base_scores.gather(1, topk_indices) + extra_scores.gather(1, topk_indices)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_candidate_mask_refine_supports_varied_indices_by_row():
    device = torch.device("cuda")
    base_scores = torch.arange(24, device=device, dtype=torch.float32).reshape(3, 8)
    extra_scores = torch.full((3, 8), 0.5, device=device)
    topk_indices = torch.tensor(
        [[0, 7, 2, 5], [3, 1, 6, 0], [4, 4, 2, 7]],
        device=device,
        dtype=torch.long,
    )
    candidate_refine_mask = torch.tensor(
        [[False, True, False, True], [True, False, False, True], [False, True, True, False]],
        device=device,
        dtype=torch.bool,
    )

    expected = adaptive_candidate_mask_refine_reference(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
    )
    actual = adaptive_candidate_mask_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        candidate_refine_mask,
        block_size=8,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
