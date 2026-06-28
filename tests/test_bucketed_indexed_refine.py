import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import adaptive_bucketed_indexed_refine_reference

pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import adaptive_bucketed_indexed_refine_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton bucketed indexed tests"
)


def make_inputs(n_rows=12, n_keys=192, max_candidates=128, seed=0):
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


@pytest.mark.parametrize("k", [8, 32, 128])
def test_adaptive_bucketed_indexed_refine_matches_reference(k):
    base_scores, extra_scores, topk_indices, output = make_inputs(max_candidates=128, seed=k)
    rows_bucket = torch.randperm(base_scores.shape[0], device=base_scores.device)[:5]

    expected = adaptive_bucketed_indexed_refine_reference(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        k,
        output.clone(),
    )
    actual = adaptive_bucketed_indexed_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        k,
        output.clone(),
        block_size=64,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_bucketed_indexed_refine_random_unique_rows():
    base_scores, extra_scores, topk_indices, output = make_inputs(n_rows=17, max_candidates=64, seed=99)
    rows_bucket = torch.randperm(base_scores.shape[0], device=base_scores.device)[:11]

    expected = adaptive_bucketed_indexed_refine_reference(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        32,
        output.clone(),
    )
    actual = adaptive_bucketed_indexed_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        32,
        output.clone(),
        block_size=32,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_bucketed_indexed_refine_unselected_rows_and_slots_unchanged():
    base_scores, extra_scores, topk_indices, output = make_inputs(n_rows=10, max_candidates=32, seed=123)
    rows_bucket = torch.tensor([1, 4, 7], device=base_scores.device, dtype=torch.long)
    k = 8

    actual = adaptive_bucketed_indexed_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        k,
        output.clone(),
        block_size=16,
    )

    selected = torch.zeros_like(output, dtype=torch.bool)
    selected[rows_bucket[:, None], torch.arange(k, device=base_scores.device)[None, :]] = True
    torch.testing.assert_close(actual[~selected], output[~selected], rtol=1e-6, atol=1e-6)


def test_adaptive_bucketed_indexed_refine_empty_rows_bucket_is_noop():
    base_scores, extra_scores, topk_indices, output = make_inputs(n_rows=6, max_candidates=16, seed=7)
    rows_bucket = torch.empty((0,), device=base_scores.device, dtype=torch.long)

    actual = adaptive_bucketed_indexed_refine_triton(
        base_scores,
        extra_scores,
        topk_indices,
        rows_bucket,
        8,
        output.clone(),
    )

    torch.testing.assert_close(actual, output, rtol=1e-6, atol=1e-6)
