import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import adaptive_score_combine_reference

pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import adaptive_score_combine_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton combine tests"
)


@pytest.mark.parametrize("shape", [(1, 1), (4, 3), (7, 9)])
def test_adaptive_score_combine_triton_matches_reference(shape):
    torch.manual_seed(shape[0] * 100 + shape[1])
    device = torch.device("cuda")
    n_rows, _ = shape

    base_scores_topk = torch.randn(shape, device=device, dtype=torch.float32)
    extra_scores_topk = torch.randn(shape, device=device, dtype=torch.float32)
    refine_mask = torch.arange(n_rows, device=device) % 2 == 0

    expected = adaptive_score_combine_reference(
        base_scores_topk,
        extra_scores_topk,
        refine_mask,
    )
    actual = adaptive_score_combine_triton(
        base_scores_topk,
        extra_scores_topk,
        refine_mask,
        block_size=16,
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_adaptive_score_combine_keeps_unrefined_rows_at_base_scores():
    device = torch.device("cuda")
    base_scores_topk = torch.randn((3, 4), device=device)
    extra_scores_topk = torch.randn((3, 4), device=device)
    refine_mask = torch.zeros(3, device=device, dtype=torch.bool)

    actual = adaptive_score_combine_triton(
        base_scores_topk,
        extra_scores_topk,
        refine_mask,
        block_size=8,
    )

    torch.testing.assert_close(actual, base_scores_topk)


def test_adaptive_score_combine_adds_extra_scores_for_refined_rows():
    device = torch.device("cuda")
    base_scores_topk = torch.randn((3, 4), device=device)
    extra_scores_topk = torch.randn((3, 4), device=device)
    refine_mask = torch.ones(3, device=device, dtype=torch.bool)

    actual = adaptive_score_combine_triton(
        base_scores_topk,
        extra_scores_topk,
        refine_mask,
        block_size=8,
    )

    torch.testing.assert_close(actual, base_scores_topk + extra_scores_topk)
