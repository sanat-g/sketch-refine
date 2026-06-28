import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import candidate_softmax_v_reference

pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import candidate_softmax_v_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton candidate softmax V tests"
)


@pytest.mark.parametrize("max_candidates", [8, 32, 128])
def test_candidate_softmax_v_triton_matches_reference(max_candidates):
    torch.manual_seed(max_candidates)
    device = torch.device("cuda")
    n_rows = 5
    n_keys = 160
    value_dim = 32
    candidate_scores = torch.randn((n_rows, max_candidates), device=device, dtype=torch.float32)
    candidate_indices = torch.stack([
        torch.randperm(n_keys, device=device)[:max_candidates]
        for _ in range(n_rows)
    ])
    v = torch.randn((n_rows, n_keys, value_dim), device=device, dtype=torch.float32)
    choices = torch.tensor([8, 32, 128], device=device, dtype=torch.long).clamp(max=max_candidates)
    assigned_topk = choices[torch.arange(n_rows, device=device) % choices.numel()]
    assigned_topk = torch.clamp(assigned_topk, min=1)

    expected = candidate_softmax_v_reference(candidate_scores, candidate_indices, v, assigned_topk)
    actual = candidate_softmax_v_triton(candidate_scores, candidate_indices, v, assigned_topk)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_candidate_softmax_v_varied_indices_and_widths():
    device = torch.device("cuda")
    candidate_scores = torch.tensor(
        [[1.0, 0.0, -1.0, 2.0], [0.5, 1.5, -0.5, 0.25]],
        device=device,
        dtype=torch.float32,
    )
    candidate_indices = torch.tensor([[3, 1, 7, 0], [2, 5, 4, 1]], device=device, dtype=torch.long)
    v = torch.randn((2, 8, 16), device=device, dtype=torch.float32)
    assigned_topk = torch.tensor([4, 2], device=device, dtype=torch.long)

    expected = candidate_softmax_v_reference(candidate_scores, candidate_indices, v, assigned_topk)
    actual = candidate_softmax_v_triton(candidate_scores, candidate_indices, v, assigned_topk)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


def test_candidate_softmax_v_zero_width_returns_zero():
    device = torch.device("cuda")
    candidate_scores = torch.randn((3, 8), device=device)
    candidate_indices = torch.randint(0, 20, (3, 8), device=device)
    v = torch.randn((3, 20, 8), device=device)
    assigned_topk = torch.tensor([0, 1, 8], device=device, dtype=torch.long)

    actual = candidate_softmax_v_triton(candidate_scores, candidate_indices, v, assigned_topk)
    expected = candidate_softmax_v_reference(candidate_scores, candidate_indices, v, assigned_topk)

    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]), rtol=0, atol=0)
