import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.reference import fragility_gate_reference

triton = pytest.importorskip("triton")
pytest.importorskip("triton.language")

from adaptive_sketch.kernels import fragility_gate_triton


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for Triton gate tests"
)


@pytest.mark.parametrize("n_elements", [1, 17, 129])
@pytest.mark.parametrize("threshold", [0.05, 0.25])
def test_fragility_gate_triton_matches_reference(n_elements, threshold):
    torch.manual_seed(n_elements)
    device = torch.device("cuda")

    top2 = torch.randn(n_elements, device=device, dtype=torch.float32)
    top1 = top2 + torch.rand(n_elements, device=device, dtype=torch.float32) + 0.05
    q_norm = torch.rand(n_elements, device=device, dtype=torch.float32) * 3.0
    residual_norm = torch.rand(n_elements, device=device, dtype=torch.float32) * 2.0

    expected_fragility, expected_mask = fragility_gate_reference(
        top1,
        top2,
        q_norm,
        residual_norm,
        threshold,
        sketch_dim=512,
        eps=1e-6,
    )
    actual_fragility, actual_mask = fragility_gate_triton(
        top1,
        top2,
        q_norm,
        residual_norm,
        threshold,
        sketch_dim=512,
        eps=1e-6,
        block_size=64,
    )

    torch.testing.assert_close(actual_fragility, expected_fragility, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_mask, expected_mask)


def test_fragility_gate_triton_supports_non_default_sketch_dim_and_eps():
    device = torch.device("cuda")
    top1 = torch.tensor([1.0, 1.5, 2.0, 3.0], device=device)
    top2 = torch.tensor([0.5, 1.4, 1.0, 2.5], device=device)
    q_norm = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    residual_norm = torch.tensor([0.5, 0.5, 1.0, 2.0], device=device)
    threshold = 0.2

    expected_fragility, expected_mask = fragility_gate_reference(
        top1,
        top2,
        q_norm,
        residual_norm,
        threshold,
        sketch_dim=1024,
        eps=1e-4,
    )
    actual_fragility, actual_mask = fragility_gate_triton(
        top1,
        top2,
        q_norm,
        residual_norm,
        threshold,
        sketch_dim=1024,
        eps=1e-4,
        block_size=8,
    )

    torch.testing.assert_close(actual_fragility, expected_fragility, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual_mask, expected_mask)
