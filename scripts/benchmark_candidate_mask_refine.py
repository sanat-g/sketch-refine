#!/usr/bin/env python3
"""Microbenchmark candidate-mask adaptive refinement Triton kernel."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.kernels import adaptive_candidate_mask_refine_triton
from adaptive_sketch.reference import adaptive_candidate_mask_refine_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-rows", type=int, default=4096)
    parser.add_argument("--num-keys", type=int, default=512)
    parser.add_argument("--max-candidates", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def make_inputs(args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create synthetic benchmark tensors on CUDA."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for candidate-mask refinement benchmark")
    if args.max_candidates > args.num_keys:
        raise ValueError("max_candidates must be <= num_keys for unique generated indices")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    base_scores = torch.randn((args.n_rows, args.num_keys), device=device, dtype=dtype)
    extra_scores = torch.randn((args.n_rows, args.num_keys), device=device, dtype=dtype)
    topk_indices = torch.empty((args.n_rows, args.max_candidates), device=device, dtype=torch.long)
    for row in range(args.n_rows):
        topk_indices[row] = torch.randperm(args.num_keys, device=device)[: args.max_candidates]
    return base_scores, extra_scores, topk_indices


def all_true_mask(n_rows: int, max_candidates: int, device: torch.device) -> torch.Tensor:
    """Create an all-true candidate mask."""
    return torch.ones((n_rows, max_candidates), device=device, dtype=torch.bool)


def random_budget_mask(
    n_rows: int,
    max_candidates: int,
    avg_refined_candidates: int,
    device: torch.device,
) -> torch.Tensor:
    """Select a fixed global number of random candidate slots."""
    total_slots = n_rows * max_candidates
    selected = min(max(avg_refined_candidates * n_rows, 0), total_slots)
    mask = torch.zeros(total_slots, device=device, dtype=torch.bool)
    if selected > 0:
        mask[torch.randperm(total_slots, device=device)[:selected]] = True
    return mask.reshape(n_rows, max_candidates)


def candidate_dim(base_dim: int, extra_dim: int, avg_refined_candidates: float, num_keys: int) -> float:
    return base_dim + extra_dim * (avg_refined_candidates / num_keys)


def time_kernel(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    candidate_refine_mask: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    """Return mean kernel time in milliseconds using CUDA events."""
    torch.cuda.synchronize()
    for _ in range(warmup):
        adaptive_candidate_mask_refine_triton(
            base_scores,
            extra_scores,
            topk_indices,
            candidate_refine_mask,
        )
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        adaptive_candidate_mask_refine_triton(
            base_scores,
            extra_scores,
            topk_indices,
            candidate_refine_mask,
        )
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def correctness_smoke(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
) -> None:
    """Check the benchmark path on a tiny slice before timing."""
    n_rows = min(4, base_scores.shape[0])
    max_candidates = min(8, topk_indices.shape[1])
    mask = torch.rand((n_rows, max_candidates), device=base_scores.device) > 0.5
    expected = adaptive_candidate_mask_refine_reference(
        base_scores[:n_rows],
        extra_scores[:n_rows],
        topk_indices[:n_rows, :max_candidates],
        mask,
    )
    actual = adaptive_candidate_mask_refine_triton(
        base_scores[:n_rows],
        extra_scores[:n_rows],
        topk_indices[:n_rows, :max_candidates],
        mask,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-3)


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows: list[dict[str, float | str]]) -> None:
    headers = ["config", "avg_refined_candidates", "candidate_adjusted_dim", "mean_ms", "relative_vs_all_true_256"]
    print(" | ".join(f"{h:>28}" for h in headers))
    print("-" * (31 * len(headers)))
    for row in rows:
        print(
            f"{row['config']:>28} | "
            f"{row['avg_refined_candidates']:28.2f} | "
            f"{row['candidate_adjusted_dim']:28.2f} | "
            f"{row['mean_ms']:28.4f} | "
            f"{row['relative_vs_all_true_256']:28.3f}"
        )


def main() -> None:
    args = parse_args()
    base_scores, extra_scores, topk_indices = make_inputs(args)
    correctness_smoke(base_scores, extra_scores, topk_indices)

    device = base_scores.device
    n_rows = args.n_rows
    max_candidates = args.max_candidates
    base_dim = 512
    extra_dim = 512

    configs: list[tuple[str, torch.Tensor, torch.Tensor, float]] = []
    for width in (8, 32, 128, 256):
        if width <= max_candidates:
            topk_for_config = topk_indices[:, :width]
            mask = all_true_mask(n_rows, width, device)
            configs.append((f"all_true_max_candidates_{width}", topk_for_config, mask, float(width)))

    for target_dim in (550, 600, 650, 700):
        avg_candidates = int(round((target_dim - base_dim) / extra_dim * args.num_keys))
        mask = random_budget_mask(n_rows, max_candidates, avg_candidates, device)
        configs.append((f"random_budget_dim_{target_dim}", topk_indices, mask, float(avg_candidates)))

    rows: list[dict[str, float | str]] = []
    baseline_ms = None
    for name, topk_for_config, mask, avg_candidates in configs:
        mean_ms = time_kernel(
            base_scores,
            extra_scores,
            topk_for_config,
            mask,
            warmup=args.warmup,
            iters=args.iters,
        )
        if name == "all_true_max_candidates_256":
            baseline_ms = mean_ms
        rows.append({
            "config": name,
            "avg_refined_candidates": avg_candidates,
            "candidate_adjusted_dim": candidate_dim(base_dim, extra_dim, avg_candidates, args.num_keys),
            "mean_ms": mean_ms,
            "relative_vs_all_true_256": 0.0,
        })

    if baseline_ms is None:
        raise RuntimeError("baseline all_true_first_256 config was not run")
    for row in rows:
        row["relative_vs_all_true_256"] = float(row["mean_ms"]) / baseline_ms

    output_path = Path("outputs/csvs/candidate_mask_refine_benchmark.csv")
    write_csv(output_path, rows)
    print_rows(rows)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
