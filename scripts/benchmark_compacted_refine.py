#!/usr/bin/env python3
"""Benchmark dense candidate-mask refinement against compacted sparse refinement."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.kernels import adaptive_candidate_mask_refine_triton, adaptive_compacted_refine_triton
from adaptive_sketch.reference import adaptive_compacted_refine_reference


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-rows", type=int, default=4096)
    parser.add_argument("--num-keys", type=int, default=512)
    parser.add_argument("--max-candidates", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def make_inputs(args: argparse.Namespace) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for compacted refinement benchmark")
    if args.max_candidates > args.num_keys:
        raise ValueError("max_candidates must be <= num_keys")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    base_scores = torch.randn((args.n_rows, args.num_keys), device=device, dtype=torch.float32)
    extra_scores = torch.randn((args.n_rows, args.num_keys), device=device, dtype=torch.float32)
    topk_indices = torch.empty((args.n_rows, args.max_candidates), device=device, dtype=torch.long)
    for row in range(args.n_rows):
        topk_indices[row] = torch.randperm(args.num_keys, device=device)[: args.max_candidates]
    return base_scores, extra_scores, topk_indices


def make_random_selection(
    n_rows: int,
    max_candidates: int,
    m_selected: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    total = n_rows * max_candidates
    flat = torch.randperm(total, device=device)[:m_selected]
    selected_rows = flat // max_candidates
    selected_slots = flat % max_candidates
    return flat, selected_rows, selected_slots


def dense_mask_from_flat(n_rows: int, max_candidates: int, flat: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros(n_rows * max_candidates, device=flat.device, dtype=torch.bool)
    mask[flat] = True
    return mask.reshape(n_rows, max_candidates)


def time_dense(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    candidate_mask: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        adaptive_candidate_mask_refine_triton(base_scores, extra_scores, topk_indices, candidate_mask)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        adaptive_candidate_mask_refine_triton(base_scores, extra_scores, topk_indices, candidate_mask)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_compacted(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    selected_rows: torch.Tensor,
    selected_slots: torch.Tensor,
    selected_keys: torch.Tensor,
    output: torch.Tensor,
    warmup: int,
    iters: int,
) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        adaptive_compacted_refine_triton(
            base_scores,
            extra_scores,
            selected_rows,
            selected_slots,
            selected_keys,
            output,
        )
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        adaptive_compacted_refine_triton(
            base_scores,
            extra_scores,
            selected_rows,
            selected_slots,
            selected_keys,
            output,
        )
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def correctness_smoke(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
) -> None:
    n_rows = min(4, base_scores.shape[0])
    max_candidates = min(8, topk_indices.shape[1])
    output = base_scores[:n_rows].gather(1, topk_indices[:n_rows, :max_candidates]).clone()
    selected_rows = torch.tensor([0, 1, 1, 3], device=base_scores.device, dtype=torch.long)
    selected_slots = torch.tensor([0, 2, 5, 7], device=base_scores.device, dtype=torch.long)
    selected_keys = topk_indices[:n_rows, :max_candidates][selected_rows, selected_slots]
    expected = adaptive_compacted_refine_reference(
        base_scores[:n_rows],
        extra_scores[:n_rows],
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
    )
    actual = adaptive_compacted_refine_triton(
        base_scores[:n_rows],
        extra_scores[:n_rows],
        selected_rows,
        selected_slots,
        selected_keys,
        output.clone(),
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def write_csv(path: Path, rows: list[dict[str, float | int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def print_rows(rows: list[dict[str, float | int]]) -> None:
    headers = ["target_dim", "M", "avg_selected_per_row", "dense_mask_ms", "compacted_ms", "speedup_vs_dense"]
    print(" | ".join(f"{h:>24}" for h in headers))
    print("-" * (27 * len(headers)))
    for row in rows:
        print(
            f"{row['target_dim']:24.0f} | "
            f"{row['M']:24d} | "
            f"{row['avg_selected_per_row']:24.2f} | "
            f"{row['dense_mask_ms']:24.4f} | "
            f"{row['compacted_ms']:24.4f} | "
            f"{row['speedup_vs_dense']:24.2f}"
        )


def main() -> None:
    args = parse_args()
    base_scores, extra_scores, topk_indices = make_inputs(args)
    correctness_smoke(base_scores, extra_scores, topk_indices)

    n_rows = args.n_rows
    max_candidates = args.max_candidates
    device = base_scores.device
    rows: list[dict[str, float | int]] = []

    base_output = base_scores.gather(1, topk_indices).contiguous()
    for target_dim in (550, 600, 650, 700):
        avg_selected = target_dim - 512
        m_selected = int(round(n_rows * avg_selected))
        flat, selected_rows, selected_slots = make_random_selection(
            n_rows,
            max_candidates,
            m_selected,
            device,
        )
        candidate_mask = dense_mask_from_flat(n_rows, max_candidates, flat)
        selected_keys = topk_indices[selected_rows, selected_slots]
        output = base_output.clone()

        dense_ms = time_dense(
            base_scores,
            extra_scores,
            topk_indices,
            candidate_mask,
            args.warmup,
            args.iters,
        )
        compacted_ms = time_compacted(
            base_scores,
            extra_scores,
            selected_rows,
            selected_slots,
            selected_keys,
            output,
            args.warmup,
            args.iters,
        )
        rows.append({
            "target_dim": float(target_dim),
            "M": int(m_selected),
            "avg_selected_per_row": float(m_selected) / n_rows,
            "dense_mask_ms": dense_ms,
            "compacted_ms": compacted_ms,
            "speedup_vs_dense": dense_ms / compacted_ms if compacted_ms > 0 else float("inf"),
        })

    output_path = Path("outputs/csvs/compacted_refine_benchmark.csv")
    write_csv(output_path, rows)
    print_rows(rows)
    print(f"\nWrote {output_path}")


if __name__ == "__main__":
    main()
