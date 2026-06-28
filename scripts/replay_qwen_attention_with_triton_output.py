#!/usr/bin/env python3
"""Offline Qwen trace replay using Triton candidate softmax/V aggregation."""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.kernels import candidate_softmax_v_triton
from adaptive_sketch.reference import candidate_softmax_v_reference
from adaptive_sketch.metrics import full_attention
from adaptive_sketch.policies import (
    adaptive_scores_from_buckets,
    assign_budgeted_bucket_policy,
    fragility_from_base,
    make_qwen_score_estimates as make_score_estimates,
    seq_len_bucket,
)
from replay_qwen_attention_traces import LONG_TRACE_PATH, TARGET_DIMS, default_trace_path

OUTPUT_PATH = Path("outputs/csvs/qwen_triton_output_replay_summary.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-traces", type=int, default=120)
    args = parser.parse_args()
    if args.trace_path is None:
        args.trace_path = LONG_TRACE_PATH if LONG_TRACE_PATH.exists() else default_trace_path()
    return args


def prepare_trace_tensors(trace: dict[str, Any], target_dim: float, seed: int, device: torch.device):
    q = trace["q"].float().to(device)
    k = trace["k"].float().to(device)
    value = trace["v"].float().to(device)
    true_scores, _true_probs, _true_out = full_attention(q, k, value)
    base_scores, full_scores, estimated_noise = make_score_estimates(true_scores, seed)
    fragility = fragility_from_base(base_scores, estimated_noise)
    assigned = assign_budgeted_bucket_policy(base_scores, fragility, target_dim)
    adaptive_scores = adaptive_scores_from_buckets(base_scores, full_scores, assigned)

    max_candidates = min(256, adaptive_scores.shape[1])
    candidate_scores, candidate_indices = adaptive_scores.topk(max_candidates, dim=1)
    assigned = assigned.clamp(max=max_candidates)

    # Build one V bank per query row.
    v_bank = value.unsqueeze(0).expand(value.shape[0], -1, -1).contiguous()
    pytorch_out = candidate_softmax_v_reference(candidate_scores, candidate_indices, v_bank, assigned)
    full_probs = torch.softmax(full_scores, dim=-1)
    full_out = full_probs @ value
    return candidate_scores, candidate_indices, v_bank, assigned, pytorch_out, full_out


def replay_one(trace: dict[str, Any], target_dim: float, seed: int, device: torch.device) -> dict[str, float | str]:
    candidate_scores, candidate_indices, v_bank, assigned, pytorch_out, full_out = prepare_trace_tensors(
        trace,
        target_dim,
        seed,
        device,
    )
    triton_out = candidate_softmax_v_triton(candidate_scores, candidate_indices, v_bank, assigned)
    diff = (triton_out - pytorch_out).abs()
    seq_len = int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", candidate_scores.shape[0])))
    return {
        "seq_len_bucket": seq_len_bucket(seq_len),
        "target_dim": float(target_dim),
        "num_rows": float(candidate_scores.shape[0]),
        "output_mse_vs_full": torch.mean((triton_out - full_out) ** 2).item(),
        "triton_vs_pytorch_output_max_error": diff.max().item(),
        "triton_vs_pytorch_output_mean_error": diff.mean().item(),
    }


def average(rows: list[dict[str, float | str]]) -> dict[str, float | str]:
    return {
        "seq_len_bucket": rows[0]["seq_len_bucket"],
        "target_dim": rows[0]["target_dim"],
        "num_traces": float(len(rows)),
        "num_rows": sum(float(r["num_rows"]) for r in rows),
        "output_mse_vs_full": sum(float(r["output_mse_vs_full"]) for r in rows) / len(rows),
        "triton_vs_pytorch_output_max_error": max(float(r["triton_vs_pytorch_output_max_error"]) for r in rows),
        "triton_vs_pytorch_output_mean_error": sum(float(r["triton_vs_pytorch_output_mean_error"]) for r in rows) / len(rows),
    }


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seq_len_bucket",
        "target_dim",
        "num_traces",
        "num_rows",
        "output_mse_vs_full",
        "triton_vs_pytorch_output_max_error",
        "triton_vs_pytorch_output_mean_error",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict[str, float | str]]) -> None:
    headers = ["bucket", "target", "traces", "rows", "mse_vs_full", "max_err", "mean_err"]
    print(" | ".join(f"{h:>12}" for h in headers))
    print("-" * (15 * len(headers)))
    for row in rows:
        print(
            f"{row['seq_len_bucket']:>12} | "
            f"{row['target_dim']:12.0f} | "
            f"{row['num_traces']:12.0f} | "
            f"{row['num_rows']:12.0f} | "
            f"{row['output_mse_vs_full']:12.6f} | "
            f"{row['triton_vs_pytorch_output_max_error']:12.6f} | "
            f"{row['triton_vs_pytorch_output_mean_error']:12.6f}"
        )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Triton output replay")
    payload = torch.load(args.trace_path, map_location="cpu")
    traces = payload["traces"][: args.max_traces]
    device = torch.device("cuda")

    summary = []
    for target_dim in TARGET_DIMS:
        rows = [replay_one(trace, target_dim, args.seed + idx, device) for idx, trace in enumerate(traces)]
        for bucket in ["<=128", "129-256", "257-512", ">512"]:
            bucket_rows = [row for row in rows if row["seq_len_bucket"] == bucket]
            if bucket_rows:
                summary.append(average(bucket_rows))

    write_csv(args.output, summary)
    print(f"Loaded {len(traces)} traces from {args.trace_path}")
    print_table(summary)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
