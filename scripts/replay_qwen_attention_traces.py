#!/usr/bin/env python3
"""Offline replay of captured Qwen attention traces with bucketed refinement."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.metrics import (
    attention_replay_metrics as metrics,
    bucket_fracs,
    candidate_adjusted_dim,
    full_attention,
)
from adaptive_sketch.policies import (
    adaptive_scores_from_buckets,
    assign_budgeted_bucket_policy,
    fragility_from_base,
    make_qwen_score_estimates as make_score_estimates,
    seq_len_bucket,
)

LONG_TRACE_PATH = Path("outputs/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt")
ARCHIVED_LONG_TRACE_PATH = Path("outputs/archive/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt")
SHORT_TRACE_PATH = Path("outputs/qwen_traces/qwen2_5_0_5b_attention_traces.pt")
ARCHIVED_SHORT_TRACE_PATH = Path("outputs/archive/qwen_traces/qwen2_5_0_5b_attention_traces.pt")
OUTPUT_PATH = Path("outputs/csvs/qwen_trace_replay_summary_long.csv")
TARGET_DIMS = (600.0, 650.0, 700.0)


def default_trace_path() -> Path:
    return LONG_TRACE_PATH if LONG_TRACE_PATH.exists() else (ARCHIVED_LONG_TRACE_PATH if ARCHIVED_LONG_TRACE_PATH.exists() else (SHORT_TRACE_PATH if SHORT_TRACE_PATH.exists() else ARCHIVED_SHORT_TRACE_PATH))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-sketch-dim", type=int, default=512)
    parser.add_argument("--extra-sketch-dim", type=int, default=512)
    args = parser.parse_args()
    if args.trace_path is None:
        args.trace_path = default_trace_path()
    return args


def replay_trace(trace: dict[str, Any], target_dim: float, seed: int) -> dict[str, float | int | str]:
    q = trace["q"].float()
    k = trace["k"].float()
    v = trace["v"].float()
    seq_len = int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", q.shape[0])))
    true_scores, true_probs, true_out = full_attention(q, k, v)
    base_scores, full_scores, estimated_noise = make_score_estimates(true_scores, seed)
    fragility = fragility_from_base(base_scores, estimated_noise)
    assigned = assign_budgeted_bucket_policy(base_scores, fragility, target_dim)
    adaptive_scores = adaptive_scores_from_buckets(base_scores, full_scores, assigned)

    base_top1, base_kl, base_mse = metrics(true_scores, true_probs, true_out, base_scores, v)
    full_top1, full_kl, full_mse = metrics(true_scores, true_probs, true_out, full_scores, v)
    adaptive_top1, adaptive_kl, adaptive_mse = metrics(true_scores, true_probs, true_out, adaptive_scores, v)
    fracs = bucket_fracs(assigned)
    return {
        "target_dim": target_dim,
        "seq_len_bucket": seq_len_bucket(seq_len),
        "actual_seq_len": float(seq_len),
        "candidate_dim": candidate_adjusted_dim(assigned),
        "base_top1_flip": base_top1,
        "full_top1_flip": full_top1,
        "adaptive_top1_flip": adaptive_top1,
        "base_attention_kl": base_kl,
        "full_attention_kl": full_kl,
        "adaptive_attention_kl": adaptive_kl,
        "base_output_mse": base_mse,
        "full_output_mse": full_mse,
        "adaptive_output_mse": adaptive_mse,
        **fracs,
    }


def average_rows(rows: list[dict[str, float | int | str]]) -> dict[str, float | str]:
    numeric_keys = [key for key in rows[0] if key != "seq_len_bucket"]
    out: dict[str, float | str] = {key: sum(float(row[key]) for row in rows) / len(rows) for key in numeric_keys}
    out["seq_len_bucket"] = str(rows[0]["seq_len_bucket"])
    out["num_traces"] = float(len(rows))
    return out


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seq_len_bucket",
        "target_dim",
        "num_traces",
        "actual_seq_len",
        "candidate_dim",
        "base_top1_flip",
        "full_top1_flip",
        "adaptive_top1_flip",
        "base_attention_kl",
        "full_attention_kl",
        "adaptive_attention_kl",
        "base_output_mse",
        "full_output_mse",
        "adaptive_output_mse",
        "frac_k0",
        "frac_k8",
        "frac_k32",
        "frac_k128",
        "frac_k256",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_table(rows: list[dict[str, float | str]]) -> None:
    headers = ["bucket", "target", "n", "avg_seq", "cand_dim", "top1_flip", "kl", "mse", "k0", "k8", "k32", "k128", "k256"]
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * (13 * len(headers)))
    for row in rows:
        print(
            f"{row['seq_len_bucket']:>10} | "
            f"{row['target_dim']:10.0f} | "
            f"{row['num_traces']:10.0f} | "
            f"{row['actual_seq_len']:10.1f} | "
            f"{row['candidate_dim']:10.2f} | "
            f"{row['adaptive_top1_flip']:10.4f} | "
            f"{row['adaptive_attention_kl']:10.6f} | "
            f"{row['adaptive_output_mse']:10.6f} | "
            f"{row['frac_k0']:10.3f} | "
            f"{row['frac_k8']:10.3f} | "
            f"{row['frac_k32']:10.3f} | "
            f"{row['frac_k128']:10.3f} | "
            f"{row['frac_k256']:10.3f}"
        )


def main() -> None:
    args = parse_args()
    payload = torch.load(args.trace_path, map_location="cpu")
    traces = payload["traces"]
    if not traces:
        raise ValueError(f"No traces found in {args.trace_path}")

    summary = []
    for target_dim in TARGET_DIMS:
        rows = [replay_trace(trace, target_dim, args.seed + idx) for idx, trace in enumerate(traces)]
        buckets = sorted({str(row["seq_len_bucket"]) for row in rows}, key=lambda x: ["<=128", "129-256", "257-512", ">512"].index(x))
        for bucket in buckets:
            bucket_rows = [row for row in rows if row["seq_len_bucket"] == bucket]
            summary.append(average_rows(bucket_rows))

    write_csv(args.output, summary)
    print(f"Loaded {len(traces)} traces from {args.trace_path}")
    print_table(summary)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
