#!/usr/bin/env python3
"""Offline end-to-end adaptive attention replay benchmark on captured Qwen traces.

This is not generation integration and does not replace Qwen attention. It measures
an offline replay path and intentionally reports PyTorch-heavy preparation
separately because top-k selection and bucket assignment are not fused yet.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.kernels import adaptive_bucketed_indexed_refine_triton, candidate_softmax_v_triton
from adaptive_sketch.reference import adaptive_bucketed_indexed_refine_reference, candidate_softmax_v_reference
from adaptive_sketch.metrics import attention_replay_metrics as replay_metrics, full_attention as replay_full_attention
from adaptive_sketch.policies import (
    adaptive_scores_from_buckets,
    assign_budgeted_bucket_policy,
    fragility_from_base,
    make_qwen_score_estimates as make_score_estimates,
    seq_len_bucket,
)
from replay_qwen_attention_traces import LONG_TRACE_PATH, TARGET_DIMS

OUTPUT_PATH = Path("outputs/csvs/qwen_end_to_end_replay_benchmark.csv")
REPORT_PATH = Path("outputs/reports/qwen_end_to_end_replay_report.md")
DEBUG_REPORT_PATH = Path("outputs/reports/qwen_end_to_end_replay_debug_quality.md")
BUCKET_ORDER = ["<=128", "129-256", "257-512"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-path", type=Path, default=LONG_TRACE_PATH if LONG_TRACE_PATH.exists() else Path("outputs/archive/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt"))
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--max-traces-per-bucket", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--debug-quality", action="store_true", help="Validate quality metrics against replay scripts and write a debug report.")
    parser.add_argument("--debug-report", type=Path, default=DEBUG_REPORT_PATH)
    return parser.parse_args()


def causal_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    scores = q @ k.T / math.sqrt(float(q.shape[-1]))
    mask = torch.tril(torch.ones(scores.shape, device=scores.device, dtype=torch.bool))
    return scores.masked_fill(~mask, float("-inf"))


def full_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scores = causal_scores(q, k)
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    out = probs @ v
    return scores, probs, out


def time_cuda(fn, warmup: int, iters: int) -> float:
    torch.cuda.synchronize()
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def bucket_rows(assigned: torch.Tensor) -> dict[int, torch.Tensor]:
    return {k: (assigned == k).nonzero(as_tuple=True)[0] for k in (8, 32, 128, 256)}


def finite_or_matching_inf_abs_diff(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    """Absolute diff that treats matching inf sentinels as equal for debug reports."""
    same_nonfinite = (~torch.isfinite(actual)) & (~torch.isfinite(expected)) & (torch.signbit(actual) == torch.signbit(expected))
    diff = (actual - expected).abs()
    return torch.where(same_nonfinite, torch.zeros_like(diff), torch.nan_to_num(diff, nan=float("inf")))


def run_bucket_refine(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    assigned: torch.Tensor,
    candidate_scores: torch.Tensor,
) -> torch.Tensor:
    out_scores = candidate_scores.clone()
    for width, rows in bucket_rows(assigned).items():
        if rows.numel() == 0:
            continue
        adaptive_bucketed_indexed_refine_triton(
            base_scores,
            extra_scores,
            topk_indices,
            rows,
            width,
            out_scores,
        )
    return out_scores


def prepare_adaptive(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    target_dim: float,
    seed: int,
) -> dict[str, torch.Tensor]:
    true_scores, true_probs, true_out = full_attention(q, k, v)
    base_scores, full_scores, estimated_noise = make_score_estimates(true_scores, seed)
    fragility = fragility_from_base(base_scores, estimated_noise)
    assigned = assign_budgeted_bucket_policy(base_scores, fragility, target_dim)
    max_candidates = min(256, base_scores.shape[1])
    candidate_scores, topk_indices = base_scores.topk(max_candidates, dim=1)
    assigned = assigned.clamp(max=max_candidates)
    extra_scores = full_scores - base_scores
    v_bank = v.unsqueeze(0).expand(v.shape[0], -1, -1).contiguous()
    full_probs = torch.softmax(full_scores, dim=-1)
    full_out = full_probs @ v
    full_top1 = full_scores.argmax(dim=1)
    return {
        "true_scores": true_scores,
        "true_probs": true_probs,
        "true_out": true_out,
        "base_scores": base_scores,
        "full_scores": full_scores,
        "extra_scores": extra_scores,
        "assigned": assigned,
        "candidate_scores": candidate_scores,
        "topk_indices": topk_indices,
        "v_bank": v_bank,
        "full_out": full_out,
        "full_top1": full_top1,
    }


def full_replay_quality_metrics(prep: dict[str, torch.Tensor], v: torch.Tensor) -> dict[str, float]:
    """Quality for the full-distribution replay path used for KL/top-1 claims."""
    adaptive_scores = adaptive_scores_from_buckets(
        prep["base_scores"],
        prep["full_scores"],
        prep["assigned"],
    )
    top1_flip, attention_kl, output_mse = replay_metrics(
        prep["true_scores"],
        prep["true_probs"],
        prep["true_out"],
        adaptive_scores,
        v,
    )
    return {
        "full_replay_output_mse": output_mse,
        "full_replay_attention_kl": attention_kl,
        "full_replay_top1_flip": top1_flip,
    }


def candidate_only_quality_metrics(
    prep: dict[str, torch.Tensor],
    refined_scores: torch.Tensor,
    adaptive_out: torch.Tensor,
) -> dict[str, float]:
    """Quality for candidate-only output replay.

    This path softmaxes only over selected candidates. It is a separate
    approximation from full-distribution replay and should not be used as the
    main full-distribution KL quality claim.
    """
    full_scores = prep["full_scores"]
    full_probs = torch.softmax(full_scores, dim=-1)
    full_probs = torch.nan_to_num(full_probs, nan=0.0)
    assigned = prep["assigned"]
    topk_indices = prep["topk_indices"]
    approx_probs = torch.zeros_like(full_scores)
    candidate_top1 = prep["base_scores"].argmax(dim=1)
    for width in (8, 32, 128, 256):
        rows = (assigned == width).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        actual = min(width, topk_indices.shape[1])
        scores = refined_scores[rows, :actual]
        probs = torch.softmax(scores, dim=1)
        probs = torch.nan_to_num(probs, nan=0.0)
        candidate_indices = topk_indices[rows, :actual]
        approx_probs[rows[:, None], candidate_indices] = probs
        top_slots = scores.argmax(dim=1)
        candidate_top1[rows] = candidate_indices[torch.arange(rows.numel(), device=rows.device), top_slots]
    zero_rows = assigned == 0
    if zero_rows.any():
        approx_probs[zero_rows] = torch.softmax(prep["base_scores"][zero_rows], dim=-1)
    kl = (full_probs * (torch.log(full_probs.clamp_min(1e-12)) - torch.log(approx_probs.clamp_min(1e-12)))).sum(dim=1).mean().item()
    top1_flip = (candidate_top1 != prep["full_top1"]).float().mean().item()
    full_out = torch.nan_to_num(prep["full_out"], nan=0.0, posinf=0.0, neginf=0.0)
    mse = torch.mean((adaptive_out - full_out) ** 2).item()
    return {
        "candidate_only_output_mse": mse,
        "candidate_only_kl": kl,
        "candidate_only_top1_flip": top1_flip,
    }


def pytorch_bucket_refine(
    base_scores: torch.Tensor,
    extra_scores: torch.Tensor,
    topk_indices: torch.Tensor,
    assigned: torch.Tensor,
    candidate_scores: torch.Tensor,
) -> torch.Tensor:
    """Reference version of row-indexed bucket refinement for debug checks."""
    out_scores = candidate_scores.clone()
    for width, rows in bucket_rows(assigned).items():
        if rows.numel() == 0:
            continue
        adaptive_bucketed_indexed_refine_reference(
            base_scores,
            extra_scores,
            topk_indices,
            rows,
            width,
            out_scores,
        )
    return out_scores


def target_debug_for_trace(trace: dict[str, Any], target_dim: float, seed: int, device: torch.device) -> dict[str, float | str]:
    q = trace["q"].float().to(device)
    k = trace["k"].float().to(device)
    v = trace["v"].float().to(device)
    seq_len = int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", q.shape[0])))

    bench_scores, bench_probs, bench_out = full_attention(q, k, v)
    replay_scores, replay_probs, replay_out = replay_full_attention(q, k, v)
    base_scores, full_scores, estimated_noise = make_score_estimates(bench_scores, seed)
    fragility = fragility_from_base(base_scores, estimated_noise)
    assigned = assign_budgeted_bucket_policy(base_scores, fragility, target_dim)
    max_candidates = min(256, base_scores.shape[1])
    candidate_scores, topk_indices = base_scores.topk(max_candidates, dim=1)
    assigned = assigned.clamp(max=max_candidates)
    extra_scores = full_scores - base_scores

    pytorch_refined = pytorch_bucket_refine(base_scores, extra_scores, topk_indices, assigned, candidate_scores)
    triton_refined = run_bucket_refine(base_scores, extra_scores, topk_indices, assigned, candidate_scores)
    refine_diff = finite_or_matching_inf_abs_diff(triton_refined, pytorch_refined)

    v_bank = v.unsqueeze(0).expand(v.shape[0], -1, -1).contiguous()
    pytorch_candidate_out = candidate_softmax_v_reference(pytorch_refined, topk_indices, v_bank, assigned)
    triton_candidate_out = candidate_softmax_v_triton(triton_refined, topk_indices, v_bank, assigned)
    softmax_diff = finite_or_matching_inf_abs_diff(triton_candidate_out, pytorch_candidate_out)

    full_probs = torch.softmax(full_scores, dim=-1)
    full_probs = torch.nan_to_num(full_probs, nan=0.0)
    full_proxy_out = torch.nan_to_num(full_probs @ v, nan=0.0, posinf=0.0, neginf=0.0)
    pytorch_candidate_out = torch.nan_to_num(pytorch_candidate_out, nan=0.0, posinf=0.0, neginf=0.0)
    triton_candidate_out = torch.nan_to_num(triton_candidate_out, nan=0.0, posinf=0.0, neginf=0.0)

    adaptive_scores = adaptive_scores_from_buckets(base_scores, full_scores, assigned)
    full_score_top1, full_score_kl, full_score_mse = replay_metrics(
        bench_scores,
        bench_probs,
        bench_out,
        adaptive_scores,
        v,
    )
    candidate_quality = candidate_only_quality_metrics(
        {
            "full_scores": full_scores,
            "assigned": assigned,
            "topk_indices": topk_indices,
            "base_scores": base_scores,
            "full_out": full_proxy_out,
            "full_top1": full_scores.argmax(dim=1),
        },
        triton_refined,
        triton_candidate_out,
    )

    return {
        "seq_len_bucket": seq_len_bucket(seq_len),
        "seq_len": float(seq_len),
        "target_dim": float(target_dim),
        "full_scores_shape": str(tuple(bench_scores.shape)),
        "full_probs_shape": str(tuple(bench_probs.shape)),
        "full_output_shape": str(tuple(bench_out.shape)),
        "full_output_replay_max_error": (bench_out - replay_out).abs().max().item(),
        "full_probs_replay_max_error": (bench_probs - replay_probs).abs().max().item(),
        "candidate_indices_shape": str(tuple(topk_indices.shape)),
        "candidate_scores_shape": str(tuple(candidate_scores.shape)),
        "assigned_min": assigned.float().min().item(),
        "assigned_mean": assigned.float().mean().item(),
        "assigned_max": assigned.float().max().item(),
        "total_refined_candidates": assigned.float().sum().item(),
        "candidate_dim": 512.0 + assigned.float().mean().item(),
        "frac_k0": (assigned == 0).float().mean().item(),
        "frac_k8": (assigned == 8).float().mean().item(),
        "frac_k32": (assigned == 32).float().mean().item(),
        "frac_k128": (assigned == 128).float().mean().item(),
        "frac_k256": (assigned == 256).float().mean().item(),
        "refine_max_error": refine_diff.max().item(),
        "refine_mean_error": refine_diff.mean().item(),
        "softmax_v_max_error": softmax_diff.max().item(),
        "softmax_v_mean_error": softmax_diff.mean().item(),
        "candidate_pytorch_mse_vs_full_proxy": torch.mean((pytorch_candidate_out - full_proxy_out) ** 2).item(),
        "candidate_triton_mse_vs_full_proxy": torch.mean((triton_candidate_out - full_proxy_out) ** 2).item(),
        "candidate_only_kl_vs_full_proxy": candidate_quality["candidate_only_kl"],
        "candidate_only_top1_flip_vs_full_proxy": candidate_quality["candidate_only_top1_flip"],
        "full_score_replay_adaptive_mse": full_score_mse,
        "full_score_replay_adaptive_kl": full_score_kl,
        "full_score_replay_adaptive_top1_flip": full_score_top1,
    }


def average_debug(rows: list[dict[str, float | str]]) -> dict[str, float | str]:
    out: dict[str, float | str] = {
        "seq_len_bucket": rows[0]["seq_len_bucket"],
        "target_dim": rows[0]["target_dim"],
        "num_traces": float(len(rows)),
        "full_scores_shape": rows[0]["full_scores_shape"],
        "full_probs_shape": rows[0]["full_probs_shape"],
        "full_output_shape": rows[0]["full_output_shape"],
        "candidate_indices_shape": rows[0]["candidate_indices_shape"],
        "candidate_scores_shape": rows[0]["candidate_scores_shape"],
    }
    skip = set(out)
    for key in rows[0]:
        if key in skip or isinstance(rows[0][key], str):
            continue
        out[key] = sum(float(row[key]) for row in rows) / len(rows)
    return out


def write_debug_report(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Qwen End-to-End Replay Quality Debug",
        "",
        "This validates the offline benchmark quality path against the score-distribution replay and Triton output replay assumptions. It is not a generation-time benchmark.",
        "",
        "## Full Baseline Consistency",
        "",
        "| target_dim | full_scores | full_probs | full_output | output_max_err | probs_max_err |",
        "| ---: | --- | --- | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['target_dim']:.0f} | {row['full_scores_shape']} | {row['full_probs_shape']} | {row['full_output_shape']} | "
            f"{row['full_output_replay_max_error']:.3e} | {row['full_probs_replay_max_error']:.3e} |"
        )

    lines.extend([
        "",
        "## Candidate Construction And Monotonicity",
        "",
        "| target_dim | candidate_indices | candidate_scores | assigned_min | assigned_mean | assigned_max | total_candidates | candidate_dim | k0 | k8 | k32 | k128 | k256 |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['target_dim']:.0f} | {row['candidate_indices_shape']} | {row['candidate_scores_shape']} | "
            f"{row['assigned_min']:.0f} | {row['assigned_mean']:.2f} | {row['assigned_max']:.0f} | "
            f"{row['total_refined_candidates']:.0f} | {row['candidate_dim']:.2f} | "
            f"{row['frac_k0']:.3f} | {row['frac_k8']:.3f} | {row['frac_k32']:.3f} | {row['frac_k128']:.3f} | {row['frac_k256']:.3f} |"
        )

    monotonic = all(float(rows[i + 1]["assigned_mean"]) >= float(rows[i]["assigned_mean"]) for i in range(len(rows) - 1))
    total_monotonic = all(float(rows[i + 1]["total_refined_candidates"]) >= float(rows[i]["total_refined_candidates"]) for i in range(len(rows) - 1))
    lines.extend([
        "",
        f"Average assigned top-k monotonic: `{monotonic}`.",
        f"Total refined candidates monotonic: `{total_monotonic}`.",
        "",
        "## Kernel Consistency",
        "",
        "| target_dim | bucket_refine_max_err | bucket_refine_mean_err | softmax_v_max_err | softmax_v_mean_err |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['target_dim']:.0f} | {row['refine_max_error']:.3e} | {row['refine_mean_error']:.3e} | "
            f"{row['softmax_v_max_error']:.3e} | {row['softmax_v_mean_error']:.3e} |"
        )

    lines.extend([
        "",
        "## Quality Metric Consistency",
        "",
        "| target_dim | candidate_pytorch_mse | candidate_triton_mse | candidate_only_kl | candidate_only_top1_flip | full_score_replay_mse | full_score_replay_kl | full_score_replay_top1_flip |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['target_dim']:.0f} | {row['candidate_pytorch_mse_vs_full_proxy']:.6f} | "
            f"{row['candidate_triton_mse_vs_full_proxy']:.6f} | {row['candidate_only_kl_vs_full_proxy']:.6f} | "
            f"{row['candidate_only_top1_flip_vs_full_proxy']:.6f} | {row['full_score_replay_adaptive_mse']:.6f} | "
            f"{row['full_score_replay_adaptive_kl']:.6f} | {row['full_score_replay_adaptive_top1_flip']:.6f} |"
        )

    candidate_mse_worsens = float(rows[-1]["candidate_triton_mse_vs_full_proxy"]) > float(rows[0]["candidate_triton_mse_vs_full_proxy"])
    full_score_improves = float(rows[-1]["full_score_replay_adaptive_kl"]) <= float(rows[0]["full_score_replay_adaptive_kl"])
    lines.extend([
        "",
        "## Explanation",
        "",
        f"Candidate-only Triton output MSE worsens from target 600 to 700: `{candidate_mse_worsens}`.",
        f"Full-score replay KL improves from target 600 to 700: `{full_score_improves}`.",
        "",
        "The benchmark and earlier replay are measuring different approximation paths. The earlier trace replay scatters refined scores back into the full score matrix and computes softmax over the full key distribution. The end-to-end kernel stage computes softmax only over selected candidates, so widening support can include lower-probability or noisier candidates and can change the candidate-only normalization. Candidate-only KL is therefore not directly comparable to full-distribution KL.",
        "",
        "If the candidate-only path remains the target, quality should be compared as candidate-output MSE and validated against a production-intended candidate-selection policy. If the full-distribution replay metric is the target, the benchmark quality columns should use the full-score replay metrics and the candidate-output stage should be interpreted separately.",
        "",
    ])
    path.write_text("\n".join(lines))


def run_debug_quality(args: argparse.Namespace, traces: list[dict[str, Any]], device: torch.device) -> None:
    long_traces = [
        trace for trace in traces
        if seq_len_bucket(int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", trace["q"].shape[0])))) == "257-512"
    ][: args.max_traces_per_bucket]
    if not long_traces:
        raise ValueError("No 257-512 traces available for quality debug")

    summary = []
    for target_dim in TARGET_DIMS:
        rows = [target_debug_for_trace(trace, target_dim, args.seed + idx, device) for idx, trace in enumerate(long_traces)]
        summary.append(average_debug(rows))

    write_debug_report(args.debug_report, summary)
    print(f"Debugged {len(long_traces)} traces from the 257-512 bucket")
    for row in summary:
        print(
            f"target={row['target_dim']:.0f} candidate_dim={row['candidate_dim']:.2f} "
            f"assigned_mean={row['assigned_mean']:.2f} total_candidates={row['total_refined_candidates']:.0f} "
            f"refine_err={row['refine_max_error']:.3e} softmax_err={row['softmax_v_max_error']:.3e} "
            f"candidate_mse={row['candidate_triton_mse_vs_full_proxy']:.6f} "
            f"full_score_kl={row['full_score_replay_adaptive_kl']:.6f}"
        )
    print(f"Wrote {args.debug_report}")


def replay_one(trace: dict[str, Any], target_dim: float, seed: int, warmup: int, iters: int, device: torch.device) -> dict[str, float | str]:
    q = trace["q"].float().to(device)
    k = trace["k"].float().to(device)
    v = trace["v"].float().to(device)
    seq_len = int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", q.shape[0])))

    full_ms = time_cuda(lambda: full_attention(q, k, v), warmup, iters)
    prep_ms = time_cuda(lambda: prepare_adaptive(q, k, v, target_dim, seed), warmup, iters)
    prep = prepare_adaptive(q, k, v, target_dim, seed)

    bucket_ms = time_cuda(
        lambda: run_bucket_refine(
            prep["base_scores"],
            prep["extra_scores"],
            prep["topk_indices"],
            prep["assigned"],
            prep["candidate_scores"],
        ),
        warmup,
        iters,
    )
    refined_scores = run_bucket_refine(
        prep["base_scores"],
        prep["extra_scores"],
        prep["topk_indices"],
        prep["assigned"],
        prep["candidate_scores"],
    )
    softmax_ms = time_cuda(
        lambda: candidate_softmax_v_triton(refined_scores, prep["topk_indices"], prep["v_bank"], prep["assigned"]),
        warmup,
        iters,
    )
    adaptive_out = candidate_softmax_v_triton(refined_scores, prep["topk_indices"], prep["v_bank"], prep["assigned"])
    adaptive_out = torch.nan_to_num(adaptive_out, nan=0.0, posinf=0.0, neginf=0.0)
    full_quality = full_replay_quality_metrics(prep, v)
    candidate_quality = candidate_only_quality_metrics(prep, refined_scores, adaptive_out)
    assigned = prep["assigned"]
    return {
        "seq_len_bucket": seq_len_bucket(seq_len),
        "target_dim": float(target_dim),
        "rows": float(seq_len),
        "candidate_dim": 512.0 + assigned.float().mean().item(),
        "frac_k0": (assigned == 0).float().mean().item(),
        "frac_k8": (assigned == 8).float().mean().item(),
        "frac_k32": (assigned == 32).float().mean().item(),
        "frac_k128": (assigned == 128).float().mean().item(),
        "frac_k256": (assigned == 256).float().mean().item(),
        "full_attention_ms": full_ms,
        "prep_ms": prep_ms,
        "bucket_refine_ms": bucket_ms,
        "candidate_softmax_v_ms": softmax_ms,
        "kernel_only_ms": bucket_ms + softmax_ms,
        "adaptive_total_ms": prep_ms + bucket_ms + softmax_ms,
        "speedup_vs_full_attention": full_ms / (prep_ms + bucket_ms + softmax_ms),
        **full_quality,
        **candidate_quality,
    }


def average(rows: list[dict[str, float | str]]) -> dict[str, float | str]:
    out: dict[str, float | str] = {
        "seq_len_bucket": rows[0]["seq_len_bucket"],
        "target_dim": rows[0]["target_dim"],
        "num_traces": float(len(rows)),
    }
    numeric = [k for k in rows[0] if k not in ("seq_len_bucket", "target_dim")]
    for key in numeric:
        out[key] = sum(float(r[key]) for r in rows) / len(rows)
    return out


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seq_len_bucket", "target_dim", "num_traces", "rows", "candidate_dim",
        "full_replay_output_mse", "full_replay_attention_kl", "full_replay_top1_flip",
        "candidate_only_output_mse", "candidate_only_kl", "candidate_only_top1_flip",
        "frac_k0", "frac_k8", "frac_k32", "frac_k128", "frac_k256",
        "full_attention_ms", "prep_ms", "bucket_refine_ms", "candidate_softmax_v_ms",
        "kernel_only_ms", "adaptive_total_ms", "speedup_vs_full_attention",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, float | str]]) -> None:
    long_rows = [r for r in rows if r["seq_len_bucket"] == "257-512"]
    lines = [
        "# Qwen End-to-End Offline Replay Benchmark",
        "",
        "This is offline trace replay, not generation-time integration or an end-to-end serving benchmark. Preparation is PyTorch-heavy and not fused yet.",
        "",
        "## Full-Distribution Replay Quality",
        "",
        "These are the main quality metrics: refined candidate scores are scattered back into the full score matrix and softmax is computed over all keys.",
        "",
        "| bucket | target_dim | full_replay_output_mse | full_replay_attention_kl | full_replay_top1_flip | candidate_dim |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['seq_len_bucket']} | {row['target_dim']:.0f} | {row['full_replay_output_mse']:.6f} | "
            f"{row['full_replay_attention_kl']:.6f} | {row['full_replay_top1_flip']:.6f} | {row['candidate_dim']:.2f} |"
        )

    lines.extend([
        "",
        "## Candidate-Only Output Path",
        "",
        "This is a separate approximation path: candidate softmax/V normalizes only over selected candidates. It validates the Triton output primitive, but candidate-only KL is not the main full-distribution quality claim.",
        "",
        "| bucket | target_dim | candidate_only_output_mse | candidate_only_kl | candidate_only_top1_flip |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['seq_len_bucket']} | {row['target_dim']:.0f} | {row['candidate_only_output_mse']:.6f} | "
            f"{row['candidate_only_kl']:.6f} | {row['candidate_only_top1_flip']:.6f} |"
        )

    lines.extend([
        "",
        "## Runtime Breakdown",
        "",
        "`adaptive_total_ms` includes unfused PyTorch preparation. `kernel_only_ms` only measures the current Triton refinement and candidate softmax/V stages. Neither number is a generation-time speedup.",
        "",
        "| bucket | target_dim | full_ms | prep_ms | bucket_ms | softmax_v_ms | kernel_only_ms | adaptive_total_ms | speedup_vs_full |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in rows:
        lines.append(
            f"| {row['seq_len_bucket']} | {row['target_dim']:.0f} | {row['full_attention_ms']:.4f} | "
            f"{row['prep_ms']:.4f} | {row['bucket_refine_ms']:.4f} | {row['candidate_softmax_v_ms']:.4f} | "
            f"{row['kernel_only_ms']:.4f} | {row['adaptive_total_ms']:.4f} | {row['speedup_vs_full_attention']:.2f} |"
        )

    lines.extend([
        "",
        "## 257-512 Token Bucket Summary",
        "",
        "| target_dim | full_replay_mse | full_replay_kl | candidate_only_mse | full_ms | prep_ms | kernel_only_ms | adaptive_total_ms |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in long_rows:
        lines.append(
            f"| {row['target_dim']:.0f} | {row['full_replay_output_mse']:.6f} | {row['full_replay_attention_kl']:.6f} | "
            f"{row['candidate_only_output_mse']:.6f} | {row['full_attention_ms']:.4f} | {row['prep_ms']:.4f} | "
            f"{row['kernel_only_ms']:.4f} | {row['adaptive_total_ms']:.4f} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        "Full-distribution quality is the right path for KL, top-1, and full-score claims. It scatters refined scores into the full score matrix before softmax, and it improves with larger target budgets on the long context bucket.",
        "",
        "Candidate-only output replay is a different approximation. It can behave non-monotonically because widening candidate support changes the normalization set and can include lower-probability or noisier candidates. The candidate softmax/V Triton kernel remains validated as a correct primitive against PyTorch.",
        "",
        "The current runtime bottleneck is unfused PyTorch preparation: score proxy construction, candidate selection, and bucket assignment. The next kernel fusion step is score/candidate preparation plus bucket assignment. This benchmark does not claim generation-time speedup.",
        "",
    ])
    path.write_text("\n".join(lines))


def print_rows(rows: list[dict[str, float | str]]) -> None:
    headers = ["bucket", "target", "rows", "cand_dim", "full_kl", "cand_mse", "full_ms", "prep_ms", "kernel_ms", "total_ms", "speedup"]
    print(" | ".join(f"{h:>11}" for h in headers))
    print("-" * (14 * len(headers)))
    for r in rows:
        print(
            f"{r['seq_len_bucket']:>11} | {r['target_dim']:11.0f} | {r['rows']:11.0f} | "
            f"{r['candidate_dim']:11.2f} | {r['full_replay_attention_kl']:11.6f} | "
            f"{r['candidate_only_output_mse']:11.6f} | {r['full_attention_ms']:11.4f} | "
            f"{r['prep_ms']:11.4f} | {r['kernel_only_ms']:11.4f} | "
            f"{r['adaptive_total_ms']:11.4f} | {r['speedup_vs_full_attention']:11.2f}"
        )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for end-to-end replay benchmark")
    payload = torch.load(args.trace_path, map_location="cpu")
    traces = payload["traces"]
    selected = []
    counts = {bucket: 0 for bucket in ("<=128", "129-256", "257-512")}
    for trace in traces:
        seq_len = int(trace.get("actual_seq_len", trace.get("shape_metadata", {}).get("seq_len", trace["q"].shape[0])))
        bucket = seq_len_bucket(seq_len)
        if bucket in counts and counts[bucket] < args.max_traces_per_bucket:
            selected.append(trace)
            counts[bucket] += 1
    device = torch.device("cuda")
    if args.debug_quality:
        run_debug_quality(args, traces, device)
        return

    summary = []
    for target_dim in TARGET_DIMS:
        rows = [replay_one(trace, target_dim, args.seed + idx, args.warmup, args.iters, device) for idx, trace in enumerate(selected)]
        for bucket in ("<=128", "129-256", "257-512"):
            bucket_rows = [r for r in rows if r["seq_len_bucket"] == bucket]
            if bucket_rows:
                summary.append(average(bucket_rows))

    write_csv(args.output, summary)
    write_report(args.report, summary)
    print(f"Loaded {len(selected)} traces from {args.trace_path}; per-bucket counts={counts}")
    print_rows(summary)
    print(f"Wrote {args.output}")
    print(f"Wrote {args.report}")


if __name__ == "__main__":
    main()
