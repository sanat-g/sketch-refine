#!/usr/bin/env python3
"""Synthetic quality-cost simulation for adaptive sketch refinement.

This is a small CPU-friendly simulation of TurboQuant-style scoring behavior.
It does not load a model or implement full attention; it compares noisy score
estimates under base, full, and fragility-gated adaptive sketch refinement.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_sketch.metrics import attention_kl, gap_recovered, top1_flip_rate
from adaptive_sketch.policies import assign_dynamic_topk
from adaptive_sketch.reference import fragility_gate_reference


def parse_csv_ints(value: str) -> list[int]:
    """Parse a comma-separated integer list."""
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_csv_floats(value: str) -> list[float]:
    """Parse a comma-separated float list."""
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Recommended top-k stress config:\n"
            "  python scripts/run_synthetic_adaptive.py --sweep "
            "--num-rows 2048 --num-keys 512 "
            "--top-k-values 8,16,32,64,128 "
            "--threshold-values 0.5,0.75,1.0,1.25,1.5,2.0"
        ),
    )
    parser.add_argument("--num-rows", type=int, default=4096)
    parser.add_argument("--num-keys", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--base-sketch-dim", type=int, default=512)
    parser.add_argument("--extra-sketch-dim", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--dynamic-topk", action="store_true")
    parser.add_argument("--dynamic-topk-distribution-aware", action="store_true")
    parser.add_argument("--kl-policy-sweep", action="store_true")
    parser.add_argument("--bucket-policy-sweep", action="store_true")
    parser.add_argument("--mass-threshold", type=float, default=0.80)
    parser.add_argument("--top-k-values", type=str, default="4,8,16,32,64")
    parser.add_argument("--threshold-values", type=str, default="0.5,0.75,1.0,1.25,1.5,2.0")
    return parser.parse_args()


def make_true_scores(num_rows: int, num_keys: int, generator: torch.Generator) -> torch.Tensor:
    """Create true logits of shape ``[num_rows, num_keys]`` with controlled margins."""
    scores = torch.randn(num_rows, num_keys, generator=generator) * 0.25 - 0.5
    top1_idx = torch.randint(num_keys, (num_rows,), generator=generator)
    offsets = torch.randint(1, num_keys, (num_rows,), generator=generator)
    top2_idx = (top1_idx + offsets) % num_keys

    fragile_rows = torch.rand(num_rows, generator=generator) < 0.45
    small_margins = 0.02 + 0.12 * torch.rand(num_rows, generator=generator)
    large_margins = 0.45 + 1.10 * torch.rand(num_rows, generator=generator)
    margins = torch.where(fragile_rows, small_margins, large_margins)

    top2_values = 1.0 + 0.50 * torch.rand(num_rows, generator=generator)
    cap = top2_values[:, None] - (0.20 + 0.50 * torch.rand(num_rows, 1, generator=generator))
    scores = torch.minimum(scores, cap)

    rows = torch.arange(num_rows)
    scores[rows, top2_idx] = top2_values
    scores[rows, top1_idx] = top2_values + margins
    return scores


def make_score_estimates(
    true_scores: torch.Tensor,
    base_sketch_dim: int,
    extra_sketch_dim: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(base_scores, full_scores, estimated_noise)`` for ``[N, K]`` scores."""
    num_rows = true_scores.shape[0]
    estimated_noise = 0.16 + 0.30 * torch.rand(num_rows, generator=generator)
    base_noise = torch.randn(true_scores.shape, generator=generator) * estimated_noise[:, None]

    full_sketch_dim = base_sketch_dim + extra_sketch_dim
    full_noise_scale = math.sqrt(base_sketch_dim / full_sketch_dim)

    base_scores = true_scores + base_noise
    full_scores = true_scores + base_noise * full_noise_scale
    return base_scores, full_scores, estimated_noise


def adaptive_refine_topk(
    base_scores: torch.Tensor,
    full_scores: torch.Tensor,
    refine_mask: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Use full scores only for base top-k candidates on refined rows."""
    top_k = min(top_k, base_scores.shape[1])
    adaptive_scores = base_scores.clone()
    topk_idx = base_scores.topk(top_k, dim=1).indices
    current_topk = adaptive_scores.gather(1, topk_idx)
    full_topk = full_scores.gather(1, topk_idx)
    refined_topk = torch.where(refine_mask[:, None], full_topk, current_topk)
    adaptive_scores.scatter_(1, topk_idx, refined_topk)
    return adaptive_scores


def dynamic_refine_topk(
    base_scores: torch.Tensor,
    full_scores: torch.Tensor,
    assigned_top_k: torch.Tensor,
) -> torch.Tensor:
    """Use full scores for a row-specific number of base top-k candidates.

    Args:
        base_scores: Tensor of shape ``[N, num_keys]`` with base sketch scores.
        full_scores: Tensor of shape ``[N, num_keys]`` with lower-noise full scores.
        assigned_top_k: Integer tensor of shape ``[N]`` with candidate counts per row.

    Returns:
        Tensor of shape ``[N, num_keys]``. Rows with assigned width 0 are unchanged;
        other rows refine only their base-score top candidates up to that width.
    """
    adaptive_scores = base_scores.clone()
    for top_k in sorted(int(k) for k in assigned_top_k.unique().tolist() if int(k) > 0):
        row_mask = assigned_top_k == top_k
        row_idx = row_mask.nonzero(as_tuple=True)[0]
        if row_idx.numel() == 0:
            continue
        actual_top_k = min(top_k, base_scores.shape[1])
        base_rows = base_scores[row_idx]
        full_rows = full_scores[row_idx]
        topk_idx = base_rows.topk(actual_top_k, dim=1).indices
        adaptive_scores[row_idx[:, None], topk_idx] = full_rows.gather(1, topk_idx)
    return adaptive_scores


def write_csv(path: Path, rows: list[dict[str, float | int | str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_dataset(args: argparse.Namespace) -> dict[str, torch.Tensor | float]:
    """Generate one synthetic dataset and reusable base/full metrics."""
    generator = torch.Generator().manual_seed(args.seed)
    true_scores = make_true_scores(args.num_rows, args.num_keys, generator)
    base_scores, full_scores, estimated_noise = make_score_estimates(
        true_scores,
        args.base_sketch_dim,
        args.extra_sketch_dim,
        generator,
    )
    base_top2 = base_scores.topk(2, dim=1).values

    return {
        "true_scores": true_scores,
        "base_scores": base_scores,
        "full_scores": full_scores,
        "estimated_noise": estimated_noise,
        "top1_base": base_top2[:, 0],
        "top2_base": base_top2[:, 1],
        "base_top1_flip": top1_flip_rate(true_scores, base_scores),
        "full_top1_flip": top1_flip_rate(true_scores, full_scores),
        "base_attention_kl": attention_kl(true_scores, base_scores),
        "full_attention_kl": attention_kl(true_scores, full_scores),
    }


def run_once(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
    top_k: int,
    threshold: float,
) -> dict[str, float | int]:
    """Run one adaptive configuration on a prepared synthetic dataset."""
    num_rows = int(args.num_rows)
    q_norm = torch.ones(num_rows)
    residual_norm = data["estimated_noise"] * math.sqrt(float(args.base_sketch_dim))
    _, refine_mask = fragility_gate_reference(
        data["top1_base"],
        data["top2_base"],
        q_norm,
        residual_norm,
        threshold,
        sketch_dim=args.base_sketch_dim,
    )
    actual_top_k = min(top_k, args.num_keys)
    adaptive_scores = adaptive_refine_topk(
        data["base_scores"],
        data["full_scores"],
        refine_mask,
        actual_top_k,
    )

    adaptive_top1_flip = top1_flip_rate(data["true_scores"], adaptive_scores)
    adaptive_attention_kl = attention_kl(data["true_scores"], adaptive_scores)
    refinement_fraction = refine_mask.float().mean().item()
    effective_dim_row = args.base_sketch_dim + refinement_fraction * args.extra_sketch_dim
    effective_dim_candidate_adjusted = (
        args.base_sketch_dim
        + refinement_fraction * args.extra_sketch_dim * (actual_top_k / args.num_keys)
    )

    base_top1_flip = float(data["base_top1_flip"])
    full_top1_flip = float(data["full_top1_flip"])
    base_attention_kl = float(data["base_attention_kl"])
    full_attention_kl = float(data["full_attention_kl"])

    return {
        "top_k": int(actual_top_k),
        "num_keys": int(args.num_keys),
        "threshold": float(threshold),
        "refinement_fraction": refinement_fraction,
        "effective_dim_row": effective_dim_row,
        "effective_dim_candidate_adjusted": effective_dim_candidate_adjusted,
        "base_top1_flip": base_top1_flip,
        "full_top1_flip": full_top1_flip,
        "adaptive_top1_flip": adaptive_top1_flip,
        "base_attention_kl": base_attention_kl,
        "full_attention_kl": full_attention_kl,
        "adaptive_attention_kl": adaptive_attention_kl,
        "top1_gap_rec_%": gap_recovered(base_top1_flip, full_top1_flip, adaptive_top1_flip),
        "kl_gap_rec_%": gap_recovered(base_attention_kl, full_attention_kl, adaptive_attention_kl),
    }


def run_dynamic_once(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
) -> dict[str, float | int | str]:
    """Run dynamic candidate-width refinement on a prepared synthetic dataset."""
    num_rows = int(args.num_rows)
    q_norm = torch.ones(num_rows)
    residual_norm = data["estimated_noise"] * math.sqrt(float(args.base_sketch_dim))
    fragility, _ = fragility_gate_reference(
        data["top1_base"],
        data["top2_base"],
        q_norm,
        residual_norm,
        threshold=1.0,
        sketch_dim=args.base_sketch_dim,
    )
    assigned_top_k = assign_dynamic_topk(fragility, args.num_keys)
    dynamic_scores = dynamic_refine_topk(data["base_scores"], data["full_scores"], assigned_top_k)

    dynamic_top1_flip = top1_flip_rate(data["true_scores"], dynamic_scores)
    dynamic_attention_kl = attention_kl(data["true_scores"], dynamic_scores)
    refinement_fraction = (assigned_top_k > 0).float().mean().item()
    average_assigned_top_k = assigned_top_k.float().mean().item()
    candidate_adjusted_dim = (
        args.base_sketch_dim
        + args.extra_sketch_dim * (average_assigned_top_k / args.num_keys)
    )

    base_top1_flip = float(data["base_top1_flip"])
    full_top1_flip = float(data["full_top1_flip"])
    base_attention_kl = float(data["base_attention_kl"])
    full_attention_kl = float(data["full_attention_kl"])

    return {
        "mode": "dynamic_topk",
        "num_keys": int(args.num_keys),
        "refinement_fraction": refinement_fraction,
        "average_assigned_top_k": average_assigned_top_k,
        "candidate_adjusted_dim": candidate_adjusted_dim,
        "base_top1_flip": base_top1_flip,
        "full_top1_flip": full_top1_flip,
        "dynamic_top1_flip": dynamic_top1_flip,
        "base_attention_kl": base_attention_kl,
        "full_attention_kl": full_attention_kl,
        "dynamic_attention_kl": dynamic_attention_kl,
        "top1_gap_rec_%": gap_recovered(base_top1_flip, full_top1_flip, dynamic_top1_flip),
        "kl_gap_rec_%": gap_recovered(base_attention_kl, full_attention_kl, dynamic_attention_kl),
    }


def assign_distribution_dynamic_topk(
    base_scores: torch.Tensor,
    fragility: torch.Tensor,
    mass_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
    """Assign candidate widths from fragility and base attention mass concentration."""
    num_keys = base_scores.shape[1]
    base_probs = torch.softmax(base_scores, dim=1)
    entropy = -(base_probs * torch.log(base_probs.clamp_min(1e-12))).sum(dim=1)
    top1_prob = base_probs.max(dim=1).values

    max_k = min(256, num_keys)
    sorted_probs = base_probs.topk(max_k, dim=1).values
    cumsum = sorted_probs.cumsum(dim=1)

    def mass_at(k: int) -> torch.Tensor:
        actual_k = min(k, num_keys)
        return cumsum[:, actual_k - 1]

    top8_mass = mass_at(8)
    top32_mass = mass_at(32)
    top128_mass = mass_at(128)

    assigned_top_k = torch.zeros_like(fragility, dtype=torch.long)
    active = fragility >= 0.75
    assigned_top_k[active & (top8_mass >= mass_threshold)] = min(8, num_keys)
    assigned_top_k[active & (top8_mass < mass_threshold) & (top32_mass >= mass_threshold)] = min(32, num_keys)
    assigned_top_k[active & (top32_mass < mass_threshold) & (top128_mass >= mass_threshold)] = min(128, num_keys)
    assigned_top_k[active & (top128_mass < mass_threshold)] = min(256, num_keys)

    masses = {8: top8_mass, 32: top32_mass, 128: top128_mass}
    return assigned_top_k, entropy, top1_prob, masses


def run_distribution_dynamic_once(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
) -> dict[str, float | int | str]:
    """Run distribution-aware dynamic candidate-width refinement."""
    num_rows = int(args.num_rows)
    q_norm = torch.ones(num_rows)
    residual_norm = data["estimated_noise"] * math.sqrt(float(args.base_sketch_dim))
    fragility, _ = fragility_gate_reference(
        data["top1_base"],
        data["top2_base"],
        q_norm,
        residual_norm,
        threshold=1.0,
        sketch_dim=args.base_sketch_dim,
    )
    assigned_top_k, entropy, top1_prob, masses = assign_distribution_dynamic_topk(
        data["base_scores"],
        fragility,
        args.mass_threshold,
    )
    dynamic_scores = dynamic_refine_topk(data["base_scores"], data["full_scores"], assigned_top_k)

    distribution_top1_flip = top1_flip_rate(data["true_scores"], dynamic_scores)
    distribution_attention_kl = attention_kl(data["true_scores"], dynamic_scores)
    refinement_fraction = (assigned_top_k > 0).float().mean().item()
    average_assigned_top_k = assigned_top_k.float().mean().item()
    candidate_adjusted_dim = (
        args.base_sketch_dim
        + args.extra_sketch_dim * (average_assigned_top_k / args.num_keys)
    )

    base_top1_flip = float(data["base_top1_flip"])
    full_top1_flip = float(data["full_top1_flip"])
    base_attention_kl = float(data["base_attention_kl"])
    full_attention_kl = float(data["full_attention_kl"])

    return {
        "mode": "distribution_dynamic_topk",
        "num_keys": int(args.num_keys),
        "mass_threshold": float(args.mass_threshold),
        "refinement_fraction": refinement_fraction,
        "average_assigned_top_k": average_assigned_top_k,
        "candidate_adjusted_dim": candidate_adjusted_dim,
        "mean_entropy": entropy.mean().item(),
        "mean_top1_prob": top1_prob.mean().item(),
        "mean_top8_mass": masses[8].mean().item(),
        "mean_top32_mass": masses[32].mean().item(),
        "mean_top128_mass": masses[128].mean().item(),
        "base_top1_flip": base_top1_flip,
        "full_top1_flip": full_top1_flip,
        "distribution_top1_flip": distribution_top1_flip,
        "base_attention_kl": base_attention_kl,
        "full_attention_kl": full_attention_kl,
        "distribution_attention_kl": distribution_attention_kl,
        "top1_gap_rec_%": gap_recovered(base_top1_flip, full_top1_flip, distribution_top1_flip),
        "kl_gap_rec_%": gap_recovered(base_attention_kl, full_attention_kl, distribution_attention_kl),
    }


def single_run_rows(args: argparse.Namespace, result: dict[str, float | int]) -> list[dict[str, float | str]]:
    """Format one adaptive result as the original three-row summary."""
    return [
        {
            "mode": "base_512",
            "effective_sketch_dim": float(args.base_sketch_dim),
            "refinement_fraction": 0.0,
            "top1_flip_rate": result["base_top1_flip"],
            "attention_kl": result["base_attention_kl"],
            "top1_gap_recovered_pct": 0.0,
            "kl_gap_recovered_pct": 0.0,
        },
        {
            "mode": "full_1024",
            "effective_sketch_dim": float(args.base_sketch_dim + args.extra_sketch_dim),
            "refinement_fraction": 1.0,
            "top1_flip_rate": result["full_top1_flip"],
            "attention_kl": result["full_attention_kl"],
            "top1_gap_recovered_pct": 100.0,
            "kl_gap_recovered_pct": 100.0,
        },
        {
            "mode": "adaptive",
            "effective_sketch_dim": result["effective_dim_row"],
            "refinement_fraction": result["refinement_fraction"],
            "top1_flip_rate": result["adaptive_top1_flip"],
            "attention_kl": result["adaptive_attention_kl"],
            "top1_gap_recovered_pct": result["top1_gap_rec_%"],
            "kl_gap_recovered_pct": result["kl_gap_rec_%"],
        },
    ]


def print_summary(rows: list[dict[str, float | str]]) -> None:
    headers = [
        "mode",
        "effective_dim",
        "refine_frac",
        "top1_flip",
        "attention_kl",
        "top1_gap_rec_%",
        "kl_gap_rec_%",
    ]
    print(" | ".join(f"{h:>15}" for h in headers))
    print("-" * (18 * len(headers)))
    for row in rows:
        print(
            f"{row['mode']:>15} | "
            f"{row['effective_sketch_dim']:15.2f} | "
            f"{row['refinement_fraction']:15.4f} | "
            f"{row['top1_flip_rate']:15.4f} | "
            f"{row['attention_kl']:15.6f} | "
            f"{row['top1_gap_recovered_pct']:15.2f} | "
            f"{row['kl_gap_recovered_pct']:15.2f}"
        )


def print_sweep_best(rows: list[dict[str, float | int]]) -> None:
    """Print constrained best sweep rows."""
    checks = [
        ("best top1 recovery under candidate_adjusted_dim <= 600", "top1_gap_rec_%", 600.0),
        ("best top1 recovery under candidate_adjusted_dim <= 650", "top1_gap_rec_%", 650.0),
        ("best KL recovery under candidate_adjusted_dim <= 650", "kl_gap_rec_%", 650.0),
        ("best KL recovery under candidate_adjusted_dim <= 700", "kl_gap_rec_%", 700.0),
    ]
    print("\nBest sweep configurations")
    for label, metric, max_dim in checks:
        candidates = [row for row in rows if float(row["effective_dim_candidate_adjusted"]) <= max_dim]
        if not candidates:
            print(f"{label}: no rows")
            continue
        best = max(candidates, key=lambda row: float(row[metric]))
        print(
            f"{label}: top_k={best['top_k']}, threshold={best['threshold']:.2f}, "
            f"row_dim={best['effective_dim_row']:.2f}, "
            f"candidate_dim={best['effective_dim_candidate_adjusted']:.2f}, "
            f"refine_frac={best['refinement_fraction']:.4f}, "
            f"top1_gap_rec={best['top1_gap_rec_%']:.2f}%, kl_gap_rec={best['kl_gap_rec_%']:.2f}%, "
            f"adaptive_top1_flip={best['adaptive_top1_flip']:.4f}, "
            f"adaptive_kl={best['adaptive_attention_kl']:.6f}"
        )


def run_single(args: argparse.Namespace) -> None:
    data = make_dataset(args)
    result = run_once(args, data, args.top_k, args.threshold)
    rows = single_run_rows(args, result)

    print(
        f"Synthetic adaptive sketch simulation: rows={args.num_rows}, keys={args.num_keys}, "
        f"top_k={min(args.top_k, args.num_keys)}, threshold={args.threshold}, seed={args.seed}"
    )
    print(f"refinement_fraction={result['refinement_fraction']:.4f}")
    print_summary(rows)

    output_path = Path("outputs/csvs/synthetic_adaptive_summary.csv")
    write_csv(output_path, rows)
    print(f"\nWrote {output_path}")


def run_sweep(args: argparse.Namespace) -> None:
    top_k_values = parse_csv_ints(args.top_k_values)
    threshold_values = parse_csv_floats(args.threshold_values)
    if not top_k_values:
        raise ValueError("--top-k-values must include at least one integer")
    if not threshold_values:
        raise ValueError("--threshold-values must include at least one float")

    data = make_dataset(args)
    rows = [
        run_once(args, data, top_k, threshold)
        for top_k in top_k_values
        for threshold in threshold_values
    ]
    rows = sorted(
        rows,
        key=lambda row: (
            float(row["effective_dim_candidate_adjusted"]),
            float(row["effective_dim_row"]),
            -float(row["kl_gap_rec_%"]),
            int(row["top_k"]),
        ),
    )

    output_path = Path("outputs/csvs/synthetic_adaptive_sweep.csv")
    write_csv(output_path, rows)

    print(
        f"Synthetic adaptive sweep: rows={args.num_rows}, keys={args.num_keys}, "
        f"top_k_values={top_k_values}, threshold_values={threshold_values}, seed={args.seed}"
    )
    print(f"Wrote {output_path} with {len(rows)} rows")
    print_sweep_best(rows)


def read_best_fixed_from_sweep(path: Path, num_keys: int) -> dict[str, float | int | str] | None:
    """Read the best fixed top-k row for the current num_keys from a prior sweep CSV."""
    if not path.exists():
        return None
    rows: list[dict[str, float | int | str]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if int(float(row.get("num_keys", -1))) != num_keys:
                continue
            rows.append({
                "mode": "best_fixed_topk",
                "top_k": int(float(row["top_k"])),
                "threshold": float(row["threshold"]),
                "candidate_adjusted_dim": float(row["effective_dim_candidate_adjusted"]),
                "refinement_fraction": float(row["refinement_fraction"]),
                "top1_flip_rate": float(row["adaptive_top1_flip"]),
                "attention_kl": float(row["adaptive_attention_kl"]),
                "top1_gap_recovered_pct": float(row["top1_gap_rec_%"]),
                "kl_gap_recovered_pct": float(row["kl_gap_rec_%"]),
            })
    if not rows:
        return None
    return max(rows, key=lambda row: (float(row["top1_gap_recovered_pct"]), float(row["kl_gap_recovered_pct"])))


def print_dynamic_summary(
    args: argparse.Namespace,
    dynamic_results: list[dict[str, float | int | str]],
    best_fixed: dict[str, float | int | str] | None,
) -> None:
    """Print base, full, fixed, and dynamic summary rows."""
    first = dynamic_results[0]
    rows: list[dict[str, float | int | str]] = [
        {
            "mode": "base_512",
            "candidate_dim": float(args.base_sketch_dim),
            "refine_frac": 0.0,
            "avg_top_k": 0.0,
            "top1_flip": first["base_top1_flip"],
            "attention_kl": first["base_attention_kl"],
            "top1_gap_rec_%": 0.0,
            "kl_gap_rec_%": 0.0,
        },
        {
            "mode": "full_1024",
            "candidate_dim": float(args.base_sketch_dim + args.extra_sketch_dim),
            "refine_frac": 1.0,
            "avg_top_k": float(args.num_keys),
            "top1_flip": first["full_top1_flip"],
            "attention_kl": first["full_attention_kl"],
            "top1_gap_rec_%": 100.0,
            "kl_gap_rec_%": 100.0,
        },
    ]
    if best_fixed is not None:
        rows.append({
            "mode": f"fixed_k{best_fixed['top_k']}_t{best_fixed['threshold']:.2f}",
            "candidate_dim": best_fixed["candidate_adjusted_dim"],
            "refine_frac": best_fixed["refinement_fraction"],
            "avg_top_k": best_fixed["top_k"],
            "top1_flip": best_fixed["top1_flip_rate"],
            "attention_kl": best_fixed["attention_kl"],
            "top1_gap_rec_%": best_fixed["top1_gap_recovered_pct"],
            "kl_gap_rec_%": best_fixed["kl_gap_recovered_pct"],
        })

    for result in dynamic_results:
        mode = str(result["mode"])
        if mode == "dynamic_topk":
            top1_key = "dynamic_top1_flip"
            kl_key = "dynamic_attention_kl"
        elif mode == "distribution_dynamic_topk":
            top1_key = "distribution_top1_flip"
            kl_key = "distribution_attention_kl"
        else:
            raise ValueError(f"unknown dynamic mode: {mode}")
        rows.append({
            "mode": mode,
            "candidate_dim": result["candidate_adjusted_dim"],
            "refine_frac": result["refinement_fraction"],
            "avg_top_k": result["average_assigned_top_k"],
            "top1_flip": result[top1_key],
            "attention_kl": result[kl_key],
            "top1_gap_rec_%": result["top1_gap_rec_%"],
            "kl_gap_rec_%": result["kl_gap_rec_%"],
        })

    headers = ["mode", "candidate_dim", "refine_frac", "avg_top_k", "top1_flip", "attention_kl", "top1_gap_rec_%", "kl_gap_rec_%"]
    print(" | ".join(f"{h:>26}" for h in headers))
    print("-" * (29 * len(headers)))
    for row in rows:
        print(
            f"{row['mode']:>26} | "
            f"{row['candidate_dim']:26.2f} | "
            f"{row['refine_frac']:26.4f} | "
            f"{row['avg_top_k']:26.2f} | "
            f"{row['top1_flip']:26.4f} | "
            f"{row['attention_kl']:26.6f} | "
            f"{row['top1_gap_rec_%']:26.2f} | "
            f"{row['kl_gap_rec_%']:26.2f}"
        )


def run_dynamic_topk(args: argparse.Namespace) -> None:
    data = make_dataset(args)
    dynamic_result = run_dynamic_once(args, data)
    output_path = Path("outputs/csvs/synthetic_dynamic_topk_summary.csv")
    write_csv(output_path, [dynamic_result])

    best_fixed = read_best_fixed_from_sweep(Path("outputs/csvs/synthetic_adaptive_sweep.csv"), args.num_keys)
    print(
        f"Synthetic dynamic top-k simulation: rows={args.num_rows}, keys={args.num_keys}, seed={args.seed}"
    )
    print("Bands: fragility <0.75 -> k=0, 0.75-1.25 -> k=8, 1.25-2.0 -> k=32, >=2.0 -> k=128")
    if best_fixed is None:
        print("No matching prior fixed top-k sweep row found in outputs/csvs/synthetic_adaptive_sweep.csv")
    print_dynamic_summary(args, [dynamic_result], best_fixed)
    print(f"\nWrote {output_path}")


def run_distribution_dynamic_topk(args: argparse.Namespace) -> None:
    data = make_dataset(args)
    regular_dynamic_result = run_dynamic_once(args, data)
    distribution_result = run_distribution_dynamic_once(args, data)
    output_path = Path("outputs/csvs/synthetic_distribution_dynamic_topk_summary.csv")
    write_csv(output_path, [distribution_result])

    best_fixed = read_best_fixed_from_sweep(Path("outputs/csvs/synthetic_adaptive_sweep.csv"), args.num_keys)
    print(
        f"Synthetic distribution-aware dynamic top-k simulation: rows={args.num_rows}, "
        f"keys={args.num_keys}, seed={args.seed}, mass_threshold={args.mass_threshold}"
    )
    print(
        "Policy: fragility <0.75 -> k=0; otherwise choose the smallest of "
        "k=8/32/128 reaching the mass threshold, else k=256"
    )
    if best_fixed is None:
        print("No matching prior fixed top-k sweep row found in outputs/csvs/synthetic_adaptive_sweep.csv")
    print_dynamic_summary(args, [regular_dynamic_result, distribution_result], best_fixed)
    print(f"\nWrote {output_path}")



def compute_base_fragility(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
) -> torch.Tensor:
    """Compute per-row fragility from base top-1/top-2 scores."""
    q_norm = torch.ones(int(args.num_rows))
    residual_norm = data["estimated_noise"] * math.sqrt(float(args.base_sketch_dim))
    fragility, _ = fragility_gate_reference(
        data["top1_base"],
        data["top2_base"],
        q_norm,
        residual_norm,
        threshold=1.0,
        sketch_dim=args.base_sketch_dim,
    )
    return fragility


def distribution_stats(base_scores: torch.Tensor, max_k: int = 256) -> dict[str, torch.Tensor]:
    """Compute base softmax statistics and sorted top candidate probabilities."""
    actual_max_k = min(max_k, base_scores.shape[1])
    base_probs = torch.softmax(base_scores, dim=1)
    top_probs, top_indices = base_probs.topk(actual_max_k, dim=1)
    cumsum = top_probs.cumsum(dim=1)
    entropy = -(base_probs * torch.log(base_probs.clamp_min(1e-12))).sum(dim=1)
    return {
        "base_probs": base_probs,
        "top_probs": top_probs,
        "top_indices": top_indices,
        "cumsum": cumsum,
        "entropy": entropy,
    }


def top_mass(stats: dict[str, torch.Tensor], top_k: int) -> torch.Tensor:
    """Return cumulative base probability mass for the top-k candidates."""
    cumsum = stats["cumsum"]
    actual_top_k = min(top_k, cumsum.shape[1])
    return cumsum[:, actual_top_k - 1]


def assigned_by_mass_menu(
    fragility: torch.Tensor,
    stats: dict[str, torch.Tensor],
    menu: tuple[int, ...],
    mass_threshold: float,
    num_keys: int,
) -> torch.Tensor:
    """Assign the smallest menu top-k whose cumulative mass reaches threshold."""
    assigned_top_k = torch.zeros_like(fragility, dtype=torch.long)
    active = fragility >= 0.75
    remaining = active.clone()
    for top_k in menu:
        actual_top_k = min(top_k, num_keys)
        choose = remaining & (top_mass(stats, actual_top_k) >= mass_threshold)
        assigned_top_k[choose] = actual_top_k
        remaining = remaining & ~choose
    assigned_top_k[remaining] = min(menu[-1], num_keys)
    return assigned_top_k


def assigned_by_distribution_risk(
    fragility: torch.Tensor,
    top32_mass: torch.Tensor,
    cuts: tuple[float, float, float],
    widths: tuple[int, int, int, int],
    num_keys: int,
) -> torch.Tensor:
    """Assign top-k from fragility times diffuse-distribution risk bands."""
    risk = fragility * (1.0 - top32_mass)
    assigned_top_k = torch.zeros_like(fragility, dtype=torch.long)
    active = fragility >= 0.75
    assigned_top_k[active & (risk < cuts[0])] = min(widths[0], num_keys)
    assigned_top_k[active & (risk >= cuts[0]) & (risk < cuts[1])] = min(widths[1], num_keys)
    assigned_top_k[active & (risk >= cuts[1]) & (risk < cuts[2])] = min(widths[2], num_keys)
    assigned_top_k[active & (risk >= cuts[2])] = min(widths[3], num_keys)
    return assigned_top_k


def candidate_mask_from_priority_budget(
    fragility: torch.Tensor,
    stats: dict[str, torch.Tensor],
    target_candidate_dim: float,
    base_sketch_dim: int,
    extra_sketch_dim: int,
    num_keys: int,
) -> torch.Tensor:
    """Select individual top-256 candidates by fragility-weighted base probability."""
    top_probs = stats["top_probs"]
    top_indices = stats["top_indices"]
    num_rows, max_candidates = top_probs.shape
    average_candidates = max(0.0, (target_candidate_dim - base_sketch_dim) / extra_sketch_dim * num_keys)
    candidate_budget = min(int(round(average_candidates * num_rows)), num_rows * max_candidates)

    mask = torch.zeros((num_rows, num_keys), dtype=torch.bool)
    if candidate_budget <= 0:
        return mask

    priority = fragility[:, None] * top_probs
    flat_positions = priority.flatten().topk(candidate_budget).indices
    row_idx = flat_positions // max_candidates
    top_pos = flat_positions % max_candidates
    key_idx = top_indices[row_idx, top_pos]
    mask[row_idx, key_idx] = True
    return mask


def refine_candidate_mask(
    base_scores: torch.Tensor,
    full_scores: torch.Tensor,
    candidate_mask: torch.Tensor,
) -> torch.Tensor:
    """Use full scores for selected individual candidates only."""
    refined = base_scores.clone()
    refined[candidate_mask] = full_scores[candidate_mask]
    return refined


def policy_metrics_from_scores(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
    mode: str,
    config: str,
    scores: torch.Tensor,
    refined_candidates_per_row: float,
    refine_fraction: float,
) -> dict[str, float | int | str]:
    """Build one metric row for a KL policy experiment."""
    top1_flip = top1_flip_rate(data["true_scores"], scores)
    attn_kl = attention_kl(data["true_scores"], scores)
    base_top1_flip = float(data["base_top1_flip"])
    full_top1_flip = float(data["full_top1_flip"])
    base_attention_kl = float(data["base_attention_kl"])
    full_attention_kl = float(data["full_attention_kl"])
    candidate_dim = args.base_sketch_dim + args.extra_sketch_dim * (refined_candidates_per_row / args.num_keys)
    return {
        "policy": mode,
        "config": config,
        "candidate_adjusted_dim": candidate_dim,
        "refine_fraction": refine_fraction,
        "average_refined_candidates_per_row": refined_candidates_per_row,
        "top1_flip": top1_flip,
        "attention_kl": attn_kl,
        "top1_gap_rec_%": gap_recovered(base_top1_flip, full_top1_flip, top1_flip),
        "kl_gap_rec_%": gap_recovered(base_attention_kl, full_attention_kl, attn_kl),
    }


def policy_metrics_from_assigned_topk(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
    mode: str,
    config: str,
    assigned_top_k: torch.Tensor,
) -> dict[str, float | int | str]:
    """Evaluate a row-wise assigned-top-k policy."""
    scores = dynamic_refine_topk(data["base_scores"], data["full_scores"], assigned_top_k)
    refined_candidates_per_row = assigned_top_k.float().mean().item()
    refine_fraction = (assigned_top_k > 0).float().mean().item()
    return policy_metrics_from_scores(
        args,
        data,
        mode,
        config,
        scores,
        refined_candidates_per_row,
        refine_fraction,
    )


def policy_metrics_from_candidate_mask(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
    mode: str,
    config: str,
    candidate_mask: torch.Tensor,
) -> dict[str, float | int | str]:
    """Evaluate an individual-candidate mask policy."""
    scores = refine_candidate_mask(data["base_scores"], data["full_scores"], candidate_mask)
    refined_candidates_per_row = candidate_mask.float().sum(dim=1).mean().item()
    refine_fraction = candidate_mask.any(dim=1).float().mean().item()
    return policy_metrics_from_scores(
        args,
        data,
        mode,
        config,
        scores,
        refined_candidates_per_row,
        refine_fraction,
    )


def print_kl_policy_best(rows: list[dict[str, float | int | str]]) -> None:
    """Print best KL-policy sweep configurations."""
    print("\nBest KL policy configurations")
    for max_dim in (600.0, 650.0, 700.0):
        candidates = [row for row in rows if float(row["candidate_adjusted_dim"]) <= max_dim]
        if not candidates:
            print(f"best KL recovery under candidate_dim <= {max_dim:.0f}: no rows")
            continue
        best = max(candidates, key=lambda row: float(row["kl_gap_rec_%"]))
        print(
            f"best KL recovery under candidate_dim <= {max_dim:.0f}: "
            f"policy={best['policy']}, config={best['config']}, "
            f"candidate_dim={best['candidate_adjusted_dim']:.2f}, "
            f"avg_candidates={best['average_refined_candidates_per_row']:.2f}, "
            f"refine_frac={best['refine_fraction']:.4f}, "
            f"top1_gap_rec={best['top1_gap_rec_%']:.2f}%, "
            f"kl_gap_rec={best['kl_gap_rec_%']:.2f}%"
        )

    strong_top1 = [row for row in rows if float(row["top1_gap_rec_%"]) >= 99.0]
    if not strong_top1:
        print("top1_gap_rec >= 99%: no rows")
        return
    strong_top1 = sorted(strong_top1, key=lambda row: float(row["kl_gap_rec_%"]), reverse=True)[:5]
    print("\nbest configs with top1_gap_rec >= 99%")
    for row in strong_top1:
        print(
            f"policy={row['policy']}, config={row['config']}, "
            f"candidate_dim={row['candidate_adjusted_dim']:.2f}, "
            f"top1_gap_rec={row['top1_gap_rec_%']:.2f}%, "
            f"kl_gap_rec={row['kl_gap_rec_%']:.2f}%, "
            f"top1_flip={row['top1_flip']:.4f}, kl={row['attention_kl']:.6f}"
        )


def run_kl_policy_sweep(args: argparse.Namespace) -> None:
    """Run distribution-aware KL recovery policy experiments."""
    data = make_dataset(args)
    fragility = compute_base_fragility(args, data)
    stats = distribution_stats(data["base_scores"], max_k=256)
    top32 = top_mass(stats, 32)

    rows: list[dict[str, float | int | str]] = []

    menus = [
        (8, 32, 128, 256),
        (16, 64, 128, 256),
        (8, 32, 64, 128, 256),
    ]
    for menu in menus:
        for threshold in (0.70, 0.80, 0.90, 0.95):
            assigned_top_k = assigned_by_mass_menu(fragility, stats, menu, threshold, args.num_keys)
            rows.append(policy_metrics_from_assigned_topk(
                args,
                data,
                "A_mass_threshold",
                f"menu={'-'.join(str(k) for k in menu)};mass={threshold:.2f}",
                assigned_top_k,
            ))

    risk_variants = [
        ("conservative", (0.50, 1.00, 2.00), (8, 32, 128, 256)),
        ("balanced", (0.25, 0.50, 1.00), (8, 32, 128, 256)),
        ("aggressive", (0.10, 0.25, 0.50), (16, 64, 128, 256)),
    ]
    for name, cuts, widths in risk_variants:
        assigned_top_k = assigned_by_distribution_risk(fragility, top32, cuts, widths, args.num_keys)
        rows.append(policy_metrics_from_assigned_topk(
            args,
            data,
            "B_distribution_risk",
            f"{name};cuts={'-'.join(f'{c:.2f}' for c in cuts)};widths={'-'.join(str(w) for w in widths)}",
            assigned_top_k,
        ))

    for target_dim in (550.0, 600.0, 650.0, 700.0):
        candidate_mask = candidate_mask_from_priority_budget(
            fragility,
            stats,
            target_dim,
            args.base_sketch_dim,
            args.extra_sketch_dim,
            args.num_keys,
        )
        rows.append(policy_metrics_from_candidate_mask(
            args,
            data,
            "C_budgeted_priority",
            f"target_dim={target_dim:.0f}",
            candidate_mask,
        ))

    rows = sorted(rows, key=lambda row: (float(row["candidate_adjusted_dim"]), -float(row["kl_gap_rec_%"])))
    output_path = Path("outputs/csvs/synthetic_kl_policy_sweep.csv")
    write_csv(output_path, rows)

    print(
        f"Synthetic KL policy sweep: rows={args.num_rows}, keys={args.num_keys}, seed={args.seed}, "
        f"experiments={len(rows)}"
    )
    print(f"Wrote {output_path}")
    print_kl_policy_best(rows)


def assign_budgeted_bucket_policy(
    fragility: torch.Tensor,
    stats: dict[str, torch.Tensor],
    target_dim: float,
    base_dim: int = 512,
) -> torch.Tensor:
    """Greedily assign prefix bucket widths under an average top-k budget."""
    widths = (0, 8, 32, 128, 256)
    masses = {
        0: torch.zeros_like(fragility),
        8: top_mass(stats, 8),
        32: top_mass(stats, 32),
        128: top_mass(stats, 128),
        256: top_mass(stats, 256),
    }
    upgrades: list[tuple[float, int, int, int]] = []
    for old_k, new_k in zip(widths[:-1], widths[1:]):
        gain = masses[new_k] - masses[old_k]
        priority = fragility * gain / float(new_k - old_k)
        for row, row_priority in enumerate(priority.tolist()):
            upgrades.append((row_priority, row, old_k, new_k))
    upgrades.sort(reverse=True, key=lambda item: item[0])

    num_rows = fragility.numel()
    target_total = max(0.0, (target_dim - base_dim) * num_rows)
    assigned = torch.zeros(num_rows, device=fragility.device, dtype=torch.long)
    used_total = 0.0

    # Extra passes let a row step through larger buckets.
    for _ in range(len(widths) - 1):
        changed = False
        for _, row, old_k, new_k in upgrades:
            if int(assigned[row].item()) != old_k:
                continue
            delta = new_k - old_k
            if used_total + delta > target_total:
                continue
            assigned[row] = new_k
            used_total += delta
            changed = True
        if not changed:
            break
    return assigned


def bucket_fraction(assigned_topk: torch.Tensor, width: int) -> float:
    """Return fraction of rows assigned a specific bucket width."""
    return (assigned_topk == width).float().mean().item()


def bucket_policy_metrics(
    args: argparse.Namespace,
    data: dict[str, torch.Tensor | float],
    assigned_topk: torch.Tensor,
    target_dim: float,
) -> dict[str, float | int | str]:
    """Evaluate one bucket-prefix assignment policy."""
    scores = dynamic_refine_topk(data["base_scores"], data["full_scores"], assigned_topk)
    avg_topk = assigned_topk.float().mean().item()
    candidate_dim = args.base_sketch_dim + avg_topk
    top1_flip = top1_flip_rate(data["true_scores"], scores)
    attn_kl = attention_kl(data["true_scores"], scores)
    base_top1_flip = float(data["base_top1_flip"])
    full_top1_flip = float(data["full_top1_flip"])
    base_attention_kl = float(data["base_attention_kl"])
    full_attention_kl = float(data["full_attention_kl"])
    return {
        "target_dim": float(target_dim),
        "candidate_dim": candidate_dim,
        "avg_assigned_topk": avg_topk,
        "base_top1_flip": base_top1_flip,
        "full_top1_flip": full_top1_flip,
        "bucket_top1_flip": top1_flip,
        "base_attention_kl": base_attention_kl,
        "full_attention_kl": full_attention_kl,
        "bucket_attention_kl": attn_kl,
        "top1_gap_rec_%": gap_recovered(base_top1_flip, full_top1_flip, top1_flip),
        "kl_gap_rec_%": gap_recovered(base_attention_kl, full_attention_kl, attn_kl),
        "frac_k0": bucket_fraction(assigned_topk, 0),
        "frac_k8": bucket_fraction(assigned_topk, 8),
        "frac_k32": bucket_fraction(assigned_topk, 32),
        "frac_k128": bucket_fraction(assigned_topk, 128),
        "frac_k256": bucket_fraction(assigned_topk, 256),
    }


def print_bucket_policy_best(rows: list[dict[str, float | int | str]]) -> None:
    """Print best bucket policy configurations."""
    print("\nBest bucket policy configurations")
    for max_dim in (600.0, 650.0, 700.0):
        candidates = [row for row in rows if float(row["candidate_dim"]) <= max_dim]
        if not candidates:
            print(f"best KL recovery under candidate_dim <= {max_dim:.0f}: no rows")
            continue
        best = max(candidates, key=lambda row: float(row["kl_gap_rec_%"]))
        print(
            f"best KL recovery under candidate_dim <= {max_dim:.0f}: "
            f"target_dim={best['target_dim']:.0f}, candidate_dim={best['candidate_dim']:.2f}, "
            f"avg_topk={best['avg_assigned_topk']:.2f}, "
            f"top1_gap_rec={best['top1_gap_rec_%']:.2f}%, "
            f"kl_gap_rec={best['kl_gap_rec_%']:.2f}%"
        )

    strong = [row for row in rows if float(row["top1_gap_rec_%"]) >= 99.0]
    print("\nconfigs with top1_gap_rec >= 99%")
    if not strong:
        print("none")
        return
    for row in sorted(strong, key=lambda item: float(item["candidate_dim"])):
        print(
            f"target_dim={row['target_dim']:.0f}, candidate_dim={row['candidate_dim']:.2f}, "
            f"top1_gap_rec={row['top1_gap_rec_%']:.2f}%, kl_gap_rec={row['kl_gap_rec_%']:.2f}%, "
            f"fractions=(k0={row['frac_k0']:.3f}, k8={row['frac_k8']:.3f}, "
            f"k32={row['frac_k32']:.3f}, k128={row['frac_k128']:.3f}, k256={row['frac_k256']:.3f})"
        )


def run_bucket_policy_sweep(args: argparse.Namespace) -> None:
    """Run kernel-friendly budgeted bucket-prefix policy experiments."""
    data = make_dataset(args)
    fragility = compute_base_fragility(args, data)
    stats = distribution_stats(data["base_scores"], max_k=256)
    rows = []
    for target_dim in (550.0, 600.0, 650.0, 700.0):
        assigned_topk = assign_budgeted_bucket_policy(
            fragility,
            stats,
            target_dim,
            base_dim=args.base_sketch_dim,
        )
        rows.append(bucket_policy_metrics(args, data, assigned_topk, target_dim))

    output_path = Path("outputs/csvs/synthetic_bucket_policy_sweep.csv")
    write_csv(output_path, rows)
    print(
        f"Synthetic bucket policy sweep: rows={args.num_rows}, keys={args.num_keys}, "
        f"seed={args.seed}, experiments={len(rows)}"
    )
    print(f"Wrote {output_path}")
    print_bucket_policy_best(rows)

def validate_args(args: argparse.Namespace) -> None:
    if args.num_rows <= 0 or args.num_keys < 2:
        raise ValueError("num_rows must be positive and num_keys must be at least 2")
    if args.top_k <= 0:
        raise ValueError("top_k must be positive")
    if args.sweep and any(top_k <= 0 for top_k in parse_csv_ints(args.top_k_values)):
        raise ValueError("all --top-k-values must be positive")
    mode_count = sum([
        args.sweep,
        args.dynamic_topk,
        args.dynamic_topk_distribution_aware,
        args.kl_policy_sweep,
        args.bucket_policy_sweep,
    ])
    if mode_count > 1:
        raise ValueError("choose only one simulation mode")
    if not 0.0 < args.mass_threshold <= 1.0:
        raise ValueError("--mass-threshold must be in (0, 1]")
    if args.base_sketch_dim <= 0 or args.extra_sketch_dim <= 0:
        raise ValueError("sketch dimensions must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if args.sweep:
        run_sweep(args)
    elif args.dynamic_topk:
        run_dynamic_topk(args)
    elif args.dynamic_topk_distribution_aware:
        run_distribution_dynamic_topk(args)
    elif args.kl_policy_sweep:
        run_kl_policy_sweep(args)
    elif args.bucket_policy_sweep:
        run_bucket_policy_sweep(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
