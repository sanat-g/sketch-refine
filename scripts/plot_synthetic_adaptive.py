#!/usr/bin/env python3
"""Plot and summarize synthetic adaptive sketch experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SWEEP_PATH = Path("outputs/csvs/synthetic_adaptive_sweep.csv")
DYNAMIC_PATH = Path("outputs/csvs/synthetic_dynamic_topk_summary.csv")
FIGURE_DIR = Path("outputs/reports/figures")
REPORT_PATH = Path("outputs/reports/synthetic_adaptive_report.md")


def require_inputs() -> None:
    missing = [path for path in (SWEEP_PATH, DYNAMIC_PATH) if not path.exists()]
    if missing:
        names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required input CSV(s): {names}")


def dynamic_as_plot_row(dynamic: pd.Series) -> dict[str, float | str]:
    """Normalize the dynamic summary row to the sweep plotting schema."""
    return {
        "label": "dynamic_topk",
        "candidate_dim": float(dynamic["candidate_adjusted_dim"]),
        "top1_gap_rec_%": float(dynamic["top1_gap_rec_%"]),
        "kl_gap_rec_%": float(dynamic["kl_gap_rec_%"]),
        "top1_flip": float(dynamic["dynamic_top1_flip"]),
        "attention_kl": float(dynamic["dynamic_attention_kl"]),
    }


def plot_metric(
    sweep: pd.DataFrame,
    dynamic_row: dict[str, float | str],
    y_col: str,
    y_label: str,
    output_path: Path,
) -> None:
    """Plot fixed top-k sweep points plus the dynamic point."""
    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    topk_values = sorted(sweep["top_k"].unique())
    cmap = plt.get_cmap("viridis", len(topk_values))
    for idx, top_k in enumerate(topk_values):
        group = sweep[sweep["top_k"] == top_k].sort_values("effective_dim_candidate_adjusted")
        ax.scatter(
            group["effective_dim_candidate_adjusted"],
            group[y_col],
            s=34,
            alpha=0.85,
            color=cmap(idx),
            label=f"fixed top_k={int(top_k)}",
        )

    ax.scatter(
        [dynamic_row["candidate_dim"]],
        [dynamic_row[y_col]],
        marker="*",
        s=190,
        color="crimson",
        edgecolor="black",
        linewidth=0.7,
        label="dynamic_topk",
        zorder=5,
    )

    ax.set_xlabel("Candidate-adjusted effective sketch dimension")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, ncols=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def best_fixed_under(sweep: pd.DataFrame, max_candidate_dim: float) -> pd.Series:
    """Return the best fixed top-k row under a candidate-dim budget."""
    candidates = sweep[sweep["effective_dim_candidate_adjusted"] <= max_candidate_dim]
    if candidates.empty:
        raise ValueError(f"No fixed sweep rows under candidate dim <= {max_candidate_dim}")
    ordered = candidates.sort_values(
        ["top1_gap_rec_%", "kl_gap_rec_%", "effective_dim_candidate_adjusted"],
        ascending=[False, False, True],
    )
    return ordered.iloc[0]


def format_pct(value: float) -> str:
    return f"{value:.2f}%"


def make_report(sweep: pd.DataFrame, dynamic: pd.Series, best_fixed: pd.Series) -> str:
    """Build a compact Markdown report from the synthetic outputs."""
    base_top1 = float(dynamic["base_top1_flip"])
    full_top1 = float(dynamic["full_top1_flip"])
    base_kl = float(dynamic["base_attention_kl"])
    full_kl = float(dynamic["full_attention_kl"])

    rows = [
        {
            "mode": "base_512",
            "candidate_dim": 512.0,
            "top1_flip": base_top1,
            "attention_kl": base_kl,
            "top1_gap_rec": "0.00%",
            "kl_gap_rec": "0.00%",
        },
        {
            "mode": "full_1024",
            "candidate_dim": 1024.0,
            "top1_flip": full_top1,
            "attention_kl": full_kl,
            "top1_gap_rec": "100.00%",
            "kl_gap_rec": "100.00%",
        },
        {
            "mode": f"best_fixed_topk_k{int(best_fixed['top_k'])}_t{float(best_fixed['threshold']):.2f}",
            "candidate_dim": float(best_fixed["effective_dim_candidate_adjusted"]),
            "top1_flip": float(best_fixed["adaptive_top1_flip"]),
            "attention_kl": float(best_fixed["adaptive_attention_kl"]),
            "top1_gap_rec": format_pct(float(best_fixed["top1_gap_rec_%"])),
            "kl_gap_rec": format_pct(float(best_fixed["kl_gap_rec_%"])),
        },
        {
            "mode": "dynamic_topk",
            "candidate_dim": float(dynamic["candidate_adjusted_dim"]),
            "top1_flip": float(dynamic["dynamic_top1_flip"]),
            "attention_kl": float(dynamic["dynamic_attention_kl"]),
            "top1_gap_rec": format_pct(float(dynamic["top1_gap_rec_%"])),
            "kl_gap_rec": format_pct(float(dynamic["kl_gap_rec_%"])),
        },
    ]

    table_lines = [
        "| mode | candidate_dim | top1_flip | attention_kl | top1_gap_rec | kl_gap_rec |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        table_lines.append(
            f"| {row['mode']} | {row['candidate_dim']:.2f} | {row['top1_flip']:.4f} | "
            f"{row['attention_kl']:.6f} | {row['top1_gap_rec']} | {row['kl_gap_rec']} |"
        )

    topk_values = ", ".join(str(int(v)) for v in sorted(sweep["top_k"].unique()))
    thresholds = ", ".join(f"{float(v):.2f}" for v in sorted(sweep["threshold"].unique()))

    return "\n".join(
        [
            "# Synthetic Adaptive Sketch Report",
            "",
            "## Inputs",
            f"- Fixed top-k sweep rows: {len(sweep)}",
            f"- num_keys: {int(dynamic['num_keys'])}",
            f"- fixed top_k values: {topk_values}",
            f"- threshold values: {thresholds}",
            "",
            "## Summary",
            *table_lines,
            "",
            "## Interpretation",
            (
                "Dynamic top-k recovers full top-1 routing at much lower candidate-adjusted "
                "sketch cost than full-row refinement. In this synthetic setup, KL recovery "
                "still requires wider candidate refinement because matching the winner is easier "
                "than matching the full attention probability distribution."
            ),
            "",
            "## Figures",
            "- `figures/top1_recovery_vs_candidate_dim.png`",
            "- `figures/kl_recovery_vs_candidate_dim.png`",
            "- `figures/top1_flip_vs_candidate_dim.png`",
            "- `figures/kl_vs_candidate_dim.png`",
            "",
        ]
    )


def main() -> None:
    require_inputs()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    sweep = pd.read_csv(SWEEP_PATH)
    dynamic_df = pd.read_csv(DYNAMIC_PATH)
    if dynamic_df.empty:
        raise ValueError(f"{DYNAMIC_PATH} is empty")
    dynamic = dynamic_df.iloc[0]
    dynamic_row = dynamic_as_plot_row(dynamic)

    plot_specs = [
        ("top1_gap_rec_%", "Top-1 gap recovered (%)", "top1_recovery_vs_candidate_dim.png"),
        ("kl_gap_rec_%", "KL gap recovered (%)", "kl_recovery_vs_candidate_dim.png"),
        ("adaptive_top1_flip", "Top-1 flip rate", "top1_flip_vs_candidate_dim.png"),
        ("adaptive_attention_kl", "Attention KL", "kl_vs_candidate_dim.png"),
    ]
    dynamic_key = {
        "top1_gap_rec_%": "top1_gap_rec_%",
        "kl_gap_rec_%": "kl_gap_rec_%",
        "adaptive_top1_flip": "top1_flip",
        "adaptive_attention_kl": "attention_kl",
    }

    for y_col, y_label, filename in plot_specs:
        row_for_plot = dict(dynamic_row)
        row_for_plot[y_col] = dynamic_row[dynamic_key[y_col]]
        plot_metric(sweep, row_for_plot, y_col, y_label, FIGURE_DIR / filename)

    best_fixed = best_fixed_under(sweep, max_candidate_dim=600.0)
    REPORT_PATH.write_text(make_report(sweep, dynamic, best_fixed))

    print(f"Wrote {FIGURE_DIR / 'top1_recovery_vs_candidate_dim.png'}")
    print(f"Wrote {FIGURE_DIR / 'kl_recovery_vs_candidate_dim.png'}")
    print(f"Wrote {FIGURE_DIR / 'top1_flip_vs_candidate_dim.png'}")
    print(f"Wrote {FIGURE_DIR / 'kl_vs_candidate_dim.png'}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
