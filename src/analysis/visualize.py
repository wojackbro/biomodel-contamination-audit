"""Visualization and analysis for contamination audit results.

Produces publication-quality figures showing:
  1. Contamination rates across models and benchmarks (heatmap)
  2. Contamination rate vs. sequence identity threshold curves
  3. Model ranking changes pre/post decontamination
  4. Split quality assessment across benchmarks
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Publication-quality defaults
plt.rcParams.update({
    "figure.dpi": 150,
    "figure.figsize": (10, 6),
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.constrained_layout.use": True,
})


def plot_contamination_heatmap(
    summary_df: pd.DataFrame,
    method: str = "sequence_identity",
    threshold: float = 0.3,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Heatmap of contamination rates: models (rows) x benchmarks (columns)."""
    filtered = summary_df[
        (summary_df["method"] == method) & (summary_df["threshold"] == threshold)
    ]

    if filtered.empty:
        logger.warning("No data for method=%s, threshold=%.2f", method, threshold)
        return plt.figure()

    pivot = filtered.pivot_table(
        index="model",
        columns="benchmark",
        values="contamination_rate",
        aggfunc="first",
    )

    fig, ax = plt.subplots(figsize=(max(8, len(pivot.columns) * 1.5), max(4, len(pivot) * 0.8)))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1%",
        cmap="YlOrRd",
        vmin=0,
        vmax=1,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "Contamination Rate"},
    )
    ax.set_title(f"Contamination Rate ({method}, threshold={threshold})")
    ax.set_ylabel("Model")
    ax.set_xlabel("Benchmark")

    if output_path:
        fig.savefig(output_path, bbox_inches="tight")
        logger.info("Saved heatmap to %s", output_path)

    return fig


def plot_threshold_curves(
    summary_df: pd.DataFrame,
    method: str = "sequence_identity",
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Line plot: contamination rate vs. threshold for each (model, benchmark) pair."""
    filtered = summary_df[summary_df["method"] == method].copy()

    if filtered.empty:
        logger.warning("No data for method=%s", method)
        return plt.figure()

    filtered["pair"] = filtered["model"] + " / " + filtered["benchmark"]

    fig, ax = plt.subplots(figsize=(10, 6))
    for pair, group in filtered.groupby("pair"):
        group_sorted = group.sort_values("threshold")
        ax.plot(
            group_sorted["threshold"],
            group_sorted["contamination_rate"],
            marker="o",
            label=pair,
            linewidth=2,
            markersize=5,
        )

    ax.set_xlabel("Sequence Identity Threshold")
    ax.set_ylabel("Contamination Rate")
    ax.set_title(f"Contamination Rate vs. Threshold ({method})")
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    if output_path:
        fig.savefig(output_path, bbox_inches="tight")

    return fig


def plot_ranking_comparison(
    pre_decontam_scores: dict[str, float],
    post_decontam_scores: dict[str, float],
    metric_name: str = "Accuracy",
    benchmark_name: str = "",
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Paired bar chart comparing model rankings before/after decontamination."""
    models = list(pre_decontam_scores.keys())
    pre = [pre_decontam_scores[m] for m in models]
    post = [post_decontam_scores.get(m, 0) for m in models]

    pre_rank = np.argsort(np.argsort(-np.array(pre))) + 1
    post_rank = np.argsort(np.argsort(-np.array(post))) + 1

    x = np.arange(len(models))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(x - width / 2, pre, width, label="Original", color="#4C72B0", alpha=0.85)
    ax1.bar(x + width / 2, post, width, label="Decontaminated", color="#DD8452", alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=45, ha="right")
    ax1.set_ylabel(metric_name)
    ax1.set_title(f"{benchmark_name} — {metric_name}")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    for i, model in enumerate(models):
        ax2.annotate(
            "",
            xy=(1, post_rank[i]),
            xytext=(0, pre_rank[i]),
            arrowprops=dict(
                arrowstyle="->",
                color="#C44E52" if post_rank[i] > pre_rank[i] else "#55A868",
                lw=2,
            ),
        )
        ax2.text(-0.05, pre_rank[i], f"{pre_rank[i]}. {model}", ha="right", va="center")
        ax2.text(1.05, post_rank[i], f"{post_rank[i]}. {model}", ha="left", va="center")

    ax2.set_xlim(-0.5, 1.5)
    ax2.set_ylim(0.5, len(models) + 0.5)
    ax2.invert_yaxis()
    ax2.set_title("Ranking Change After Decontamination")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["Original", "Decontaminated"])
    ax2.set_yticks([])

    if output_path:
        fig.savefig(output_path, bbox_inches="tight")

    return fig


def plot_split_quality(
    split_results: pd.DataFrame,
    output_path: str | Path | None = None,
) -> plt.Figure:
    """Bar chart showing split leakage rates across benchmarks and thresholds."""
    fig, ax = plt.subplots(figsize=(12, 5))

    benchmarks = split_results["benchmark"].unique()
    thresholds = sorted(split_results["identity_threshold"].unique())
    x = np.arange(len(benchmarks))
    n_thresholds = len(thresholds)
    width = 0.8 / n_thresholds

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_thresholds))

    for i, threshold in enumerate(thresholds):
        mask = split_results["identity_threshold"] == threshold
        rates = []
        for bench in benchmarks:
            row = split_results[mask & (split_results["benchmark"] == bench)]
            rates.append(row["leakage_rate"].values[0] if len(row) > 0 else 0)

        ax.bar(
            x + i * width - (n_thresholds - 1) * width / 2,
            rates,
            width,
            label=f"{threshold:.0%} identity",
            color=colors[i],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, rotation=45, ha="right")
    ax.set_ylabel("Leakage Rate")
    ax.set_title("Train/Test Split Leakage at Various Identity Thresholds")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    if output_path:
        fig.savefig(output_path, bbox_inches="tight")

    return fig


def generate_full_report(
    summary_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Generate all publication figures from audit results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    contamination_data = summary_df[summary_df["method"].notna()].copy()
    split_data = summary_df[summary_df.get("split_method", pd.Series()).notna()].copy()

    methods = contamination_data["method"].unique() if "method" in contamination_data else []

    for method in methods:
        method_data = contamination_data[contamination_data["method"] == method]
        thresholds = method_data["threshold"].unique()

        for threshold in thresholds:
            plot_contamination_heatmap(
                contamination_data,
                method=method,
                threshold=threshold,
                output_path=output_dir / f"heatmap_{method}_t{threshold:.2f}.png",
            )

        plot_threshold_curves(
            contamination_data,
            method=method,
            output_path=output_dir / f"threshold_curves_{method}.png",
        )

    if not split_data.empty and "identity_threshold" in split_data.columns:
        plot_split_quality(
            split_data,
            output_path=output_dir / "split_quality.png",
        )

    logger.info("All figures saved to %s", output_dir)
