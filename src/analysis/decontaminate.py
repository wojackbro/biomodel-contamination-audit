"""Benchmark decontamination and re-evaluation framework.

After identifying contaminated test sequences, this module:
  1. Removes contaminated sequences from the test set
  2. Re-evaluates model predictions on the clean subset
  3. Compares original vs. decontaminated metrics
  4. Tests whether model rankings change
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import stats

from src.contamination.base import ContaminationReport
from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


@dataclass
class DecontaminationResult:
    """Results of evaluating a model on original vs. decontaminated test set."""

    model_name: str
    benchmark_name: str
    method: str
    threshold: float
    original_metric: float
    decontaminated_metric: float
    original_n: int
    decontaminated_n: int
    removed_n: int
    metric_name: str = "accuracy"
    p_value: float | None = None

    @property
    def metric_delta(self) -> float:
        return self.decontaminated_metric - self.original_metric

    @property
    def relative_change(self) -> float:
        if self.original_metric == 0:
            return 0.0
        return self.metric_delta / self.original_metric

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "benchmark": self.benchmark_name,
            "method": self.method,
            "threshold": self.threshold,
            "metric": self.metric_name,
            "original": round(self.original_metric, 4),
            "decontaminated": round(self.decontaminated_metric, 4),
            "delta": round(self.metric_delta, 4),
            "relative_change": round(self.relative_change, 4),
            "original_n": self.original_n,
            "decontaminated_n": self.decontaminated_n,
            "removed_n": self.removed_n,
            "p_value": round(self.p_value, 6) if self.p_value is not None else None,
        }


class BenchmarkDecontaminator:
    """Removes contaminated sequences and re-evaluates model performance."""

    def get_contaminated_ids(self, report: ContaminationReport) -> set[str]:
        """Extract the set of contaminated test sequence IDs from a report."""
        return {hit.test_seq_id for hit in report.hits if hit.is_contaminated}

    def decontaminate_test_set(
        self,
        test_sequences: list[BioSequence],
        contamination_report: ContaminationReport,
    ) -> tuple[list[BioSequence], list[BioSequence]]:
        """Split test set into clean and contaminated subsets.

        Returns (clean_sequences, contaminated_sequences).
        """
        contaminated_ids = self.get_contaminated_ids(contamination_report)
        clean = [s for s in test_sequences if s.id not in contaminated_ids]
        contaminated = [s for s in test_sequences if s.id in contaminated_ids]

        logger.info(
            "Decontamination: %d clean, %d removed (%.1f%% contaminated)",
            len(clean),
            len(contaminated),
            100 * len(contaminated) / max(len(test_sequences), 1),
        )

        return clean, contaminated

    def evaluate_metric(
        self,
        predictions: dict[str, float],
        labels: dict[str, float],
        sequence_ids: set[str] | None = None,
        metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    ) -> float:
        """Compute a metric over a (possibly filtered) set of sequences.

        Args:
            predictions: seq_id -> predicted value
            labels: seq_id -> true value
            sequence_ids: if provided, only evaluate these sequences
            metric_fn: custom metric function(y_true, y_pred) -> float.
                       Defaults to Spearman correlation for regression.
        """
        if sequence_ids is not None:
            common_ids = set(predictions.keys()) & set(labels.keys()) & sequence_ids
        else:
            common_ids = set(predictions.keys()) & set(labels.keys())

        if not common_ids:
            return 0.0

        sorted_ids = sorted(common_ids)
        y_true = np.array([labels[sid] for sid in sorted_ids])
        y_pred = np.array([predictions[sid] for sid in sorted_ids])

        if metric_fn is not None:
            return metric_fn(y_true, y_pred)

        rho, _ = stats.spearmanr(y_true, y_pred)
        return float(rho) if not np.isnan(rho) else 0.0

    def evaluate_decontamination(
        self,
        predictions: dict[str, float],
        labels: dict[str, float],
        contamination_report: ContaminationReport,
        metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        metric_name: str = "spearman_rho",
    ) -> DecontaminationResult:
        """Compare model performance on original vs. decontaminated test set."""
        contaminated_ids = self.get_contaminated_ids(contamination_report)
        all_ids = set(predictions.keys()) & set(labels.keys())
        clean_ids = all_ids - contaminated_ids

        original_metric = self.evaluate_metric(predictions, labels, all_ids, metric_fn)
        decontam_metric = self.evaluate_metric(predictions, labels, clean_ids, metric_fn)

        # Bootstrap test for significance of the difference
        p_value = self._bootstrap_significance(
            predictions, labels, all_ids, clean_ids, metric_fn
        )

        return DecontaminationResult(
            model_name=contamination_report.model_name,
            benchmark_name=contamination_report.benchmark_name,
            method=contamination_report.method,
            threshold=contamination_report.threshold,
            original_metric=original_metric,
            decontaminated_metric=decontam_metric,
            original_n=len(all_ids),
            decontaminated_n=len(clean_ids),
            removed_n=len(contaminated_ids & all_ids),
            metric_name=metric_name,
            p_value=p_value,
        )

    def _bootstrap_significance(
        self,
        predictions: dict[str, float],
        labels: dict[str, float],
        all_ids: set[str],
        clean_ids: set[str],
        metric_fn: Callable | None,
        n_bootstrap: int = 1000,
        seed: int = 42,
    ) -> float:
        """Bootstrap test for whether the metric changes significantly after decontamination."""
        rng = np.random.RandomState(seed)
        all_list = sorted(all_ids)
        clean_list = sorted(clean_ids)
        n_all = len(all_list)
        n_clean = len(clean_list)

        if n_clean == 0 or n_all == 0:
            return 1.0

        observed_diff = (
            self.evaluate_metric(predictions, labels, clean_ids, metric_fn)
            - self.evaluate_metric(predictions, labels, all_ids, metric_fn)
        )

        diffs = []
        for _ in range(n_bootstrap):
            boot_all = set(rng.choice(all_list, size=n_all, replace=True))
            boot_clean = set(rng.choice(clean_list, size=n_clean, replace=True))
            d = (
                self.evaluate_metric(predictions, labels, boot_clean, metric_fn)
                - self.evaluate_metric(predictions, labels, boot_all, metric_fn)
            )
            diffs.append(d)

        diffs = np.array(diffs)
        p_value = np.mean(np.abs(diffs) >= np.abs(observed_diff))
        return float(p_value)


def compare_model_rankings(
    decontam_results: list[DecontaminationResult],
) -> dict[str, Any]:
    """Analyze whether model rankings change after decontamination.

    Returns ranking comparison statistics.
    """
    if not decontam_results:
        return {}

    models = [r.model_name for r in decontam_results]
    original_scores = np.array([r.original_metric for r in decontam_results])
    decontam_scores = np.array([r.decontaminated_metric for r in decontam_results])

    original_ranks = stats.rankdata(-original_scores)
    decontam_ranks = stats.rankdata(-decontam_scores)

    rank_changes = decontam_ranks - original_ranks
    tau, tau_p = stats.kendalltau(original_ranks, decontam_ranks)

    return {
        "models": models,
        "original_ranks": original_ranks.tolist(),
        "decontaminated_ranks": decontam_ranks.tolist(),
        "rank_changes": rank_changes.tolist(),
        "kendall_tau": float(tau),
        "kendall_p_value": float(tau_p),
        "any_ranking_change": bool(np.any(rank_changes != 0)),
        "max_rank_shift": int(np.max(np.abs(rank_changes))),
    }
