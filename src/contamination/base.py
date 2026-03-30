"""Base class for contamination detectors."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


@dataclass
class ContaminationHit:
    """A single contamination detection between a test and training sequence."""

    test_seq_id: str
    train_seq_id: str
    method: str
    score: float
    threshold: float
    is_contaminated: bool
    details: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        status = "CONTAMINATED" if self.is_contaminated else "clean"
        return (
            f"ContaminationHit({self.test_seq_id} <-> {self.train_seq_id}, "
            f"{self.method}={self.score:.3f}, threshold={self.threshold}, {status})"
        )


@dataclass
class ContaminationReport:
    """Aggregated contamination detection results for a (model, benchmark) pair."""

    model_name: str
    benchmark_name: str
    method: str
    threshold: float
    total_test_sequences: int
    contaminated_count: int
    hits: list[ContaminationHit] = field(default_factory=list)

    @property
    def contamination_rate(self) -> float:
        if self.total_test_sequences == 0:
            return 0.0
        return self.contaminated_count / self.total_test_sequences

    @property
    def clean_count(self) -> int:
        return self.total_test_sequences - self.contaminated_count

    def summary(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "benchmark": self.benchmark_name,
            "method": self.method,
            "threshold": self.threshold,
            "total_test": self.total_test_sequences,
            "contaminated": self.contaminated_count,
            "clean": self.clean_count,
            "contamination_rate": round(self.contamination_rate, 4),
        }


class BaseContaminationDetector(ABC):
    """Abstract base class for all contamination detection methods."""

    method_name: str = "base"

    @abstractmethod
    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float,
        **kwargs: Any,
    ) -> ContaminationReport:
        """Run contamination detection between test and training sets.

        Args:
            test_sequences: Benchmark test sequences to check.
            train_sequences: Model training sequences to check against.
            threshold: Detection threshold (method-specific semantics).

        Returns:
            ContaminationReport with hits and summary statistics.
        """

    def detect_multi_threshold(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        thresholds: list[float],
        **kwargs: Any,
    ) -> list[ContaminationReport]:
        """Run detection at multiple thresholds."""
        reports = []
        for threshold in thresholds:
            logger.info(
                "%s: running at threshold=%.3f (%d test, %d train)",
                self.method_name,
                threshold,
                len(test_sequences),
                len(train_sequences),
            )
            report = self.detect(test_sequences, train_sequences, threshold, **kwargs)
            reports.append(report)
        return reports
