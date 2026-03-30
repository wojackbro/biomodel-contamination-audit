"""Audit pipeline orchestrator.

Coordinates running all contamination detection methods across all
(model, benchmark) pairs, collects results, and produces structured output.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from src.contamination.base import BaseContaminationDetector, ContaminationReport
from src.contamination.exact_match import ExactMatchDetector
from src.contamination.ngram_overlap import NgramOverlapDetector
from src.contamination.sequence_identity import SequenceIdentityDetector
from src.contamination.structural_similarity import StructuralSimilarityDetector
from src.benchmarks.loader import BenchmarkLoader
from src.models.training_data import TrainingDataResolver, TrainingDataSource
from src.splits.homology_split import HomologySplitValidator, SplitValidationResult
from src.utils.config import AuditConfig
from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    """Complete audit results for one (model, benchmark) pair."""

    model_key: str
    benchmark_key: str
    contamination_reports: list[ContaminationReport] = field(default_factory=list)
    split_validations: list[SplitValidationResult] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    runtime_seconds: float = 0.0

    def to_dataframe(self) -> pd.DataFrame:
        """Convert contamination reports to a summary DataFrame."""
        rows = []
        for report in self.contamination_reports:
            rows.append({
                "model": self.model_key,
                "benchmark": self.benchmark_key,
                **report.summary(),
            })
        for sv in self.split_validations:
            rows.append({
                "model": self.model_key,
                "benchmark": self.benchmark_key,
                **sv.summary(),
            })
        return pd.DataFrame(rows)


class ContaminationAuditPipeline:
    """Orchestrates contamination auditing across models and benchmarks."""

    def __init__(self, config: AuditConfig):
        self.config = config
        self.results: list[AuditResult] = []

        self._init_detectors()
        self.split_validator = HomologySplitValidator()
        self.training_resolver = TrainingDataResolver()

    def _init_detectors(self) -> None:
        """Initialize enabled contamination detectors from config."""
        self.detectors: dict[str, BaseContaminationDetector] = {}
        methods = self.config.detection_methods

        if "exact_match" in methods and methods["exact_match"].enabled:
            self.detectors["exact_match"] = ExactMatchDetector()

        if "sequence_identity" in methods and methods["sequence_identity"].enabled:
            sid_cfg = methods["sequence_identity"]
            self.detectors["sequence_identity"] = SequenceIdentityDetector(
                mmseqs_binary=sid_cfg.tool or "mmseqs",
                coverage=sid_cfg.extra.get("coverage", 0.8),
                evalue=sid_cfg.extra.get("evalue", 1e-3),
            )

        if "ngram_overlap" in methods and methods["ngram_overlap"].enabled:
            self.detectors["ngram_overlap"] = NgramOverlapDetector()

        if "structural_similarity" in methods and methods["structural_similarity"].enabled:
            struct_cfg = methods["structural_similarity"]
            self.detectors["structural_similarity"] = StructuralSimilarityDetector(
                foldseek_binary=struct_cfg.tool or "foldseek",
            )

        logger.info("Initialized detectors: %s", list(self.detectors.keys()))

    def audit_pair(
        self,
        model_key: str,
        benchmark_key: str,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
    ) -> AuditResult:
        """Run all enabled detectors on a single (model, benchmark) pair."""
        start = time.time()
        model_cfg = self.config.models.get(model_key)
        bench_cfg = self.config.benchmarks.get(benchmark_key)

        result = AuditResult(
            model_key=model_key,
            benchmark_key=benchmark_key,
            metadata={
                "model_name": model_cfg.name if model_cfg else model_key,
                "benchmark_name": bench_cfg.name if bench_cfg else benchmark_key,
                "test_count": len(test_sequences),
                "train_count": len(train_sequences),
            },
        )

        logger.info(
            "=== Auditing %s vs %s (%d test, %d train) ===",
            model_key,
            benchmark_key,
            len(test_sequences),
            len(train_sequences),
        )

        for method_name, detector in self.detectors.items():
            method_cfg = self.config.detection_methods.get(method_name)
            if not method_cfg:
                continue

            thresholds = method_cfg.thresholds
            if not thresholds:
                thresholds = [0.5]

            if method_name == "ngram_overlap":
                k_values = method_cfg.extra.get("k_values", method_cfg.thresholds)
                containment_threshold = method_cfg.extra.get("containment_threshold", 0.5)
                for k in k_values:
                    report = detector.detect(
                        test_sequences,
                        train_sequences,
                        threshold=containment_threshold,
                        k=int(k),
                        model_name=model_key,
                        benchmark_name=benchmark_key,
                    )
                    result.contamination_reports.append(report)
            else:
                for threshold in thresholds:
                    report = detector.detect(
                        test_sequences,
                        train_sequences,
                        threshold=threshold,
                        model_name=model_key,
                        benchmark_name=benchmark_key,
                    )
                    result.contamination_reports.append(report)

        for identity_threshold in self.config.identity_thresholds:
            sv = self.split_validator.validate_split(
                test_sequences,
                train_sequences,
                identity_threshold,
                benchmark_name=benchmark_key,
            )
            result.split_validations.append(sv)

        result.runtime_seconds = time.time() - start
        logger.info(
            "Audit of %s vs %s completed in %.1fs",
            model_key,
            benchmark_key,
            result.runtime_seconds,
        )

        return result

    def run_full_audit(
        self,
        model_benchmark_pairs: list[tuple[str, str, list[BioSequence], list[BioSequence]]],
    ) -> list[AuditResult]:
        """Run the full audit across all (model, benchmark) pairs.

        Each tuple is (model_key, benchmark_key, test_sequences, train_sequences).
        """
        self.results = []

        for model_key, bench_key, test_seqs, train_seqs in model_benchmark_pairs:
            result = self.audit_pair(model_key, bench_key, test_seqs, train_seqs)
            self.results.append(result)

        return self.results

    def get_summary_dataframe(self) -> pd.DataFrame:
        """Aggregate all results into a single summary DataFrame."""
        dfs = [r.to_dataframe() for r in self.results if not r.to_dataframe().empty]
        if not dfs:
            return pd.DataFrame()
        return pd.concat(dfs, ignore_index=True)

    def save_results(self, output_dir: str | Path | None = None) -> None:
        """Save all results to disk."""
        output_dir = Path(output_dir or self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        summary_df = self.get_summary_dataframe()
        summary_df.to_csv(output_dir / "contamination_summary.csv", index=False)

        for result in self.results:
            pair_dir = output_dir / f"{result.model_key}__{result.benchmark_key}"
            pair_dir.mkdir(exist_ok=True)

            for report in result.contamination_reports:
                hits_data = [
                    {
                        "test_id": h.test_seq_id,
                        "train_id": h.train_seq_id,
                        "score": h.score,
                        "is_contaminated": h.is_contaminated,
                        **h.details,
                    }
                    for h in report.hits
                ]
                fname = f"{report.method}_t{report.threshold:.2f}_hits.json"
                with open(pair_dir / fname, "w") as f:
                    json.dump(
                        {"summary": report.summary(), "hits": hits_data},
                        f,
                        indent=2,
                    )

            for sv in result.split_validations:
                fname = f"split_validation_t{sv.identity_threshold:.2f}.json"
                with open(pair_dir / fname, "w") as f:
                    json.dump(sv.summary(), f, indent=2)

        logger.info("Results saved to %s", output_dir)
