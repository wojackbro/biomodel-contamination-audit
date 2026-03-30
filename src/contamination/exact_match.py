"""Exact sequence match contamination detection.

The simplest baseline: checks whether any test sequence appears verbatim
in the training set. Uses SHA-256 hashing for O(1) lookups.
"""

from __future__ import annotations

import logging
from typing import Any

from src.contamination.base import (
    BaseContaminationDetector,
    ContaminationHit,
    ContaminationReport,
)
from src.utils.sequence_io import BioSequence, build_sequence_index

logger = logging.getLogger(__name__)


class ExactMatchDetector(BaseContaminationDetector):
    """Detects exact sequence matches between test and training sets."""

    method_name = "exact_match"

    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float = 1.0,
        **kwargs: Any,
    ) -> ContaminationReport:
        train_index = build_sequence_index(train_sequences)
        train_id_lookup = {}
        for seq in train_sequences:
            train_id_lookup.setdefault(seq.hash, []).append(seq.id)

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        for test_seq in test_sequences:
            if test_seq.hash in train_index:
                matched_train_ids = train_id_lookup[test_seq.hash]
                for train_id in matched_train_ids:
                    hits.append(
                        ContaminationHit(
                            test_seq_id=test_seq.id,
                            train_seq_id=train_id,
                            method=self.method_name,
                            score=1.0,
                            threshold=threshold,
                            is_contaminated=True,
                        )
                    )
                contaminated_ids.add(test_seq.id)

        logger.info(
            "Exact match: %d/%d test sequences found in training set",
            len(contaminated_ids),
            len(test_sequences),
        )

        return ContaminationReport(
            model_name=kwargs.get("model_name", "unknown"),
            benchmark_name=kwargs.get("benchmark_name", "unknown"),
            method=self.method_name,
            threshold=threshold,
            total_test_sequences=len(test_sequences),
            contaminated_count=len(contaminated_ids),
            hits=hits,
        )
