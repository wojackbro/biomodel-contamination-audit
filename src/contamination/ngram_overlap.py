"""K-mer (n-gram) overlap contamination detection for biological sequences.

Adapted from text-domain contamination detection, but using amino acid or
nucleotide k-mers instead of word n-grams. Computes containment similarity:
the fraction of test k-mers that appear in the training set.

This captures partial sequence overlap that exact matching would miss,
and is faster than full alignment for an initial sweep.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

from src.contamination.base import (
    BaseContaminationDetector,
    ContaminationHit,
    ContaminationReport,
)
from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


def extract_kmers(sequence: str, k: int) -> set[str]:
    """Extract the set of unique k-mers from a sequence."""
    seq = sequence.upper().strip()
    if len(seq) < k:
        return set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def kmer_containment(query_kmers: set[str], reference_kmers: set[str]) -> float:
    """Fraction of query k-mers contained in the reference set."""
    if not query_kmers:
        return 0.0
    return len(query_kmers & reference_kmers) / len(query_kmers)


def kmer_jaccard(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two k-mer sets."""
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


class NgramOverlapDetector(BaseContaminationDetector):
    """Detects contamination via k-mer containment similarity."""

    method_name = "ngram_overlap"

    def __init__(self, metric: str = "containment"):
        """
        Args:
            metric: "containment" (asymmetric, recommended) or "jaccard" (symmetric).
        """
        if metric not in ("containment", "jaccard"):
            raise ValueError(f"Unknown metric: {metric}")
        self.metric = metric

    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float = 0.5,
        k: int = 8,
        **kwargs: Any,
    ) -> ContaminationReport:
        """
        Args:
            threshold: Containment/Jaccard threshold above which a sequence is flagged.
            k: K-mer size. Typical values: 3-5 for amino acids, 8-12 for nucleotides.
        """
        logger.info("Building training k-mer index (k=%d)...", k)
        train_kmer_union: set[str] = set()
        train_kmer_per_seq: dict[str, set[str]] = {}

        for seq in train_sequences:
            kmers = extract_kmers(seq.sequence, k)
            train_kmer_union |= kmers
            train_kmer_per_seq[seq.id] = kmers

        logger.info(
            "Training set: %d sequences, %d unique %d-mers",
            len(train_sequences),
            len(train_kmer_union),
            k,
        )

        similarity_fn = kmer_containment if self.metric == "containment" else kmer_jaccard

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        for test_seq in test_sequences:
            test_kmers = extract_kmers(test_seq.sequence, k)

            global_score = similarity_fn(test_kmers, train_kmer_union)

            best_local_score = 0.0
            best_train_id = ""

            if global_score >= threshold:
                for train_id, train_kmers in train_kmer_per_seq.items():
                    local_score = similarity_fn(test_kmers, train_kmers)
                    if local_score > best_local_score:
                        best_local_score = local_score
                        best_train_id = train_id

            is_contaminated = global_score >= threshold
            hits.append(
                ContaminationHit(
                    test_seq_id=test_seq.id,
                    train_seq_id=best_train_id,
                    method=self.method_name,
                    score=global_score,
                    threshold=threshold,
                    is_contaminated=is_contaminated,
                    details={
                        "k": k,
                        "metric": self.metric,
                        "global_score": global_score,
                        "best_pairwise_score": best_local_score,
                        "test_kmer_count": len(test_kmers),
                    },
                )
            )

            if is_contaminated:
                contaminated_ids.add(test_seq.id)

        logger.info(
            "K-mer overlap (k=%d, %s >= %.2f): %d/%d contaminated",
            k,
            self.metric,
            threshold,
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
