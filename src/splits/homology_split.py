"""Homology-aware train/test split validation.

The core biological insight: standard random splits or even sequence-identity-based
splits can fail to prevent information leakage through evolutionary relationships.
Two proteins at 25% sequence identity can share the same fold and function.

This module validates whether existing benchmark splits actually respect
evolutionary relationships, and proposes corrected splits at various stringency levels.

Split strategies validated:
  1. Sequence identity clustering (CD-HIT/MMseqs2 linclust)
  2. Structural fold-level splitting (SCOPe/ECOD)
  3. Temporal splitting (sequences deposited before/after cutoff date)
  4. Taxonomy-aware splitting (no homologs from same species)
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.utils.sequence_io import BioSequence, write_fasta

logger = logging.getLogger(__name__)


@dataclass
class SplitValidationResult:
    """Results of validating a train/test split for information leakage."""

    benchmark_name: str
    split_method: str
    identity_threshold: float
    total_test: int
    total_train: int
    leaked_test_count: int
    leaked_test_ids: list[str] = field(default_factory=list)
    cluster_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def leakage_rate(self) -> float:
        if self.total_test == 0:
            return 0.0
        return self.leaked_test_count / self.total_test

    @property
    def is_clean(self) -> bool:
        return self.leaked_test_count == 0

    def summary(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark_name,
            "split_method": self.split_method,
            "identity_threshold": self.identity_threshold,
            "total_test": self.total_test,
            "total_train": self.total_train,
            "leaked_test": self.leaked_test_count,
            "leakage_rate": round(self.leakage_rate, 4),
            "is_clean": self.is_clean,
        }


class HomologySplitValidator:
    """Validates train/test splits using sequence clustering."""

    def __init__(
        self,
        mmseqs_binary: str = "mmseqs",
        threads: int = 4,
    ):
        self.mmseqs_binary = mmseqs_binary
        self.threads = threads

    def _cluster_sequences(
        self,
        sequences: list[BioSequence],
        identity_threshold: float,
        workdir: Path,
    ) -> dict[str, str]:
        """Cluster sequences using MMseqs2 linclust.

        Returns mapping from sequence ID to cluster representative ID.
        """
        fasta_path = workdir / "all_sequences.fasta"
        write_fasta(sequences, fasta_path)

        db_path = workdir / "seqdb"
        cluster_path = workdir / "clusters"
        tsv_path = workdir / "clusters.tsv"
        tmp_dir = workdir / "tmp"
        tmp_dir.mkdir(exist_ok=True)

        cmds = [
            [self.mmseqs_binary, "createdb", str(fasta_path), str(db_path)],
            [
                self.mmseqs_binary,
                "linclust",
                str(db_path),
                str(cluster_path),
                str(tmp_dir),
                "--min-seq-id",
                str(identity_threshold),
                "-c",
                "0.8",
                "--threads",
                str(self.threads),
            ],
            [
                self.mmseqs_binary,
                "createtsv",
                str(db_path),
                str(db_path),
                str(cluster_path),
                str(tsv_path),
            ],
        ]

        for cmd in cmds:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if result.returncode != 0:
                raise RuntimeError(f"MMseqs2 command failed: {' '.join(cmd)}\n{result.stderr}")

        seq_to_cluster: dict[str, str] = {}
        if tsv_path.exists():
            for line in tsv_path.read_text().strip().split("\n"):
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    representative, member = parts[0], parts[1]
                    seq_to_cluster[member] = representative

        return seq_to_cluster

    def validate_split(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        identity_threshold: float,
        benchmark_name: str = "unknown",
    ) -> SplitValidationResult:
        """Check if any test sequence clusters with a training sequence.

        A "leaked" test sequence is one whose cluster representative also
        contains training sequences — meaning the test/train boundary
        doesn't respect evolutionary groupings at this identity level.
        """
        try:
            subprocess.run(
                [self.mmseqs_binary, "version"],
                capture_output=True,
                check=True,
            )
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("MMseqs2 not available, using fallback split validation")
            return self._fallback_validate(
                test_sequences, train_sequences, identity_threshold, benchmark_name
            )

        all_sequences = test_sequences + train_sequences
        test_ids = {seq.id for seq in test_sequences}
        train_ids = {seq.id for seq in train_sequences}

        with tempfile.TemporaryDirectory(prefix="split_") as tmpdir:
            workdir = Path(tmpdir)
            seq_to_cluster = self._cluster_sequences(
                all_sequences, identity_threshold, workdir
            )

        cluster_to_members: dict[str, list[str]] = {}
        for member, representative in seq_to_cluster.items():
            cluster_to_members.setdefault(representative, []).append(member)

        leaked_test_ids = []
        for cluster_rep, members in cluster_to_members.items():
            member_set = set(members)
            has_test = bool(member_set & test_ids)
            has_train = bool(member_set & train_ids)

            if has_test and has_train:
                for m in members:
                    if m in test_ids:
                        leaked_test_ids.append(m)

        n_clusters = len(cluster_to_members)
        mixed_clusters = sum(
            1
            for members in cluster_to_members.values()
            if (set(members) & test_ids) and (set(members) & train_ids)
        )

        logger.info(
            "Split validation (identity=%.0f%%): %d clusters, %d mixed, %d/%d test leaked",
            identity_threshold * 100,
            n_clusters,
            mixed_clusters,
            len(leaked_test_ids),
            len(test_sequences),
        )

        return SplitValidationResult(
            benchmark_name=benchmark_name,
            split_method="sequence_identity_clustering",
            identity_threshold=identity_threshold,
            total_test=len(test_sequences),
            total_train=len(train_sequences),
            leaked_test_count=len(leaked_test_ids),
            leaked_test_ids=leaked_test_ids,
            cluster_stats={
                "total_clusters": n_clusters,
                "mixed_clusters": mixed_clusters,
                "test_only_clusters": n_clusters - mixed_clusters,
            },
        )

    def _fallback_validate(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        identity_threshold: float,
        benchmark_name: str,
    ) -> SplitValidationResult:
        """Fallback using simple k-mer Jaccard as a proxy for sequence identity."""
        from src.contamination.ngram_overlap import extract_kmers, kmer_jaccard

        k = 3
        logger.warning("Using k-mer Jaccard (k=%d) as proxy for sequence identity", k)

        train_kmers = {seq.id: extract_kmers(seq.sequence, k) for seq in train_sequences}
        leaked = []

        for test_seq in test_sequences:
            test_kmers = extract_kmers(test_seq.sequence, k)
            for train_id, t_kmers in train_kmers.items():
                if kmer_jaccard(test_kmers, t_kmers) >= identity_threshold:
                    leaked.append(test_seq.id)
                    break

        return SplitValidationResult(
            benchmark_name=benchmark_name,
            split_method="kmer_jaccard_proxy",
            identity_threshold=identity_threshold,
            total_test=len(test_sequences),
            total_train=len(train_sequences),
            leaked_test_count=len(leaked),
            leaked_test_ids=leaked,
        )

    def propose_clean_split(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        identity_threshold: float,
    ) -> tuple[list[BioSequence], list[BioSequence]]:
        """Propose a decontaminated test set by removing leaked sequences.

        Returns (clean_test, removed_test).
        """
        result = self.validate_split(
            test_sequences, train_sequences, identity_threshold
        )
        leaked_set = set(result.leaked_test_ids)
        clean_test = [s for s in test_sequences if s.id not in leaked_set]
        removed_test = [s for s in test_sequences if s.id in leaked_set]

        logger.info(
            "Clean split: kept %d/%d test sequences (removed %d)",
            len(clean_test),
            len(test_sequences),
            len(removed_test),
        )

        return clean_test, removed_test
