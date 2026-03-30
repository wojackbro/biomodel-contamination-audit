"""Sequence identity contamination detection via MMseqs2.

This is the critical bio-specific detector. Unlike text, biological sequences
can be "contaminated" even without exact matches — a 90% identical homolog
in the training set can inflate benchmark scores. We use MMseqs2 for fast
all-vs-all alignment and flag test sequences that have high-identity hits
in the training data.

Key parameters:
  - identity threshold: e.g., 0.3 means 30% sequence identity
  - coverage: minimum alignment coverage (fraction of shorter sequence)
  - e-value: statistical significance cutoff
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.contamination.base import (
    BaseContaminationDetector,
    ContaminationHit,
    ContaminationReport,
)
from src.utils.sequence_io import BioSequence, write_fasta

logger = logging.getLogger(__name__)


class SequenceIdentityDetector(BaseContaminationDetector):
    """Detects contamination via pairwise sequence identity using MMseqs2."""

    method_name = "sequence_identity"

    def __init__(
        self,
        mmseqs_binary: str = "mmseqs",
        coverage: float = 0.8,
        evalue: float = 1e-3,
        threads: int = 4,
    ):
        self.mmseqs_binary = mmseqs_binary
        self.coverage = coverage
        self.evalue = evalue
        self.threads = threads

    def _check_mmseqs(self) -> bool:
        """Verify mmseqs2 is available."""
        try:
            subprocess.run(
                [self.mmseqs_binary, "version"],
                capture_output=True,
                check=True,
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            logger.warning("MMseqs2 not found at '%s'", self.mmseqs_binary)
            return False

    def _run_mmseqs_search(
        self,
        test_fasta: Path,
        train_fasta: Path,
        workdir: Path,
        min_identity: float,
    ) -> list[dict[str, Any]]:
        """Run MMseqs2 easy-search and parse the tab-separated output."""
        output_file = workdir / "results.tsv"
        tmp_dir = workdir / "tmp"
        tmp_dir.mkdir(exist_ok=True)

        cmd = [
            self.mmseqs_binary,
            "easy-search",
            str(test_fasta),
            str(train_fasta),
            str(output_file),
            str(tmp_dir),
            "--min-seq-id",
            str(min_identity),
            "-c",
            str(self.coverage),
            "-e",
            str(self.evalue),
            "--threads",
            str(self.threads),
            "--format-output",
            "query,target,pident,alnlen,qlen,tlen,evalue,bits,qcov,tcov",
        ]

        logger.info("Running: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)

        if result.returncode != 0:
            logger.error("MMseqs2 failed: %s", result.stderr)
            raise RuntimeError(f"MMseqs2 search failed: {result.stderr}")

        hits = []
        if output_file.exists():
            for line in output_file.read_text().strip().split("\n"):
                if not line:
                    continue
                fields = line.split("\t")
                if len(fields) >= 8:
                    hits.append({
                        "query": fields[0],
                        "target": fields[1],
                        "pident": float(fields[2]),
                        "alnlen": int(fields[3]),
                        "qlen": int(fields[4]),
                        "tlen": int(fields[5]),
                        "evalue": float(fields[6]),
                        "bits": float(fields[7]),
                        "qcov": float(fields[8]) if len(fields) > 8 else 0.0,
                        "tcov": float(fields[9]) if len(fields) > 9 else 0.0,
                    })

        return hits

    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float = 0.3,
        **kwargs: Any,
    ) -> ContaminationReport:
        if not self._check_mmseqs():
            return self._fallback_detect(test_sequences, train_sequences, threshold, **kwargs)

        with tempfile.TemporaryDirectory(prefix="seqid_") as tmpdir:
            workdir = Path(tmpdir)
            test_fasta = workdir / "test.fasta"
            train_fasta = workdir / "train.fasta"

            write_fasta(test_sequences, test_fasta)
            write_fasta(train_sequences, train_fasta)

            raw_hits = self._run_mmseqs_search(test_fasta, train_fasta, workdir, threshold)

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        best_per_query: dict[str, dict] = {}
        for raw in raw_hits:
            qid = raw["query"]
            if qid not in best_per_query or raw["pident"] > best_per_query[qid]["pident"]:
                best_per_query[qid] = raw

        for qid, raw in best_per_query.items():
            is_contaminated = raw["pident"] >= threshold
            hits.append(
                ContaminationHit(
                    test_seq_id=qid,
                    train_seq_id=raw["target"],
                    method=self.method_name,
                    score=raw["pident"],
                    threshold=threshold,
                    is_contaminated=is_contaminated,
                    details={
                        "evalue": raw["evalue"],
                        "alnlen": raw["alnlen"],
                        "bits": raw["bits"],
                    },
                )
            )
            if is_contaminated:
                contaminated_ids.add(qid)

        logger.info(
            "Sequence identity (>= %.1f%%): %d/%d test sequences contaminated",
            threshold * 100,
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

    def _fallback_detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float,
        **kwargs: Any,
    ) -> ContaminationReport:
        """CPU-based fallback using Biopython pairwise alignment when MMseqs2 is unavailable.

        Only suitable for small datasets. For real audits, install MMseqs2.
        """
        from Bio import pairwise2

        logger.warning("Falling back to Biopython pairwise alignment (slow for large datasets)")

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        for test_seq in test_sequences:
            best_identity = 0.0
            best_train_id = ""

            for train_seq in train_sequences:
                alignments = pairwise2.align.globalxx(
                    test_seq.sequence, train_seq.sequence, score_only=True
                )
                identity = alignments / max(len(test_seq.sequence), len(train_seq.sequence))

                if identity > best_identity:
                    best_identity = identity
                    best_train_id = train_seq.id

            if best_identity >= threshold:
                contaminated_ids.add(test_seq.id)

            hits.append(
                ContaminationHit(
                    test_seq_id=test_seq.id,
                    train_seq_id=best_train_id,
                    method=self.method_name,
                    score=best_identity,
                    threshold=threshold,
                    is_contaminated=best_identity >= threshold,
                )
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
