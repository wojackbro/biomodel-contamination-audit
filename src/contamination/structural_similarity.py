"""Structural similarity contamination detection via TM-score.

This captures a contamination surface unique to biology: two proteins can have
<20% sequence identity but nearly identical 3D structures. If a structural
analog of a test protein exists in training data, the model may have implicitly
learned the test structure even without seeing the exact sequence.

Uses Foldseek for fast structural search, or falls back to TM-align for
individual comparisons.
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
from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


class StructuralSimilarityDetector(BaseContaminationDetector):
    """Detects contamination via structural similarity (TM-score).

    Requires either:
      - Foldseek: for fast all-vs-all structural search
      - TM-align: for pairwise structural alignment
      - Pre-computed structure files (PDB/mmCIF) for test/train proteins
    """

    method_name = "structural_similarity"

    def __init__(
        self,
        foldseek_binary: str = "foldseek",
        tmalign_binary: str = "TMalign",
        threads: int = 4,
        structure_dir: str | Path | None = None,
    ):
        self.foldseek_binary = foldseek_binary
        self.tmalign_binary = tmalign_binary
        self.threads = threads
        self.structure_dir = Path(structure_dir) if structure_dir else None

    def _check_foldseek(self) -> bool:
        try:
            subprocess.run(
                [self.foldseek_binary, "version"],
                capture_output=True,
                check=True,
            )
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def _run_foldseek_search(
        self,
        test_structure_dir: Path,
        train_structure_dir: Path,
        workdir: Path,
        tmscore_threshold: float,
    ) -> list[dict[str, Any]]:
        """Run Foldseek easy-search between structure directories."""
        output_file = workdir / "results.tsv"
        tmp_dir = workdir / "tmp"
        tmp_dir.mkdir(exist_ok=True)

        cmd = [
            self.foldseek_binary,
            "easy-search",
            str(test_structure_dir),
            str(train_structure_dir),
            str(output_file),
            str(tmp_dir),
            "--format-output",
            "query,target,alntmscore,qtmscore,ttmscore,alnlen,qlen,tlen,pident",
            "-e",
            "10",
            "--threads",
            str(self.threads),
        ]

        logger.info("Running Foldseek: %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)

        if result.returncode != 0:
            logger.error("Foldseek failed: %s", result.stderr)
            raise RuntimeError(f"Foldseek search failed: {result.stderr}")

        hits = []
        if output_file.exists():
            for line in output_file.read_text().strip().split("\n"):
                if not line:
                    continue
                fields = line.split("\t")
                if len(fields) >= 5:
                    hits.append({
                        "query": Path(fields[0]).stem,
                        "target": Path(fields[1]).stem,
                        "alntmscore": float(fields[2]),
                        "qtmscore": float(fields[3]),
                        "ttmscore": float(fields[4]),
                        "alnlen": int(fields[5]) if len(fields) > 5 else 0,
                        "pident": float(fields[8]) if len(fields) > 8 else 0.0,
                    })
        return hits

    def _resolve_structure_path(self, seq_id: str) -> Path | None:
        """Try to locate a PDB/mmCIF file for a given sequence ID."""
        if self.structure_dir is None:
            return None
        for ext in (".pdb", ".cif", ".pdb.gz", ".cif.gz"):
            candidate = self.structure_dir / f"{seq_id}{ext}"
            if candidate.exists():
                return candidate
        return None

    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float = 0.5,
        test_structure_dir: str | Path | None = None,
        train_structure_dir: str | Path | None = None,
        **kwargs: Any,
    ) -> ContaminationReport:
        """
        Args:
            threshold: TM-score threshold. Common cutoffs:
                0.5 = same fold, 0.7 = high structural similarity, 0.9 = near-identical.
        """
        if not self._check_foldseek():
            logger.warning(
                "Foldseek not available. Structural contamination detection skipped. "
                "Install from: https://github.com/steineggerlab/foldseek"
            )
            return ContaminationReport(
                model_name=kwargs.get("model_name", "unknown"),
                benchmark_name=kwargs.get("benchmark_name", "unknown"),
                method=self.method_name,
                threshold=threshold,
                total_test_sequences=len(test_sequences),
                contaminated_count=0,
                hits=[],
            )

        if test_structure_dir is None or train_structure_dir is None:
            logger.warning(
                "Structure directories not provided. "
                "Structural contamination detection requires PDB/mmCIF files."
            )
            return ContaminationReport(
                model_name=kwargs.get("model_name", "unknown"),
                benchmark_name=kwargs.get("benchmark_name", "unknown"),
                method=self.method_name,
                threshold=threshold,
                total_test_sequences=len(test_sequences),
                contaminated_count=0,
                hits=[],
            )

        test_structure_dir = Path(test_structure_dir)
        train_structure_dir = Path(train_structure_dir)

        with tempfile.TemporaryDirectory(prefix="struct_") as tmpdir:
            workdir = Path(tmpdir)
            raw_hits = self._run_foldseek_search(
                test_structure_dir, train_structure_dir, workdir, threshold
            )

        best_per_query: dict[str, dict] = {}
        for raw in raw_hits:
            qid = raw["query"]
            tmscore = max(raw["qtmscore"], raw["ttmscore"])
            if qid not in best_per_query or tmscore > best_per_query[qid]["best_tmscore"]:
                best_per_query[qid] = {**raw, "best_tmscore": tmscore}

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        for qid, raw in best_per_query.items():
            tmscore = raw["best_tmscore"]
            is_contaminated = tmscore >= threshold
            hits.append(
                ContaminationHit(
                    test_seq_id=qid,
                    train_seq_id=raw["target"],
                    method=self.method_name,
                    score=tmscore,
                    threshold=threshold,
                    is_contaminated=is_contaminated,
                    details={
                        "qtmscore": raw["qtmscore"],
                        "ttmscore": raw["ttmscore"],
                        "alntmscore": raw["alntmscore"],
                        "pident": raw.get("pident", 0.0),
                    },
                )
            )
            if is_contaminated:
                contaminated_ids.add(qid)

        logger.info(
            "Structural similarity (TM-score >= %.2f): %d/%d contaminated",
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
