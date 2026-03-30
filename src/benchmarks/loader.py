"""Benchmark dataset loaders.

Handles downloading and parsing benchmark test sets for the audited benchmarks.
Each loader returns standardized BioSequence objects.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from src.utils.sequence_io import BioSequence, read_fasta

logger = logging.getLogger(__name__)


class BenchmarkLoader(ABC):
    """Base class for benchmark dataset loaders."""

    name: str = "base"

    def __init__(self, data_dir: str | Path = "data/raw"):
        self.data_dir = Path(data_dir)

    @abstractmethod
    def load_test_sequences(self) -> list[BioSequence]:
        """Load and return the benchmark test sequences."""

    @abstractmethod
    def load_train_sequences(self) -> list[BioSequence]:
        """Load and return the benchmark training sequences (if separate from model training)."""

    def load_labels(self) -> dict[str, Any] | None:
        """Load labels/targets for re-evaluation after decontamination."""
        return None


class TAPELoader(BenchmarkLoader):
    """Loader for TAPE benchmark tasks."""

    name = "tape"

    def __init__(self, task: str, data_dir: str | Path = "data/raw/tape"):
        super().__init__(data_dir)
        self.task = task
        self.task_dir = self.data_dir / task

    def _parse_tape_json(self, split: str) -> list[BioSequence]:
        """Parse TAPE's LMDB/JSON format."""
        json_path = self.task_dir / f"{split}.json"
        if not json_path.exists():
            fasta_path = self.task_dir / f"{split}.fasta"
            if fasta_path.exists():
                return read_fasta(fasta_path, source=f"tape_{self.task}_{split}")
            logger.warning("TAPE %s %s data not found at %s", self.task, split, self.task_dir)
            return []

        sequences = []
        with open(json_path) as f:
            data = json.load(f)

        for entry in data:
            seq_id = entry.get("id", entry.get("name", ""))
            primary = entry.get("primary", entry.get("sequence", ""))
            sequences.append(
                BioSequence(
                    id=str(seq_id),
                    sequence=primary,
                    source=f"tape_{self.task}_{split}",
                    metadata={k: v for k, v in entry.items() if k not in ("primary", "sequence")},
                )
            )
        return sequences

    def load_test_sequences(self) -> list[BioSequence]:
        return self._parse_tape_json("test")

    def load_train_sequences(self) -> list[BioSequence]:
        return self._parse_tape_json("train")


class FLIPLoader(BenchmarkLoader):
    """Loader for FLIP benchmark."""

    name = "flip"

    def __init__(self, data_dir: str | Path = "data/raw/flip"):
        super().__init__(data_dir)

    def _parse_csv(self, path: Path, split_col: str = "set") -> dict[str, list[BioSequence]]:
        import pandas as pd

        if not path.exists():
            logger.warning("FLIP data not found at %s", path)
            return {"train": [], "test": []}

        df = pd.read_csv(path)
        result: dict[str, list[BioSequence]] = {}

        for split_name, group in df.groupby(split_col):
            seqs = []
            for _, row in group.iterrows():
                seqs.append(
                    BioSequence(
                        id=str(row.get("id", row.name)),
                        sequence=str(row.get("sequence", row.get("mutant_sequence", ""))),
                        source=f"flip_{split_name}",
                        metadata=row.to_dict(),
                    )
                )
            result[str(split_name)] = seqs

        return result

    def load_test_sequences(self) -> list[BioSequence]:
        all_seqs = []
        for csv_path in self.data_dir.glob("**/*.csv"):
            splits = self._parse_csv(csv_path)
            all_seqs.extend(splits.get("test", []))
        return all_seqs

    def load_train_sequences(self) -> list[BioSequence]:
        all_seqs = []
        for csv_path in self.data_dir.glob("**/*.csv"):
            splits = self._parse_csv(csv_path)
            all_seqs.extend(splits.get("train", []))
        return all_seqs


class ProteinGymLoader(BenchmarkLoader):
    """Loader for ProteinGym variant effect prediction benchmark."""

    name = "proteingym"

    def __init__(self, data_dir: str | Path = "data/raw/proteingym"):
        super().__init__(data_dir)

    def load_test_sequences(self) -> list[BioSequence]:
        """Load reference (wild-type) sequences from ProteinGym."""
        ref_path = self.data_dir / "reference_sequences.fasta"
        if ref_path.exists():
            return read_fasta(ref_path, source="proteingym")

        csv_path = self.data_dir / "DMS_substitutions.csv"
        if not csv_path.exists():
            logger.warning("ProteinGym data not found at %s", self.data_dir)
            return []

        import pandas as pd

        df = pd.read_csv(csv_path)
        seqs = []
        seen = set()
        for _, row in df.iterrows():
            uid = row.get("UniProt_ID", row.get("DMS_id", ""))
            if uid in seen:
                continue
            seen.add(uid)
            seqs.append(
                BioSequence(
                    id=str(uid),
                    sequence=str(row.get("target_seq", "")),
                    source="proteingym",
                )
            )
        return seqs

    def load_train_sequences(self) -> list[BioSequence]:
        return []


class GenericFastaLoader(BenchmarkLoader):
    """Generic loader for any benchmark stored as FASTA files."""

    name = "generic_fasta"

    def __init__(
        self,
        test_path: str | Path,
        train_path: str | Path | None = None,
        data_dir: str | Path = "data/raw",
    ):
        super().__init__(data_dir)
        self.test_path = Path(test_path)
        self.train_path = Path(train_path) if train_path else None

    def load_test_sequences(self) -> list[BioSequence]:
        if self.test_path.exists():
            return read_fasta(self.test_path)
        return []

    def load_train_sequences(self) -> list[BioSequence]:
        if self.train_path and self.train_path.exists():
            return read_fasta(self.train_path)
        return []


BENCHMARK_LOADERS: dict[str, type[BenchmarkLoader]] = {
    "tape": TAPELoader,
    "flip": FLIPLoader,
    "proteingym": ProteinGymLoader,
    "generic": GenericFastaLoader,
}
