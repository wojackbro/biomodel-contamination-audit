"""Utilities for reading and writing biological sequences in various formats."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from Bio import SeqIO


@dataclass
class BioSequence:
    """A biological sequence with metadata."""

    id: str
    sequence: str
    description: str = ""
    source: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def hash(self) -> str:
        """SHA-256 hash of the uppercased, stripped sequence."""
        return hashlib.sha256(self.sequence.upper().strip().encode()).hexdigest()

    def __hash__(self) -> int:
        return hash(self.hash)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BioSequence):
            return NotImplemented
        return self.hash == other.hash


def read_fasta(path: str | Path, source: str = "") -> list[BioSequence]:
    """Read sequences from a FASTA file."""
    sequences = []
    for record in SeqIO.parse(str(path), "fasta"):
        sequences.append(
            BioSequence(
                id=record.id,
                sequence=str(record.seq),
                description=record.description,
                source=source,
            )
        )
    return sequences


def write_fasta(sequences: list[BioSequence], path: str | Path) -> None:
    """Write sequences to a FASTA file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for seq in sequences:
            f.write(f">{seq.id} {seq.description}\n")
            for i in range(0, len(seq.sequence), 80):
                f.write(seq.sequence[i : i + 80] + "\n")


def read_sequences_from_dir(
    directory: str | Path, pattern: str = "*.fasta", source: str = ""
) -> list[BioSequence]:
    """Read all sequences from FASTA files in a directory."""
    directory = Path(directory)
    sequences = []
    for fasta_path in sorted(directory.glob(pattern)):
        sequences.extend(read_fasta(fasta_path, source=source or fasta_path.stem))
    return sequences


def build_sequence_index(sequences: list[BioSequence]) -> dict[str, BioSequence]:
    """Build a hash -> sequence lookup index for fast deduplication."""
    return {seq.hash: seq for seq in sequences}
