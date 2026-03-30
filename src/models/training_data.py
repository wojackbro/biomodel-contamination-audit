"""Training data resolvers for bio-foundation models.

Maps model identifiers to their training datasets (e.g., UniRef50, BFD,
RNAcentral) and provides utilities to obtain or sample from those datasets.

Since full training sets can be hundreds of GB, this module supports:
  1. Using pre-downloaded local copies
  2. Streaming from UniProt/RNAcentral APIs
  3. Working with cluster representatives as a proxy for full training data
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils.sequence_io import BioSequence, read_fasta, read_sequences_from_dir

logger = logging.getLogger(__name__)


@dataclass
class TrainingDataSource:
    """Metadata about a model's training data."""

    name: str
    database: str
    version: str
    url: str
    local_path: Path | None = None
    cluster_representatives_path: Path | None = None
    estimated_size: int = 0


# Known training data configurations
TRAINING_DATA_REGISTRY: dict[str, dict[str, Any]] = {
    "uniref50": {
        "database": "UniRef50",
        "url_template": "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
        "format": "fasta",
    },
    "uniref90": {
        "database": "UniRef90",
        "url_template": "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref90/uniref90.fasta.gz",
        "format": "fasta",
    },
    "bfd": {
        "database": "Big Fantastic Database",
        "url_template": "https://bfd.mmseqs.com/",
        "format": "fasta",
    },
    "rnacentral": {
        "database": "RNAcentral",
        "url_template": "https://ftp.ebi.ac.uk/pub/databases/RNAcentral/current_release/sequences/rnacentral_active.fasta.gz",
        "format": "fasta",
    },
    "multi_species_genomes": {
        "database": "Multi-species genomes",
        "url_template": None,
        "format": "fasta",
    },
}


class TrainingDataResolver:
    """Resolves and loads training data for a given model."""

    def __init__(self, data_dir: str | Path = "data/raw/training"):
        self.data_dir = Path(data_dir)

    def resolve(self, model_key: str, training_config: dict[str, Any]) -> TrainingDataSource:
        """Resolve training data source from model config."""
        primary_db = training_config.get("primary", "unknown")
        version = training_config.get("version", "unknown")

        local_path = self.data_dir / model_key / f"{primary_db}.fasta"
        cluster_path = self.data_dir / model_key / f"{primary_db}_representatives.fasta"

        registry_entry = TRAINING_DATA_REGISTRY.get(primary_db, {})

        return TrainingDataSource(
            name=f"{model_key}_{primary_db}",
            database=registry_entry.get("database", primary_db),
            version=version,
            url=registry_entry.get("url_template", ""),
            local_path=local_path if local_path.exists() else None,
            cluster_representatives_path=cluster_path if cluster_path.exists() else None,
        )

    def load_training_sequences(
        self,
        source: TrainingDataSource,
        max_sequences: int | None = None,
        use_representatives: bool = True,
    ) -> list[BioSequence]:
        """Load training sequences from a resolved source.

        Args:
            source: Resolved training data source.
            max_sequences: Cap on number of sequences to load (for memory).
            use_representatives: If True, prefer cluster representatives over full DB.
        """
        path = None
        if use_representatives and source.cluster_representatives_path:
            path = source.cluster_representatives_path
            logger.info("Loading cluster representatives from %s", path)
        elif source.local_path:
            path = source.local_path
            logger.info("Loading full training data from %s", path)

        if path is None:
            logger.warning(
                "Training data not found locally for %s. "
                "Place FASTA files in %s or use scripts/download_data.py",
                source.name,
                self.data_dir,
            )
            return []

        sequences = read_fasta(path, source=source.name)

        if max_sequences and len(sequences) > max_sequences:
            import random

            random.seed(42)
            sequences = random.sample(sequences, max_sequences)
            logger.info("Sampled %d sequences from %s", max_sequences, source.name)

        return sequences
