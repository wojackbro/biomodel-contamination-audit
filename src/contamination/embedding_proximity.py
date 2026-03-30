"""Embedding-space proximity contamination detection.

Uses a bio-foundation model's own representations to detect contamination:
if a test sequence's embedding is very close to a training sequence's embedding,
the model has likely "memorized" the training example. This is particularly
relevant for detecting contamination through distant homologs that might
evade sequence identity checks.

This is analogous to membership inference attacks in the privacy literature.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from src.contamination.base import (
    BaseContaminationDetector,
    ContaminationHit,
    ContaminationReport,
)
from src.utils.sequence_io import BioSequence

logger = logging.getLogger(__name__)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


class EmbeddingProximityDetector(BaseContaminationDetector):
    """Detects contamination via embedding-space proximity."""

    method_name = "embedding_proximity"

    def __init__(
        self,
        distance_metric: str = "cosine",
        batch_size: int = 32,
        use_faiss: bool = True,
    ):
        self.distance_metric = distance_metric
        self.batch_size = batch_size
        self.use_faiss = use_faiss

    def _compute_embeddings(
        self, sequences: list[BioSequence], model_name: str
    ) -> np.ndarray:
        """Compute per-sequence embeddings using a pretrained model.

        Returns array of shape (n_sequences, embedding_dim).
        """
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError:
            raise ImportError(
                "Embedding proximity detection requires torch and transformers. "
                "Install with: pip install torch transformers"
            )

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        all_embeddings = []
        for i in range(0, len(sequences), self.batch_size):
            batch_seqs = [s.sequence for s in sequences[i : i + self.batch_size]]

            # ESM models expect space-separated amino acids
            if "esm" in model_name.lower():
                batch_seqs = [" ".join(list(s)) for s in batch_seqs]

            inputs = tokenizer(
                batch_seqs,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1024,
            ).to(device)

            with torch.no_grad():
                outputs = model(**inputs)

            # Mean pooling over sequence length
            embeddings = outputs.last_hidden_state.mean(dim=1)
            all_embeddings.append(embeddings.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0)

    def _find_nearest_neighbors(
        self,
        test_embeddings: np.ndarray,
        train_embeddings: np.ndarray,
        k: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Find k nearest training embeddings for each test embedding.

        Returns (distances, indices) each of shape (n_test, k).
        """
        if self.use_faiss:
            try:
                import faiss

                d = train_embeddings.shape[1]

                if self.distance_metric == "cosine":
                    faiss.normalize_L2(train_embeddings)
                    faiss.normalize_L2(test_embeddings)
                    index = faiss.IndexFlatIP(d)
                else:
                    index = faiss.IndexFlatL2(d)

                index.add(train_embeddings.astype(np.float32))
                distances, indices = index.search(test_embeddings.astype(np.float32), k)

                if self.distance_metric == "cosine":
                    distances = distances  # inner product = cosine for normalized vectors

                return distances, indices
            except ImportError:
                logger.info("FAISS not available, falling back to brute-force search")

        # Brute-force fallback
        from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

        if self.distance_metric == "cosine":
            sim_matrix = sklearn_cosine(test_embeddings, train_embeddings)
            indices = np.argsort(-sim_matrix, axis=1)[:, :k]
            distances = np.take_along_axis(sim_matrix, indices, axis=1)
        else:
            from scipy.spatial.distance import cdist

            dist_matrix = cdist(test_embeddings, train_embeddings, metric="euclidean")
            indices = np.argsort(dist_matrix, axis=1)[:, :k]
            distances = np.take_along_axis(dist_matrix, indices, axis=1)

        return distances, indices

    def detect(
        self,
        test_sequences: list[BioSequence],
        train_sequences: list[BioSequence],
        threshold: float = 0.95,
        model_name: str = "facebook/esm2_t33_650M_UR50D",
        **kwargs: Any,
    ) -> ContaminationReport:
        """
        Args:
            threshold: For cosine, sequences above this similarity are flagged.
                       For euclidean, sequences below this distance are flagged.
        """
        logger.info("Computing test embeddings (%d sequences)...", len(test_sequences))
        test_embs = self._compute_embeddings(test_sequences, model_name)

        logger.info("Computing training embeddings (%d sequences)...", len(train_sequences))
        train_embs = self._compute_embeddings(train_sequences, model_name)

        logger.info("Finding nearest neighbors...")
        distances, indices = self._find_nearest_neighbors(test_embs, train_embs, k=1)

        hits: list[ContaminationHit] = []
        contaminated_ids: set[str] = set()

        for i, test_seq in enumerate(test_sequences):
            nn_dist = float(distances[i, 0])
            nn_idx = int(indices[i, 0])
            nn_train_id = train_sequences[nn_idx].id

            if self.distance_metric == "cosine":
                is_contaminated = nn_dist >= threshold
                score = nn_dist
            else:
                is_contaminated = nn_dist <= threshold
                score = nn_dist

            hits.append(
                ContaminationHit(
                    test_seq_id=test_seq.id,
                    train_seq_id=nn_train_id,
                    method=self.method_name,
                    score=score,
                    threshold=threshold,
                    is_contaminated=is_contaminated,
                    details={
                        "distance_metric": self.distance_metric,
                        "embedding_model": model_name,
                    },
                )
            )
            if is_contaminated:
                contaminated_ids.add(test_seq.id)

        logger.info(
            "Embedding proximity (%s >= %.3f): %d/%d contaminated",
            self.distance_metric,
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
