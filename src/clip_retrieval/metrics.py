"""Retrieval metrics for diagonal image-caption pairs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalMetrics:
    """Metrics for one retrieval direction."""

    recall_at_1: float
    recall_at_3: float
    mean_reciprocal_rank: float
    correct_ranks: list[int]

    def as_dict(self) -> dict[str, float | list[int]]:
        """Return a JSON-serializable representation."""

        return {
            "recall_at_1": self.recall_at_1,
            "recall_at_3": self.recall_at_3,
            "mean_reciprocal_rank": self.mean_reciprocal_rank,
            "correct_ranks": self.correct_ranks,
        }


def compute_retrieval_metrics(ranking_order: np.ndarray) -> RetrievalMetrics:
    """Compute metrics when item i should retrieve item i."""

    if ranking_order.ndim != 2 or ranking_order.shape[0] != ranking_order.shape[1]:
        raise ValueError("Ranking order must be a square matrix")
    correct_ranks = np.diag(ranking_order) + 1
    return RetrievalMetrics(
        recall_at_1=float(np.mean(correct_ranks <= 1)),
        recall_at_3=float(np.mean(correct_ranks <= 3)),
        mean_reciprocal_rank=float(np.mean(1.0 / correct_ranks)),
        correct_ranks=correct_ranks.tolist(),
    )
