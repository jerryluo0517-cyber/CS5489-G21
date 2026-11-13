"""Retrieval metrics for bidirectional image-text retrieval."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_K_VALUES: tuple[int, ...] = (1, 5, 10)


@dataclass(frozen=True)
class RetrievalMetrics:
    """Metrics computed for one retrieval direction."""

    recall: dict[int, float]
    median_rank: float
    mean_average_precision: float
    first_relevant_ranks: list[int]

    def as_dict(self) -> dict[str, float | list[int]]:
        """Return a JSON-serializable representation."""

        metrics: dict[str, float | list[int]] = {
            f"recall_at_{k}": value for k, value in self.recall.items()
        }
        metrics["median_rank"] = self.median_rank
        metrics["map"] = self.mean_average_precision
        metrics["first_relevant_ranks"] = self.first_relevant_ranks
        return metrics


def compute_retrieval_metrics(
    similarity: np.ndarray,
    relevance: np.ndarray | None = None,
    *,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
) -> RetrievalMetrics:
    """Compute Recall@K, median rank and mAP for one retrieval direction.

    Args:
        similarity: ``[num_queries, num_candidates]`` score matrix; higher is better.
        relevance: Boolean matrix of the same shape marking correct candidates per
            query. When omitted, query ``i`` is expected to retrieve candidate
            ``i`` (diagonal ground truth for one-to-one pairs).
        k_values: Positive cut-off values used for Recall@K.

    Raises:
        ValueError: If shapes are inconsistent, ``k_values`` is invalid, or a
            query has no relevant candidate.
    """

    scores = np.asarray(similarity, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("Similarity matrix must be two-dimensional")

    if relevance is None:
        if scores.shape[0] != scores.shape[1]:
            raise ValueError("Diagonal ground truth requires a square similarity matrix")
        targets = np.eye(scores.shape[0], dtype=bool)
    else:
        targets = np.asarray(relevance, dtype=bool)
        if targets.shape != scores.shape:
            raise ValueError(
                f"Relevance shape {targets.shape} does not match similarity shape {scores.shape}"
            )

    if any(k < 1 for k in k_values):
        raise ValueError("k_values must contain positive integers")

    relevant_counts = targets.sum(axis=1)
    if np.any(relevant_counts == 0):
        empty_queries = np.flatnonzero(relevant_counts == 0).tolist()
        raise ValueError(f"Queries without relevant candidates: {empty_queries[:10]}")

    order = np.argsort(-scores, axis=1, kind="stable")
    ranked_targets = np.take_along_axis(targets, order, axis=1)

    # Rank (1-based) of the first relevant candidate for each query.
    first_ranks = np.argmax(ranked_targets, axis=1) + 1
    recall = {k: float(np.mean(first_ranks <= k)) for k in k_values}

    average_precisions = []
    for row in range(ranked_targets.shape[0]):
        hit_positions = np.flatnonzero(ranked_targets[row])
        precision_at_hits = (np.arange(hit_positions.size) + 1) / (hit_positions + 1)
        average_precisions.append(float(precision_at_hits.mean()))

    return RetrievalMetrics(
        recall=recall,
        median_rank=float(np.median(first_ranks)),
        mean_average_precision=float(np.mean(average_precisions)),
        first_relevant_ranks=first_ranks.tolist(),
    )
