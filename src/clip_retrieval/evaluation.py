"""Pure score calculations shared by the inference entry points."""

from __future__ import annotations

import numpy as np

from clip_retrieval.metrics import RetrievalMetrics, compute_retrieval_metrics
from clip_retrieval.retrieval import RetrievalResult


def evaluate_retrieval(
    result: RetrievalResult,
    k_values: tuple[int, ...],
    relevance: np.ndarray | None = None,
) -> dict[str, RetrievalMetrics]:
    """Score both directions using [num_images, num_captions] ground truth."""

    return {
        "text_to_image": compute_retrieval_metrics(
            result.similarity.T, None if relevance is None else relevance.T, k_values=k_values
        ),
        "image_to_text": compute_retrieval_metrics(result.similarity, relevance, k_values=k_values),
    }


def score_winoground(
    scores: np.ndarray,
) -> tuple[dict[str, int | float], list[dict[str, bool]]]:
    """Score [groups, image_index, caption_index] with official strict inequalities."""

    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 3 or scores.shape[1:] != (2, 2) or len(scores) == 0:
        raise ValueError("Winoground scores must have shape [N, 2, 2] with N > 0")
    if not np.isfinite(scores).all():
        raise ValueError("Winoground scores must be finite")
    s00, s01 = scores[:, 0, 0], scores[:, 0, 1]
    s10, s11 = scores[:, 1, 0], scores[:, 1, 1]
    text_correct = (s00 > s01) & (s11 > s10)
    image_correct = (s00 > s10) & (s11 > s01)
    group_correct = text_correct & image_correct
    flags = {
        "text_correct": text_correct,
        "image_correct": image_correct,
        "group_correct": group_correct,
    }
    summary: dict[str, int | float] = {"num_groups": len(scores)}
    for name, correct in flags.items():
        summary[name] = int(correct.sum())
        summary[name.replace("correct", "score")] = float(correct.mean())
    rows = [
        {
            "text_correct": bool(text_correct[i]),
            "image_correct": bool(image_correct[i]),
            "group_correct": bool(group_correct[i]),
        }
        for i in range(len(scores))
    ]
    return summary, rows
