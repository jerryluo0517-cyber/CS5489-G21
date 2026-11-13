"""Image-text similarity and ranking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class RetrievalResult:
    """Similarity matrix and descending ranking orders."""

    similarity: np.ndarray
    image_to_text_order: np.ndarray
    text_to_image_order: np.ndarray


def compute_similarity(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
) -> np.ndarray:
    """Compute an [num_images, num_texts] cosine similarity matrix."""

    if image_features.ndim != 2 or text_features.ndim != 2:
        raise ValueError("Features must be two-dimensional tensors")
    if image_features.shape[1] != text_features.shape[1]:
        raise ValueError("Image and text feature dimensions must match")
    return (image_features @ text_features.T).numpy()


def rank_retrieval(similarity: np.ndarray) -> RetrievalResult:
    """Create image-to-text and text-to-image descending rankings."""

    if similarity.ndim != 2:
        raise ValueError("Similarity matrix must be two-dimensional")
    return RetrievalResult(
        similarity=similarity,
        image_to_text_order=np.argsort(-similarity, axis=1),
        text_to_image_order=np.argsort(-similarity.T, axis=1),
    )
