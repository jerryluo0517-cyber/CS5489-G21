"""Flickr30K manifest and bidirectional recall helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from clip_retrieval.metrics import compute_retrieval_metrics

CAPTIONS_PER_IMAGE = 5


def load_rows(path: Path) -> list[dict]:
    """Read a manifest with distinct images and five captions per image."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected unique image IDs in {path}")
    if any(len(row["captions"]) != CAPTIONS_PER_IMAGE for row in rows):
        raise ValueError(f"Expected five captions per image in {path}")
    return rows


def evaluate(images: np.ndarray, texts: np.ndarray) -> dict[str, float]:
    """Compute bidirectional recall percentages from ordered image and caption features."""
    texts = texts.reshape(-1, images.shape[1])
    scores = images @ texts.T
    image_ids = np.arange(len(images))
    relevance = image_ids[:, None] == np.repeat(image_ids, CAPTIONS_PER_IMAGE)[None, :]
    result = {}
    for direction, matrix, correct in (
        ("text_to_image", scores.T, relevance.T),
        ("image_to_text", scores, relevance),
    ):
        metrics = compute_retrieval_metrics(matrix, correct)
        result.update({f"{direction}_R@{k}": value * 100 for k, value in metrics.recall.items()})
    return result


def mean_r1(result: dict[str, float]) -> float:
    """Average text-to-image and image-to-text recall at rank one."""
    return (result["text_to_image_R@1"] + result["image_to_text_R@1"]) / 2
