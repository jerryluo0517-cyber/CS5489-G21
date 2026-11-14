"""Save inspectable rankings separately from evaluation metrics."""

from __future__ import annotations

import json
from pathlib import Path

from clip_retrieval.data import RetrievalDataset
from clip_retrieval.retrieval import RetrievalResult
from clip_retrieval.visualization import save_retrieval_grid


def save_rankings(
    dataset: RetrievalDataset,
    result: RetrievalResult,
    output_dir: Path,
    *,
    top_k: int,
) -> None:
    """Export top matches in both directions, using full paths to identify images."""

    text_to_image = []
    for text_index, caption in enumerate(dataset.captions):
        matches = [
            {
                "image": str(dataset.image_paths[image_index]),
                "score": float(result.similarity[image_index, text_index]),
            }
            for image_index in result.text_to_image_order[text_index, :top_k]
        ]
        text_to_image.append({"caption": caption, "matches": matches})

    image_to_text = []
    for image_index, image_path in enumerate(dataset.image_paths):
        matches = [
            {
                "caption_index": int(text_index),
                "caption": dataset.captions[text_index],
                "score": float(result.similarity[image_index, text_index]),
            }
            for text_index in result.image_to_text_order[image_index, :top_k]
        ]
        image_to_text.append({"image": str(image_path), "matches": matches})

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"text_to_image": text_to_image, "image_to_text": image_to_text}
    (output_dir / "rankings.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def save_text_search(
    image_paths: list[Path],
    query: str,
    result: RetrievalResult,
    output_dir: Path,
    *,
    top_k: int,
) -> None:
    """Save an unlabelled user query without mixing it into retrieval metrics."""

    matches = [
        {
            "image": str(image_paths[index]),
            "score": float(result.similarity[index, 0]),
        }
        for index in result.text_to_image_order[0, :top_k]
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "query_results.json").write_text(
        json.dumps({"query": query, "matches": matches}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    save_retrieval_grid(
        image_paths,
        [query],
        result.text_to_image_order,
        output_dir / "query_grid.jpg",
        queries=1,
        top_k=top_k,
    )
