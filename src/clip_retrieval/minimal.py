"""Command-line entry point for the minimal CLIP retrieval demo."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch

from clip_retrieval.config import load_config
from clip_retrieval.data import load_sample_pairs
from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.metrics import compute_retrieval_metrics
from clip_retrieval.retrieval import compute_similarity, rank_retrieval
from clip_retrieval.visualization import save_retrieval_grid

LOGGER = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds used by Python and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the minimal CLIP retrieval baseline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/minimal.yaml"),
        help="Path to the YAML configuration file.",
    )
    parser.add_argument("--device", help="Override the configured device.")
    parser.add_argument("--output-dir", type=Path, help="Override the output directory.")
    parser.add_argument("--images-root", type=Path, help="Override the image directory.")
    parser.add_argument("--manifest", type=Path, help="Override the pair manifest.")
    return parser.parse_args()


def main() -> None:
    """Run the complete retrieval smoke test."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    config = load_config(args.config)

    device = args.device or config.model.device
    output_dir = (
        args.output_dir.expanduser().resolve() if args.output_dir else config.retrieval.output_dir
    )
    set_seed(config.seed)

    images_root = (
        args.images_root.expanduser().resolve() if args.images_root else config.data.images_root
    )
    manifest = args.manifest.expanduser().resolve() if args.manifest else config.data.manifest
    pairs = load_sample_pairs(images_root, manifest)
    encoder = ClipEncoder(
        model_name=config.model.name,
        pretrained=config.model.pretrained,
        device=device,
        image_batch_size=config.model.image_batch_size,
        text_batch_size=config.model.text_batch_size,
    )

    LOGGER.info("Encoding %d image-caption pairs on %s", len(pairs), encoder.device)
    image_features = encoder.encode_images([pair.image_path for pair in pairs])
    text_features = encoder.encode_texts([pair.caption for pair in pairs])
    result = rank_retrieval(compute_similarity(image_features, text_features))

    text_to_image = compute_retrieval_metrics(result.text_to_image_order)
    image_to_text = compute_retrieval_metrics(result.image_to_text_order)
    metrics = {
        "model": config.model.name,
        "pretrained": config.model.pretrained,
        "device": str(encoder.device),
        "num_images": len(pairs),
        "num_captions": len(pairs),
        "text_to_image": text_to_image.as_dict(),
        "image_to_text": image_to_text.as_dict(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    query_count = min(config.retrieval.visualization_queries, len(pairs))
    for query_index in range(query_count):
        LOGGER.info("Query %d: %s", query_index + 1, pairs[query_index].caption)
        top_indices = result.text_to_image_order[query_index, : config.retrieval.top_k]
        for rank, image_index in enumerate(top_indices, start=1):
            LOGGER.info(
                "  %d. %s (score=%.4f)",
                rank,
                pairs[image_index].image_path.name,
                result.similarity[image_index, query_index],
            )

    save_retrieval_grid(
        [pair.image_path for pair in pairs],
        [pair.caption for pair in pairs],
        result.text_to_image_order,
        output_dir / "retrieval_grid.jpg",
        queries=query_count,
        top_k=config.retrieval.top_k,
    )
    LOGGER.info("Results saved to %s", output_dir)
    LOGGER.info("Metrics:\n%s", json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
