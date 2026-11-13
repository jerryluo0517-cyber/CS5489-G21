"""Command-line entry point for the minimal CLIP retrieval demo."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from clip_retrieval.config import ProjectConfig, load_config
from clip_retrieval.data import SamplePair, load_sample_pairs
from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.metrics import RetrievalMetrics, compute_retrieval_metrics
from clip_retrieval.retrieval import RetrievalResult, compute_similarity, rank_retrieval
from clip_retrieval.visualization import save_retrieval_grid

LOGGER = logging.getLogger(__name__)

MetricsPayload = dict[str, Any]


def set_seed(seed: int) -> None:
    """Set random seeds used by Python and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    """Parse command-line overrides for the YAML configuration."""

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


def _override_path(value: Path | None, default: Path) -> Path:
    return value.expanduser().resolve() if value else default


def encode_and_rank(
    pairs: list[SamplePair],
    config: ProjectConfig,
    device: str,
) -> tuple[RetrievalResult, str]:
    """Encode every pair and return the ranking plus the resolved device name."""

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
    similarity = compute_similarity(image_features, text_features)
    return rank_retrieval(similarity), str(encoder.device)


def evaluate_retrieval(
    result: RetrievalResult,
    k_values: tuple[int, ...],
) -> dict[str, RetrievalMetrics]:
    """Score both directions assuming one caption per image (diagonal ground truth)."""

    return {
        "text_to_image": compute_retrieval_metrics(result.similarity.T, k_values=k_values),
        "image_to_text": compute_retrieval_metrics(result.similarity, k_values=k_values),
    }


def log_top_matches(
    pairs: list[SamplePair],
    result: RetrievalResult,
    *,
    queries: int,
    top_k: int,
) -> None:
    """Log the top matches for the first few text queries."""

    queries = min(queries, len(pairs))
    top_k = min(top_k, len(pairs))
    for query_index in range(queries):
        LOGGER.info("Query %d: %s", query_index + 1, pairs[query_index].caption)
        for rank, image_index in enumerate(
            result.text_to_image_order[query_index, :top_k], start=1
        ):
            LOGGER.info(
                "  %d. %s (score=%.4f)",
                rank,
                pairs[image_index].image_path.name,
                result.similarity[image_index, query_index],
            )


def save_metrics(
    output_dir: Path,
    config: ProjectConfig,
    *,
    device: str,
    num_pairs: int,
    k_values: tuple[int, ...],
    metrics: dict[str, RetrievalMetrics],
) -> MetricsPayload:
    """Write ``metrics.json`` and return the same payload."""

    payload: MetricsPayload = {
        "model": config.model.name,
        "pretrained": config.model.pretrained,
        "device": device,
        "num_images": num_pairs,
        "num_captions": num_pairs,
        "k_values": list(k_values),
        "text_to_image": metrics["text_to_image"].as_dict(),
        "image_to_text": metrics["image_to_text"].as_dict(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def run_retrieval(
    config: ProjectConfig,
    *,
    device: str | None = None,
    output_dir: Path | None = None,
    images_root: Path | None = None,
    manifest: Path | None = None,
) -> MetricsPayload:
    """Run encoding, ranking, evaluation and result saving for one configuration."""

    set_seed(config.seed)
    resolved_output = _override_path(output_dir, config.retrieval.output_dir)
    pairs = load_sample_pairs(
        _override_path(images_root, config.data.images_root),
        _override_path(manifest, config.data.manifest),
    )

    result, device_name = encode_and_rank(pairs, config, device or config.model.device)
    k_values = config.retrieval.k_values
    metrics = evaluate_retrieval(result, k_values)
    payload = save_metrics(
        resolved_output,
        config,
        device=device_name,
        num_pairs=len(pairs),
        k_values=k_values,
        metrics=metrics,
    )

    query_count = min(config.retrieval.visualization_queries, len(pairs))
    log_top_matches(pairs, result, queries=query_count, top_k=config.retrieval.top_k)
    save_retrieval_grid(
        [pair.image_path for pair in pairs],
        [pair.caption for pair in pairs],
        result.text_to_image_order,
        resolved_output / "retrieval_grid.jpg",
        queries=query_count,
        top_k=config.retrieval.top_k,
    )
    LOGGER.info("Results saved to %s", resolved_output)
    return payload


def main() -> None:
    """Run the complete retrieval smoke test."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    config = load_config(args.config)
    payload = run_retrieval(
        config,
        device=args.device,
        output_dir=args.output_dir,
        images_root=args.images_root,
        manifest=args.manifest,
    )
    LOGGER.info("Metrics:\n%s", json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
