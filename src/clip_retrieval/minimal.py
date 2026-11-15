"""Shared inference entry point for retrieval and Winoground evaluation."""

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
from clip_retrieval.data import RetrievalDataset, load_retrieval_dataset
from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.evaluation import evaluate_retrieval
from clip_retrieval.experiment import save_run_info
from clip_retrieval.metrics import RetrievalMetrics
from clip_retrieval.results import save_rankings, save_text_search
from clip_retrieval.retrieval import RetrievalResult, compute_similarity, rank_retrieval
from clip_retrieval.visualization import save_retrieval_grid
from clip_retrieval.winoground import load_winoground, run_winoground

LOGGER = logging.getLogger(__name__)

MetricsPayload = dict[str, Any]


def set_seed(seed: int) -> None:
    """Set random seeds used by Python and PyTorch."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    """Parse command-line overrides for the YAML configuration."""

    parser = argparse.ArgumentParser(description="Evaluate frozen CLIP-family models")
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
    parser.add_argument("--task", choices=("retrieval", "winoground", "all"), default="retrieval")
    parser.add_argument("--query", help="Search images with an additional English description.")
    return parser.parse_args()


def _override_path(value: Path | None, default: Path) -> Path:
    return value.expanduser().resolve() if value else default


def build_encoder(config: ProjectConfig, device: str | None = None) -> ClipEncoder:
    """Use the same model/tokenizer settings for every evaluation task."""

    return ClipEncoder(
        model_name=config.model.name,
        pretrained=config.model.pretrained,
        device=device or config.model.device,
        image_batch_size=config.model.image_batch_size,
        text_batch_size=config.model.text_batch_size,
        backend=config.model.backend,
        tokenizer_backend=config.model.tokenizer_backend,
        tokenizer_name=config.model.tokenizer_name,
        checkpoint=config.model.checkpoint,
    )


def log_top_matches(
    dataset: RetrievalDataset,
    result: RetrievalResult,
    *,
    queries: int,
    top_k: int,
) -> None:
    """Log the top matches for the first few text queries."""

    queries = min(queries, len(dataset.captions))
    top_k = min(top_k, len(dataset.image_paths))
    for query_index in range(queries):
        LOGGER.info("Query %d: %s", query_index + 1, dataset.captions[query_index])
        for rank, image_index in enumerate(
            result.text_to_image_order[query_index, :top_k], start=1
        ):
            LOGGER.info(
                "  %d. %s (score=%.4f)",
                rank,
                dataset.image_paths[image_index].name,
                result.similarity[image_index, query_index],
            )


def save_metrics(
    output_dir: Path,
    config: ProjectConfig,
    *,
    device: str,
    num_images: int,
    num_captions: int,
    k_values: tuple[int, ...],
    metrics: dict[str, RetrievalMetrics],
) -> MetricsPayload:
    """Write ``metrics.json`` and return the same payload."""

    payload: MetricsPayload = {
        "model": config.model.name,
        "pretrained": config.model.pretrained,
        "device": device,
        "num_images": num_images,
        "num_captions": num_captions,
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
    query: str | None = None,
    encoder: ClipEncoder | None = None,
) -> MetricsPayload:
    """Run encoding, ranking, evaluation and result saving for one configuration."""

    if config.data is None or config.retrieval is None:
        raise ValueError("Retrieval needs data and retrieval config sections")
    if query is not None and not query.strip():
        raise ValueError("Query must not be blank")
    set_seed(config.seed)
    resolved_output = _override_path(output_dir, config.retrieval.output_dir)
    resolved_images = _override_path(images_root, config.data.images_root)
    resolved_manifest = _override_path(manifest, config.data.manifest)
    dataset = load_retrieval_dataset(resolved_images, resolved_manifest)
    encoder = encoder if encoder is not None else build_encoder(config, device)
    LOGGER.info(
        "Encoding %d unique images and %d captions on %s",
        len(dataset.image_paths),
        len(dataset.captions),
        encoder.device,
    )
    image_features = encoder.encode_images(dataset.image_paths)
    text_features = encoder.encode_texts(dataset.captions)
    result = rank_retrieval(compute_similarity(image_features, text_features))
    k_values = config.retrieval.k_values
    metrics = evaluate_retrieval(result, k_values, dataset.relevance_matrix())
    payload = save_metrics(
        resolved_output,
        config,
        device=str(encoder.device),
        num_images=len(dataset.image_paths),
        num_captions=len(dataset.captions),
        k_values=k_values,
        metrics=metrics,
    )

    save_rankings(dataset, result, resolved_output, top_k=config.retrieval.top_k)
    query_count = min(config.retrieval.visualization_queries, len(dataset.captions))
    log_top_matches(dataset, result, queries=query_count, top_k=config.retrieval.top_k)
    save_retrieval_grid(
        dataset.image_paths,
        dataset.captions,
        result.text_to_image_order,
        resolved_output / "retrieval_grid.jpg",
        queries=query_count,
        top_k=config.retrieval.top_k,
    )
    if query is not None:
        query_features = encoder.encode_texts([query.strip()])
        search = rank_retrieval(compute_similarity(image_features, query_features))
        save_text_search(
            dataset.image_paths,
            query.strip(),
            search,
            resolved_output,
            top_k=config.retrieval.top_k,
        )
    save_run_info(
        resolved_output,
        config,
        task="retrieval",
        model_metadata=encoder.metadata,
        manifest=resolved_manifest,
        images_root=resolved_images,
        protocol={
            "num_images": len(dataset.image_paths),
            "num_captions": len(dataset.captions),
            "ground_truth": "caption_image_indices",
            "query": query,
            "image_paths": dataset.image_paths,
            "caption_image_indices": dataset.caption_image_indices,
            "k_values": k_values,
            "top_k": config.retrieval.top_k,
        },
    )
    LOGGER.info("Results saved to %s", resolved_output)
    return payload


def main() -> None:
    """Load one frozen model and evaluate the requested tasks."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    config = load_config(args.config)
    if args.task in {"retrieval", "all"} and (config.data is None or config.retrieval is None):
        raise ValueError("Retrieval needs data and retrieval config sections")
    if args.task in {"winoground", "all"} and config.winoground is None:
        raise ValueError("Winoground needs a winoground config section")
    if args.task == "winoground" and any((args.images_root, args.manifest, args.query)):
        raise ValueError(
            "Use the winoground section for image paths and manifests; --query is retrieval-only"
        )
    if args.task == "all" and args.output_dir is None:
        if config.retrieval.output_dir.resolve() == config.winoground.output_dir.resolve():
            raise ValueError("Retrieval and Winoground need separate output directories")
    # Validate local inputs before loading/downloading a potentially large model.
    if args.task in {"retrieval", "all"}:
        load_retrieval_dataset(
            _override_path(args.images_root, config.data.images_root),
            _override_path(args.manifest, config.data.manifest),
        )
        if args.query is not None and not args.query.strip():
            raise ValueError("Query must not be blank")
    if args.task in {"winoground", "all"}:
        load_winoground(config.winoground.images_root, config.winoground.manifest)
    set_seed(config.seed)
    encoder = build_encoder(config, args.device)
    if args.task in {"retrieval", "all"}:
        destination = args.output_dir
        if destination is not None and args.task == "all":
            destination = destination / "retrieval"
        payload = run_retrieval(
            config,
            device=args.device,
            output_dir=destination,
            images_root=args.images_root,
            manifest=args.manifest,
            query=args.query,
            encoder=encoder,
        )
        LOGGER.info("Retrieval metrics:\n%s", json.dumps(payload, indent=2, ensure_ascii=False))
    if args.task in {"winoground", "all"}:
        destination = args.output_dir
        if destination is not None and args.task == "all":
            destination = destination / "winoground"
        payload = run_winoground(config, encoder, output_dir=destination)
        LOGGER.info("Winoground metrics:\n%s", json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
