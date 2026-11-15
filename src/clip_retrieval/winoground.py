"""Evaluate local Winoground groups without requiring network access or training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clip_retrieval.config import ProjectConfig
from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.evaluation import score_winoground
from clip_retrieval.experiment import save_run_info, write_json
from clip_retrieval.retrieval import compute_similarity


@dataclass(frozen=True)
class WinogroundSample:
    """One complete, indivisible pair of images and captions."""

    group_id: str
    image_paths: tuple[Path, Path]
    captions: tuple[str, str]


def load_winoground(images_root: Path, manifest: Path) -> list[WinogroundSample]:
    """Read explicit image paths from JSONL; invalid or missing groups are never skipped."""

    samples = []
    seen_ids = set()
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), (str, int)):
            raise ValueError(f"Missing group id at line {line_number}")
        group_id = str(raw["id"])
        if not group_id or group_id in seen_ids:
            raise ValueError(f"Empty or duplicate group id at line {line_number}")
        seen_ids.add(group_id)
        for key in ("image_0", "image_1", "caption_0", "caption_1"):
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise ValueError(f"Invalid {key} for group {group_id}")
        paths = tuple((images_root / raw[f"image_{i}"]).resolve() for i in (0, 1))
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Group {group_id}: image not found: {path}")
        samples.append(WinogroundSample(group_id, paths, (raw["caption_0"], raw["caption_1"])))
    if not samples:
        raise ValueError(f"No Winoground groups in {manifest}")
    return samples


def run_winoground(
    config: ProjectConfig,
    encoder: ClipEncoder,
    *,
    output_dir: Path | None = None,
) -> dict:
    """Encode groups in bounded batches, retaining all four scores per group."""

    settings = config.winoground
    if settings is None:
        raise ValueError("The config needs a winoground section")
    samples = load_winoground(settings.images_root, settings.manifest)
    all_scores = []
    for start in range(0, len(samples), settings.group_batch_size):
        batch = samples[start : start + settings.group_batch_size]
        paths = [path for sample in batch for path in sample.image_paths]
        captions = [caption for sample in batch for caption in sample.captions]
        image_features = encoder.encode_images(paths)
        text_features = encoder.encode_texts(captions)
        # Use the same cosine function as retrieval; ignore cross-group scores.
        similarities = compute_similarity(image_features, text_features)
        for i in range(len(batch)):
            all_scores.append(similarities[2 * i : 2 * i + 2, 2 * i : 2 * i + 2])
    scores = np.stack(all_scores)
    summary, flags = score_winoground(scores)
    summary.update({"num_images": 2 * len(samples), "num_captions": 2 * len(samples)})
    predictions = []
    for sample, matrix, correct in zip(samples, scores, flags, strict=True):
        predictions.append(
            {
                "id": sample.group_id,
                "image_0": str(sample.image_paths[0]),
                "image_1": str(sample.image_paths[1]),
                "caption_0": sample.captions[0],
                "caption_1": sample.captions[1],
                "scores": matrix.tolist(),
                **correct,
            }
        )
    destination = output_dir.expanduser().resolve() if output_dir else settings.output_dir
    write_json(destination / "winoground_metrics.json", summary)
    write_json(destination / "winoground_predictions.json", predictions)
    save_run_info(
        destination,
        config,
        task="winoground",
        model_metadata=encoder.metadata,
        manifest=settings.manifest,
        images_root=settings.images_root,
        protocol={
            "score_axes": ["image", "caption"],
            "comparison": "strict_greater_than",
            "num_groups": len(samples),
            "skipped_groups": 0,
            "group_ids": [sample.group_id for sample in samples],
        },
    )
    return summary
