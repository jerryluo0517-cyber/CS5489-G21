"""Dataset manifest loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class SamplePair:
    """One image-caption pair."""

    image_path: Path
    caption: str


@dataclass(frozen=True)
class RetrievalDataset:
    """Unique images, all captions, and the image index for each caption."""

    image_paths: list[Path]
    captions: list[str]
    caption_image_indices: list[int]

    def relevance_matrix(self) -> np.ndarray:
        """Return [num_images, num_captions] ground truth, including multiple captions."""

        image_indices = np.arange(len(self.image_paths))[:, None]
        return image_indices == np.asarray(self.caption_image_indices)[None, :]


def load_sample_pairs(images_root: Path, manifest_path: Path) -> list[SamplePair]:
    """Load and validate image-caption pairs from a YAML manifest."""

    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("pairs") if isinstance(raw, dict) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"No pairs found in manifest: {manifest_path}")

    pairs: list[SamplePair] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid pair at manifest index {index}")
        relative_path = entry.get("image")
        caption = entry.get("caption")
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError(f"Invalid image path at manifest index {index}")
        if not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Invalid caption at manifest index {index}")

        image_path = (images_root / relative_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        pairs.append(SamplePair(image_path=image_path, caption=caption.strip()))

    return pairs


def load_retrieval_dataset(images_root: Path, manifest_path: Path) -> RetrievalDataset:
    """Keep captions in manifest order and encode each distinct image only once."""

    pairs = load_sample_pairs(images_root, manifest_path)
    image_indices: dict[Path, int] = {}
    captions: list[str] = []
    caption_image_indices: list[int] = []
    for pair in pairs:
        if pair.image_path not in image_indices:
            image_indices[pair.image_path] = len(image_indices)
        captions.append(pair.caption)
        caption_image_indices.append(image_indices[pair.image_path])
    return RetrievalDataset(list(image_indices), captions, caption_image_indices)
