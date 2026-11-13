"""Dataset manifest loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class SamplePair:
    """One image-caption pair."""

    image_path: Path
    caption: str


def load_sample_pairs(images_root: Path, manifest_path: Path) -> list[SamplePair]:
    """Load and validate image-caption pairs from a YAML manifest."""

    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    entries = raw.get("pairs") if isinstance(raw, dict) else None
    if not entries:
        raise ValueError(f"No pairs found in manifest: {manifest_path}")

    pairs: list[SamplePair] = []
    for index, entry in enumerate(entries):
        try:
            relative_path = str(entry["image"])
            caption = str(entry["caption"]).strip()
        except (KeyError, TypeError) as error:
            raise ValueError(f"Invalid pair at manifest index {index}") from error

        image_path = (images_root / relative_path).resolve()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
        if not caption:
            raise ValueError(f"Empty caption at manifest index {index}")
        pairs.append(SamplePair(image_path=image_path, caption=caption))

    return pairs
