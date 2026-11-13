"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelConfig:
    """CLIP model settings."""

    name: str
    pretrained: str
    device: str
    image_batch_size: int
    text_batch_size: int


@dataclass(frozen=True)
class DataConfig:
    """Dataset paths and manifest location."""

    images_root: Path
    manifest: Path


@dataclass(frozen=True)
class RetrievalConfig:
    """Retrieval output settings."""

    output_dir: Path
    top_k: int
    visualization_queries: int


@dataclass(frozen=True)
class ProjectConfig:
    """Complete project configuration."""

    project_root: Path
    seed: int
    model: ModelConfig
    data: DataConfig
    retrieval: RetrievalConfig


def _resolve_path(project_root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (project_root / path).resolve()


def load_config(path: Path) -> ProjectConfig:
    """Load a YAML configuration file and resolve relative paths."""

    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")

    project_root = (path.parent / raw.get("project_root", "..")).resolve()
    model = raw["model"]
    data = raw["data"]
    retrieval = raw["retrieval"]

    return ProjectConfig(
        project_root=project_root,
        seed=int(raw.get("seed", 42)),
        model=ModelConfig(
            name=str(model["name"]),
            pretrained=str(model["pretrained"]),
            device=str(model.get("device", "auto")),
            image_batch_size=int(model.get("image_batch_size", 8)),
            text_batch_size=int(model.get("text_batch_size", 64)),
        ),
        data=DataConfig(
            images_root=_resolve_path(project_root, str(data["images_root"])),
            manifest=_resolve_path(project_root, str(data["manifest"])),
        ),
        retrieval=RetrievalConfig(
            output_dir=_resolve_path(project_root, str(retrieval["output_dir"])),
            top_k=int(retrieval.get("top_k", 3)),
            visualization_queries=int(retrieval.get("visualization_queries", 3)),
        ),
    )
