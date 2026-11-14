"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from clip_retrieval.metrics import DEFAULT_K_VALUES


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
    k_values: tuple[int, ...] = DEFAULT_K_VALUES

    def __post_init__(self) -> None:
        if self.top_k < 1 or self.visualization_queries < 1:
            raise ValueError("top_k and visualization_queries must be positive")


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


def _require_section(raw: dict[str, Any], key: str, path: Path) -> dict[str, Any]:
    section = raw.get(key)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid section '{key}' in {path}")
    return section


def _require_value(section: dict[str, Any], section_name: str, key: str, path: Path) -> Any:
    if key not in section:
        raise ValueError(f"Missing required key '{section_name}.{key}' in {path}")
    return section[key]


def _parse_k_values(value: Any, path: Path) -> tuple[int, ...]:
    if value is None:
        return DEFAULT_K_VALUES
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"'retrieval.k_values' must be a non-empty list in {path}")
    try:
        k_values = tuple(sorted(int(k) for k in value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"'retrieval.k_values' must contain integers in {path}") from error
    if any(k < 1 for k in k_values):
        raise ValueError(f"'retrieval.k_values' must be positive in {path}")
    return k_values


def load_config(path: Path) -> ProjectConfig:
    """Load a YAML configuration file and resolve relative paths."""

    path = path.expanduser().resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")

    project_root = (path.parent / raw.get("project_root", "..")).resolve()
    model = _require_section(raw, "model", path)
    data = _require_section(raw, "data", path)
    retrieval = _require_section(raw, "retrieval", path)

    return ProjectConfig(
        project_root=project_root,
        seed=int(raw.get("seed", 42)),
        model=ModelConfig(
            name=str(_require_value(model, "model", "name", path)),
            pretrained=str(_require_value(model, "model", "pretrained", path)),
            device=str(model.get("device", "auto")),
            image_batch_size=int(model.get("image_batch_size", 8)),
            text_batch_size=int(model.get("text_batch_size", 64)),
        ),
        data=DataConfig(
            images_root=_resolve_path(
                project_root, str(_require_value(data, "data", "images_root", path))
            ),
            manifest=_resolve_path(
                project_root, str(_require_value(data, "data", "manifest", path))
            ),
        ),
        retrieval=RetrievalConfig(
            output_dir=_resolve_path(
                project_root, str(_require_value(retrieval, "retrieval", "output_dir", path))
            ),
            top_k=int(retrieval.get("top_k", 3)),
            visualization_queries=int(retrieval.get("visualization_queries", 3)),
            k_values=_parse_k_values(retrieval.get("k_values"), path),
        ),
    )
