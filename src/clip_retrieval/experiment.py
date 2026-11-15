"""Record reproducible inference settings without introducing a training framework."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any
from uuid import uuid4

from clip_retrieval.config import ProjectConfig


def hash_file(path: Path) -> str:
    """Hash files incrementally, including large local checkpoints."""

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    """Write UTF-8 JSON with explicit Path serialization and no NaN scores."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str, allow_nan=False),
        encoding="utf-8",
    )


def _git_output(root: Path, *args: str) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), *args], stderr=subprocess.DEVNULL, text=True, timeout=5
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def save_run_info(
    output_dir: Path,
    config: ProjectConfig,
    *,
    task: str,
    model_metadata: dict[str, Any],
    manifest: Path,
    images_root: Path,
    protocol: dict[str, Any],
) -> None:
    """Save resolved inputs, manifest identity, model settings and software versions."""

    packages = {}
    for package in ("torch", "torchvision", "open_clip_torch", "numpy", "Pillow", "PyYAML"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    payload = {
        "run_id": str(uuid4()),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "task": task,
        "config": asdict(config),
        "resolved_inputs": {
            "manifest": manifest.resolve(),
            "manifest_sha256": hash_file(manifest),
            "images_root": images_root.resolve(),
            "output_dir": output_dir.resolve(),
        },
        "model": model_metadata,
        "protocol": protocol,
        "environment": {"python": platform.python_version(), "packages": packages},
        "git": {
            "commit": _git_output(config.project_root, "rev-parse", "HEAD"),
            "worktree_status": _git_output(config.project_root, "status", "--short"),
        },
    }
    write_json(output_dir / "run.json", payload)
