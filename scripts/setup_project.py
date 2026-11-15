#!/usr/bin/env python3
"""Configure a collaborator's environment using only Python's standard library."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 11)

# Executed by the configured interpreter, not by the bootstrap interpreter.
HEALTH_CHECK = """
import importlib
import importlib.metadata
import json
import sys
import torch
from clip_retrieval.config import load_config
from clip_retrieval.data import load_retrieval_dataset
from clip_retrieval.winoground import load_winoground

config_path, requested_device, with_data = sys.argv[1:]
from pathlib import Path
config = load_config(Path(config_path)) if Path(config_path).is_file() else None
if requested_device == 'config':
    requested_device = config.model.device if config else 'auto'
packages = {}
for package, module in [('torch', 'torch'), ('torchvision', 'torchvision'),
                        ('open_clip_torch', 'open_clip'), ('Pillow', 'PIL'),
                        ('numpy', 'numpy'), ('PyYAML', 'yaml'),
                        ('pytest', 'pytest'), ('ruff', 'ruff')]:
    importlib.import_module(module)
    packages[package] = importlib.metadata.version(package)
if with_data == '1':
    import datasets
    packages['datasets'] = importlib.metadata.version('datasets')
cuda = torch.cuda.is_available()
mps = torch.backends.mps.is_available()
device = requested_device
if requested_device == 'auto':
    device = 'cuda' if cuda else 'mps' if mps else 'cpu'
if (device == 'cuda' and not cuda) or (device == 'mps' and not mps):
    raise RuntimeError('Requested device is unavailable: ' + device)
report = {'python': sys.executable, 'python_version': sys.version.split()[0],
          'device': device, 'cuda_available': cuda, 'mps_available': mps,
          'packages': packages, 'config': config_path,
          'retrieval_ready': False, 'winoground_ready': False}
if config is not None:
    if config.data and config.data.manifest.is_file():
        dataset = load_retrieval_dataset(config.data.images_root, config.data.manifest)
        report['retrieval_ready'] = True
        report['num_images'] = len(dataset.image_paths)
        report['num_captions'] = len(dataset.captions)
    if config.winoground and config.winoground.manifest.is_file():
        groups = load_winoground(config.winoground.images_root, config.winoground.manifest)
        report['winoground_ready'] = True
        report['winoground_groups'] = len(groups)
print(json.dumps(report))
"""


def run(command: list[str], *, capture: bool = False) -> str:
    """Run arguments directly, preserving spaces and avoiding shell interpolation."""

    try:
        result = subprocess.run(
            command, cwd=ROOT, check=True, text=True, stdout=subprocess.PIPE if capture else None
        )
    except subprocess.CalledProcessError as error:
        if capture and error.stdout:
            print(error.stdout, file=sys.stderr)
        raise
    return result.stdout if capture else ""


def python_version(python: str) -> tuple[int, int]:
    output = run([python, "-c", "import sys; print('%d.%d' % sys.version_info[:2])"], capture=True)
    major, minor = output.strip().split(".")
    return int(major), int(minor)


def choose_python(requested: str | None) -> str:
    """Find a compatible interpreter; never install or replace system Python."""

    candidates = (
        [requested]
        if requested
        else [sys.executable, "python3.12", "python3.11", "python3.13", "python3"]
    )
    for candidate in candidates:
        if not candidate:
            continue
        executable = shutil.which(candidate)
        if executable and python_version(executable) >= MIN_PYTHON:
            return executable
    raise RuntimeError(
        "Python 3.11+ is required. Install Python 3.12 or pass --python /path/to/python."
    )


def environment_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def write_local_config(
    path: Path, images_root: Path, manifest: Path, device: str, *, overwrite: bool = False
) -> bool:
    """Create a readable local YAML config; preserve existing edits by default."""

    if path.exists() and not overwrite:
        return False

    # JSON quoting is valid inside YAML and handles Windows paths and spaces.
    def quote(value: Path) -> str:
        return json.dumps(str(value), ensure_ascii=False)

    content = f"""project_root: {quote(ROOT)}
seed: 42

model:
  name: ViT-B-32-quickgelu
  pretrained: openai
  backend: open_clip
  tokenizer_backend: open_clip
  device: {device}
  image_batch_size: 8
  text_batch_size: 64

data:
  images_root: {quote(images_root)}
  manifest: {quote(manifest)}

retrieval:
  output_dir: {quote(ROOT / "output/local/retrieval")}
  top_k: 3
  visualization_queries: 3
  k_values: [1, 5, 10]

winoground:
  images_root: {quote(ROOT / "data/winoground")}
  manifest: {quote(ROOT / "data/winoground/examples.jsonl")}
  output_dir: {quote(ROOT / "output/local/winoground")}
  group_batch_size: 16
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One-command CLIP project setup and verification")
    parser.add_argument("--python", help="Python 3.11+ interpreter to use")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--venv", type=Path, help="Virtual environment directory (default: .venv)")
    modes.add_argument(
        "--inplace",
        action="store_true",
        help="Install in the current runtime, e.g. Colab or an existing lab environment",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local.yaml")
    parser.add_argument("--images-root", type=Path, help="Existing retrieval image directory")
    parser.add_argument("--manifest", type=Path, help="Existing retrieval YAML manifest")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument(
        "--with-data", action="store_true", help="Install datasets for HF data export"
    )
    parser.add_argument(
        "--download-winoground",
        action="store_true",
        help="Export Winoground with your existing HF authorization",
    )
    parser.add_argument(
        "--download-model", action="store_true", help="Preload the configured model weights"
    )
    parser.add_argument(
        "--overwrite-config", action="store_true", help="Replace the local config explicitly"
    )
    parser.add_argument("--no-tests", action="store_true", help="Skip pytest after installation")
    parser.add_argument(
        "--check", action="store_true", help="Check only; no installation or config updates"
    )
    args = parser.parse_args(argv)
    if bool(args.images_root) != bool(args.manifest):
        parser.error("--images-root and --manifest must be supplied together")
    if args.check and (args.download_model or args.download_winoground or args.overwrite_config):
        parser.error("--check cannot download files or overwrite configuration")
    if args.images_root and not args.images_root.expanduser().is_dir():
        parser.error("--images-root must be an existing directory")
    if args.manifest and not args.manifest.expanduser().is_file():
        parser.error("--manifest must be an existing YAML file")
    args.config = args.config.expanduser().resolve()
    if args.config.exists() and not args.overwrite_config and not args.check:
        if args.images_root or args.device is not None:
            parser.error(
                "Config already exists; use --overwrite-config to change data paths or device"
            )
    return args


def check_environment(python: str, config: Path, device: str, with_data: bool) -> dict:
    report = json.loads(
        run(
            [python, "-c", HEALTH_CHECK, str(config), device, "1" if with_data else "0"],
            capture=True,
        )
    )
    run([python, "-m", "pip", "check"], capture=True)
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    venv = (args.venv or ROOT / ".venv").expanduser().resolve()
    if args.inplace:
        python = choose_python(args.python)
    else:
        python = str(environment_python(venv))
        if not Path(python).is_file():
            if args.check:
                raise RuntimeError(f"Environment not found: {python}; run setup first.")
            base_python = choose_python(args.python)
            if venv.exists() and any(venv.iterdir()):
                raise RuntimeError(
                    f"Refusing to reuse a non-empty directory without a Python environment: {venv}"
                )
            print(f"Creating environment: {venv}", flush=True)
            run([base_python, "-m", "venv", str(venv)])
    if python_version(python) < MIN_PYTHON:
        raise RuntimeError("The selected environment requires Python 3.11+.")

    with_data = args.with_data or args.download_winoground
    if not args.check:
        extras = "dev,data" if with_data else "dev"
        print("Installing project dependencies...", flush=True)
        run([python, "-m", "pip", "install", "--editable", f"{ROOT}[{extras}]"])
        for folder in (
            ROOT / "data/retrieval/images",
            ROOT / "data/winoground",
            ROOT / "output/local",
        ):
            folder.mkdir(parents=True, exist_ok=True)
        created = write_local_config(
            args.config,
            args.images_root.expanduser().resolve()
            if args.images_root
            else ROOT / "data/retrieval/images",
            args.manifest.expanduser().resolve()
            if args.manifest
            else ROOT / "data/retrieval/pairs.yaml",
            args.device or "auto",
            overwrite=args.overwrite_config,
        )
        print(f"{'Created' if created else 'Preserved'} config: {args.config}", flush=True)
        if args.download_winoground:
            code = """
from pathlib import Path
from clip_retrieval.config import load_config
import sys
settings = load_config(Path(sys.argv[1])).winoground
if settings is None:
    raise ValueError('Config needs a winoground section')
if settings.manifest != settings.images_root / 'examples.jsonl':
    raise ValueError('Download requires manifest: <images_root>/examples.jsonl')
print(settings.manifest)
"""
            existing = Path(run([python, "-c", code, str(args.config)], capture=True).strip())
            if not existing.exists():
                run(
                    [
                        python,
                        "-m",
                        "clip_retrieval.export_winoground",
                        "--output-dir",
                        str(existing.parent),
                    ]
                )
            else:
                print(f"Preserved existing Winoground export: {existing}", flush=True)
        if args.download_model:
            code = (
                "from pathlib import Path; from clip_retrieval.config import load_config; "
                "from clip_retrieval.minimal import build_encoder; "
                "import sys; build_encoder(load_config(Path(sys.argv[1])))"
            )
            run([python, "-c", code, str(args.config)])
        if not args.no_tests:
            run([python, "-m", "pytest", "-q"])

    report = check_environment(python, args.config, args.device or "config", with_data)
    if not args.check:
        destination = ROOT / ".local/setup.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Environment check passed.")
    print(f'Retrieval: "{python}" -m clip_retrieval --config "{args.config}" --task retrieval')
    if not report["retrieval_ready"]:
        print(
            "Retrieval data is not ready. Prepare real images/captions and update the local config."
        )
    if not report["winoground_ready"]:
        print("Winoground data is not ready. See docs/QUICKSTART.md for authorized data export.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Setup failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
