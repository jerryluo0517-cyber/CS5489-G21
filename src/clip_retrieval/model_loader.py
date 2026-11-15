"""Load frozen CLIP-family weights together with their evaluation transforms and tokenizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import open_clip
import torch

from clip_retrieval.config import ModelConfig
from clip_retrieval.experiment import hash_file

CLIPS_TOKENIZER = "hf-hub:UCSC-VLAA/ViT-L-14-CLIPS-224-Recap-DataComp-1B"


@dataclass
class LoadedModel:
    """All model-specific inference components; never mix tokenizers across models."""

    model: torch.nn.Module
    preprocess: Any
    tokenizer: Any
    metadata: dict[str, Any]


def _clips_module() -> Any:
    try:
        return import_module("clips")
    except ImportError as error:
        raise ImportError(
            "CLIPS requires the official 'clips' module. Add the CLIC/CLIPS repository "
            "to PYTHONPATH; see docs/EVALUATION.md. No tokenizer fallback is used."
        ) from error


def load_local_checkpoint(model: torch.nn.Module, path: Path) -> None:
    """Strictly load tensor weights, optionally wrapped by state_dict/model and DDP."""

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict):
        for key in ("state_dict", "model"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Checkpoint has no tensor state dict: {path}")
    # These wrappers occur in DDP and the CLIC model wrapper. Architecture stays strict.
    for prefix in ("module.", "model."):
        if all(isinstance(key, str) and key.startswith(prefix) for key in state):
            state = {key[len(prefix) :]: value for key, value in state.items()}
    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(f"Checkpoint state dict must contain only tensors: {path}")
    model.load_state_dict(state, strict=True)


def load_model(config: ModelConfig, device: torch.device) -> LoadedModel:
    """Load OpenCLIP, official CLIPS, or HF CLIC, then apply an optional checkpoint."""

    if config.checkpoint is not None and not config.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {config.checkpoint}")
    # Check optional dependencies before initializing/downloading large models.
    clips = _clips_module() if "clips" in (config.backend, config.tokenizer_backend) else None
    if config.backend == "clips":
        model, preprocess = clips.create_model_from_pretrained(config.name)
    else:
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.name, pretrained=config.pretrained, device="cpu"
        )
    if config.checkpoint is not None:
        load_local_checkpoint(model, config.checkpoint)
    model = model.to(device)
    model.eval()
    model.requires_grad_(False)

    tokenizer_name = config.tokenizer_name or (
        CLIPS_TOKENIZER if config.tokenizer_backend == "clips" else config.name
    )
    context_length = getattr(model, "context_length", None)
    tokenizer_options = {"context_length": context_length} if context_length is not None else {}
    tokenizer_factory = (
        clips.get_tokenizer if config.tokenizer_backend == "clips" else open_clip.get_tokenizer
    )
    tokenizer = tokenizer_factory(tokenizer_name, **tokenizer_options)
    metadata = {
        "requested": asdict(config),
        "resolved_device": str(device),
        "tokenizer_name": tokenizer_name,
        "tokenizer_backend": config.tokenizer_backend,
        "context_length": context_length,
        "preprocess": repr(preprocess),
        "preprocess_config": getattr(getattr(model, "visual", None), "preprocess_cfg", None),
        "checkpoint_sha256": hash_file(config.checkpoint) if config.checkpoint else None,
        "frozen": True,
    }
    return LoadedModel(model, preprocess, tokenizer, metadata)
