"""Device selection utilities."""

from __future__ import annotations

import torch


def choose_device(requested: str) -> torch.device:
    """Resolve an explicit device or select the best available device."""

    requested = requested.lower()
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
