"""Frozen CLIP encoder wrapper."""

from __future__ import annotations

from pathlib import Path

import open_clip
import torch
from PIL import Image

from clip_retrieval.device import choose_device


class ClipEncoder:
    """Encode images and captions without updating CLIP parameters."""

    def __init__(
        self,
        model_name: str,
        pretrained: str,
        device: str,
        image_batch_size: int,
        text_batch_size: int,
    ) -> None:
        if image_batch_size < 1 or text_batch_size < 1:
            raise ValueError("Image and text batch sizes must be positive")
        self.device = choose_device(device)
        self.image_batch_size = image_batch_size
        self.text_batch_size = text_batch_size
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=self.device,
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.model.requires_grad_(False)

    def _load_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            return self.preprocess(image.convert("RGB"))

    def encode_images(self, paths: list[Path]) -> torch.Tensor:
        """Return L2-normalized image features as [N, D] CPU tensors."""

        if not paths:
            raise ValueError("At least one image is required")
        features: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(paths), self.image_batch_size):
                batch_paths = paths[start : start + self.image_batch_size]
                images = torch.stack([self._load_image(path) for path in batch_paths])
                batch_features = self.model.encode_image(images.to(self.device))
                batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                features.append(batch_features.float().cpu())
        return torch.cat(features, dim=0)

    def encode_texts(self, captions: list[str]) -> torch.Tensor:
        """Return L2-normalized text features as [N, D] CPU tensors."""

        if not captions:
            raise ValueError("At least one caption is required")
        features: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(captions), self.text_batch_size):
                batch = captions[start : start + self.text_batch_size]
                tokens = self.tokenizer(batch).to(self.device)
                batch_features = self.model.encode_text(tokens)
                batch_features = batch_features / batch_features.norm(dim=-1, keepdim=True)
                features.append(batch_features.float().cpu())
        return torch.cat(features, dim=0)
