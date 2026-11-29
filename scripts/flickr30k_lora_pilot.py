"""Reproduce the matched plain-text and LoRA validation pilots on Flickr30K."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import open_clip
import torch
from flickr30k_common import CAPTIONS_PER_IMAGE, evaluate, load_rows
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize

from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.experiment import hash_file, write_json

MODEL = "ViT-B-32-quickgelu"
BATCH_IMAGES = 16
WEIGHT_DECAY = 0.01
LORA_RANK = 8
LORA_ALPHA = 16
PILOTS = {"plain": 1e-5, "lora": 1e-4}


class QueryValueLoRA(nn.Module):
    """Add separate low-rank updates to the query and value projections."""

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        width = weight.shape[1]
        if weight.shape != (3 * width, width) or width < LORA_RANK:
            raise ValueError("Expected a fused square QKV projection that supports rank 8")
        self.down = nn.Parameter(weight.new_empty(2, LORA_RANK, width))
        self.up = nn.Parameter(weight.new_zeros(2, width, LORA_RANK))
        limit = 1.0 / math.sqrt(width)
        nn.init.uniform_(self.down, -limit, limit)

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        query, key, value = weight.chunk(3, dim=0)
        delta_query, delta_value = (self.up @ self.down) * (LORA_ALPHA / LORA_RANK)
        return torch.cat((query + delta_query, key, value + delta_value), dim=0)


def install_lora(model: nn.Module) -> None:
    model.requires_grad_(False)
    for block in model.transformer.resblocks:
        attention = block.attn
        adapter = QueryValueLoRA(attention.in_proj_weight)
        parametrize.register_parametrization(attention, "in_proj_weight", adapter)
    model.logit_scale.requires_grad_(True)


def contrastive_loss(logits: torch.Tensor) -> torch.Tensor:
    """Use five caption positions with one positive per image at each position."""
    batch_size = logits.shape[0]
    targets = torch.arange(batch_size, device=logits.device)
    text_loss = F.cross_entropy(logits.T, targets.repeat_interleave(CAPTIONS_PER_IMAGE))
    positions = logits.reshape(batch_size, batch_size, CAPTIONS_PER_IMAGE)
    grouped = positions.permute(2, 0, 1).flatten(0, 1)
    image_loss = F.cross_entropy(grouped, targets.repeat(CAPTIONS_PER_IMAGE))
    return (text_loss + image_loss) / 2


def train_epoch(
    encoder: ClipEncoder,
    images: torch.Tensor,
    tokens: torch.Tensor,
    batches: list[np.ndarray],
    method: str,
    seed: int,
) -> int:
    model = encoder.model
    model.requires_grad_(True)
    model.visual.requires_grad_(False)
    model.eval()
    torch.manual_seed(seed)
    if method == "lora":
        probe = tokens[0].to(encoder.device)
        with torch.inference_mode():
            before = model.encode_text(probe)
        install_lora(model)
        with torch.inference_mode():
            torch.testing.assert_close(model.encode_text(probe), before, atol=1e-6, rtol=1e-5)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    count = sum(parameter.numel() for parameter in parameters)
    optimizer = torch.optim.AdamW(parameters, lr=PILOTS[method], weight_decay=WEIGHT_DECAY)
    model.train()
    print(f"{method}: training {count:,} parameters in {len(batches)} updates", flush=True)
    for step, batch in enumerate(batches, start=1):
        image = images[batch].to(encoder.device)
        captions = tokens[batch].flatten(0, 1).to(encoder.device)
        optimizer.zero_grad(set_to_none=True)
        text = F.normalize(model.encode_text(captions).float(), dim=-1)
        scale = model.logit_scale.exp().clamp(max=100)
        loss = contrastive_loss(scale * (image @ text.T))
        if not torch.isfinite(loss).item():
            raise RuntimeError(f"Non-finite loss at {method} update {step}")
        loss.backward()
        optimizer.step()
        if step % 32 == 0 or step == len(batches):
            print(f"{method}: {step}/{len(batches)} updates", flush=True)
    model.zero_grad(set_to_none=True)
    model.eval()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Prepared Flickr30K project")
    parser.add_argument(
        "--initial-checkpoint", type=Path, required=True, help="OpenAI CLIP weights"
    )
    parser.add_argument("--output", type=Path, required=True, help="Validation results JSON path")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--train-images", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=5489)
    args = parser.parse_args()
    if not args.initial_checkpoint.is_file():
        parser.error("--initial-checkpoint must be a local model weights file")

    project = args.project.resolve()
    data = project / "data" / "flickr30k"
    train_path, validation_path = data / "train.json", data / "validation.json"
    train, validation = load_rows(train_path), load_rows(validation_path)
    if not 2 <= args.train_images <= len(train):
        parser.error("--train-images must be between 2 and the training split size")
    if {row["id"] for row in train} & {row["id"] for row in validation}:
        raise ValueError("Training and validation image IDs overlap")

    rng = np.random.default_rng(args.seed)
    subset = [train[i] for i in rng.choice(len(train), size=args.train_images, replace=False)]
    order = rng.permutation(len(subset))
    batches = [order[i : i + BATCH_IMAGES] for i in range(0, len(order), BATCH_IMAGES)]
    if len(batches[-1]) == 1:
        final = batches.pop()
        batches[-1] = np.concatenate((batches[-1], final))

    weights = str(args.initial_checkpoint.absolute())
    encoder = ClipEncoder(MODEL, weights, args.device, 32, 64)
    print(f"Encoding frozen image features on {encoder.device}", flush=True)
    train_images = encoder.encode_images([project / row["path"] for row in subset])
    validation_images = encoder.encode_images([project / row["path"] for row in validation])
    train_captions = [caption for row in subset for caption in row["captions"]]
    validation_captions = [caption for row in validation for caption in row["captions"]]
    tokens = encoder.tokenizer(train_captions).reshape(len(subset), CAPTIONS_PER_IMAGE, -1)
    initial = {
        key: value.detach().to("cpu", copy=True)
        for key, value in encoder.model.state_dict().items()
    }

    results = {}
    for method, learning_rate in PILOTS.items():
        encoder.model.load_state_dict(initial)
        count = train_epoch(encoder, train_images, tokens, batches, method, args.seed)
        text = encoder.encode_texts(validation_captions)
        scores = evaluate(validation_images.numpy(), text.numpy())
        results[method] = {"learning_rate": learning_rate, "trainable_parameters": count, **scores}
        print(
            f"{method}: validation T2I R@1={scores['text_to_image_R@1']:.2f}%, "
            f"I2T R@1={scores['image_to_text_R@1']:.2f}%",
            flush=True,
        )

    write_json(
        args.output,
        {
            "model": f"OpenAI CLIP {MODEL}",
            "device": str(encoder.device),
            "torch_version": torch.__version__,
            "open_clip_version": open_clip.__version__,
            "initial_checkpoint_sha256": hash_file(args.initial_checkpoint),
            "train_manifest_sha256": hash_file(train_path),
            "validation_manifest_sha256": hash_file(validation_path),
            "sampled_ids_sha256": hashlib.sha256(
                "\n".join(row["id"] for row in subset).encode()
            ).hexdigest(),
            "seed": args.seed,
            "training_images": len(subset),
            "training_captions_per_arm": len(train_captions),
            "validation_images": len(validation),
            "validation_captions": len(validation_captions),
            "epochs": 1,
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "max_images_per_batch": max(map(len, batches)),
            "updates_per_arm": len(batches),
            "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "targets": ["query", "value"]},
            "validation": results,
        },
    )
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
