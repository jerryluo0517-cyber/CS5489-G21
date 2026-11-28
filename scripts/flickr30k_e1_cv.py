"""Tune the E1 text-tower learning rate on three Flickr30K training folds."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from flickr30k_pca_cv import evaluate, load_rows
from torch.nn import functional as F

from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.experiment import hash_file, write_json

MODEL = "ViT-B-32-quickgelu"
LEARNING_RATES = (5e-6, 1e-5)
FOLDS = 3
BATCH_SIZE = 64
WEIGHT_DECAY = 0.01


def ids_digest(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(row["id"] for row in rows).encode()).hexdigest()


def train_one_epoch(
    encoder: ClipEncoder,
    images: torch.Tensor,
    tokens: torch.Tensor,
    fit: np.ndarray,
    learning_rate: float,
    seed: int,
) -> int:
    model = encoder.model
    model.requires_grad_(True)
    model.visual.requires_grad_(False)
    model.train()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    captions = random.Random(seed)
    order = rng.permutation(fit)
    optimizer = torch.optim.AdamW(
        (param for param in model.parameters() if param.requires_grad),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    steps = 0
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start : start + BATCH_SIZE]
        if len(batch) < 2:
            continue
        positions = [captions.randrange(tokens.shape[1]) for _ in batch]
        token_batch = tokens[batch, positions].to(encoder.device)
        image_batch = images[batch].to(encoder.device)
        targets = torch.arange(len(batch), device=encoder.device)
        optimizer.zero_grad(set_to_none=True)
        texts = F.normalize(model.encode_text(token_batch).float(), dim=-1)
        scale = model.logit_scale.exp().clamp(max=100)
        logits = scale * (image_batch @ texts.T)
        loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
        loss.backward()
        optimizer.step()
        steps += 1
    if not torch.isfinite(loss).item():
        raise RuntimeError(f"Training loss is non-finite for learning rate {learning_rate:g}")
    return steps


def refit_selected(
    args: argparse.Namespace,
    encoder: ClipEncoder,
    project: Path,
    training: list[dict],
    sample: list[dict],
    images: torch.Tensor,
    tokens: torch.Tensor,
    selection: dict,
) -> None:
    rate = selection["selected_learning_rate"]
    print(f"Refitting the locked learning rate {rate:g} on {len(sample)} images", flush=True)
    steps = train_one_epoch(encoder, images, tokens, np.arange(len(sample)), rate, args.seed)
    encoder.model.eval()

    path = project / "data" / "flickr30k" / "test.json"
    test = load_rows(path)
    if {row["id"] for row in training} & {row["id"] for row in test}:
        raise ValueError("Training and test image IDs overlap")
    test_images = encoder.encode_images([project / row["path"] for row in test])
    test_captions = [caption for row in test for caption in row["captions"]]
    text = encoder.encode_texts(test_captions)
    write_json(
        args.output,
        {
            "selection_sha256": hash_file(args.selection),
            "selected_learning_rate": rate,
            "encoding_device": str(encoder.device),
            "training_images": len(sample),
            "epochs": 1,
            "optimizer_steps": steps,
            "test_images": len(test),
            "test_manifest_sha256": hash_file(path),
            "test": evaluate(test_images.numpy(), text.numpy()),
        },
    )
    print(f"Saved fixed-configuration test results to {args.output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Prepared Flickr30K project")
    parser.add_argument(
        "--initial-checkpoint", type=Path, required=True, help="OpenAI CLIP weights"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Refit and test a completed CV selection")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=5489)
    args = parser.parse_args()
    project = args.project.resolve()
    manifest = project / "data" / "flickr30k" / "train.json"
    train = load_rows(manifest)
    if not 6 <= args.sample_size <= len(train):
        parser.error("--sample-size must be between 6 and the size of the training split")
    if not args.initial_checkpoint.is_file():
        parser.error("--initial-checkpoint must be a local model weights file")

    indices = np.random.default_rng(args.seed).permutation(len(train))[: args.sample_size]
    sample = [train[index] for index in indices]
    selection = None
    if args.selection:
        if args.output.resolve() == args.selection.resolve():
            parser.error("--output must be separate from --selection")
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        expected = {
            "seed": args.seed,
            "sampled_ids_sha256": ids_digest(sample),
            "train_manifest_sha256": hash_file(manifest),
            "initial_checkpoint_sha256": hash_file(args.initial_checkpoint),
            "epochs_per_fold": 1,
            "batch_size": BATCH_SIZE,
            "weight_decay": WEIGHT_DECAY,
        }
        if any(selection.get(key) != value for key, value in expected.items()):
            raise ValueError("CV selection does not match the refit settings or data")
        if selection["selected_learning_rate"] not in LEARNING_RATES:
            raise ValueError("CV selection contains an unexpected learning rate")
    folds = np.array_split(np.arange(len(sample)), FOLDS)
    encoder = ClipEncoder(MODEL, str(args.initial_checkpoint.absolute()), args.device, 32, 128)
    print(f"Encoding {len(sample)} training images on {encoder.device}", flush=True)
    images = encoder.encode_images([project / row["path"] for row in sample])
    captions = [caption for row in sample for caption in row["captions"]]
    tokens = encoder.tokenizer(captions).reshape(len(sample), 5, -1)
    if selection is not None:
        refit_selected(args, encoder, project, train, sample, images, tokens, selection)
        return
    initial = {
        key: value.detach().to("cpu", copy=True)
        for key, value in encoder.model.state_dict().items()
    }

    results = {rate: [] for rate in LEARNING_RATES}
    for number, held_out in enumerate(folds, start=1):
        fit = np.setdiff1d(np.arange(len(sample)), held_out)
        for rate in LEARNING_RATES:
            encoder.model.load_state_dict(initial)
            steps = train_one_epoch(encoder, images, tokens, fit, rate, args.seed)
            encoder.model.eval()
            text = encoder.encode_texts(
                [caption for i in held_out for caption in sample[i]["captions"]]
            )
            metrics = evaluate(images[held_out].numpy(), text.numpy())
            mean_r1 = (metrics["text_to_image_R@1"] + metrics["image_to_text_R@1"]) / 2
            results[rate].append(
                {
                    "fold": number,
                    "training_images": len(fit),
                    "validation_images": len(held_out),
                    "validation_ids_sha256": ids_digest([sample[i] for i in held_out]),
                    "optimizer_steps": steps,
                    "mean_bidirectional_R@1_pct": mean_r1,
                    **metrics,
                }
            )
            print(f"Fold {number}/{FOLDS}, lr={rate:g}: mean R@1 {mean_r1:.2f}%", flush=True)
            gc.collect()
            if encoder.device.type == "mps":
                torch.mps.empty_cache()

    candidates = []
    for rate, rows in results.items():
        scores = [row["mean_bidirectional_R@1_pct"] for row in rows]
        candidates.append(
            {
                "learning_rate": rate,
                "mean_R@1_pct": float(np.mean(scores)),
                "sample_std_pp": float(np.std(scores, ddof=1)),
                "folds": rows,
            }
        )
    winner = max(candidates, key=lambda item: (item["mean_R@1_pct"], -item["learning_rate"]))
    write_json(
        args.output,
        {
            "model": f"OpenAI CLIP {MODEL}",
            "encoding_device": str(encoder.device),
            "torch": torch.__version__,
            "seed": args.seed,
            "sampled_train_images": len(sample),
            "sampled_ids_sha256": ids_digest(sample),
            "train_manifest_sha256": hash_file(manifest),
            "initial_checkpoint_sha256": hash_file(args.initial_checkpoint),
            "epochs_per_fold": 1,
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "selection": "Highest mean of validation T2I and I2T R@1 across the three folds",
            "candidates": candidates,
            "selected_learning_rate": winner["learning_rate"],
        },
    )
    print(f"Selected {winner['learning_rate']:g}; wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
