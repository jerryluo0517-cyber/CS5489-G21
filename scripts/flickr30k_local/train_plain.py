"""Ordinary CLIP contrastive fine-tuning, with the image tower frozen."""

import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from baseline import (
    RESULTS,
    ROOT,
    encode_images,
    encode_texts,
    extract_flickr,
    model_bundle,
    recall,
    synchronize,
)

RELATIONS = [
    (" in front of ", " behind "),
    (" behind ", " in front of "),
    (" above ", " below "),
    (" below ", " above "),
    (" to the left of ", " to the right of "),
    (" to the right of ", " to the left of "),
    (" on top of ", " under "),
]


def hard_negative(caption):
    """Swap one explicit spatial relation; uncertain examples remain possible."""
    for source, target in RELATIONS:
        pattern = re.compile(re.escape(source), re.IGNORECASE)
        if len(pattern.findall(caption)) == 1:
            return pattern.sub(target, caption, count=1)
    return None


def read_rows(path):
    return json.loads(Path(path).read_text())


def image_features(model, preprocess, rows, dev, batch):
    paths = [ROOT / r["path"] for r in rows]
    return encode_images(model, preprocess, paths, dev, batch)


def validate(model, tokenizer, image_vecs, rows, dev, batch):
    texts = [c for r in rows for c in r["captions"]]
    image_ids = np.array([r["id"] for r in rows])
    caption_ids = np.array([r["id"] for r in rows for _ in r["captions"]])
    model.eval()
    text_vecs = encode_texts(model, tokenizer, texts, dev, batch)
    return {
        "text_to_image": recall(text_vecs, image_vecs, caption_ids, image_ids),
        "image_to_text": recall(image_vecs, text_vecs, image_ids, caption_ids),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-limit", type=int, default=3000)
    p.add_argument("--val-limit", type=int, default=500)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=5489)
    p.add_argument("--hard", action="store_true")
    p.add_argument("--hard-weight", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.1)
    args = p.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    train_rows = read_rows(extract_flickr("train", args.train_limit))
    val_rows = read_rows(extract_flickr("validation", args.val_limit))
    model, preprocess, tokenizer, dev = model_bundle()
    if dev != "mps":
        raise RuntimeError("This experiment expects MPS; verify GPU availability before training.")
    for param in model.visual.parameters():
        param.requires_grad_(False)
    # Text tower only; image features remain fixed, avoiding repeated image forward passes.
    train_images = image_features(model, preprocess, train_rows, dev, 32)
    val_images = image_features(model, preprocess, val_rows, dev, 32)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.01
    )
    RESULTS.mkdir(exist_ok=True)
    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    tag = "hard" if args.hard else "plain"
    checkpoint = checkpoint_dir / f"{tag}_text_tower_best.pt"
    baseline_metrics = validate(model, tokenizer, val_images, val_rows, dev, 64)
    best = baseline_metrics["text_to_image"]["R@1"] + baseline_metrics["image_to_text"]["R@1"]
    history = [{"epoch": 0, "metrics": baseline_metrics, "selection_score": best}]
    # Include the initial weights when selecting the best validation checkpoint.
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(train_rows))
        losses = []
        for start in range(0, len(order), args.batch_size):
            indices = order[start : start + args.batch_size]
            if len(indices) < 2:
                continue
            # Pick one of five positives for each distinct image in this step.
            captions = [random.choice(train_rows[int(i)]["captions"]) for i in indices]
            texts = tokenizer(captions).to(dev)
            images = torch.from_numpy(train_images[indices]).to(dev)
            optimizer.zero_grad(set_to_none=True)
            text_vecs = torch.nn.functional.normalize(model.encode_text(texts).float(), dim=-1)
            logits = model.logit_scale.exp().clamp(max=100) * images @ text_vecs.T
            labels = torch.arange(len(indices), device=dev)
            loss = (
                torch.nn.functional.cross_entropy(logits, labels)
                + torch.nn.functional.cross_entropy(logits.T, labels)
            ) / 2
            if args.hard:
                negative_pairs = [(j, n) for j, c in enumerate(captions) if (n := hard_negative(c))]
                if negative_pairs:
                    neg_texts = tokenizer([n for _, n in negative_pairs]).to(dev)
                    neg_vecs = torch.nn.functional.normalize(
                        model.encode_text(neg_texts).float(), dim=-1
                    )
                    selected = torch.tensor([j for j, _ in negative_pairs], device=dev)
                    pos_scores = (images[selected] * text_vecs[selected]).sum(dim=-1)
                    neg_scores = (images[selected] * neg_vecs).sum(dim=-1)
                    loss = (
                        loss
                        + args.hard_weight
                        * torch.relu(args.margin - pos_scores + neg_scores).mean()
                    )
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        synchronize(dev)
        metrics = validate(model, tokenizer, val_images, val_rows, dev, 64)
        score = metrics["text_to_image"]["R@1"] + metrics["image_to_text"]["R@1"]
        history.append(
            {
                "epoch": epoch,
                "loss": float(np.mean(losses)),
                "metrics": metrics,
                "selection_score": score,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if score > best:
            best = score
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    result = {
        "model": "ViT-B-32-quickgelu/openai",
        "train_images": len(train_rows),
        "validation_images": len(val_rows),
        "train_method": "frozen image tower; text tower symmetric contrastive loss"
        + (" plus spatial hard-negative margin loss" if args.hard else ""),
        "config": vars(args),
        "device": dev,
        "seconds": time.perf_counter() - started,
        "best_epoch": max(history, key=lambda x: x["selection_score"])["epoch"],
        "checkpoint": str(checkpoint),
        "history": history,
    }
    (RESULTS / f"{tag}_train.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
