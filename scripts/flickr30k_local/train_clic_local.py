"""Small CLIC-inspired experiment; not an exact reproduction of Peleg et al."""

import argparse
import json
import random
import re
import time

import numpy as np
import torch
from baseline import RESULTS, ROOT, encode_images, extract_flickr, model_bundle, synchronize
from PIL import Image
from train_plain import read_rows, validate

STOP = set(
    (
        "a an the and or is are was were with from that this there their his her its they them "
        "into onto over under near next while where which who for of on in to at by as it man "
        "woman men women person people one two three four five young old small large little white "
        "black blue red green brown standing sitting wearing holding looking background"
    ).split()
)
WORD = re.compile(r"\b[A-Za-z]{4,}\b")


def clean(s):
    return s.strip().rstrip(" .")


def swap_words(a, b, rng):
    """Swap distinct content words across two captions; lightweight POS-free approximation."""
    aa = [
        (m.group(), m.start(), m.end()) for m in WORD.finditer(a) if m.group().lower() not in STOP
    ]
    bb = [
        (m.group(), m.start(), m.end()) for m in WORD.finditer(b) if m.group().lower() not in STOP
    ]
    pairs = [(x, y) for x in aa for y in bb if x[0].lower() != y[0].lower()]
    if not pairs:
        return None
    x, y = rng.choice(pairs)
    return a[: x[1]] + y[0] + a[x[2] :] + ". " + b[: y[1]] + x[0] + b[y[2] :]


def joined_image(a, b, left_first, preprocess):
    with Image.open(ROOT / a["path"]) as ia, Image.open(ROOT / b["path"]) as ib:
        ia, ib = ia.convert("RGB"), ib.convert("RGB")
        if not left_first:
            ia, ib = ib, ia
        # Equal-width panels preserve both scenes and avoid aspect-ratio leaks.
        panel = 224
        canvas = Image.new("RGB", (panel * 2, panel), "white")
        for i, im in enumerate((ia, ib)):
            im.thumbnail((panel, panel))
            canvas.paste(im, (i * panel + (panel - im.width) // 2, (panel - im.height) // 2))
        return preprocess(canvas)


def encode_normalized_text(model, tokens):
    return torch.nn.functional.normalize(model.encode_text(tokens).float(), dim=-1)


def contrastive(model, images, text_vec):
    logits = model.logit_scale.exp().clamp(max=100) * images @ text_vec.T
    labels = torch.arange(len(images), device=images.device)
    return (
        torch.nn.functional.cross_entropy(logits, labels)
        + torch.nn.functional.cross_entropy(logits.T, labels)
    ) / 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-limit", type=int, default=3000)
    p.add_argument("--val-limit", type=int, default=500)
    p.add_argument("--pairs", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=5489)
    args = p.parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_rows(extract_flickr("train", args.train_limit))
    val_rows = read_rows(extract_flickr("validation", args.val_limit))
    model, preprocess, tokenizer, dev = model_bundle()
    if dev != "mps":
        raise RuntimeError("MPS unavailable")
    for param in model.visual.parameters():
        param.requires_grad_(False)
    # Validation and ordinary-step image features remain fixed.
    val_images = encode_images(model, preprocess, [ROOT / r["path"] for r in val_rows], dev, 32)
    single_images = encode_images(model, preprocess, [ROOT / r["path"] for r in rows], dev, 32)
    count = min(args.pairs, len(rows))
    anchors = list(range(count))
    rng.shuffle(anchors)
    partners = [rng.randrange(len(rows)) for _ in anchors]
    partners = [
        (v + 1) % len(rows) if v == a else v for a, v in zip(anchors, partners, strict=False)
    ]
    mosaics = []
    positives = [[] for _ in range(4)]
    negatives = []
    valid = []
    for a, b in zip(anchors, partners, strict=False):
        x, y = rows[a], rows[b]
        left_first = bool(rng.getrandbits(1))
        mosaics.append(joined_image(x, y, left_first, preprocess))
        ca, cb = [clean(s) for s in x["captions"]], [clean(s) for s in y["captions"]]
        if not left_first:
            ca, cb = cb, ca
        positives[0].append(ca[0] + ". " + cb[0])
        positives[1].append(cb[0] + ". " + ca[0])
        positives[2].append(ca[1] + ". " + cb[1])
        positives[3].append(cb[2] + ". " + ca[2])
        n = swap_words(ca[0], cb[0], rng)
        negatives.append(n or positives[0][-1])
        valid.append(n is not None)
    mosaic_features = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, count, 32):
            batch = torch.stack(mosaics[start : start + 32]).to(dev)
            x = torch.nn.functional.normalize(model.encode_image(batch).float(), dim=-1)
            mosaic_features.append(x.cpu())
    mosaic_features = torch.cat(mosaic_features).numpy()
    del mosaics
    optimizer = torch.optim.AdamW(
        (x for x in model.parameters() if x.requires_grad),
        lr=args.lr,
        betas=(0.9, 0.98),
        weight_decay=0.1,
    )
    checkpoint = ROOT / "checkpoints/clic_local_best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    initial = validate(model, tokenizer, val_images, val_rows, dev, 64)
    best = initial["text_to_image"]["R@1"] + initial["image_to_text"]["R@1"]
    history = [{"epoch": 0, "metrics": initial, "selection_score": best}]
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = np.random.permutation(count)
        losses = []
        for start in range(0, count, args.batch_size):
            ids = order[start : start + args.batch_size]
            if len(ids) < 2:
                continue
            model.train()
            optimizer.zero_grad(set_to_none=True)
            composite_image_features = torch.from_numpy(mosaic_features[ids]).to(dev)
            positive_text_features = [
                encode_normalized_text(model, tokenizer([texts[int(i)] for i in ids]).to(dev))
                for texts in positives
            ]
            multi_positive_loss = (
                sum(
                    contrastive(model, composite_image_features, text_features)
                    for text_features in positive_text_features
                )
                / 4
            )
            valid_negative_positions = [j for j, i in enumerate(ids) if valid[int(i)]]
            if valid_negative_positions:
                negative_captions = [negatives[int(ids[j])] for j in valid_negative_positions]
                negative_text_features = encode_normalized_text(
                    model, tokenizer(negative_captions).to(dev)
                )
                matched_image_features = composite_image_features[valid_negative_positions]
                negative_scores = model.logit_scale.exp().clamp(max=100) * (
                    matched_image_features * negative_text_features
                ).sum(-1)
                negative_loss = (
                    sum(
                        torch.nn.functional.softplus(
                            negative_scores
                            - model.logit_scale.exp().clamp(max=100)
                            * (
                                matched_image_features * text_features[valid_negative_positions]
                            ).sum(-1)
                        ).mean()
                        for text_features in positive_text_features
                    )
                    / 4
                )
            else:
                negative_loss = torch.zeros((), device=dev)
            order_consistency_loss = (
                (positive_text_features[0] - positive_text_features[1]).norm(dim=-1).mean()
            )
            clic_loss = 0.5 * multi_positive_loss + 0.5 * negative_loss + order_consistency_loss
            clic_loss.backward()
            optimizer.step()
            losses.append(float(clic_loss.detach().cpu()))
            # As in CLIC, alternate with an ordinary single-image CLIP step.
            optimizer.zero_grad(set_to_none=True)
            original = [anchors[int(i)] for i in ids]
            single = torch.from_numpy(single_images[original]).to(dev)
            captions = [rows[j]["captions"][0] for j in original]
            standard_text_features = encode_normalized_text(model, tokenizer(captions).to(dev))
            standard_loss = contrastive(model, single, standard_text_features)
            standard_loss.backward()
            optimizer.step()
            losses.append(float(standard_loss.detach().cpu()))
        synchronize(dev)
        metrics = validate(model, tokenizer, val_images, val_rows, dev, 64)
        score = metrics["text_to_image"]["R@1"] + metrics["image_to_text"]["R@1"]
        history.append(
            {
                "epoch": epoch,
                "loss_mean": float(np.mean(losses)),
                "metrics": metrics,
                "selection_score": score,
            }
        )
        print(json.dumps(history[-1]), flush=True)
        if score > best:
            best = score
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
    result = {
        "method": "CLIC-inspired local approximation",
        "config": vars(args),
        "pairs": count,
        "negative_pairs": int(sum(valid)),
        "seconds_training_only": time.perf_counter() - started,
        "best_epoch": max(history, key=lambda x: x["selection_score"])["epoch"],
        "checkpoint": str(checkpoint),
        "history": history,
    }
    (RESULTS / "clic_local_train.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
