"""Reproducible zero-shot CLIP retrieval on Flickr30k and Winoground."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf-cache"))

import numpy as np
import torch
import open_clip
from datasets import load_dataset, load_from_disk
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUN_ROOT = Path(os.environ.get("CS5489_RUN_DIR", str(ROOT))).resolve()
CACHE = RUN_ROOT / "cache"
RESULTS = RUN_ROOT / "results"
MODEL, PRETRAINED = "ViT-B-32-quickgelu", "openai"


def device(requested="auto"):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; submit GPU work through scripts/submit.sh")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    return requested


def synchronize(dev):
    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def model_bundle(checkpoint=None, requested_device="auto"):
    dev = device(requested_device)
    local_initial = ROOT / ".hf-cache/initial/openai.pt"
    initial = os.environ.get("CS5489_INITIAL_CHECKPOINT", str(local_initial) if local_initial.is_file() else PRETRAINED)
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=None if checkpoint else initial,
        cache_dir=str(Path(os.environ["HF_HOME"]) / "open_clip"))
    if checkpoint:
        checkpoint = Path(checkpoint).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model = model.eval().to(dev)
    return model, preprocess, open_clip.get_tokenizer(MODEL), dev


def extract_flickr(split="test", limit=None):
    """Keep only the official test-labelled rows; persist images for repeatable runs."""
    image_dir = DATA / "flickr30k" / "images"
    suffix = f"_{limit}" if limit else ""
    manifest = DATA / "flickr30k" / f"{split}{suffix}.json"
    image_dir.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        return manifest
    if limit:
        for existing in sorted(manifest.parent.glob(f"{split}*.json")):
            saved = json.loads(existing.read_text())
            if len(saved) >= limit:
                manifest.write_text(json.dumps(saved[:limit], ensure_ascii=False, indent=2))
                return manifest
    rows = load_dataset("AnyModal/flickr30k", split=split, streaming=True)
    records = []
    for row in rows:
        expected_label = "val" if split == "validation" else split
        if row.get("split") != expected_label:
            continue
        filename = Path(str(row["filename"])).name
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            filename += ".jpg"
        path = image_dir / filename
        if not path.exists():
            row["image"].convert("RGB").save(path, quality=95)
        records.append({"id": filename, "path": str(path.relative_to(ROOT)), "captions": list(row["original_alt_text"])})
        if limit and len(records) >= limit:
            break
    if not records:
        raise RuntimeError(f"No {split}-labelled Flickr30k rows found; inspect upstream schema/split.")
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    return manifest


@torch.inference_mode()
def encode_images(model, preprocess, paths, dev, batch_size):
    features = []
    for start in range(0, len(paths), batch_size):
        batch = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]]).to(dev)
        x = model.encode_image(batch)
        x = torch.nn.functional.normalize(x.float(), dim=-1)
        features.append(x.cpu().numpy())
    return np.concatenate(features)


@torch.inference_mode()
def encode_texts(model, tokenizer, texts, dev, batch_size):
    features = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer(texts[start:start + batch_size]).to(dev)
        x = model.encode_text(tokens)
        x = torch.nn.functional.normalize(x.float(), dim=-1)
        features.append(x.cpu().numpy())
    return np.concatenate(features)


def recall(query, gallery, correct_ids, gallery_ids, ks=(1, 5, 10), chunk=256):
    hits = {k: 0 for k in ks}
    actual_ks = {k: min(k, len(gallery)) for k in ks}
    for start in range(0, len(query), chunk):
        scores = query[start:start + chunk] @ gallery.T
        ranked = np.argsort(-scores, axis=1, kind="stable")[:, :max(actual_ks.values())]
        for offset, indices in enumerate(ranked):
            target = correct_ids[start + offset]
            for k in ks:
                if target in gallery_ids[indices[:actual_ks[k]]]:
                    hits[k] += 1
    return {f"R@{k}": hits[k] / len(query) for k in ks}


def flickr(args):
    manifest = extract_flickr()
    records = json.loads(manifest.read_text())
    paths = [ROOT / r["path"] for r in records]
    captions = [c for r in records for c in r["captions"]]
    caption_ids = np.array([r["id"] for r in records for _ in r["captions"]])
    image_ids = np.array([r["id"] for r in records])
    model, preprocess, tokenizer, dev = model_bundle(args.checkpoint, args.device)
    CACHE.mkdir(parents=True, exist_ok=True)
    tag = "baseline" if not args.checkpoint else Path(args.checkpoint).stem
    feature_path = CACHE / f"flickr30k_test_{MODEL}_{PRETRAINED}_{tag}.npz"
    t0 = time.perf_counter()
    if feature_path.exists() and not args.rebuild:
        saved = np.load(feature_path)
        image_features, text_features = saved["images"], saved["texts"]
        if len(image_features) != len(paths) or len(text_features) != len(captions):
            raise RuntimeError("Feature cache length mismatch; rerun with --rebuild")
    else:
        image_features = encode_images(model, preprocess, paths, dev, args.batch_size)
        text_features = encode_texts(model, tokenizer, captions, dev, args.batch_size)
        np.savez(feature_path, images=image_features, texts=text_features)
    synchronize(dev)
    encoding_seconds = time.perf_counter() - t0
    t0 = time.perf_counter()
    metrics = {
        "text_to_image": recall(text_features, image_features, caption_ids, image_ids),
        "image_to_text": recall(image_features, text_features, image_ids, caption_ids),
    }
    result = {"dataset": "AnyModal/flickr30k", "split": "test", "model": MODEL,
              "pretrained": PRETRAINED, "checkpoint": args.checkpoint, "device": dev, "images": len(paths),
              "captions": len(captions), "encoding_seconds_including_cache_load": encoding_seconds,
              "ranking_seconds": time.perf_counter() - t0, **metrics}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"flickr30k_{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def winoground_scores(scores):
    """scores shape: (N, 2 images, 2 captions). Strict inequalities."""
    s = np.asarray(scores)
    text = (s[:, 0, 0] > s[:, 0, 1]) & (s[:, 1, 1] > s[:, 1, 0])
    image = (s[:, 0, 0] > s[:, 1, 0]) & (s[:, 1, 1] > s[:, 0, 1])
    return {"text": float(text.mean()), "image": float(image.mean()), "group": float((text & image).mean())}


def winoground(args):
    local = DATA / "winoground"
    if not (local / "READY.json").is_file():
        raise RuntimeError("Winoground not prepared. Run .venv/bin/python scripts/prepare_winoground.py on the development machine first.")
    rows = load_from_disk(str(local))
    if len(rows) != 400:
        raise RuntimeError(f"Expected 400 Winoground groups, found {len(rows)}")
    model, preprocess, tokenizer, dev = model_bundle(args.checkpoint, args.device)
    scores = []
    t0 = time.perf_counter()
    for row in rows:
        images = torch.stack([preprocess(row["image_0"].convert("RGB")), preprocess(row["image_1"].convert("RGB"))]).to(dev)
        texts = tokenizer([row["caption_0"], row["caption_1"]]).to(dev)
        with torch.inference_mode():
            vi = torch.nn.functional.normalize(model.encode_image(images).float(), dim=-1)
            vt = torch.nn.functional.normalize(model.encode_text(texts).float(), dim=-1)
        scores.append((vi @ vt.T).cpu().numpy())
    synchronize(dev)
    result = {"dataset": "facebook/winoground", "split": "test", "model": MODEL,
              "pretrained": PRETRAINED, "checkpoint": args.checkpoint, "device": dev, "groups": len(scores),
              "seconds": time.perf_counter() - t0, **winoground_scores(scores)}
    RESULTS.mkdir(parents=True, exist_ok=True)
    tag = "baseline" if not args.checkpoint else Path(args.checkpoint).stem
    (RESULTS / f"winoground_{tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["flickr", "winoground", "extract"])
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--checkpoint")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.task == "extract":
        print(extract_flickr(args.split, args.limit))
    elif args.task == "flickr":
        flickr(args)
    else:
        winoground(args)


if __name__ == "__main__":
    main()
