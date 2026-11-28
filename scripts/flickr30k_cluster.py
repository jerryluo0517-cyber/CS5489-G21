"""Analyze Flickr30K retrieval errors by clustering frozen CLIP image features."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
from flickr30k_pca_cv import CAPTIONS_PER_IMAGE, load_rows
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.experiment import hash_file, write_json
from clip_retrieval.metrics import compute_retrieval_metrics

MODEL = "ViT-B-32-quickgelu"
DIMENSIONS = 512
REPRESENTATIVES = 4


def load_features(path: Path, image_count: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        images, texts = cache["images"], cache["texts"]
    for label, matrix, rows in (
        ("images", images, image_count),
        ("texts", texts, image_count * CAPTIONS_PER_IMAGE),
    ):
        if matrix.shape != (rows, DIMENSIONS):
            raise ValueError(f"Unexpected {label} feature shape in {path}: {matrix.shape}")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5):
            raise ValueError(f"Expected finite unit-normalized {label} features in {path}")
    return images, texts


def top1_hits(images: np.ndarray, texts: np.ndarray) -> dict[str, np.ndarray]:
    scores = images @ texts.T
    image_index = np.arange(len(images))
    matches = image_index[:, None] == np.repeat(image_index, CAPTIONS_PER_IMAGE)[None, :]
    return {
        direction: np.array(
            compute_retrieval_metrics(matrix, relevance, k_values=(1,)).first_relevant_ranks
        )
        == 1
        for direction, matrix, relevance in (
            ("text_to_image", scores.T, matches.T),
            ("image_to_text", scores, matches),
        )
    }


def summarize(
    hits_by_model: dict[str, dict[str, np.ndarray]],
    images_in_group: np.ndarray,
) -> dict:
    scores = {}
    for direction, mask in (
        ("text_to_image", np.repeat(images_in_group, CAPTIONS_PER_IMAGE)),
        ("image_to_text", images_in_group),
    ):
        queries = int(mask.sum())
        hits = {
            model: int(results[direction][mask].sum()) for model, results in hits_by_model.items()
        }
        scores[direction] = {"queries": queries, "hits_at_1": hits}
    return scores


def save_representatives(records: list[dict], project: Path, output: Path) -> None:
    tile = 176
    gap = 12
    header = 68
    panel_width = 2 * (tile + gap)
    panel_height = 2 * (tile + gap) + 48
    rows = (len(records) + 1) // 2
    canvas = Image.new("RGB", (2 * panel_width + gap, header + rows * panel_height), "#f7f8fa")
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=24)
    label_font = ImageFont.load_default(size=17)
    draw.text((gap, 18), "Flickr30K image clusters", font=title_font, fill="#17283b")
    draw.text(
        (gap, 47),
        "Test images nearest to each training cluster center",
        font=label_font,
        fill="#3c4c5e",
    )
    for index, record in enumerate(records):
        left = gap + (index % 2) * panel_width
        top = header + (index // 2) * panel_height
        title = f"Cluster {record['cluster']}  ·  {record['test_images']} test images"
        draw.text((left, top + 6), title, font=label_font, fill="#17283b")
        for position, sample in enumerate(record["representatives"]):
            with Image.open(project / sample["path"]) as source:
                thumb = ImageOps.contain(source.convert("RGB"), (tile, tile))
            x = left + (position % 2) * (tile + gap)
            y = top + 36 + (position // 2) * (tile + gap)
            draw.rectangle((x, y, x + tile - 1, y + tile - 1), fill="#e3e7eb")
            canvas.paste(thumb, (x + (tile - thumb.width) // 2, y + (tile - thumb.height) // 2))
    canvas.save(output, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True, help="Prepared Flickr30K project")
    parser.add_argument("--e0-cache", type=Path, required=True)
    parser.add_argument("--e1-cache", type=Path, required=True)
    parser.add_argument(
        "--initial-checkpoint", type=Path, required=True, help="Local OpenAI weights"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--clusters", type=int, default=8)
    parser.add_argument("--seed", type=int, default=5489)
    args = parser.parse_args()

    project = args.project.resolve()
    data = project / "data" / "flickr30k"
    train_path, test_path = data / "train.json", data / "test.json"
    train, test = load_rows(train_path), load_rows(test_path)
    if not 2 <= args.clusters <= args.sample_size <= len(train):
        parser.error("Require 2 <= --clusters <= --sample-size <= number of training images")
    if {row["id"] for row in train} & {row["id"] for row in test}:
        raise ValueError("Training and test image IDs overlap")
    if not args.initial_checkpoint.is_file():
        parser.error("--initial-checkpoint must be a local model weights file")

    e0_images, e0_texts = load_features(args.e0_cache, len(test))
    e1_images, e1_texts = load_features(args.e1_cache, len(test))
    if not np.array_equal(e0_images, e1_images):
        raise ValueError("E0 and E1 must share identical image features")

    indices = np.random.default_rng(args.seed).permutation(len(train))[: args.sample_size]
    sample = [train[index] for index in indices]
    encoder = ClipEncoder(MODEL, str(args.initial_checkpoint.absolute()), args.device, 32, 128)
    print(f"Encoding {len(sample)} training images on {encoder.device}", flush=True)
    train_images = encoder.encode_images([project / row["path"] for row in sample]).numpy()

    clusterer = KMeans(n_clusters=args.clusters, n_init=10, random_state=args.seed)
    with threadpool_limits(limits=4):
        clusterer.fit(train_images)
        distances = clusterer.transform(e0_images)
    labels = distances.argmin(axis=1)
    hits = {"E0": top1_hits(e0_images, e0_texts), "E1": top1_hits(e1_images, e1_texts)}

    clusters = []
    for index in range(args.clusters):
        members = np.flatnonzero(labels == index)
        nearest = members[np.argsort(distances[members, index], kind="stable")[:REPRESENTATIVES]]
        clusters.append(
            {
                "cluster": index + 1,
                "train_images": int(np.count_nonzero(clusterer.labels_ == index)),
                "test_images": len(members),
                "recall": summarize(hits, labels == index),
                "representatives": [
                    {"id": test[i]["id"], "path": test[i]["path"]} for i in nearest
                ],
            }
        )

    summary = {
        "model": f"OpenAI CLIP {MODEL}",
        "encoding_device": str(encoder.device),
        "seed": args.seed,
        "dimensions": DIMENSIONS,
        "cluster_count": args.clusters,
        "kmeans_initializations": clusterer.n_init,
        "sampled_train_images": len(sample),
        "sampled_ids_sha256": hashlib.sha256(
            "\n".join(row["id"] for row in sample).encode()
        ).hexdigest(),
        "train_manifest_sha256": hash_file(train_path),
        "test_manifest_sha256": hash_file(test_path),
        "initial_checkpoint_sha256": hash_file(args.initial_checkpoint),
        "test_cache_sha256": {"E0": hash_file(args.e0_cache), "E1": hash_file(args.e1_cache)},
        "test_images": len(test),
        "test_captions": len(test) * CAPTIONS_PER_IMAGE,
        "overall": summarize(hits, np.ones(len(test), dtype=bool)),
        "clusters": clusters,
    }
    write_json(args.output_dir / "clustering_results.json", summary)
    save_representatives(clusters, project, args.output_dir / "cluster_representatives.jpg")
    print(f"Saved cluster metrics and representative images in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
