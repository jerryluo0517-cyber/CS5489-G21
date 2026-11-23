"""Select a shared CLIP PCA dimension with three image-level validation folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.metrics import compute_retrieval_metrics

DIMENSIONS = (64, 128, 256)
CAPTIONS_PER_IMAGE = 5


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Expected unique image IDs in {path}")
    if any(len(row["captions"]) != CAPTIONS_PER_IMAGE for row in rows):
        raise ValueError(f"Expected five captions per image in {path}")
    return rows


def encode(encoder: ClipEncoder, root: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    images = encoder.encode_images([root / row["path"] for row in rows]).numpy()
    captions = [caption for row in rows for caption in row["captions"]]
    texts = encoder.encode_texts(captions).numpy()
    return images, texts.reshape(len(rows), CAPTIONS_PER_IMAGE, -1)


def fit_pca(images: np.ndarray, texts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit one centered rotation, weighting the image and text modalities equally."""
    images = images.astype(np.float64)
    texts = texts.reshape(-1, images.shape[1]).astype(np.float64)
    mean = (images.mean(axis=0) + texts.mean(axis=0)) / 2
    images -= mean
    texts -= mean
    covariance = (images.T @ images / len(images) + texts.T @ texts / len(texts)) / 2
    variances, axes = np.linalg.eigh(covariance)
    return mean, axes[:, ::-1], np.maximum(variances[::-1], 0)


def project(features: np.ndarray, mean: np.ndarray, axes: np.ndarray) -> np.ndarray:
    features = ((features - mean) @ axes).astype(np.float32)
    norm = np.linalg.norm(features, axis=-1, keepdims=True)
    return features / np.maximum(norm, np.finfo(np.float32).eps)


def evaluate(images: np.ndarray, texts: np.ndarray) -> dict[str, float]:
    texts = texts.reshape(-1, images.shape[1])
    scores = images @ texts.T
    image_ids = np.arange(len(images))
    relevance = image_ids[:, None] == np.repeat(image_ids, CAPTIONS_PER_IMAGE)[None, :]
    result = {}
    for direction, matrix, correct in (
        ("text_to_image", scores.T, relevance.T),
        ("image_to_text", scores, relevance),
    ):
        metrics = compute_retrieval_metrics(matrix, correct)
        result.update({f"{direction}_R@{k}": value * 100 for k, value in metrics.recall.items()})
    return result


def mean_r1(result: dict[str, float]) -> float:
    return (result["text_to_image_R@1"] + result["image_to_text_R@1"]) / 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, required=True, help="Archived project with Flickr30K."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=5489)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()
    root = args.project.resolve()
    data = root / "data" / "flickr30k"
    training = load_rows(data / "train.json")
    minimum_fit_images = args.sample_size - (args.sample_size + 2) // 3
    if args.sample_size > len(training) or minimum_fit_images * (CAPTIONS_PER_IMAGE + 1) <= max(
        DIMENSIONS
    ):
        parser.error("--sample-size must fit within the split and support 256 PCA axes per fold")
    draws = np.random.default_rng(args.seed).permutation(len(training))[: args.sample_size]
    sample = [training[index] for index in draws]
    model = ClipEncoder("ViT-B-32-quickgelu", "openai", args.device, 32, 128)
    print(f"Encoding {len(sample)} training images on {model.device}", flush=True)
    images, texts = encode(model, root, sample)

    folds = np.array_split(np.arange(len(sample)), 3)
    choices = {dimension: [] for dimension in (*DIMENSIONS, images.shape[1])}
    for fold_number, validation in enumerate(folds, 1):
        fit = np.setdiff1d(np.arange(len(sample)), validation)
        mean, basis, _ = fit_pca(images[fit], texts[fit])
        choices[images.shape[1]].append(evaluate(images[validation], texts[validation]))
        for dimension in DIMENSIONS:
            axes = basis[:, :dimension]
            choices[dimension].append(
                evaluate(
                    project(images[validation], mean, axes), project(texts[validation], mean, axes)
                )
            )
        print(f"Fold {fold_number}/3 completed", flush=True)

    summaries = {
        dimension: {
            "mean_bidirectional_R@1": float(np.mean([mean_r1(row) for row in scores])),
            "std_bidirectional_R@1": float(np.std([mean_r1(row) for row in scores], ddof=1)),
            "folds": scores,
        }
        for dimension, scores in choices.items()
    }
    selected = max(DIMENSIONS, key=lambda dim: summaries[dim]["mean_bidirectional_R@1"])
    print(f"Selected {selected} dimensions; opening the independent test split", flush=True)

    mean, basis, variances = fit_pca(images, texts)
    test_path = data / "test.json"
    test = load_rows(test_path)
    if {row["id"] for row in training} & {row["id"] for row in test}:
        raise ValueError("Training and test image IDs overlap")
    test_i, test_t = encode(model, root, test)
    axes = basis[:, :selected]
    report = {
        "model": model.metadata["requested"]["name"],
        "device": str(model.device),
        "seed": args.seed,
        "training_images": len(training),
        "sampled_images": len(sample),
        "sampled_ids_sha256": hashlib.sha256(
            "\n".join(row["id"] for row in sample).encode()
        ).hexdigest(),
        "validation_images_per_fold": [len(indices) for indices in folds],
        "selection": "Highest three-fold mean of the two Recall@1 directions among PCA dimensions",
        "validation": summaries,
        "selected_dimension": selected,
        "cumulative_explained_variance_pct": float(
            variances[:selected].sum() / variances.sum() * 100
        ),
        "test_images": len(test),
        "test_captions": len(test) * CAPTIONS_PER_IMAGE,
        "test_manifest_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "test": {
            "original": evaluate(test_i, test_t),
            "projected": evaluate(project(test_i, mean, axes), project(test_t, mean, axes)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
