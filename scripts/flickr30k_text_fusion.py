"""Select a frozen/fine-tuned CLIP caption feature mixture on Flickr30K validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from flickr30k_cluster import load_features
from flickr30k_common import evaluate, load_rows, mean_r1

from clip_retrieval.encoder import ClipEncoder
from clip_retrieval.experiment import hash_file, write_json

MODEL = "ViT-B-32-quickgelu"
MIXTURES = (0.25, 0.50, 0.75)


def blend(e0: np.ndarray, e1: np.ndarray, fraction_e1: float) -> np.ndarray:
    text = (1 - fraction_e1) * e0 + fraction_e1 * e1
    return text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), np.finfo(text.dtype).eps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--e1-checkpoint", type=Path, required=True)
    parser.add_argument("--e0-cache", type=Path, required=True)
    parser.add_argument("--e1-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()
    for checkpoint in (args.initial_checkpoint, args.e1_checkpoint):
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
    project = args.project.resolve()
    data = project / "data" / "flickr30k"
    validation_path, test_path = data / "validation.json", data / "test.json"
    validation = load_rows(validation_path)
    captions = [caption for row in validation for caption in row["captions"]]
    initial = str(args.initial_checkpoint.absolute())

    original = ClipEncoder(MODEL, initial, args.device, 32, 128)
    device = str(original.device)
    print(f"Encoding E0 validation features on {device}", flush=True)
    val_images = original.encode_images([project / row["path"] for row in validation]).numpy()
    val_e0 = original.encode_texts(captions).numpy()
    del original
    adapted = ClipEncoder(MODEL, initial, args.device, 32, 128, checkpoint=args.e1_checkpoint)
    print("Encoding E1 validation captions", flush=True)
    val_e1 = adapted.encode_texts(captions).numpy()

    candidates = []
    for fraction in MIXTURES:
        metrics = evaluate(val_images, blend(val_e0, val_e1, fraction))
        candidates.append({"E1_weight": fraction, "mean_R@1_pct": mean_r1(metrics), **metrics})
    chosen = max(candidates, key=lambda item: (item["mean_R@1_pct"], -item["E1_weight"]))
    weight = chosen["E1_weight"]
    print(f"Selected E1 weight {weight:.2f} on validation", flush=True)

    test = load_rows(test_path)
    if {row["id"] for row in validation} & {row["id"] for row in test}:
        raise ValueError("Validation and test image IDs overlap")
    e0_images, e0_texts = load_features(args.e0_cache, len(test))
    e1_images, e1_texts = load_features(args.e1_cache, len(test))
    if not np.array_equal(e0_images, e1_images):
        raise ValueError("E0 and E1 must share identical image features")
    write_json(
        args.output,
        {
            "model": f"OpenAI CLIP {MODEL}",
            "encoding_device": device,
            "initial_checkpoint_sha256": hash_file(args.initial_checkpoint),
            "E1_checkpoint_sha256": hash_file(args.e1_checkpoint),
            "validation_images": len(validation),
            "validation_manifest_sha256": hash_file(validation_path),
            "validation_candidates": candidates,
            "selected_E1_weight": weight,
            "selection": "Highest validation mean of T2I and I2T R@1 among interior mixtures",
            "test_images": len(test),
            "test_manifest_sha256": hash_file(test_path),
            "test_cache_sha256": {"E0": hash_file(args.e0_cache), "E1": hash_file(args.e1_cache)},
            "test": {
                "E0": evaluate(e0_images, e0_texts),
                "E1": evaluate(e0_images, e1_texts),
                "fusion": evaluate(e0_images, blend(e0_texts, e1_texts, weight)),
            },
        },
    )
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
