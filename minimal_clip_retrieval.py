from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image, ImageDraw, ImageFont


PAIRS = [
    (
        "ice_cream/101858.jpg",
        "several bowls of ice cream decorated with pineapple and fruit",
    ),
    (
        "ice_cream/104465.jpg",
        "a strawberry sundae with whipped cream in a glass",
    ),
    (
        "ice_cream/1164.jpg",
        "a scoop of pink ice cream in a white cup",
    ),
    (
        "ice_cream/116769.jpg",
        "a bowl of chocolate ice cream with a spoon",
    ),
    (
        "frozen_yogurt/100093.jpg",
        "a bowl of fresh fruit with kiwi strawberries and mango",
    ),
    (
        "frozen_yogurt/101902.jpg",
        "frozen yogurt topped with blueberries peaches and colorful sprinkles",
    ),
    (
        "frozen_yogurt/104280.jpg",
        "frozen yogurt with caramel sauce and nuts in a cup",
    ),
    (
        "frozen_yogurt/106917.jpg",
        "chocolate frozen yogurt with cereal and berries in a red bowl",
    ),
]


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalized_matrix(images: torch.Tensor, texts: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        image_features = images / images.norm(dim=-1, keepdim=True)
        text_features = texts / texts.norm(dim=-1, keepdim=True)
        similarity = image_features @ text_features.T
    return similarity.cpu().numpy()


def ranking_rows(similarity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    image_to_text = np.argsort(-similarity, axis=1)
    text_to_image = np.argsort(-similarity.T, axis=1)
    return image_to_text, text_to_image


def reciprocal_rank(ranks: np.ndarray) -> float:
    diagonal = np.diag(ranks)
    return float(np.mean(1.0 / (diagonal + 1)))


def recall_at_k(ranks: np.ndarray, k: int) -> float:
    diagonal = np.diag(ranks)
    return float(np.mean(diagonal < k))


def load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def make_result_grid(
    image_paths: list[Path],
    captions: list[str],
    text_ranks: np.ndarray,
    output_path: Path,
    *,
    queries: int = 3,
    top_k: int = 3,
) -> None:
    thumb_size = 224
    label_height = 82
    margin = 16
    header_height = 48
    width = margin + top_k * (thumb_size + margin)
    height = header_height + queries * (thumb_size + label_height + margin)
    canvas = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(16)
    body_font = load_font(11)
    small_font = load_font(10)
    draw.text((margin, margin), "Minimal CLIP text-to-image retrieval", font=title_font, fill="#102a43")

    for row in range(queries):
        query = captions[row]
        y = header_height + row * (thumb_size + label_height + margin)
        ranked_indices = text_ranks[row, :top_k]
        draw.text(
            (margin, y - 3),
            f"Query {row + 1}: {query}",
            font=body_font,
            fill="#1b4965",
        )
        image_y = y + 19
        for col, image_index in enumerate(ranked_indices):
            x = margin + col * (thumb_size + margin)
            with Image.open(image_paths[image_index]) as source:
                image = source.convert("RGB")
                image.thumbnail((thumb_size, thumb_size))
                tile = Image.new("RGB", (thumb_size, thumb_size), "white")
                tile.paste(image, ((thumb_size - image.width) // 2, (thumb_size - image.height) // 2))
            canvas.paste(tile, (x, image_y))
            label = f"rank {col + 1}: {image_paths[image_index].name}"
            draw.multiline_text(
                (x, image_y + thumb_size + 5),
                label,
                font=small_font,
                fill="#243b53",
                spacing=2,
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description="Minimal CLIP bidirectional retrieval demo")
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default="ViT-B-32-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    args = parser.parse_args()

    device = choose_device(args.device)
    print(f"Device: {device}")

    image_paths = [args.images_root / relative for relative, _ in PAIRS]
    captions = [caption for _, caption in PAIRS]
    missing = [str(path) for path in image_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing sample images: {missing}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model,
        pretrained=args.pretrained,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(args.model)
    model.eval()

    images = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in image_paths])
    tokens = tokenizer(captions)

    with torch.inference_mode():
        image_features = model.encode_image(images.to(device))
        text_features = model.encode_text(tokens.to(device))

    similarity = normalized_matrix(image_features, text_features)
    image_to_text_ranks, text_to_image_ranks = ranking_rows(similarity)

    metrics = {
        "model": args.model,
        "pretrained": args.pretrained,
        "device": str(device),
        "num_images": len(image_paths),
        "num_captions": len(captions),
        "text_to_image": {
            "recall_at_1": recall_at_k(text_to_image_ranks, 1),
            "recall_at_3": recall_at_k(text_to_image_ranks, 3),
            "mean_reciprocal_rank": reciprocal_rank(text_to_image_ranks),
            "correct_ranks": (np.diag(text_to_image_ranks) + 1).tolist(),
        },
        "image_to_text": {
            "recall_at_1": recall_at_k(image_to_text_ranks, 1),
            "recall_at_3": recall_at_k(image_to_text_ranks, 3),
            "mean_reciprocal_rank": reciprocal_rank(image_to_text_ranks),
            "correct_ranks": (np.diag(image_to_text_ranks) + 1).tolist(),
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for row, query in enumerate(captions[:3], start=1):
        top_indices = text_to_image_ranks[row - 1, :3]
        print(f"\nQuery {row}: {query}")
        for rank, image_index in enumerate(top_indices, start=1):
            print(
                f"  {rank}. {image_paths[image_index].name} "
                f"(score={similarity[image_index, row - 1]:.4f})"
            )

    make_result_grid(
        image_paths,
        captions,
        text_to_image_ranks,
        args.output_dir / "retrieval_grid.jpg",
    )
    print("\nMetrics:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nSaved outputs to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
