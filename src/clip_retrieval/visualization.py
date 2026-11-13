"""Result visualization helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    candidates = [
        Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def save_retrieval_grid(
    image_paths: list[Path],
    captions: list[str],
    text_to_image_order: np.ndarray,
    output_path: Path,
    *,
    queries: int = 3,
    top_k: int = 3,
    thumbnail_size: int = 224,
) -> None:
    """Save a grid showing top images for several text queries."""

    queries = min(queries, len(captions))
    top_k = min(top_k, len(image_paths))
    label_height = 82
    margin = 16
    header_height = 48
    width = margin + top_k * (thumbnail_size + margin)
    height = header_height + queries * (thumbnail_size + label_height + margin)

    canvas = Image.new("RGB", (width, height), "#f5f7fa")
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    body_font = _load_font(11)
    small_font = _load_font(10)
    draw.text(
        (margin, margin),
        "Minimal CLIP text-to-image retrieval",
        font=title_font,
        fill="#102a43",
    )

    for row in range(queries):
        y = header_height + row * (thumbnail_size + label_height + margin)
        draw.text(
            (margin, y - 3),
            f"Query {row + 1}: {captions[row]}",
            font=body_font,
            fill="#1b4965",
        )
        image_y = y + 19
        for col, image_index in enumerate(text_to_image_order[row, :top_k]):
            x = margin + col * (thumbnail_size + margin)
            with Image.open(image_paths[image_index]) as source:
                image = source.convert("RGB")
                image.thumbnail((thumbnail_size, thumbnail_size))
                tile = Image.new("RGB", (thumbnail_size, thumbnail_size), "white")
                offset = (
                    (thumbnail_size - image.width) // 2,
                    (thumbnail_size - image.height) // 2,
                )
                tile.paste(image, offset)
            canvas.paste(tile, (x, image_y))
            draw.text(
                (x, image_y + thumbnail_size + 5),
                f"rank {col + 1}: {image_paths[image_index].name}",
                font=small_font,
                fill="#243b53",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)
