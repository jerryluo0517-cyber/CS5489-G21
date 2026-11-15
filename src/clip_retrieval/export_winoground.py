"""Export the authorized Hugging Face Winoground split for offline evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from clip_retrieval.experiment import write_json


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export Winoground images and a local JSONL manifest"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "Install the optional data dependency: pip install -e '.[data]'"
        ) from error
    root = args.output_dir.expanduser().resolve()
    manifest = root / "examples.jsonl"
    if manifest.exists():
        raise FileExistsError(f"Choose a new output directory; manifest already exists: {manifest}")
    # Access requires the user's own dataset agreement and HF login; no token in code.
    examples = load_dataset("facebook/winoground", split="test")
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for index, example in enumerate(examples):
        row = {
            "id": example["id"],
            "caption_0": example["caption_0"],
            "caption_1": example["caption_1"],
        }
        for image_index in (0, 1):
            relative = f"images/{index:04d}_{image_index}.png"
            example[f"image_{image_index}"].convert("RGB").save(root / relative)
            row[f"image_{image_index}"] = relative
        rows.append(row)
    manifest.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8"
    )
    write_json(
        root / "source.json",
        {
            "dataset": "facebook/winoground",
            "split": "test",
            "num_groups": len(rows),
            "dataset_fingerprint": getattr(examples, "_fingerprint", None),
        },
    )
    print(f"Exported {len(rows)} groups to {manifest}")


if __name__ == "__main__":
    main()
