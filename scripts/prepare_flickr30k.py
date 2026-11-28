"""Export the pinned Flickr30K Parquet shards and check the experiment manifest hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from PIL import Image

RESULTS = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "flickr30k_results.json"
LABELS = {"train": "train", "validation": "val", "test": "test"}
COLUMNS = ("image", "filename", "split", "original_alt_text")


def save_image(data: bytes, destination: Path) -> None:
    with Image.open(BytesIO(data)) as source, BytesIO() as image:
        source.convert("RGB").save(image, "JPEG", quality=95)
        encoded = image.getvalue()
    if destination.is_file():
        if destination.read_bytes() != encoded:
            raise ValueError(f"Existing image differs from the pinned export: {destination}")
        return
    temporary = destination.with_suffix(".jpg.partial")
    temporary.write_bytes(encoded)
    temporary.replace(destination)


def export_split(
    split: str,
    shards: list[Path],
    project: Path,
    expected: dict,
    seen_ids: set[str],
) -> str:
    output = project / "data" / "flickr30k"
    images = output / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = []
    ids = set()
    for shard in shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64, columns=COLUMNS):
            for row in batch.to_pylist():
                if row["split"] != LABELS[split]:
                    continue
                filename = Path(row["filename"]).name
                captions = row["original_alt_text"]
                if filename in seen_ids or filename in ids:
                    raise ValueError(f"Duplicate or overlapping image ID: {filename}")
                if len(captions) != 5 or not all(
                    isinstance(caption, str) and caption.strip() for caption in captions
                ):
                    raise ValueError(f"Expected five original descriptions for {filename}")
                ids.add(filename)
                path = images / filename
                save_image(row["image"]["bytes"], path)
                rows.append(
                    {
                        "id": filename,
                        "path": path.relative_to(project).as_posix(),
                        "captions": captions,
                    }
                )
        print(f"{split}: exported {len(rows):,} images after {shard.name}", flush=True)
    if len(rows) != expected["images"]:
        raise ValueError(f"{split}: expected {expected['images']} images, got {len(rows)}")
    payload = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected["manifest_sha256"]:
        raise ValueError(f"{split}: manifest SHA-256 mismatch: {digest}")
    destination = output / f"{split}.json"
    if destination.exists() and destination.read_bytes() != payload:
        raise ValueError(f"Existing manifest differs from the pinned export: {destination}")
    temporary = destination.with_suffix(".json.partial")
    temporary.write_bytes(payload)
    temporary.replace(destination)
    seen_ids.update(ids)
    return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, required=True, help="Flickr30K experiment directory"
    )
    parser.add_argument(
        "--parquet-dir", type=Path, help="Use existing shards instead of downloading"
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=tuple(LABELS),
        default=list(LABELS),
        help="Select which splits to export",
    )
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("Provide each split only once")

    reference = json.loads(RESULTS.read_text(encoding="utf-8"))
    parquet = args.parquet_dir
    if parquet is None:
        snapshot = snapshot_download(
            reference["dataset"],
            repo_type="dataset",
            revision=reference["data"]["data_revision"],
            allow_patterns=[f"data/{split}-*.parquet" for split in args.splits],
        )
        parquet = Path(snapshot) / "data"
    if (parquet / "data").is_dir():
        parquet = parquet / "data"

    project = args.project.resolve()
    seen_ids: set[str] = set()
    for split in args.splits:
        shards = sorted(parquet.glob(f"{split}-*.parquet"))
        if not shards:
            parser.error(f"No {split} Parquet shards in {parquet}")
        digest = export_split(split, shards, project, reference["data"]["splits"][split], seen_ids)
        print(f"{split}: manifest SHA-256 verified ({digest})", flush=True)


if __name__ == "__main__":
    main()
