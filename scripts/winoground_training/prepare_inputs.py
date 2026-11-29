"""Restore the exact five-round training manifests from the pinned Flickr30K Parquet files."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

SUPPORT = Path(__file__).resolve().parent
MIXED_SHA = "acc12ca300397fa0fff499f1655763d6b4fc46e72671e3e4c99856d4b516719e"
EXPANDED_SHA = "a2ad8a9266ab64a880d5eff8009ebb3143c2bec5911caabf43cf20c08239f6d9"


def write_verified(path, payload, expected=None):
    digest = hashlib.sha256(payload).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"{path.name} SHA-256 mismatch: {digest} (expected {expected})")
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Existing file differs from the reconstruction: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_bytes(payload)
    partial.replace(path)


def prepare_splits(parquet, target):
    reference = json.loads((target / "source.json").read_bytes())
    shard_hashes = {Path(item["path"]).name: item["lfs_sha256"] for item in reference["shards"]}
    for split, count in (("train", 9), ("validation", 1), ("test", 1)):
        rows = []
        for index in range(count):
            stem = f"{split}-{index:05d}-of-{count:05d}"
            shard = parquet / f"{stem}.parquet"
            with shard.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != shard_hashes[shard.name]:
                    raise ValueError(f"Parquet file differs from the pinned source: {shard.name}")
            with pq.ParquetFile(shard) as source:
                items = source.read(columns=["filename", "original_alt_text", "split"]).to_pylist()
            entries = []
            for item in items:
                name = item["filename"]
                if item["split"] != ("val" if split == "validation" else split):
                    raise ValueError(f"Unexpected split for {name} in {stem}")
                entries.append(
                    {
                        "id": name,
                        "path": f"data/flickr30k/images/{name}",
                        "captions": item["original_alt_text"],
                    }
                )
            write_verified(
                target / f"{stem}.json", json.dumps(entries, ensure_ascii=False, indent=2).encode()
            )
            rows.extend(entries)
        payload = json.dumps(rows, ensure_ascii=False, indent=2).encode()
        write_verified(target / f"{split}.json", payload, reference["split_manifest_sha256"][split])


def restore_edit(caption, spans):
    pieces = []
    for descriptor in spans.split():
        invert = descriptor.startswith("^")
        start, length = map(int, descriptor.removeprefix("^").split(":"))
        if start < 0 or length < 1 or start + length > len(caption):
            raise ValueError(f"Out-of-range caption span: {descriptor}")
        piece = caption[start : start + length]
        pieces.append(piece.swapcase() if invert else piece)
    return "".join(pieces)


def prepare_negatives(workspace):
    project = workspace / "cs5489_sanitized/project"
    sys.path.insert(0, str(project))
    from hard_negatives import hard_negative

    local = workspace / ".local"
    rows = json.loads((local / "flickr30k_full/train.json").read_bytes())
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        row["explicit_negatives"] = [
            ["spatial", text] if (text := hard_negative(caption)) else None
            for caption in row["captions"]
        ]
    with (SUPPORT / "role_slot_edits.tsv").open(encoding="ascii", newline="") as stream:
        edits = list(csv.DictReader(stream, delimiter="\t"))
    counts = Counter((edit["set"], edit["kind"]) for edit in edits)
    if counts != {
        ("base", "action_role"): 989,
        ("base", "spatial_role"): 1057,
        ("added", "action_role"): 493,
        ("added", "spatial_role"): 187,
    }:
        raise ValueError("The role-edit counts differ from the training protocol")

    def write_manifest(relative_path, checksum, newline):
        payload = (json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + newline).encode()
        write_verified(local / relative_path, payload, checksum)
        print(f"Verified {relative_path}  {checksum}")

    seen = set()
    for stage in ("base", "added"):
        if stage == "added":
            for row in rows:
                slots = row["explicit_negatives"]
                for slot, pair in enumerate(slots):
                    if pair and pair[0] == "spatial":
                        slots[slot] = None
        for edit in edits:
            if edit["set"] != stage:
                continue
            image_id = edit["image_id"]
            slot = int(edit["caption_number"]) - 1
            if (image_id, slot) in seen or slot not in range(5):
                raise ValueError(f"Invalid or duplicate role edit at {image_id} slot {slot + 1}")
            seen.add((image_id, slot))
            row = by_id[image_id]
            text = restore_edit(row["captions"][slot], edit["source_spans"])
            row["explicit_negatives"][slot] = [edit["kind"], text]
        if stage == "base":
            write_manifest("individual_6318/train_review_filtered.json", MIXED_SHA, "")
        else:
            write_manifest("pure_swap_expansion/train_expanded.json", EXPANDED_SHA, "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("output/wino-training"))
    parser.add_argument(
        "--parquet-dir", type=Path, help="Directory containing the 11 pinned shards"
    )
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    if not (workspace / "cs5489_sanitized/project/hard_negatives.py").is_file():
        parser.error("Extract five_round_source.zip into the workspace first")
    target = workspace / ".local/flickr30k_full"
    prepare_splits(args.parquet_dir or target / "data", target)
    prepare_negatives(workspace)


if __name__ == "__main__":
    main()
