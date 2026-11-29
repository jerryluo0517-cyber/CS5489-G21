# Reproduce the small-scale local E0–E3 study

This guide covers Tables S1–S3 in [report Version 1](CS5489-G21_Flickr30K_Report_v1.md#supplementary-small-scale-local-experiments). The runs use 3,000 training images, 500 validation images, a test gallery of 1,000 images and 5,000 captions, and 400 Winoground groups. See the [full-data guide](FLICKR30K_REPRODUCTION.md) for the separate 29,000-image runs.

## Source and evidence

[Evaluation and E0](../../scripts/flickr30k_local/baseline.py) · [E1 and E2 training](../../scripts/flickr30k_local/train_plain.py) · [E3 training](../../scripts/flickr30k_local/train_clic_local.py)

| Report table | Files |
|---|---|
| S1 · Training configuration and validation history | [E1](flickr30k_local/plain_train.json), [E2](flickr30k_local/hard_train.json), [E3](flickr30k_local/clic_local_train.json) |
| S2 · Flickr30K Recall@1/5/10 | [E0](flickr30k_local/flickr30k_baseline.json), [E1](flickr30k_local/flickr30k_plain_text_tower_best.json), [E2](flickr30k_local/flickr30k_hard_text_tower_best.json), [E3](flickr30k_local/flickr30k_clic_local_best.json) |
| S3 · Winoground Text, Image and Group | [E0](flickr30k_local/winoground_baseline.json), [E1](flickr30k_local/winoground_plain_text_tower_best.json), [E2](flickr30k_local/winoground_hard_text_tower_best.json), [E3](flickr30k_local/winoground_clic_local_best.json) |

The archived evaluation values are fractions. Multiply them by 100 for the report and multiply the Group fraction by 400 for its pass count. The local Winoground runner saves aggregate scores. The [separate paired analysis](WINOGROUND_REPRODUCTION.md) retains per-group scores for the cluster runs. The three training logs use workspace-relative checkpoint paths in place of the original machine paths.

## Prepare the environment and data

Run from the repository root in Bash or zsh. The original local trainers require Apple MPS. The evaluator also supports CPU. Use Python 3.12 with the [original dependency lock](../../scripts/flickr30k_local/requirements-lock.txt). The commands keep generated outputs in `.local/flickr30k-local`.

```bash
root="$PWD"
work="$root/.local/flickr30k-local"
source_dir="$root/scripts/flickr30k_local"
mkdir -p "$work"
cp "$source_dir/baseline.py" "$source_dir/train_plain.py" "$source_dir/train_clic_local.py" "$work/"
python3.12 -m venv "$work/.venv"
py="$work/.venv/bin/python"
"$py" -m pip install -r "$source_dir/requirements-lock.txt"
```

If you already have the authorized original data, copy its `data/flickr30k` directory into the workspace. Otherwise, run the pinned exporter from the repository root.

```bash
"$py" scripts/prepare_flickr30k.py --project "$work"
```

The historical run streamed Flickr30K without a revision pin. The pinned export was verified against all three local manifests and the JPEG bytes of all 4,500 images. [Pinned Flickr30K mirror](https://huggingface.co/datasets/AnyModal/flickr30k/tree/4e67dafc9f603fe99c42776c9c3e199d993c7872)

Create the limited manifests from the first rows of the pinned train and validation exports, or verify the originals if present.

```bash
"$py" - "$work/data/flickr30k" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
for split, count, name, expected in (
    ("train", 3000, "train_3000.json", "9b96836667ed0d925ec9e0134c5d4e4babc74c70421d2c83e62971b6226300ea"),
    ("validation", 500, "validation_500.json", "f5f55aa17842d118011efa47a4804bd2eac6642c0a07e4b834dfdcba0cc17b0a"),
    ("test", 1000, "test.json", "b0b1c667fce3c1c1c01bb67bb524ebcd8389f7500b318d20d353d257a85f17a2"),
):
    destination = data / name
    if destination.exists():
        payload = destination.read_bytes()
    else:
        rows = json.loads((data / f"{split}.json").read_bytes())[:count]
        payload = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f"{name}: expected {expected}, found {digest}")
    if not destination.exists():
        destination.write_bytes(payload)
    print(f"{name}: {digest}")
PY
```

## Train and evaluate

The first evaluation loads the OpenAI ViT-B-32 QuickGELU checkpoint through OpenCLIP. Complete the Winoground access agreement and authenticate with Hugging Face before running the Winoground commands. Set the working directory to the experiment workspace so the checkpoint arguments resolve correctly. [Winoground dataset access](https://huggingface.co/datasets/facebook/winoground)

```bash
cd "$work"

# E0: pretrained CLIP
"$py" baseline.py flickr --rebuild
"$py" baseline.py winoground

# E1: symmetric contrastive text-tower fine-tuning
"$py" train_plain.py --train-limit 3000 --val-limit 500 --epochs 3 --batch-size 64 --lr 1e-5 --seed 5489

# E2: E1 plus the spatial-relation margin loss
"$py" train_plain.py --train-limit 3000 --val-limit 500 --epochs 3 --batch-size 64 --lr 1e-5 --seed 5489 \
  --hard --hard-weight 0.5 --margin 0.1

# E3: CLIC-inspired composite-pair training
"$py" train_clic_local.py --train-limit 3000 --val-limit 500 --pairs 1000 \
  --epochs 2 --batch-size 16 --lr 1e-6 --seed 5489

# Evaluate the checkpoints selected on the 500-image validation split
for model in plain_text_tower_best hard_text_tower_best clic_local_best; do
  "$py" baseline.py flickr --rebuild --checkpoint "checkpoints/$model.pt" || exit 1
  "$py" baseline.py winoground --checkpoint "checkpoints/$model.pt" || exit 1
done
```

The Flickr30K evaluator reuses cached features when the manifest, local checkpoint, and encoding settings match. Use `--rebuild` after changing image files or preprocessing.

The scripts write training histories and evaluation summaries to `results/`, cached test features to `cache/`, and selected weights to `checkpoints/` within the workspace. If you already have the original E3 checkpoint, its SHA-256 is `03b74f3bc493781be8d3d2f5a1b1a68a0cacf7e849a86c0591ac82d896619b1c`.
