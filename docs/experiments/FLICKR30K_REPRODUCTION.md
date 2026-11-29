# Flickr30K experiment reproduction

Run the commands from a clean checkout of the main repository. Use Python 3.12 and a shell that supports the commands below. The original local E0 and E1 runs used PyTorch 2.14.1, OpenCLIP 4.2.2, and Pillow 12.3.0 on Apple MPS. Record package versions and the device when comparing runs across environments.

The E0–E3 supplementary study has its own [code, run logs and commands](FLICKR30K_LOCAL_REPRODUCTION.md).

## Set up the source and data

The main checkout contains evaluation and analysis utilities. The fixed experiment revision supplies the full E0 and E1 runner.

```sh
export CS5489_ROOT="$(pwd -P)"
export CS5489_ARCHIVE="$CS5489_ROOT/.local/flickr30k-archive"
python3 -m venv .venv
export CS5489_PYTHON="$CS5489_ROOT/.venv/bin/python"
"$CS5489_PYTHON" -m pip install -e . datasets pyarrow huggingface_hub scikit-learn "Pillow==12.3.0"
mkdir -p "$CS5489_ROOT/.local"
git fetch origin 8809f0e753c03579b738243e9eb73cac72d3e41e
git worktree add --detach "$CS5489_ARCHIVE" FETCH_HEAD
export CS5489_PROJECT="$CS5489_ARCHIVE/cs5489_sanitized/project"

"$CS5489_PYTHON" scripts/prepare_flickr30k.py --project "$CS5489_PROJECT"
```

The exporter downloads the original Parquet shards of the pinned dataset revision and writes the images and three manifests under the experiment checkout. It checks split sizes, distinct image IDs, and all three manifest SHA-256 values against the original experiment record. If the same Parquet shards are already available, pass their directory with `--parquet-dir /path/to/shards`. [Exporter](../../scripts/prepare_flickr30k.py) · [Reference hashes](flickr30k_results.json)

The following command retrieves the initial OpenAI checkpoint and verifies the exact file used in the original run.

```sh
CS5489_INITIAL_CHECKPOINT="$("$CS5489_PYTHON" - <<'PY'
import hashlib
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    "timm/vit_base_patch32_clip_224.openai",
    "open_clip_model.safetensors",
    revision="a6f597a30f7b82c51704746581f9a4e41421e878",
)
with open(path, "rb") as checkpoint:
    digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
assert digest == "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
print(path)
PY
)" && export CS5489_INITIAL_CHECKPOINT
```

## Reproduce the text-side LoRA pilot

Run this from the main checkout after preparing the data and initial checkpoint. The script trains the ordinary text encoder at 1e-5 and the rank-8 query/value LoRA adapters at 1e-4, starting both from the pinned OpenAI checkpoint. Both arms use the same 3,000 training images, 15,000 captions, 188 updates, and the fixed 1,014-image validation split.

```sh
export PYTORCH_ENABLE_MPS_FALLBACK=1
"$CS5489_PYTHON" scripts/flickr30k_lora_pilot.py \
  --project "$CS5489_PROJECT" --initial-checkpoint "$CS5489_INITIAL_CHECKPOINT" \
  --device auto --output output/flickr30k-lora-pilot/reproduction.json
```

Use `--device mps` to match the original Apple GPU runs. The JSON records the trainable parameter counts, bidirectional R@1/5/10, checkpoint hash, manifest hashes, and sampling seed. [LoRA runner](../../scripts/flickr30k_lora_pilot.py) · [Verified Apple MPS results](flickr30k_lora_pilot_results.json)

## Reproduce the full E0 and E1 baseline experiment

The three epochs in this section reproduce the original full training run. Use the same device for both evaluations. Set the device to MPS for the original local hardware or use automatic device selection.

```sh
export CS5489_RUN_DIR="$CS5489_ROOT/output/flickr30k-reproduction/archived-protocol"
export CS5489_DEVICE=auto
export PYTORCH_ENABLE_MPS_FALLBACK=1
cd "$CS5489_PROJECT"
"$CS5489_PYTHON" baseline.py flickr --device "$CS5489_DEVICE" --batch-size 32 --rebuild
"$CS5489_PYTHON" train_plain.py --device "$CS5489_DEVICE" --train-limit 0 --val-limit 0 \
  --epochs 3 --batch-size 64 --lr 1e-5 --seed 5489
export CS5489_E1="$CS5489_RUN_DIR/checkpoints/plain_text_tower_best.pt"
"$CS5489_PYTHON" baseline.py flickr --device "$CS5489_DEVICE" --batch-size 32 --rebuild \
  --checkpoint "$CS5489_E1"

export CS5489_E0_CACHE="$CS5489_RUN_DIR/cache/flickr30k_test_ViT-B-32-quickgelu_openai_baseline.npz"
export CS5489_E1_CACHE="$CS5489_RUN_DIR/cache/flickr30k_test_ViT-B-32-quickgelu_openai_plain_text_tower_best.npz"
cd "$CS5489_ROOT"
```

## Run the three-fold experiment and the selected configuration

The first command compares two learning rates using a fixed 3,000-image sample of the training split. The second refits the selected configuration for one epoch on all 3,000 sampled images and evaluates it on the fixed full test gallery. The reported metrics for the original 29,000-image E1 run still refer to the full training protocol above.

```sh
"$CS5489_PYTHON" scripts/flickr30k_e1_cv.py \
  --project "$CS5489_PROJECT" --initial-checkpoint "$CS5489_INITIAL_CHECKPOINT" \
  --device "$CS5489_DEVICE" --output output/flickr30k-e1-cv/selection.json
"$CS5489_PYTHON" scripts/flickr30k_e1_cv.py \
  --project "$CS5489_PROJECT" --initial-checkpoint "$CS5489_INITIAL_CHECKPOINT" \
  --device "$CS5489_DEVICE" --selection output/flickr30k-e1-cv/selection.json \
  --output output/flickr30k-e1-cv/refit.json
```

## Reproduce the image clusters and text feature comparison

The two feature caches come from the full E0 and E1 evaluations. Their rows must follow the test manifest ordering, with five adjacent caption vectors per image.

```sh
"$CS5489_PYTHON" scripts/flickr30k_cluster.py \
  --project "$CS5489_PROJECT" --initial-checkpoint "$CS5489_INITIAL_CHECKPOINT" \
  --e0-cache "$CS5489_E0_CACHE" --e1-cache "$CS5489_E1_CACHE" --device cpu \
  --output-dir output/flickr30k-clustering

"$CS5489_PYTHON" scripts/flickr30k_text_fusion.py \
  --project "$CS5489_PROJECT" --initial-checkpoint "$CS5489_INITIAL_CHECKPOINT" \
  --e1-checkpoint "$CS5489_E1" --e0-cache "$CS5489_E0_CACHE" --e1-cache "$CS5489_E1_CACHE" \
  --device cpu --output output/flickr30k-text-fusion/results.json
```

The clustering script emits per-cluster hit counts and a montage of representative images. The fusion script selects the weight on the original validation split and evaluates that mixture once on the test set. [English report](CS5489-G21_Flickr30K_Report_v1.md) · [Experiment record](FLICKR30K_REPORT.md)
