# Reproduce the Winoground experiments

Run the scoring commands from this repository's root. Both experiments use the same 400 official groups. Table 4 compares the original pretrained model (E0) with two three-epoch runs (E1 and E2). The role-swap experiment has its own five-epoch E2 control. Each score matrix has images on rows and captions on columns. Ties fail the corresponding comparison.

## Recalculate the reported results

The Table 4 comparison reads the E1 and E2 matrices from commit `8809f0e753c03579b738243e9eb73cac72d3e41e` on `publish-sanitized`. In the installed project environment, run the following.

```sh
git fetch origin publish-sanitized
python scripts/compare_winoground.py --output output/wino/comparison.json
```

The E0 reference has 35 Group passes (8.75%). E1 has 27 (6.75%) and E2 has 26 (6.50%). E2 gains five groups and loses six against E1. The published E0 record also identifies its archived predictions by path and SHA-256. [Table 4 records and E0 source](winoground_results.json) · [E1/E2 paired results](winoground_e1_e2.json) · [Scoring code](../../scripts/compare_winoground.py)

The five-epoch analysis needs only Python 3.11+ and the checked-in CSV. The following command recalculates Text, Image, Group and within-seed paired tests for all eight runs. The default output is the checked-in results JSON. Use `--output output/wino/role-swap.json` for a separate copy. [Four-arm score matrices](winoground_role_swap_scores.csv) · [Results](winoground_role_swap_results.json) · [Scorer](../../scripts/winoground_paired.py) · [Run and checkpoint fingerprints](winoground_run_manifest.json)

```sh
python scripts/winoground_paired.py
```

## Rebuild the five-epoch training inputs

The examples below use Bash from the main checkout. The historical runs used Python 3.11, a GeForce RTX 3060 Laptop GPU, PyTorch 2.0.1+cu117, torchvision 0.15.2+cu117 and OpenCLIP 2.30.0. Use a separate environment for this protocol. Prepare enough local space for the 11 Flickr30K shards, the Winoground Parquet, the initialization, eight approximately 605 MB final checkpoints, temporary optimizer checkpoints and feature caches.

```sh
python3.11 -m venv .local/wino-venv
# On Windows in Git Bash, use .local/wino-venv/Scripts/python.exe.
py="$PWD/.local/wino-venv/bin/python"
"$py" -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu117
"$py" -m pip install open_clip_torch==2.30.0 numpy==1.26.4 timm==1.0.19 Pillow==13.0.0 \
    datasets==3.6.0 pyarrow==20.0.0 pandas==2.2.3 huggingface_hub==0.36.2 safetensors==0.8.0

export W="$PWD/output/wino-training"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
"$py" -m zipfile -e scripts/winoground_training/five_round_source.zip "$W"
```

The source bundle contains the original trainers, forward evaluator, comparison code and their project modules at experiment revision `a2b2c49bbc5d00fb87a1ca6f127f66bbb49ba451`. It also includes the feature-generation script used for these runs and the original dataset and expansion metadata. The bundle SHA-256 is `ff19583e8ede451f1401300f271b9271f5b842d33b622fb05707648ffbb65954`. [Training source bundle](../../scripts/winoground_training/five_round_source.zip)

Download the authorized Flickr30K shards, the OpenAI CLIP ViT-B/32 QuickGELU initialization and the official Winoground Parquet. Use a Hugging Face account with accepted Winoground access and authenticate locally before downloading. The training split contains 29,000 images, validation 1,014 and test 1,000, each with five captions.

```sh
"$py" - <<'PY'
import os
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

local = Path(os.environ["W"]) / ".local"
snapshot_download("AnyModal/flickr30k", repo_type="dataset",
                  revision="4e67dafc9f603fe99c42776c9c3e199d993c7872",
                  allow_patterns=["data/*.parquet"], local_dir=local / "flickr30k_full")
hf_hub_download("timm/vit_base_patch32_clip_224.openai", "open_clip_model.safetensors",
                revision="a6f597a30f7b82c51704746581f9a4e41421e878",
                local_dir=local / "flickr-smoke")
hf_hub_download("facebook/winoground", "data/test-00000-of-00001.parquet", repo_type="dataset",
                revision="b400e173549071916ad1b3d449293bc8d8b4b763",
                local_dir=local / "winoground")
PY
"$py" scripts/winoground_training/prepare_inputs.py --workspace "$W"
"$py" "$W/.local/full_role_training/prepare_features.py"
```

The reconstruction checks each Parquet's SHA-256, rebuilds the original ordered train/validation/test JSON, applies E2's spatial rule and restores the reviewed role edits. The TSV stores image ID, caption number, role type and character spans into that training caption. For example, `4:3` copies three characters from index 4 and `^4:3` also swaps their case. This representation recovers spacing, case and punctuation from the authorized captions. A `base` row belongs to the first 2,046 edits. An `added` row belongs to the 680 later additions. [Restoration code](../../scripts/winoground_training/prepare_inputs.py) · [Edit coordinates](../../scripts/winoground_training/role_slot_edits.tsv)

| Restored input | SHA-256 |
| --- | --- |
| 2,046 role swaps and 8,838 retained E2 replacements | `acc12ca300397fa0fff499f1655763d6b4fc46e72671e3e4c99856d4b516719e` |
| 2,726 role swaps with all E2 replacements removed | `a2ad8a9266ab64a880d5eff8009ebb3143c2bec5911caabf43cf20c08239f6d9` |

The feature generator converts the original pixels to RGB, re-encodes at JPEG quality 95, and runs the frozen vision tower in 32-image batches. The trainer checks the initialization, ordered manifests and exact train/validation feature SHA-256 values before running. The historical GPU, software and JPEG implementation can affect those feature bytes. On a different stack, the check may stop at the mismatching split. An authorized copy of the original `features/{train,validation,test}.{npy,json}` also satisfies this input requirement.

## Train four arms and score the final checkpoints

The two seeds each make one pass over all 145,000 image–caption slots across five epochs (2,270 optimizer steps). The mixed arm uses 989 action swaps, 1,057 spatial role swaps and 8,838 retained spatial replacements. The pure arms use 2,046 or 2,726 swaps. The expanded set contains 1,482 action and 1,244 spatial role swaps. E2 uses 9,857 spatial replacements. Each arm evaluates the fixed end-of-epoch-five checkpoint.

```sh
s="$W/cs5489_sanitized/project/scripts"
l="$W/.local"
export CS5489_INITIAL_CHECKPOINT="$l/flickr-smoke/open_clip_model.safetensors"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
for seed in 5489 5490; do
  for arm in e2 updated pure2046 expanded; do
    extra=()
    case "$arm" in
      e2|updated) run_dir="$l/full_caption_2046"; trainer="$s/train_full_caption_sweep.py" ;;
      pure2046|expanded) run_dir="$l/pure_swap_expansion"; trainer="$s/train_pure_caption_sweep.py" ;;
    esac
    if [ "$arm" = expanded ]; then
      extra=(--manifest "$l/pure_swap_expansion/train_expanded.json"
             --manifest-sha256 a2ad8a9266ab64a880d5eff8009ebb3143c2bec5911caabf43cf20c08239f6d9
             --expected-action 1482 --expected-spatial 1244)
    fi
    "$py" "$trainer" --arm "$arm" --seed "$seed" "${extra[@]}" || exit 1
    result="$run_dir/evaluations/$seed-$arm.json"
    if [ ! -f "$result" ]; then
      "$py" "$s/evaluate_role_checkpoint.py" --checkpoint "$run_dir/runs/$seed-$arm/final.pt" \
          --winoground "$l/winoground/data/test-00000-of-00001.parquet" \
          --test-manifest "$l/flickr30k_full/test.json" \
          --test-features "$l/full_role_training/features/test.npy" --output "$result" || exit 1
    fi
  done
done
"$py" "$s/compare_pure_swaps.py" --output "$W/comparison"
"$py" scripts/winoground_paired.py --scores "$W/comparison/winoground_groups.csv" \
    --output "$W/comparison/paired.json"
```

To check the input hashes, complete sampling plans and negative counts before spending GPU time, run the trainer line with `--check-only` for the desired arm and seed. The eight forward files each contain 400 original 2×2 cosine matrices and Flickr30K test recalls. The comparison verifies checkpoint identities, exposure totals and within-seed sampling alignment before exporting the scores.

## Rerun the three-epoch baseline protocol

Use a separate checkout and environment for Table 4. The archived Linux runs used PyTorch 2.6.0+cu118, torchvision 0.21.0+cu118 and OpenCLIP 2.30.0. The complete historical package versions and invocation are in the archive's `runs/plain_20261114_224953_199723` and `runs/hard_20261114_234636_208593` directories. The following commands assume a CUDA-enabled environment with that stack and access to both datasets. Start in the main checkout with the five-epoch environment variables cleared.

```sh
root="$PWD"
git fetch origin publish-sanitized
git worktree add --detach "$root/output/wino-baseline" 8809f0e753c03579b738243e9eb73cac72d3e41e
p="$root/output/wino-baseline/cs5489_sanitized/project"
unset HF_HUB_OFFLINE TRANSFORMERS_OFFLINE CS5489_INITIAL_CHECKPOINT
python scripts/prepare_flickr30k.py --project "$p"
python "$p/scripts/prepare_model.py"
python "$p/scripts/prepare_winoground.py"
export CS5489_INITIAL_CHECKPOINT="$p/.hf-cache/initial/openai.pt"
export CS5489_RUN_DIR="$root/output/wino-baseline-results"
python "$p/baseline.py" winoground --device cuda
for arm in plain hard; do
  extra=()
  if [ "$arm" = hard ]; then extra=(--hard --hard-weight 0.5 --margin 0.1); fi
  python "$p/train_plain.py" --device cuda --train-limit 0 --val-limit 0 \
      --epochs 3 --batch-size 64 --lr 1e-5 --seed 5489 "${extra[@]}" || exit 1
  python "$p/baseline.py" winoground --device cuda \
      --checkpoint "$CS5489_RUN_DIR/checkpoints/${arm}_text_tower_best.pt" || exit 1
done
```

E1 and E2 select the checkpoint with the highest sum of validation text-to-image and image-to-text R@1, including the initial checkpoint. The resulting Winoground scores appear in `output/wino-baseline-results/results`. For an exact comparison of the matrices recorded by the original three-epoch runs, use the first scoring command above.
