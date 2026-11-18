#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run=${1:?run directory}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$root/.hf-cache"
export CS5489_INITIAL_CHECKPOINT="$root/.hf-cache/initial/openai.pt"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$run/predictions"
exec > >(tee -a "$run/job.log") 2>&1
cp "$root/scripts/collect_winoground_predictions.py" "$run/"
exec "${CS5489_PYTHON:-$root/.venv/bin/python}" "$root/scripts/collect_winoground_predictions.py" --output "$run/predictions"
