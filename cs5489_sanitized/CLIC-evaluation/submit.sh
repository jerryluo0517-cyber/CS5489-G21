#!/usr/bin/env bash
set -euo pipefail
: "${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}"
: "${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}"
: "${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}"
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -f "$base/project/data/winoground/READY.json" ]] || { echo 'Winoground not ready' >&2; exit 1; }
[[ -s "$base/CLIC-weights/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps/open_clip_model.safetensors" ]] || exit 1
run="$base/project/runs/official_clic_winoground_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run"
printf 'Run directory: %s\n' "$run"
exec srun -j cs5489-official-clic-winoground -p "${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}" \
  --workspace-id "${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}" \
  -f pt -r "${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}.1" -N 1 \
  bash "$base/CLIC-evaluation/run_on_gpu.sh" "$run"
