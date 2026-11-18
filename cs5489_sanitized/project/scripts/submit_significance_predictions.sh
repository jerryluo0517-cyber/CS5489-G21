#!/usr/bin/env bash
set -euo pipefail
: "${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}"
: "${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}"
: "${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run="$root/runs/significance_predictions_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$run"
printf 'Run directory: %s\n' "$run"
exec srun -j cs5489-significance-predictions -p "${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}" \
 --workspace-id "${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}" \
 -f pt -r "${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}.1" -N 1 bash "$root/scripts/run_significance_predictions.sh" "$run"
