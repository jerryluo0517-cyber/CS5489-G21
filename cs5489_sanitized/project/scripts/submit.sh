#!/usr/bin/env bash
set -euo pipefail
: "${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}"
: "${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}"
: "${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}"
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-check}; shift "$(( $# > 0 ? 1 : 0 ))"
case "$mode" in check|baseline|plain|hard|clic|winoground) ;; *) echo 'Usage: submit.sh check|baseline|plain|hard|clic|winoground [Python arguments]' >&2; exit 2;; esac
if [[ "$mode" == winoground && ! -f "$root/data/winoground/READY.json" ]]; then
  echo "Winoground not prepared. Run: $root/.venv/bin/python $root/scripts/prepare_winoground.py" >&2
  exit 1
fi
# Catch an unset/empty checkpoint variable before requesting GPU resources.
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[i]}" == --checkpoint ]]; then
    if (( i+1 >= ${#args[@]} )) || [[ -z "${args[i+1]}" || "${args[i+1]}" == --* ]]; then
      echo '--checkpoint requires an existing weight file' >&2; exit 2
    fi
    candidate=${args[i+1]}
    [[ "$candidate" == /* ]] || candidate="$root/$candidate"
    [[ -s "$candidate" ]] || { echo "Missing checkpoint: $candidate" >&2; exit 2; }
  fi
done
initial=${CS5489_INITIAL_CHECKPOINT:-$root/.hf-cache/initial/openai.pt}
needs_initial=1
for arg in "$@"; do
  case "$arg" in --checkpoint|--checkpoint=*) [[ "$mode" == baseline || "$mode" == winoground ]] && needs_initial=0 ;; --random-init|--no-model) [[ "$mode" == check ]] && needs_initial=0 ;; esac
 done
if [[ "$needs_initial" == 1 && ! -s "$initial" ]]; then
  echo "Missing initial CLIP weights: $initial" >&2
  echo "Run on development machine: $root/.venv/bin/python $root/scripts/prepare_model.py" >&2
  exit 1
fi
partition=${SCC_PARTITION_ID:?Set SCC_PARTITION_ID in your private environment}
workspace=${SCC_WORKSPACE_ID:?Set SCC_WORKSPACE_ID in your private environment}
resource=${SCC_RESOURCE_PREFIX:?Set SCC_RESOURCE_PREFIX in your private environment}
export CS5489_RUN_DIR=${CS5489_RUN_DIR:-$root/runs/${mode}_$(date +%Y%m%d_%H%M%S)_$$}
[[ ! -e "$CS5489_RUN_DIR/job.log" && ! -d "$CS5489_RUN_DIR/results" ]] || { echo "Run already exists: $CS5489_RUN_DIR" >&2; exit 1; }
mkdir -p "$CS5489_RUN_DIR"
printf 'Run directory: %s\n' "$CS5489_RUN_DIR"
# SCC uses shared AFS: submit the path, do not scp code or the Python environment.
exec srun -j "cs5489-$mode" -p "$partition" --workspace-id "$workspace" \
  -f pt -r "$resource.1" -N 1 bash "$root/scripts/run_on_gpu.sh" "$mode" "$CS5489_RUN_DIR" "$initial" "$@"
