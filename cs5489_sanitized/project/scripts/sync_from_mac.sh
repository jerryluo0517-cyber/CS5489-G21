#!/usr/bin/env bash
# Run on the Mac, after copying current Linux code changes back to the Mac.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo 'Usage: bash sync_from_mac.sh <development-machine SSH alias> [local project directory]' >&2
  exit 2
fi
host=$1
source_dir=${2:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
[[ "$host" != -* && "$host" =~ ^[A-Za-z0-9_@.-]+$ ]] || { echo 'Use a configured SSH alias' >&2; exit 2; }
[[ -d "$source_dir" ]] || exit 2
: "${CS5489_REMOTE_PROJECT_DIR:?Set the remote project directory}"
exec rsync -av --partial --progress \
  --exclude envs/ --exclude .venv/ --exclude runs/ --exclude .hf-cache/ \
  --exclude __pycache__/ --exclude .DS_Store --exclude .git/ \
  "$source_dir/" "$host:${CS5489_REMOTE_PROJECT_DIR%/}/"
