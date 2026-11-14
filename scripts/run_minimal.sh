#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$ROOT_DIR/.venv/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
  elif [[ -x "$ROOT_DIR/.venv-clip/bin/python" ]]; then
    PYTHON_BIN="$ROOT_DIR/.venv-clip/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python environment not found: $PYTHON_BIN" >&2
  echo "Run scripts/setup_environment.sh first." >&2
  exit 1
fi

export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="${TORCH_HOME:-$ROOT_DIR/.cache/torch}"

exec "$PYTHON_BIN" -m clip_retrieval --config "$ROOT_DIR/configs/minimal.yaml" "$@"
