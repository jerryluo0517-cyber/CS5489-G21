#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$ROOT_DIR/.venv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_DEV=0
USE_CURRENT_PYTHON=0

usage() {
  cat <<'EOF'
Usage: scripts/setup_environment.sh [options]

Options:
  --dev             Install development tools (pytest, ruff).
  --inplace         Install into the current Python environment (useful on Colab).
  --venv PATH       Use a custom virtual environment path.
  -h, --help        Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dev)
      INSTALL_DEV=1
      shift
      ;;
    --inplace)
      USE_CURRENT_PYTHON=1
      shift
      ;;
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage
      exit 2
      ;;
  esac
done

if [[ "$USE_CURRENT_PYTHON" -eq 1 ]]; then
  TARGET_PYTHON="$PYTHON_BIN"
else
  if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
  TARGET_PYTHON="$VENV_DIR/bin/python"
fi

"$TARGET_PYTHON" -m pip install --upgrade pip
"$TARGET_PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"

if [[ "$INSTALL_DEV" -eq 1 ]]; then
  "$TARGET_PYTHON" -m pip install -r "$ROOT_DIR/requirements-dev.txt"
fi

"$TARGET_PYTHON" -m pip install -e "$ROOT_DIR" --no-deps

cat <<EOF
Environment is ready.
Python: $TARGET_PYTHON
Run:    scripts/run_minimal.sh
EOF
