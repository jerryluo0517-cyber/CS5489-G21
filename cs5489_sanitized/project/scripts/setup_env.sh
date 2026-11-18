#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python=${PYTHON_BOOTSTRAP:-python3}
"$python" -c 'import sys; assert sys.version_info >= (3, 10), "Need Python >=3.10"'
[[ -x "$root/.venv/bin/python" ]] || "$python" -m venv "$root/.venv"
"$root/.venv/bin/python" -m pip install --index-url "${CS5489_PIP_INDEX:-https://pypi.org/simple}" --extra-index-url https://download.pytorch.org/whl/cu118 -r "$root/requirements-linux.txt"
"$root/.venv/bin/python" -m pip check
"$root/.venv/bin/python" -m pip freeze > "$root/requirements-linux-lock.txt"
"$root/.venv/bin/python" "$root/scripts/check_env.py" --device cpu --no-model
