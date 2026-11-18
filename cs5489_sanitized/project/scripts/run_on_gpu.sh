#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:?mode}; export CS5489_RUN_DIR=${2:?run directory}; export CS5489_INITIAL_CHECKPOINT=${3:?initial checkpoint path}; shift 3
python=${CS5489_PYTHON:-$root/.venv/bin/python}
[[ -x "$python" ]] || { echo 'Run bash scripts/setup_env.sh on the development machine first' >&2; exit 1; }
mkdir -p "$CS5489_RUN_DIR"
export HF_HOME=${HF_HOME:-$root/.hf-cache}
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
cd "$root"
exec > >(tee -a "$CS5489_RUN_DIR/job.log") 2>&1
cp "$root/baseline.py" "$root/train_plain.py" "$root/train_clic_local.py" "$CS5489_RUN_DIR/"
printf '%q ' "$mode" "$@" > "$CS5489_RUN_DIR/command.txt"
printf '\n' >> "$CS5489_RUN_DIR/command.txt"
printf '%s\n' "$CS5489_INITIAL_CHECKPOINT" > "$CS5489_RUN_DIR/initial_checkpoint.txt"
"$python" -m pip freeze > "$CS5489_RUN_DIR/requirements.txt"
"$python" -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU allocated"; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
case "$mode" in
 check) exec "$python" scripts/check_env.py "$@" --device cuda ;;
 baseline) exec "$python" baseline.py flickr --rebuild "$@" --device cuda ;;
 plain) exec "$python" train_plain.py "$@" --device cuda ;;
 hard) exec "$python" train_plain.py "$@" --hard --device cuda ;;
 clic) exec "$python" train_clic_local.py "$@" --device cuda ;;
 winoground) exec "$python" baseline.py winoground "$@" --device cuda ;;
 *) exit 2 ;;
esac
