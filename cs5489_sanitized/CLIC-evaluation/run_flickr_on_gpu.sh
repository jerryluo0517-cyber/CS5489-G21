#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run=${1:?run directory}
python=${CS5489_PYTHON:-$base/project/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$base/CLIC-weights/.hf-cache"
export PYTHONPATH="$base/CLIC-evaluation/deps:$base/CLIC${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p "$run/results"
exec > >(tee -a "$run/job.log") 2>&1
cp "$base/CLIC-evaluation/eval_flickr30k.py" "$base/CLIC-evaluation/official_model.py" "$run/"
cp "$base/project/baseline.py" "$run/baseline.py"
cp "$base/CLIC-weights/download_manifest.json" "$run/model_manifest.json"
"$python" -m pip freeze > "$run/requirements.txt"
"$python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), flush=True)'
exec "$python" "$base/CLIC-evaluation/eval_flickr30k.py" --device cuda --batch-size 16 --output-dir "$run/results"
