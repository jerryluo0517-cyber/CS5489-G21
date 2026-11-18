"""Offline Winoground evaluation with the authors' CLIPS implementation."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ROOT / 'CLIC'
MODEL_DIR = ROOT / 'CLIC-weights/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.path[:0] = [str(HERE / 'deps'), str(CODE)]
import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_from_disk
import clips
from clips.tokenizer import CLIPS_Tokenizer
from clips.transform import PreprocessCfg, image_transform_v2

p = argparse.ArgumentParser()
p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--check-only', action='store_true')
a = p.parse_args()
a.output_dir = a.output_dir.resolve()
a.output_dir.mkdir(parents=True, exist_ok=True)
if a.device == 'cuda':
    assert torch.cuda.is_available(), 'Submit to a GPU compute node'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

config = json.loads((MODEL_DIR / 'open_clip_config.json').read_text())
# Use the exact custom CLIPS tokenizer, not generic BERT AutoTokenizer.
assert (CODE / 'clips/vocab.txt').read_text().splitlines() == (MODEL_DIR / 'vocab.txt').read_text().splitlines()
os.chdir(CODE)  # official CLIPS_Tokenizer resolves ./clips/vocab.txt
print('Creating official CLIPS model and loading local checkpoint...', flush=True)
model = clips.CLIP(**config['model_cfg'])
loaded = clips.load_checkpoint(model, str(MODEL_DIR / 'open_clip_model.safetensors'), strict=True)
assert not loaded.missing_keys and not loaded.unexpected_keys
model = model.eval().to(a.device)
context = config['model_cfg']['text_cfg']['context_length']
tokenizer = CLIPS_Tokenizer(context_length=context, **config['model_cfg']['text_cfg'].get('tokenizer_kwargs', {}))
preprocess = image_transform_v2(PreprocessCfg(size=config['model_cfg']['vision_cfg']['image_size'], **config['preprocess_cfg']), is_train=False)
probe = tokenizer(['a dog runs', 'a cat sits'])
assert tuple(probe.shape) == (2, 80) and torch.all(probe[:, 0] == 1) and torch.all(probe[:, -1] == 101)
rows = load_from_disk(str(ROOT / 'project/data/winoground'))
assert len(rows) == 400
print('Strict checkpoint load OK; official tokenizer OK; local dataset: 400 groups', flush=True)
print('Preprocessing:', preprocess, flush=True)

predictions = []
started = time.perf_counter()
with torch.inference_mode():
    for index, row in enumerate(rows):
        # Keep single-image/text forward passes as in the official evaluator.
        images = [F.normalize(model.encode_image(preprocess(row[f'image_{i}'].convert('RGB')).unsqueeze(0).to(a.device)).float(), dim=-1) for i in range(2)]
        texts = [F.normalize(model.encode_text(tokenizer(row[f'caption_{i}']).to(a.device)).float(), dim=-1) for i in range(2)]
        scores = [[float((images[i] * texts[j]).sum().cpu()) for j in range(2)] for i in range(2)]
        s00, s01, s10, s11 = scores[0][0], scores[0][1], scores[1][0], scores[1][1]
        text = s00 > s01 and s11 > s10
        image = s00 > s10 and s11 > s01
        predictions.append({'id': row['id'], 'scores_images_by_captions': scores, 'text_correct': text, 'image_correct': image, 'group_correct': text and image})
        if a.check_only:
            print('CPU/offline smoke check: first group forward passes OK', flush=True)
            break
        if (index + 1) % 50 == 0:
            print(f'Evaluated {index + 1}/400 groups', flush=True)
if a.device == 'cuda':
    torch.cuda.synchronize()
if a.check_only:
    raise SystemExit(0)
assert len(predictions) == 400
counts = {key: sum(r[f'{key}_correct'] for r in predictions) for key in ['text', 'image', 'group']}
manifest = json.loads((ROOT / 'CLIC-weights/download_manifest.json').read_text())
result = {'model': manifest['canonical_repo'], 'architecture': 'CLIPS ViT-L/14', 'model_revision': manifest['revision'],
          'code_commit': subprocess.check_output(['git', '-C', str(CODE), 'rev-parse', 'HEAD'], text=True).strip(),
          'checkpoint': str(MODEL_DIR / 'open_clip_model.safetensors'), 'dataset': 'facebook/winoground',
          'split': 'test', 'groups': 400, 'device': a.device, 'precision': 'fp32',
          'torch_version': torch.__version__, 'cuda_runtime': torch.version.cuda,
          'gpu': torch.cuda.get_device_name(0) if a.device == 'cuda' else None,
          'tokenizer': 'Authors CLIPS_Tokenizer: WordPiece, BOS=1 EOS=2 final-CLS=101 PAD=0, context=80',
          'preprocess_cfg': config['preprocess_cfg'], 'seconds': time.perf_counter() - started,
          'correct_counts': counts, **{key: value / 400 for key, value in counts.items()}}
(a.output_dir / 'predictions.json').write_text(json.dumps(predictions, indent=2))
(a.output_dir / 'winoground_official_clips_clic_redcaps.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
