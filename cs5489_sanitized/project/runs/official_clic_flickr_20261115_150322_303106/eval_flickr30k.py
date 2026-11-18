"""Official CLIC model, exactly the project Flickr30k manifest and Recall@K functions."""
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
PROJECT = ROOT / 'project'
sys.path[:0] = [str(HERE), str(HERE / 'deps'), str(ROOT / 'CLIC'), str(PROJECT)]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['HF_DATASETS_OFFLINE'] = '1'
import numpy as np
import torch
from official_model import load_model, MODEL_DIR
from baseline import encode_images, encode_texts, recall

p = argparse.ArgumentParser()
p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--batch-size', type=int, default=16)
a = p.parse_args()
output = a.output_dir.resolve()
output.mkdir(parents=True, exist_ok=True)
manifest = PROJECT / 'data/flickr30k/test.json'
rows = json.loads(manifest.read_text())
assert len(rows) == 1000 and len({r['id'] for r in rows}) == 1000
assert all(len(r['captions']) == 5 for r in rows)
paths = [PROJECT / r['path'] for r in rows]
assert all(path.is_file() for path in paths)
captions = [c for r in rows for c in r['captions']]
image_ids = np.array([r['id'] for r in rows])
caption_ids = np.array([r['id'] for r in rows for _ in r['captions']])
model, preprocess, tokenizer, cfg = load_model(a.device)
started = time.perf_counter()
print('Encoding the same 1000 test images as E0-E3_2...', flush=True)
images = encode_images(model, preprocess, paths, a.device, a.batch_size)
print('Encoding the same 5000 original captions...', flush=True)
texts = encode_texts(model, tokenizer, captions, a.device, a.batch_size)
if a.device == 'cuda': torch.cuda.synchronize()
encoding_seconds = time.perf_counter() - started
cache = output.parent / 'cache'
cache.mkdir(exist_ok=True)
np.savez(cache / 'flickr30k_official_clips_clic_redcaps.npz', images=images, texts=texts,
         image_ids=image_ids, caption_ids=caption_ids)
started = time.perf_counter()
metrics = {'text_to_image': recall(texts, images, caption_ids, image_ids),
           'image_to_text': recall(images, texts, image_ids, caption_ids)}
metadata = json.loads((ROOT / 'CLIC-weights/download_manifest.json').read_text())
result = {'model': metadata['canonical_repo'], 'architecture': 'CLIPS ViT-L/14',
          'model_revision': metadata['revision'], 'checkpoint': str(MODEL_DIR / 'open_clip_model.safetensors'),
          'code_commit': subprocess.check_output(['git','-C',str(ROOT/'CLIC'),'rev-parse','HEAD'],text=True).strip(),
          'dataset': 'AnyModal/flickr30k', 'split': 'test', 'images': len(rows), 'captions': len(captions),
          'manifest': str(manifest), 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
          'device': a.device, 'precision': 'fp32', 'batch_size': a.batch_size,
          'torch_version': torch.__version__, 'cuda_runtime': torch.version.cuda,
          'gpu': torch.cuda.get_device_name(0) if a.device=='cuda' else None,
          'preprocess_cfg': cfg['preprocess_cfg'], 'tokenizer': 'Official CLIPS_Tokenizer, context=80',
          'metric_implementation': str(PROJECT/'baseline.py') + ':recall',
          'metric_source_sha256': hashlib.sha256((PROJECT/'baseline.py').read_bytes()).hexdigest(),
          'encoding_seconds': encoding_seconds, 'ranking_seconds': time.perf_counter()-started, **metrics}
(output/'flickr30k_official_clips_clic_redcaps.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2), flush=True)
