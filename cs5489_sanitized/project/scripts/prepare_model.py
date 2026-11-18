"""Run on the networked development machine before submitting offline GPU jobs."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import open_clip
from baseline import ROOT, MODEL, PRETRAINED

target = ROOT / '.hf-cache/initial/openai.pt'
if target.exists():
    model, _, _ = open_clip.create_model_and_transforms(MODEL, pretrained=None)
    model.load_state_dict(torch.load(target, map_location='cpu', weights_only=True))
    print('Initial weights verified:', target, flush=True)
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    print('Downloading original OpenAI CLIP weights on development machine...', flush=True)
    model, _, _ = open_clip.create_model_and_transforms(
        MODEL, pretrained=PRETRAINED, cache_dir=str(ROOT / '.hf-cache/open_clip'))
    temporary = target.with_suffix('.partial')
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, temporary)
    os.replace(temporary, target)
    print('Initial weights ready:', target, flush=True)
