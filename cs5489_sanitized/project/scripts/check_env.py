"""Check imports, split integrity and an optional CLIP forward/backward pass."""
import argparse
import json
import platform
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from baseline import ROOT, device, model_bundle

p = argparse.ArgumentParser()
p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='cpu')
p.add_argument('--no-model', action='store_true')
p.add_argument('--random-init', action='store_true', help='Exercise architecture without downloading pretrained weights')
a = p.parse_args()
print(platform.platform(), sys.version, 'torch', torch.__version__, 'CUDA runtime', torch.version.cuda)
print('Selected device:', device(a.device))
seen = set()
for name in ['train_3000', 'validation_500', 'test']:
    rows = json.loads((ROOT / 'data/flickr30k' / (name + '.json')).read_text())
    ids = {r['id'] for r in rows}
    assert len(ids) == len(rows) and not ids & seen, 'Duplicate or overlapping split IDs'
    seen |= ids
    assert all((ROOT / r['path']).is_file() for r in rows), 'Missing image'
    print(name, len(rows), 'images OK')
if not a.no_model:
    if a.random_init:
        import open_clip
        from baseline import MODEL
        dev = device(a.device)
        model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=None)
        model = model.eval().to(dev)
        tokenizer = open_clip.get_tokenizer(MODEL)
    else:
        model, preprocess, tokenizer, dev = model_bundle(requested_device=a.device)
    for param in model.visual.parameters():
        param.requires_grad_(False)
    images = torch.stack([preprocess(Image.new('RGB', (224, 224), color=c)) for c in ['red', 'blue']]).to(dev)
    tokens = tokenizer(['a red image', 'a blue image']).to(dev)
    vi = model.encode_image(images)
    vt = model.encode_text(tokens)
    loss = (vi.float() @ vt.float().T).square().mean()
    loss.backward()
    assert torch.isfinite(loss) and any(x.grad is not None for x in model.parameters() if x.requires_grad)
    print('CLIP forward/backward OK:', float(loss.detach().cpu()))
