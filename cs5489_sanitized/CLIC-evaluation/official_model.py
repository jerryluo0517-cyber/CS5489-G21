"""Load the downloaded official CLIPS+CLIC model entirely offline."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT / 'CLIC'
MODEL_DIR = ROOT / 'CLIC-weights/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps'
sys.path[:0] = [str(ROOT / 'CLIC-evaluation/deps'), str(CODE)]
import torch
import clips
from clips.tokenizer import CLIPS_Tokenizer
from clips.transform import PreprocessCfg, image_transform_v2


def load_model(device='cuda'):
    if device == 'cuda':
        assert torch.cuda.is_available()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    cfg = json.loads((MODEL_DIR / 'open_clip_config.json').read_text())
    assert (CODE / 'clips/vocab.txt').read_text().splitlines() == (MODEL_DIR / 'vocab.txt').read_text().splitlines()
    os.chdir(CODE)
    print('Loading official CLIPS ViT-L/14 checkpoint...', flush=True)
    model = clips.CLIP(**cfg['model_cfg'])
    result = clips.load_checkpoint(model, str(MODEL_DIR / 'open_clip_model.safetensors'), strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    model = model.eval().to(device)
    tokenizer = CLIPS_Tokenizer(context_length=cfg['model_cfg']['text_cfg']['context_length'],
                                **cfg['model_cfg']['text_cfg'].get('tokenizer_kwargs', {}))
    preprocess = image_transform_v2(PreprocessCfg(size=cfg['model_cfg']['vision_cfg']['image_size'],
                                                 **cfg['preprocess_cfg']), is_train=False)
    probe = tokenizer(['a dog runs', 'a cat sits'])
    assert tuple(probe.shape) == (2, 80) and torch.all(probe[:, 0] == 1) and torch.all(probe[:, -1] == 101)
    print('Strict model load and official tokenizer checks passed.', flush=True)
    return model, preprocess, tokenizer, cfg
