"""Download the paper's best CLIPS+CLIC checkpoint, pinned to an HF revision."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(ROOT / '.hf-cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
import hashlib
import json
from datetime import datetime
from zoneinfo import ZoneInfo
from huggingface_hub import HfApi, snapshot_download

REQUESTED = 'nmndeep/CLIC-CLIPS-ViT-L-14-224-PixPr-RedCaps'
api = HfApi(token=False)
info = api.model_info(REQUESTED, revision='5a786dbb170cd1e66d42f6cfb48b8ff4a3f8096c', files_metadata=True)
repo_id, revision = info.id, info.sha
files = [s.rfilename for s in info.siblings]
print(json.dumps({'repo':repo_id,'revision':revision,'files':[{'path':s.rfilename,'size':s.size} for s in info.siblings]},indent=2),flush=True)
# Prefer safetensors; avoid duplicating equivalent bin/pt formats when both exist.
has_safe = any(s.endswith('.safetensors') for s in files)
selected = [s for s in files if not s.startswith('.') and (not has_safe or not s.endswith(('.bin','.pt','.pth')))]
assert any(s.endswith(('.safetensors','.bin','.pt','.pth')) for s in selected), 'No checkpoint found'
target = ROOT / repo_id.split('/')[-1]
snapshot_download(repo_id=repo_id, revision=revision, local_dir=str(target),
                  allow_patterns=selected, token=False, max_workers=2)
verified=[]
for entry in info.siblings:
    if entry.rfilename not in selected:
        continue
    file = target / entry.rfilename
    assert file.is_file(), str(file)
    size=file.stat().st_size
    if entry.size is not None:
        assert size == entry.size, (str(file), size, entry.size)
    h=hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    digest=h.hexdigest()
    lfs=getattr(entry,'lfs',None)
    expected=getattr(lfs,'sha256',None) if lfs else None
    if isinstance(lfs,dict): expected=lfs.get('sha256')
    if expected: assert digest==expected,(str(file),'SHA256 mismatch')
    verified.append({'path':entry.rfilename,'bytes':size,'sha256':digest,'hf_lfs_sha256':expected})
record={'requested_repo':REQUESTED,'canonical_repo':repo_id,'revision':revision,
        'downloaded_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'local_dir':str(target),'selection':'Paper Table 5 best CLIPS+CLIC RedCaps/PixelProse, ViT-L/14; not the ViT-B/32 used by local E3.',
        'source_paper':'https://arxiv.org/abs/2505.24424',
        'source_code':'https://github.com/AmitPeleg/CLIC','files':verified}
(ROOT/'download_manifest.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
print('DOWNLOAD VERIFIED:',target,flush=True)
