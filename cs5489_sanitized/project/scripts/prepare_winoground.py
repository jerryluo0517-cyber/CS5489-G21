"""Prepare the authorized official Winoground test set on the development machine."""
import json
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline import DATA
from datasets import load_dataset, load_from_disk

path = DATA / 'winoground'
marker = path / 'READY.json'
if marker.exists():
    rows = load_from_disk(str(path))
else:
    print('Downloading facebook/winoground; an authorized Hugging Face account is required.', flush=True)
    rows = load_dataset('facebook/winoground', split='test')
    assert len(rows) == 400, f'Expected 400 groups, found {len(rows)}'
    rows.save_to_disk(str(path))
    rows = load_from_disk(str(path))
assert len(rows) == 400
for row in rows:
    row['image_0'].convert('RGB').load()
    row['image_1'].convert('RGB').load()
    assert isinstance(row['caption_0'], str) and isinstance(row['caption_1'], str)
marker.write_text(json.dumps({'dataset': 'facebook/winoground', 'split': 'test', 'groups': len(rows)}, indent=2))
print('Local Winoground verified:', path, len(rows), 'groups', flush=True)
