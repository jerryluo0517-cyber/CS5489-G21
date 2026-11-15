import json
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from clip_retrieval.export_winoground import main
from clip_retrieval.winoground import load_winoground


def test_authorized_dataset_export_round_trip(tmp_path, monkeypatch):
    samples = [
        {
            "id": 19,
            "image_0": Image.new("RGB", (8, 8)),
            "image_1": Image.new("RGB", (8, 8)),
            "caption_0": "first image",
            "caption_1": "second image",
        }
    ]
    calls = []

    def load_dataset(name, split):
        calls.append((name, split))
        return samples

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setattr(sys, "argv", ["export_winoground", "--output-dir", str(tmp_path)])
    main()
    groups = load_winoground(tmp_path, tmp_path / "examples.jsonl")
    assert calls == [("facebook/winoground", "test")]
    assert len(groups) == 1 and groups[0].group_id == "19"
    assert groups[0].captions == ("first image", "second image")
    assert json.loads((tmp_path / "source.json").read_text())["num_groups"] == 1
    with pytest.raises(FileExistsError):
        main()
    assert len(calls) == 1  # Refuse overwrite before re-downloading.
