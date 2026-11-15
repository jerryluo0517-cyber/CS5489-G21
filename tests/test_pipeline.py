import json
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from clip_retrieval import minimal
from clip_retrieval.config import load_config


def test_multicaption_pipeline_and_unlabelled_query(tmp_path: Path, monkeypatch) -> None:
    """Exercise loading, ranking, both metrics and exports without downloading weights."""

    for name in ("a.png", "b.png"):
        Image.new("RGB", (16, 16)).save(tmp_path / name)
    (tmp_path / "pairs.yaml").write_text(
        yaml.safe_dump(
            {
                "pairs": [
                    {"image": "a.png", "caption": "first image"},
                    {"image": "b.png", "caption": "second image"},
                    {"image": "a.png", "caption": "another first image"},
                ]
            }
        )
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "project_root": ".",
                "model": {"name": "test", "pretrained": "test", "device": "cpu"},
                "data": {"images_root": ".", "manifest": "pairs.yaml"},
                "retrieval": {"output_dir": "output", "top_k": 2, "k_values": [1, 2]},
            }
        )
    )

    class FakeEncoder:
        def __init__(self, **kwargs):
            self.device = "cpu"
            self.metadata = {"test_encoder": True}

        def encode_images(self, paths):
            assert len(paths) == 2  # Multiple captions must not duplicate image candidates.
            return torch.tensor([[2.0, 0.0], [0.0, 3.0]])

        def encode_texts(self, captions):
            if captions == ["custom query"]:
                return torch.tensor([[0.0, 1.0]])
            if len(captions) == 2:
                return torch.tensor([[1.0, 0.0], [0.0, 1.0]])
            assert len(captions) == 3
            return torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])

    monkeypatch.setattr(minimal, "ClipEncoder", FakeEncoder)
    payload = minimal.run_retrieval(load_config(config_path), query="custom query")

    assert (payload["num_images"], payload["num_captions"]) == (2, 3)
    for direction in ("text_to_image", "image_to_text"):
        assert payload[direction]["recall_at_1"] == 1.0
        assert payload[direction]["map"] == 1.0
    output = tmp_path / "output"
    query = json.loads((output / "query_results.json").read_text())
    assert query["matches"][0]["image"] == str(tmp_path / "b.png")
    rankings = json.loads((output / "rankings.json").read_text())
    assert len(rankings["image_to_text"]) == 2
    assert len(rankings["text_to_image"]) == 3  # Custom query is not a labelled query.
    assert [m["caption_index"] for m in rankings["image_to_text"][0]["matches"]] == [0, 2]
    assert (output / "retrieval_grid.jpg").is_file()
    assert (output / "query_grid.jpg").is_file()

    with pytest.raises(ValueError, match="blank"):
        minimal.run_retrieval(load_config(config_path), query=" ")

    # Both tasks must share one model instance and save separate run metadata.
    group_manifest = tmp_path / "groups.jsonl"
    group_manifest.write_text(
        json.dumps(
            {
                "id": 0,
                "image_0": "a.png",
                "image_1": "b.png",
                "caption_0": "first image",
                "caption_1": "second image",
            }
        )
    )
    raw = yaml.safe_load(config_path.read_text())
    raw["winoground"] = {"images_root": ".", "manifest": "groups.jsonl", "output_dir": "wg"}
    config_path.write_text(yaml.safe_dump(raw))
    builds = []

    def build(config, device):
        builds.append(config.model.name)
        return FakeEncoder()

    monkeypatch.setattr(minimal, "build_encoder", build)
    monkeypatch.setattr(
        "sys.argv",
        [
            "clip_retrieval",
            "--config",
            str(config_path),
            "--task",
            "all",
            "--output-dir",
            str(tmp_path / "all"),
        ],
    )
    minimal.main()
    assert builds == ["test"]
    for task in ("retrieval", "winoground"):
        info = json.loads((tmp_path / "all" / task / "run.json").read_text())
        assert info["task"] == task
        assert info["resolved_inputs"]["output_dir"] == str(tmp_path / "all" / task)
    wg = json.loads((tmp_path / "all/winoground/winoground_metrics.json").read_text())
    assert wg["num_groups"] == 1 and wg["group_score"] == 1.0
