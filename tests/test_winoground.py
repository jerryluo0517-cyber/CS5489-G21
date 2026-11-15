import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from clip_retrieval.config import ModelConfig, ProjectConfig, WinogroundConfig
from clip_retrieval.evaluation import score_winoground
from clip_retrieval.winoground import load_winoground, run_winoground


def test_official_rules_distinguish_text_image_and_group():
    # Rows index images; columns index captions. Transposing swaps text/image tests.
    text_only = [[0.6, 0.5], [0.9, 1.0]]
    scores = np.array([[[1, 0], [0, 1]], text_only, np.array(text_only).T, [[1, 1], [1, 1]]])
    summary, rows = score_winoground(scores)
    assert summary["num_groups"] == 4
    assert summary["text_score"] == summary["image_score"] == 0.5
    assert summary["group_score"] == 0.25
    assert rows[1] == {"text_correct": True, "image_correct": False, "group_correct": False}
    assert rows[2] == {"text_correct": False, "image_correct": True, "group_correct": False}
    assert not any(rows[3].values())  # Equality is a failure, not a half-correct guess.


@pytest.mark.parametrize(
    "scores", [np.zeros((0, 2, 2)), np.ones((2, 2)), np.full((1, 2, 2), np.nan)]
)
def test_invalid_scores_are_rejected(scores):
    with pytest.raises(ValueError):
        score_winoground(scores)


def manifest_rows(tmp_path):
    for name in ("a.png", "b.png"):
        (tmp_path / name).touch()
    return [
        {
            "id": i,
            "image_0": "a.png",
            "image_1": "b.png",
            "caption_0": "first",
            "caption_1": "second",
        }
        for i in range(3)
    ]


def write_manifest(tmp_path, rows):
    path = tmp_path / "groups.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    return path


def test_group_validation_never_silently_skips_samples(tmp_path):
    rows = manifest_rows(tmp_path)
    rows[1]["id"] = rows[0]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        load_winoground(tmp_path, write_manifest(tmp_path, rows))
    rows[1]["id"] = 1
    rows[1]["image_1"] = "absent.png"
    with pytest.raises(FileNotFoundError):
        load_winoground(tmp_path, write_manifest(tmp_path, rows))


def test_group_batching_outputs_scores_and_reproducibility_metadata(tmp_path):
    path = write_manifest(tmp_path, manifest_rows(tmp_path))
    cfg = ProjectConfig(
        tmp_path,
        42,
        ModelConfig("test", "test", "cpu", 4, 4),
        winoground=WinogroundConfig(tmp_path, path, tmp_path / "out", 2),
    )

    class FakeEncoder:
        metadata = {"frozen": True}

        def encode_images(self, paths):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]] * (len(paths) // 2))

        def encode_texts(self, captions):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]] * (len(captions) // 2))

    summary = run_winoground(cfg, FakeEncoder())
    assert summary["num_groups"] == 3
    assert summary["group_correct"] == 3
    assert summary["group_score"] == 1
    predictions = json.loads((tmp_path / "out/winoground_predictions.json").read_text())
    assert len(predictions) == 3
    assert predictions[0]["scores"] == [[1, 0], [0, 1]]
    info = json.loads((tmp_path / "out/run.json").read_text())
    assert info["resolved_inputs"]["manifest_sha256"]
    assert info["protocol"]["group_ids"] == ["0", "1", "2"]
    assert info["protocol"]["skipped_groups"] == 0
    assert summary == run_winoground(
        replace(cfg, winoground=replace(cfg.winoground, group_batch_size=1)),
        FakeEncoder(),
        output_dir=tmp_path / "another",
    )
