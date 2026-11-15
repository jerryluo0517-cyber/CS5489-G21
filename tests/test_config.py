import pytest
import yaml

from clip_retrieval.config import load_config


def test_existing_and_model_comparison_presets_parse():
    from pathlib import Path

    for path in Path("configs").glob("*.yaml"):
        if path.name == "minimal_pairs.yaml":
            continue
        load_config(path)


def test_winoground_only_config_and_relative_checkpoint(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "project_root": ".",
                "model": {"name": "ViT-B-32", "checkpoint": "model.pt"},
                "winoground": {
                    "images_root": "images",
                    "manifest": "groups.jsonl",
                    "output_dir": "out",
                },
            }
        )
    )
    config = load_config(path)
    assert config.data is None and config.retrieval is None
    assert config.model.checkpoint == tmp_path / "model.pt"
    assert config.winoground.manifest == tmp_path / "groups.jsonl"


def test_unknown_backend_is_not_accepted(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model:\n  name: ViT-B-32\n  pretrained: openai\n  backend: typo\n")
    with pytest.raises(ValueError, match="backend"):
        load_config(path)


def test_missing_winoground_input_fails_before_loading_weights(tmp_path, monkeypatch):
    from clip_retrieval import minimal

    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "project_root": ".",
                "model": {"name": "ViT-B-32", "pretrained": "openai"},
                "winoground": {"images_root": ".", "manifest": "absent.jsonl", "output_dir": "out"},
            }
        )
    )

    def unexpected(*args, **kwargs):
        pytest.fail("Invalid local data must fail before loading or downloading a model")

    monkeypatch.setattr(minimal, "build_encoder", unexpected)
    monkeypatch.setattr("sys.argv", ["evaluate", "--config", str(path), "--task", "winoground"])
    with pytest.raises(FileNotFoundError):
        minimal.main()
