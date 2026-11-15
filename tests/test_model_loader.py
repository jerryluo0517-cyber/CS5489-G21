from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from clip_retrieval import model_loader
from clip_retrieval.config import ModelConfig
from clip_retrieval.experiment import hash_file


class TinyModel(torch.nn.Linear):
    context_length = 7


def settings(**overrides):
    return replace(ModelConfig("ViT-B-32", "openai", "cpu", 2, 2), **overrides)


@pytest.mark.parametrize("wrapper", [None, "state_dict", "model"])
def test_load_checkpoint_wrappers_and_ddp(tmp_path, wrapper):
    source = TinyModel(2, 2)
    target = TinyModel(2, 2)
    state = {f"module.model.{k}": v for k, v in source.state_dict().items()}
    path = tmp_path / "model.pt"
    torch.save({wrapper: state} if wrapper else state, path)
    model_loader.load_local_checkpoint(target, path)
    for key, value in source.state_dict().items():
        torch.testing.assert_close(target.state_dict()[key], value)


def test_checkpoint_mismatch_is_not_silently_ignored(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"wrong_key": torch.ones(2)}, path)
    with pytest.raises(RuntimeError):
        model_loader.load_local_checkpoint(TinyModel(2, 2), path)


def test_safetensors_checkpoint(tmp_path):
    from safetensors.torch import save_file

    source = TinyModel(2, 2)
    path = tmp_path / "model.safetensors"
    save_file(source.state_dict(), str(path))
    target = TinyModel(2, 2)
    model_loader.load_local_checkpoint(target, path)
    torch.testing.assert_close(target.weight, source.weight)


def test_local_weights_and_matching_tokenizer_are_loaded(tmp_path, monkeypatch):
    source, target = TinyModel(2, 2), TinyModel(2, 2)
    path = tmp_path / "local.pt"
    torch.save(source.state_dict(), path)
    calls = []
    monkeypatch.setattr(
        model_loader.open_clip,
        "create_model_and_transforms",
        lambda *a, **k: (target, "train", "eval-transform"),
    )
    monkeypatch.setattr(
        model_loader.open_clip,
        "get_tokenizer",
        lambda name, **kwargs: calls.append((name, kwargs)) or "tokenizer",
    )
    loaded = model_loader.load_model(
        settings(pretrained=None, checkpoint=path), torch.device("cpu")
    )
    torch.testing.assert_close(loaded.model.weight, source.weight)
    assert not loaded.model.training
    assert all(not parameter.requires_grad for parameter in loaded.model.parameters())
    assert loaded.preprocess == "eval-transform"
    assert calls == [("ViT-B-32", {"context_length": 7})]
    assert loaded.metadata["checkpoint_sha256"] == hash_file(path)


def test_clips_weights_and_tokenizer_use_official_backend(monkeypatch):
    calls = []
    fake = SimpleNamespace(
        create_model_from_pretrained=lambda name: (TinyModel(2, 2), "clips-transform"),
        get_tokenizer=lambda name, **kw: calls.append((name, kw)) or "clips-tokenizer",
    )
    monkeypatch.setattr(model_loader, "import_module", lambda name: fake)
    config = settings(
        name="hf-hub:org/CLIPS",
        pretrained=None,
        backend="clips",
        tokenizer_backend="clips",
        tokenizer_name="official-clips-tokenizer",
    )
    loaded = model_loader.load_model(config, torch.device("cpu"))
    assert loaded.tokenizer == "clips-tokenizer"
    assert loaded.preprocess == "clips-transform"
    assert calls == [("official-clips-tokenizer", {"context_length": 7})]


def test_hf_clic_uses_openclip_weights_but_clips_tokenizer(monkeypatch):
    calls = []
    monkeypatch.setattr(
        model_loader.open_clip,
        "create_model_and_transforms",
        lambda name, **kw: calls.append(name) or (TinyModel(2, 2), None, "eval"),
    )
    fake = SimpleNamespace(get_tokenizer=lambda *a, **kw: "official-tokenizer")
    monkeypatch.setattr(model_loader, "import_module", lambda name: fake)
    config = settings(name="hf-hub:org/CLIC-CLIPS", pretrained=None, tokenizer_backend="clips")
    loaded = model_loader.load_model(config, torch.device("cpu"))
    assert calls == ["hf-hub:org/CLIC-CLIPS"]
    assert loaded.tokenizer == "official-tokenizer"


def test_missing_clips_does_not_fall_back_to_openclip(monkeypatch):
    def missing(name):
        raise ImportError("not installed")

    monkeypatch.setattr(model_loader, "import_module", missing)
    with pytest.raises(ImportError, match="No tokenizer fallback"):
        model_loader.load_model(
            settings(name="hf-hub:org/CLIPS", pretrained=None, tokenizer_backend="clips"),
            torch.device("cpu"),
        )


def test_missing_checkpoint_fails_before_loading_model(tmp_path, monkeypatch):
    def unexpected(*a, **kw):
        pytest.fail("Must validate checkpoint path before downloading a model")

    monkeypatch.setattr(model_loader.open_clip, "create_model_and_transforms", unexpected)
    with pytest.raises(FileNotFoundError):
        model_loader.load_model(settings(checkpoint=tmp_path / "absent.pt"), torch.device("cpu"))


def test_random_weights_and_wrong_clips_tokenizer_are_rejected():
    with pytest.raises(ValueError, match="Provide pretrained"):
        settings(pretrained=None)
    with pytest.raises(ValueError, match="tokenizer_backend"):
        settings(name="hf-hub:org/CLIPS", pretrained=None)
