"""Verify bootstrap behavior without installing packages or accessing the network."""

import importlib.util
import json
from pathlib import Path

import pytest

from clip_retrieval.config import load_config


@pytest.fixture
def setup_script():
    path = Path(__file__).resolve().parents[1] / "scripts/setup_project.py"
    spec = importlib.util.spec_from_file_location("setup_project", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_local_config_quotes_paths_and_preserves_existing_edits(
    setup_script, tmp_path, monkeypatch
):
    root = tmp_path / "project with spaces"
    monkeypatch.setattr(setup_script, "ROOT", root)
    path = root / "configs/local.yaml"
    images = root / 'images with "quotes"'
    manifest = root / "my pairs.yaml"
    assert setup_script.write_local_config(path, images, manifest, "cpu")
    config = load_config(path)
    assert config.data.images_root == images
    assert config.data.manifest == manifest
    assert config.winoground.images_root == root / "data/winoground"
    original = path.read_text()
    assert not setup_script.write_local_config(path, root, root / "other.yaml", "auto")
    assert path.read_text() == original
    assert setup_script.write_local_config(path, images, manifest, "auto", overwrite=True)
    assert load_config(path).model.device == "auto"


def test_missing_data_path_pair_fails_before_installation(setup_script):
    with pytest.raises(SystemExit):
        setup_script.parse_args(["--images-root", "somewhere"])


def test_check_cannot_download_or_overwrite(setup_script):
    for option in ("--download-model", "--download-winoground", "--overwrite-config"):
        with pytest.raises(SystemExit):
            setup_script.parse_args(["--check", option])


def test_default_setup_installs_verifies_and_creates_config(setup_script, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_script, "ROOT", tmp_path)
    monkeypatch.setattr(setup_script, "choose_python", lambda arg: "/python with spaces/python")
    monkeypatch.setattr(setup_script, "python_version", lambda arg: (3, 12))
    calls = []
    monkeypatch.setattr(setup_script, "run", lambda command, **kw: calls.append(command) or "")
    monkeypatch.setattr(
        setup_script,
        "check_environment",
        lambda *args: {"retrieval_ready": False, "winoground_ready": False, "device": "cpu"},
    )
    assert setup_script.main([]) == 0
    assert any(command[1:3] == ["-m", "venv"] for command in calls)
    installs = [command for command in calls if "--editable" in command]
    assert installs[0][-1] == f"{tmp_path}[dev]"
    assert any(command[-3:] == ["-m", "pytest", "-q"] for command in calls)
    config = load_config(tmp_path / "configs/local.yaml")
    assert config.model.device == "auto"
    assert config.data.manifest == tmp_path / "data/retrieval/pairs.yaml"
    assert not config.data.manifest.exists()  # Never manufacture evaluation data.
    report = json.loads((tmp_path / ".local/setup.json").read_text())
    assert not report["retrieval_ready"]


def test_inplace_setup_does_not_create_virtual_environment(setup_script, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_script, "ROOT", tmp_path)
    monkeypatch.setattr(setup_script, "choose_python", lambda arg: "/lab/python")
    monkeypatch.setattr(setup_script, "python_version", lambda arg: (3, 12))
    calls = []
    monkeypatch.setattr(setup_script, "run", lambda command, **kw: calls.append(command) or "")
    monkeypatch.setattr(
        setup_script,
        "check_environment",
        lambda *args: {"retrieval_ready": False, "winoground_ready": False},
    )
    setup_script.main(["--inplace", "--with-data", "--no-tests"])
    assert any(command[-1] == f"{tmp_path}[dev,data]" for command in calls)
    assert not any("venv" in command for command in calls)
    assert not any("pytest" in command for command in calls)


def test_check_is_read_only_for_config_and_installation(setup_script, tmp_path, monkeypatch):
    monkeypatch.setattr(setup_script, "ROOT", tmp_path)
    target = setup_script.environment_python(tmp_path / "env")
    target.parent.mkdir(parents=True)
    target.touch()
    monkeypatch.setattr(setup_script, "python_version", lambda arg: (3, 12))

    def unexpected(*args, **kwargs):
        pytest.fail("--check must not install packages, download files, or run installation steps")

    monkeypatch.setattr(setup_script, "run", unexpected)
    monkeypatch.setattr(
        setup_script,
        "check_environment",
        lambda *args: {"retrieval_ready": False, "winoground_ready": False},
    )
    setup_script.main(["--check", "--venv", str(tmp_path / "env")])
    assert not (tmp_path / "configs/local.yaml").exists()
    assert not (tmp_path / ".local").exists()


def test_existing_config_device_change_requires_explicit_overwrite(setup_script, tmp_path):
    config = tmp_path / "local.yaml"
    config.write_text("custom settings")
    with pytest.raises(SystemExit):
        setup_script.parse_args(["--config", str(config), "--device", "cpu"])
    assert config.read_text() == "custom settings"
