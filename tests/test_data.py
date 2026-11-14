from pathlib import Path

import numpy as np
import pytest
import yaml

from clip_retrieval.data import load_retrieval_dataset


def test_repeated_images_keep_all_captions_and_correct_targets(tmp_path: Path) -> None:
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.jpg").touch()
    manifest = tmp_path / "pairs.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "pairs": [
                    {"image": "a.jpg", "caption": " first description "},
                    {"image": "b.jpg", "caption": "second image"},
                    {"image": "./a.jpg", "caption": "another description"},
                ]
            }
        )
    )

    dataset = load_retrieval_dataset(tmp_path, manifest)

    assert dataset.image_paths == [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    assert dataset.captions == ["first description", "second image", "another description"]
    np.testing.assert_array_equal(
        dataset.relevance_matrix(), [[True, False, True], [False, True, False]]
    )


@pytest.mark.parametrize(
    "entry",
    [
        None,
        {"image": "a.jpg", "caption": None},
        {"image": "a.jpg", "caption": " "},
        {"image": 1, "caption": "description"},
    ],
)
def test_invalid_manifest_entries_raise(tmp_path: Path, entry: object) -> None:
    manifest = tmp_path / "pairs.yaml"
    manifest.write_text(yaml.safe_dump({"pairs": [entry]}))
    with pytest.raises(ValueError):
        load_retrieval_dataset(tmp_path, manifest)


def test_missing_image_raises_before_encoding(tmp_path: Path) -> None:
    manifest = tmp_path / "pairs.yaml"
    manifest.write_text("pairs:\n  - image: missing.jpg\n    caption: missing image\n")
    with pytest.raises(FileNotFoundError):
        load_retrieval_dataset(tmp_path, manifest)
