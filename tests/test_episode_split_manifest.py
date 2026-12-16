from types import SimpleNamespace

import numpy as np
import pytest

from utils import (
    load_episode_split_manifest,
    make_episode_split_manifest,
    save_episode_split_manifest,
)


@pytest.fixture
def manifest():
    dataset = SimpleNamespace(lengths=np.arange(30, 40))
    return make_episode_split_manifest(dataset, dataset_name="example", seed=42)


@pytest.mark.parametrize("name", ["train", "test"])
def test_rejects_stale_hash_after_swapping_episodes(tmp_path, manifest, name):
    train, test = manifest["splits"]["train"], manifest["splits"]["test"]
    train[0], test[0] = test[0], train[0]
    manifest["split_sha256"] = {name: manifest["split_sha256"][name]}
    path = tmp_path / "split.json"
    save_episode_split_manifest(manifest, path)

    with pytest.raises(ValueError, match=f"{name}.*SHA256"):
        load_episode_split_manifest(path)


@pytest.mark.parametrize("invalid_id", [0.5, False, "0"])
def test_rejects_ids_that_would_be_coerced_to_integers(tmp_path, manifest, invalid_id):
    train = manifest["splits"]["train"]
    train[train.index(0)] = invalid_id
    path = tmp_path / "split.json"
    save_episode_split_manifest(manifest, path)

    with pytest.raises(ValueError, match="train.*integer"):
        load_episode_split_manifest(path)


@pytest.mark.parametrize("field", ["splits", "split_sha256"])
def test_rejects_malformed_split_metadata(tmp_path, manifest, field):
    manifest[field] = None
    path = tmp_path / "split.json"
    save_episode_split_manifest(manifest, path)

    with pytest.raises(TypeError, match=field):
        load_episode_split_manifest(path)


@pytest.mark.parametrize("present", [None, ["train"], ["train", "val", "test"]])
def test_loads_current_and_legacy_split_hashes(tmp_path, manifest, present):
    expected = manifest.pop("split_sha256")
    if present:
        manifest["split_sha256"] = {name: expected[name] for name in present}
    path = tmp_path / "split.json"
    save_episode_split_manifest(manifest, path)

    loaded = load_episode_split_manifest(path)
    assert loaded["split_sha256"] == expected
    for name, ids in manifest["splits"].items():
        np.testing.assert_array_equal(loaded["split_arrays"][name], ids)
