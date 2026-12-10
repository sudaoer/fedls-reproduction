import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from fedls import data
from fedls.data import _Release, _Source, _download, _partition  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("dataset", ["cifar10", "fashion-mnist", "svhn"])
def test_partition_is_deterministic_and_uses_every_training_sample(dataset: str) -> None:
    labels = np.tile(np.arange(10, dtype=np.int64), 45)
    indices = _partition(labels, dataset, 7)
    repeated = _partition(labels, dataset, 7)
    different = _partition(labels, dataset, 8)

    assert len(indices) == 100
    assert np.array_equal(np.sort(np.concatenate(indices)), np.arange(len(labels)))
    assert all(np.array_equal(a, b) for a, b in zip(indices, repeated, strict=True))
    assert any(not np.array_equal(a, b) for a, b in zip(indices, different, strict=True))
    for client, members in enumerate(indices):
        primary = client // 10
        expected = {primary, (primary + 1) % 10} if dataset == "svhn" else {primary}
        assert members.dtype == np.int64
        assert set(labels[members].tolist()) == expected


def _local_fashion_release(root: Path) -> _Release:
    root.mkdir()
    sources: list[_Source] = []
    for prefix, count in (("train", 200), ("t10k", 20)):
        images = struct.pack(">IIII", 2051, count, 2, 2) + bytes(count * 4)
        labels = struct.pack(">II", 2049, count) + bytes(list(range(10)) * (count // 10))
        for name, payload in ((f"{prefix}-images-idx3-ubyte.gz", images), (f"{prefix}-labels-idx1-ubyte.gz", labels)):
            path = root / name
            packed = gzip.compress(payload, mtime=0)
            path.write_bytes(packed)
            sources.append(_Source(name, hashlib.md5(packed, usedforsecurity=False).hexdigest(), (path.as_uri(),)))
    return _Release(root.as_uri(), root.as_uri(), tuple(sources), (200, 20), (1, 2, 2), (0.13,), (0.31,))


def test_prepare_reuses_valid_downloads_and_recovers_damaged_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    release = _local_fashion_release(tmp_path / "source")
    monkeypatch.setattr(data, "_RELEASES", {"fashion-mnist": release})
    root = tmp_path / "data"
    data.prepare(root)
    first = data.load_data(root, "fashion-mnist")
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    record = manifest["datasets"]["fashion-mnist"]

    assert first.train_images.shape == (200, 1, 2, 2)
    assert first.test_images.shape == (20, 1, 2, 2)
    assert first.train_images.dtype == np.uint8
    assert first.train_labels.dtype == np.int64
    assert first.test_labels.dtype == np.int64
    assert len(first.fingerprint) == 64
    assert manifest["seed"] == 3407

    data.prepare(root)
    assert manifest_path.read_bytes() == manifest_bytes
    partition = root / record["partition"]["path"]
    partition.write_bytes(b"bad partition")
    with pytest.raises(ValueError, match="划分 SHA-256"):
        data.load_data(root, "fashion-mnist")

    raw_file = root / record["files"][0]["path"]
    raw_file.write_bytes(b"bad source")
    with pytest.raises(ValueError, match="数据清单登记的哈希"):
        data.load_data(root, "fashion-mnist")
    data.prepare(root)
    assert data.load_data(root, "fashion-mnist").fingerprint == first.fingerprint
    assert manifest_path.read_bytes() == manifest_bytes

    data.prepare(root, seed=3408)
    assert data.load_data(root, "fashion-mnist").fingerprint != first.fingerprint


def test_download_leaves_previous_file_on_checksum_failure(tmp_path: Path) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"wrong contents")
    name = "archive"
    release = _Source(name, hashlib.md5(b"expected", usedforsecurity=False).hexdigest(), (source.as_uri(),))
    destination = tmp_path / "raw" / "dataset" / name
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"previous file")

    with pytest.raises(RuntimeError, match="MD5"):
        _download(tmp_path, "dataset", release)

    assert destination.read_bytes() == b"previous file"
    assert list(destination.parent.iterdir()) == [destination]
