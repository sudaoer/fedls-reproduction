from __future__ import annotations

import fcntl
import gzip
import hashlib
import io
import json
import os
import pickle
import struct
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict, cast
from urllib.request import urlopen

import numpy as np
import numpy.typing as npt

Images = npt.NDArray[np.uint8]
Labels = npt.NDArray[np.int64]
Split = tuple[Images, Labels]

_CLIENTS = 100
_CLASSES = 10
_CLIENTS_PER_CLASS = _CLIENTS // _CLASSES
_MANIFEST = "manifest.json"
_VERSION = 1


@dataclass(frozen=True)
class DatasetData:
    train_images: Images
    train_labels: Labels
    test_images: Images
    test_labels: Labels
    client_indices: tuple[Labels, ...]
    mean: tuple[float, ...]
    std: tuple[float, ...]
    fingerprint: str


@dataclass(frozen=True)
class _Source:
    name: str
    md5: str
    urls: tuple[str, ...]


@dataclass(frozen=True)
class _Release:
    source_page: str
    checksum_reference: str
    files: tuple[_Source, ...]
    counts: tuple[int, int]
    image_shape: tuple[int, int, int]
    mean: tuple[float, ...]
    std: tuple[float, ...]


_FASHION_RAW = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
_SVHN_SITE = "https://ufldl.stanford.edu/housenumbers/"
_RELEASES = {
    "cifar10": _Release(
        "https://www.cs.toronto.edu/~kriz/cifar.html",
        "https://zenodo.org/records/10089977",
        (
            _Source(
                "cifar-10-python.tar.gz",
                "c58f30108f718f92721af3b95e74349a",
                (
                    "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
                    "https://zenodo.org/records/10089977/files/cifar-10-python.tar.gz?download=1",
                    "https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz",
                ),
            ),
        ),
        (50_000, 10_000),
        (3, 32, 32),
        (0.4914, 0.4822, 0.4465),
        (0.2023, 0.1994, 0.2010),
    ),
    "fashion-mnist": _Release(
        "https://github.com/zalandoresearch/fashion-mnist",
        "https://github.com/zalandoresearch/fashion-mnist#Get-the-Data",
        tuple(
            _Source(name, digest, (_FASHION_RAW + name,))
            for name, digest in (
                ("train-images-idx3-ubyte.gz", "8d4fb7e6c68d591d4c3dfef9ec88bf0d"),
                ("train-labels-idx1-ubyte.gz", "25c81989df183df01b3e8a0aad5dffbe"),
                ("t10k-images-idx3-ubyte.gz", "bef4ecab320f06d8554ea6380940ec79"),
                ("t10k-labels-idx1-ubyte.gz", "bb300cfdad3c16e7a12a480ee83cd310"),
            )
        ),
        (60_000, 10_000),
        (1, 28, 28),
        (0.1307,),
        (0.3081,),
    ),
    "svhn": _Release(
        _SVHN_SITE,
        "https://github.com/pytorch/vision/blob/main/torchvision/datasets/svhn.py",
        tuple(
            _Source(name, digest, (_SVHN_SITE + name,))
            for name, digest in (
                ("train_32x32.mat", "e26dedcc434d2e4c54c9b2d4a06d8373"),
                ("test_32x32.mat", "eb5a983be6a315427106f1b164d9cef3"),
            )
        ),
        (73_257, 26_032),
        (3, 32, 32),
        (0.4377, 0.4438, 0.4728),
        (0.1980, 0.2010, 0.1970),
    ),
}


class _FileRecord(TypedDict):
    path: str
    urls: tuple[str, ...]
    md5: str
    sha256: str
    bytes: int


class _PartitionRecord(TypedDict):
    path: str
    sha256: str
    counts: list[int]


class _DatasetRecord(TypedDict):
    source_page: str
    checksum_reference: str
    files: list[_FileRecord]
    partition: _PartitionRecord
    counts: tuple[int, int]
    image_shape: tuple[int, int, int]
    mean: tuple[float, ...]
    std: tuple[float, ...]


class _Manifest(TypedDict):
    version: int
    seed: int
    datasets: dict[str, _DatasetRecord]


def _file_digests(path: Path) -> tuple[str, str, int]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            md5.update(chunk)
            sha256.update(chunk)
            size += len(chunk)
    return md5.hexdigest(), sha256.hexdigest(), size


def _raw_path(dataset: str, source: _Source) -> Path:
    return Path("raw") / dataset / source.name


def _download(root: Path, dataset: str, source: _Source) -> _FileRecord:
    relative = _raw_path(dataset, source)
    destination = root / relative
    if destination.is_file():
        md5, sha256, size = _file_digests(destination)
        if md5 == source.md5:
            return {"path": relative.as_posix(), "urls": source.urls, "md5": md5, "sha256": sha256, "bytes": size}

    destination.parent.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for url in source.urls:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=f".{source.name}.", delete=False) as output:
            stage = Path(output.name)
            try:
                with urlopen(url, timeout=60) as response:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        output.write(chunk)
                output.flush()
                md5, sha256, size = _file_digests(stage)
                if md5 != source.md5:
                    raise ValueError(f"MD5 为 {md5}，预期 {source.md5}")
                os.fsync(output.fileno())
                stage.replace(destination)
                return {"path": relative.as_posix(), "urls": source.urls, "md5": md5, "sha256": sha256, "bytes": size}
            except (OSError, ValueError) as error:
                errors.append(f"{url} ({error})")
            finally:
                stage.unlink(missing_ok=True)
    raise RuntimeError(f"无法取得 {source.name}，尝试结果为 {'，'.join(errors)}")


def _read_cifar_split(archive: tarfile.TarFile, names: tuple[str, ...]) -> Split:
    images: list[Images] = []
    labels: list[Labels] = []
    for name in names:
        stream = archive.extractfile(f"cifar-10-batches-py/{name}")
        if stream is None:
            raise ValueError(f"CIFAR-10 缺少批次 {name}")
        with stream:
            batch = cast(dict[bytes, object], pickle.load(stream, encoding="bytes"))
        images.append(np.asarray(batch[b"data"], dtype=np.uint8).reshape(-1, 3, 32, 32))
        labels.append(np.asarray(batch[b"labels"], dtype=np.int64))
    return np.concatenate(images), np.concatenate(labels)


def _read_fashion_split(directory: Path, prefix: str) -> Split:
    image_bytes = gzip.decompress((directory / f"{prefix}-images-idx3-ubyte.gz").read_bytes())
    label_bytes = gzip.decompress((directory / f"{prefix}-labels-idx1-ubyte.gz").read_bytes())
    image_magic, count, height, width = struct.unpack_from(">IIII", image_bytes)
    label_magic, label_count = struct.unpack_from(">II", label_bytes)
    if image_magic != 2051 or label_magic != 2049 or count != label_count:
        raise ValueError(f"Fashion-MNIST 的 {prefix} IDX 文件头无效")
    images = np.frombuffer(image_bytes, dtype=np.uint8, offset=16).copy().reshape(count, 1, height, width)
    labels = np.frombuffer(label_bytes, dtype=np.uint8, offset=8).astype(np.int64)
    return images, labels


def _read_svhn_split(directory: Path, prefix: str) -> Split:
    from scipy.io import loadmat  # pyright: ignore[reportMissingTypeStubs, reportUnknownVariableType]

    table = cast(dict[str, object], loadmat(directory / f"{prefix}_32x32.mat", variable_names=("X", "y")))
    images = np.asarray(table["X"], dtype=np.uint8).transpose(3, 2, 0, 1)
    labels = np.asarray(table["y"], dtype=np.int64).reshape(-1) % 10
    return np.ascontiguousarray(images), labels


def _read_splits(root: Path, dataset: str) -> tuple[Split, Split]:
    release = _RELEASES[dataset]
    directory = root / "raw" / dataset
    if dataset == "cifar10":
        with tarfile.open(directory / release.files[0].name, "r:gz") as archive:
            train = _read_cifar_split(archive, tuple(f"data_batch_{i}" for i in range(1, 6)))
            test = _read_cifar_split(archive, ("test_batch",))
    elif dataset == "fashion-mnist":
        train, test = _read_fashion_split(directory, "train"), _read_fashion_split(directory, "t10k")
    else:
        train, test = _read_svhn_split(directory, "train"), _read_svhn_split(directory, "test")

    for (images, labels), count in zip((train, test), release.counts, strict=True):
        if images.shape != (count, *release.image_shape) or labels.shape != (count,):
            raise ValueError(f"{dataset} 的样本数量或图像尺寸与发布版本不符")
        if np.any((labels < 0) | (labels >= _CLASSES)):
            raise ValueError(f"{dataset} 含超出 0 至 9 的类别标签")
    return train, test


def _client_classes(client: int, dataset: str) -> tuple[int, ...]:
    primary = client // _CLIENTS_PER_CLASS
    if dataset == "svhn":
        return primary, (primary + 1) % _CLASSES
    return (primary,)


def _partition(labels: Labels, dataset: str, seed: int) -> tuple[Labels, ...]:
    random = np.random.default_rng(seed)
    assignments: list[list[Labels]] = [[] for _ in range(_CLIENTS)]
    for label in range(_CLASSES):
        clients = [client for client in range(_CLIENTS) if label in _client_classes(client, dataset)]
        members = np.flatnonzero(labels == label).astype(np.int64, copy=False)
        random.shuffle(members)
        for client, indices in zip(clients, np.array_split(members, len(clients)), strict=True):
            assignments[client].append(indices)
    return tuple(np.concatenate(pieces) for pieces in assignments)


def _validate_partition(labels: Labels, dataset: str, indices: tuple[Labels, ...]) -> None:
    if len(indices) != _CLIENTS:
        raise ValueError(f"{dataset} 的客户端数量须为 {_CLIENTS}")
    if not np.array_equal(np.sort(np.concatenate(indices)), np.arange(labels.size, dtype=np.int64)):
        raise ValueError(f"{dataset} 的客户端划分存在重复或遗漏")
    for client, members in enumerate(indices):
        expected = sorted(_client_classes(client, dataset))
        if np.unique(labels[members]).tolist() != expected:
            raise ValueError(f"{dataset} 客户端 {client} 的训练类别应为 {expected}")


def _partition_path(dataset: str, seed: int, digest: str) -> Path:
    return Path("partitions") / f"{dataset}-{seed}-{digest}.npz"


def _atomic_write(path: Path, body: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == body:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        stage = Path(stream.name)
        try:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
            stage.replace(path)
        finally:
            stage.unlink(missing_ok=True)


def _save_partition(root: Path, dataset: str, seed: int, indices: tuple[Labels, ...]) -> _PartitionRecord:
    data = io.BytesIO()
    np.savez_compressed(data, *indices)
    archive = data.getvalue()
    digest = hashlib.sha256(archive).hexdigest()
    path = _partition_path(dataset, seed, digest)
    _atomic_write(root / path, archive)
    return {"path": path.as_posix(), "sha256": digest, "counts": [int(members.size) for members in indices]}


def prepare(root: Path, seed: int = 3407) -> None:
    if seed < 0:
        raise ValueError("数据划分种子须为非负整数")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=4) as executor:
            downloads = {
                dataset: [executor.submit(_download, root, dataset, source) for source in release.files]
                for dataset, release in _RELEASES.items()
            }
        manifest: _Manifest = {"version": _VERSION, "seed": seed, "datasets": {}}
        for dataset, release in _RELEASES.items():
            files = [job.result() for job in downloads[dataset]]
            (_, labels), _ = _read_splits(root, dataset)
            indices = _partition(labels, dataset, seed)
            _validate_partition(labels, dataset, indices)
            manifest["datasets"][dataset] = {
                "source_page": release.source_page,
                "checksum_reference": release.checksum_reference,
                "files": files,
                "partition": _save_partition(root, dataset, seed, indices),
                "counts": release.counts,
                "image_shape": release.image_shape,
                "mean": release.mean,
                "std": release.std,
            }
        _atomic_write(root / _MANIFEST, (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _load_partition(root: Path, dataset: str, seed: int, partition: _PartitionRecord) -> tuple[Labels, ...]:
    relative = _partition_path(dataset, seed, partition["sha256"])
    if partition["path"] != relative.as_posix():
        raise ValueError(f"{dataset} 的划分路径与登记值不一致")
    contents = (root / relative).read_bytes()
    if hashlib.sha256(contents).hexdigest() != partition["sha256"]:
        raise ValueError(f"{dataset} 的划分 SHA-256 校验失败")
    with np.load(io.BytesIO(contents), allow_pickle=False) as data:
        indices = tuple(np.asarray(data[f"arr_{i}"], dtype=np.int64) for i in range(_CLIENTS))
    if tuple(members.size for members in indices) != tuple(partition["counts"]):
        raise ValueError(f"{dataset} 的客户端样本数量与登记值不一致")
    return indices


def load_data(root: Path, dataset: str) -> DatasetData:
    if dataset not in _RELEASES:
        raise ValueError(f"未知数据集 {dataset!r}")
    with (root / _MANIFEST).open(encoding="utf-8") as stream:
        manifest = cast(_Manifest, json.load(stream))
    if manifest["version"] != _VERSION:
        raise ValueError(f"不支持数据清单版本 {manifest['version']}")
    record = manifest["datasets"][dataset]
    for source, file in zip(_RELEASES[dataset].files, record["files"], strict=True):
        relative = _raw_path(dataset, source)
        md5, sha256, size = _file_digests(root / relative)
        if (file["path"], file["md5"], file["sha256"], file["bytes"]) != (relative.as_posix(), md5, sha256, size):
            raise ValueError(f"{relative} 与数据清单登记的哈希或大小不一致")
        if md5 != source.md5:
            raise ValueError(f"{relative} 的校验值与原始发布文件不一致")
    indices = _load_partition(root, dataset, manifest["seed"], record["partition"])
    (train_images, train_labels), (test_images, test_labels) = _read_splits(root, dataset)
    _validate_partition(train_labels, dataset, indices)
    identity = {
        "dataset": dataset,
        "version": manifest["version"],
        "files": [file["sha256"] for file in record["files"]],
        "partition": record["partition"]["sha256"],
        "mean": record["mean"],
        "std": record["std"],
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()
    return DatasetData(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        client_indices=indices,
        mean=tuple(record["mean"]),
        std=tuple(record["std"]),
        fingerprint=fingerprint,
    )
