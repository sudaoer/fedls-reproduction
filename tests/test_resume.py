from pathlib import Path

import numpy as np
import pytest
import torch

from fedls import runner
from fedls.cases import Case
from fedls.data import DatasetData


def test_resumed_run_matches_uninterrupted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    generator = np.random.default_rng(12)
    data = DatasetData(
        train_images=generator.integers(0, 256, size=(80, 1, 8, 8), dtype=np.uint8),
        train_labels=np.arange(80, dtype=np.int64) % 10,
        test_images=generator.integers(0, 256, size=(32, 1, 8, 8), dtype=np.uint8),
        test_labels=np.arange(32, dtype=np.int64) % 10,
        client_indices=(np.arange(40, dtype=np.int64), np.arange(40, 80, dtype=np.int64)),
        mean=(0.5,),
        std=(0.25,),
        fingerprint="synthetic",
    )

    def load_test_data(_root: Path, _dataset: str) -> DatasetData:
        return data

    monkeypatch.setattr(runner, "load_data", load_test_data)
    torch.set_num_threads(1)
    device = torch.device("cpu")
    case = Case("fashion-mnist", "baseline", 12, rounds=20)
    runner.run_case(case, tmp_path, tmp_path / "continuous", tmp_path / "continuous-cache", device)
    runner.run_case(case, tmp_path, tmp_path / "first", tmp_path / "resume-cache", device, stop_after=9)
    runner.run_case(case, tmp_path, tmp_path / "resumed", tmp_path / "resume-cache", device)

    continuous = tmp_path / "continuous" / case.id
    resumed = tmp_path / "resumed" / case.id
    assert runner.sha256(continuous / "slots.npz") == runner.sha256(resumed / "slots.npz")
    assert runner.sha256(continuous / "final-model.pt") == runner.sha256(resumed / "final-model.pt")
    with np.load(resumed / "slots.npz", allow_pickle=False) as slots:
        assert int(slots["served"].sum()) > 0
