from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import replace
from math import isclose
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import ArrayLike

from fedls import report as reporting
from fedls.cases import Case, cases
from fedls.trace import Slots, build_trace


def _write_result(root: Path, case: Case, slots: Slots) -> Path:
    directory = root / case.id
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "slots.npz", allow_pickle=False, **cast(dict[str, ArrayLike], dict(slots)))
    (directory / "final-model.pt").write_bytes(b"fixture")
    checksums = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("slots.npz", "final-model.pt")
    }
    (directory / "run.json").write_text(
        json.dumps({"case": case.as_record(), "status": "completed", "completed_rounds": case.rounds, "sha256": checksums}),
        encoding="utf-8",
    )
    return directory / "slots.npz"


def test_report_recomputes_full_matrix_and_renders_five_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = tuple(replace(case, rounds=24) for case in cases())
    monkeypatch.setattr(reporting, "cases", lambda: matrix)
    monkeypatch.setattr(reporting, "ROUNDS", 24)
    monkeypatch.setattr(reporting, "CLIENTS", 3)
    monkeypatch.setattr(reporting, "QUEUE_START", 2)
    monkeypatch.setattr(reporting, "QUEUE_STOP", 20)
    results = tmp_path / "results"
    output = tmp_path / "report"
    expected_accuracies: dict[str, float] = {}
    for case in matrix:
        slots = build_trace(case, 2.3, test_size=100, clients=3).slots
        slots["correct"][:] = slots["served"] // (1 if case.method == "fedls" else 2)
        _write_result(results, case, slots)
        expected_accuracies[case.id] = float(slots["correct"].sum() / slots["served"].sum())

    reporting.report(results, output)

    summary = cast(dict[str, object], json.loads((output / "summary.json").read_text(encoding="utf-8")))
    rows = cast(list[dict[str, object]], summary["cases"])
    assert len(rows) == 30
    assert len({row["id"] for row in rows}) == 30
    for row in rows:
        assert row["accuracy"] == expected_accuracies[cast(str, row["id"])]
    selected = next(row for row in rows if row["id"] == "cifar10-l15-fedls")
    baseline = expected_accuracies["cifar10-l15-baseline"]
    assert isclose(cast(float, selected["accuracy_gain_pp"]), 100 * (1 - baseline))
    assert isclose(cast(float, selected["accuracy_gain_relative_percent"]), 100 * (1 - baseline) / baseline)
    with (output / "summary.csv").open(newline="", encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 30
    for figure in range(3, 8):
        assert (output / f"fig{figure}.png").read_bytes().startswith(b"\x89PNG")
        assert (output / f"fig{figure}.pdf").read_bytes().startswith(b"%PDF-")


def test_report_rejects_tampered_cost_or_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reporting, "ROUNDS", 4)
    monkeypatch.setattr(reporting, "CLIENTS", 2)
    case = Case("cifar10", "fedls", 12, rounds=4)
    slots = build_trace(case, 2.3, test_size=100, clients=2).slots
    slots["compute_actual"][1, 0] += 0.1
    _write_result(tmp_path, case, slots)
    with pytest.raises(ValueError, match="compute_actual 与独立重算的成本不符"):
        reporting._load_case(tmp_path, case)  # pyright: ignore[reportPrivateUsage]

    archive = _write_result(tmp_path, case, slots)
    with archive.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="SHA-256 不匹配"):
        reporting._load_case(tmp_path, case)  # pyright: ignore[reportPrivateUsage]


def test_report_rejects_inconsistent_downloads_and_model_age(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(reporting, "ROUNDS", 4)
    monkeypatch.setattr(reporting, "CLIENTS", 2)
    case = Case("cifar10", "fedls", 12, rounds=4)
    slots = build_trace(case, 2.3, test_size=100, clients=2).slots
    original_q = float(slots["q"][1, 0])
    original_beta = float(slots["beta"][1, 0])
    slots["q"][1, 0], slots["beta"][1, 0] = 1.0, 0.5
    _write_result(tmp_path, case, slots)
    with pytest.raises(ValueError, match="参与训练概率超过模型下载概率"):
        reporting._load_case(tmp_path, case)  # pyright: ignore[reportPrivateUsage]
    slots["q"][1, 0], slots["beta"][1, 0] = original_q, original_beta

    original_download = bool(slots["download"][1, 0])
    original_participation = bool(slots["participation"][1, 0])
    slots["participation"][1, 0], slots["download"][1, 0] = True, False
    _write_result(tmp_path, case, slots)
    with pytest.raises(ValueError, match="参与训练时必须下载模型"):
        reporting._load_case(tmp_path, case)  # pyright: ignore[reportPrivateUsage]
    slots["participation"][1, 0], slots["download"][1, 0] = original_participation, original_download

    slots["aom"][1, 0] = 1 - slots["aom"][1, 0]
    _write_result(tmp_path, case, slots)
    with pytest.raises(ValueError, match="模型年龄与最近下载版本不一致"):
        reporting._load_case(tmp_path, case)  # pyright: ignore[reportPrivateUsage]
