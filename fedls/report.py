from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from numpy.lib.npyio import NpzFile
from numpy.typing import NDArray

from .cases import CLIENTS, DATASETS, RATES, ROUNDS, SEED, Case, cases

DATASET_LABELS = ("CIFAR-10", "Fashion-MNIST", "SVHN")
V_VALUES = (0.5, 1.0, 2.0, 5.0)
W_VALUES = (0.1, 0.5, 1.0, 2.0)
QUEUE_START = 1500
QUEUE_STOP = 2000
AVG_BUDGET = 0.5
SLOT_BUDGET = 5.0
TRAIN_COST = 32
REFERENCE_PATH = Path(__file__).resolve().parents[1] / "references" / "paper-figures.json"

FloatArray = NDArray[np.float64]
Scalar = int | float | str | None


@dataclass
class Result:
    summary: dict[str, Scalar]
    curves: dict[str, FloatArray]
    input_hashes: dict[str, str]
    trace_hashes: dict[str, str]


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _json_object(path: Path) -> dict[str, object]:
    value: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} 必须为 JSON 对象")
    return cast(dict[str, object], value)


def _check(condition: bool | np.bool_, case: Case, detail: str) -> None:
    if not condition:
        raise ValueError(f"{case.id} 的{detail}")


def _load_case(root: Path, case: Case) -> Result:
    directory = root / case.id
    metadata_path = directory / "run.json"
    slots_path = directory / "slots.npz"
    metadata_hash = _sha256(metadata_path)
    metadata = _json_object(metadata_path)
    _check(metadata.get("status") == "completed", case, "完成标记缺失")
    manifest_case = metadata.get("case")
    _check(isinstance(manifest_case, dict), case, "运行记录缺少场景字段")
    manifest_case = cast(dict[str, object], manifest_case)
    for key, value in case.as_record().items():
        _check(manifest_case.get(key) == value, case, f"场景字段 {key} 与正式矩阵不符")
    _check(metadata.get("completed_rounds") == ROUNDS, case, "完成轮次与正式矩阵不符")

    input_hashes = {"run.json": metadata_hash, "slots.npz": _sha256(slots_path)}
    checksums = metadata.get("sha256")
    _check(isinstance(checksums, dict), case, "运行记录缺少 SHA-256")
    checksums = cast(dict[str, object], checksums)
    _check(checksums.get("slots.npz") == input_hashes["slots.npz"], case, "slots.npz 的 SHA-256 不匹配")
    input_hashes["final-model.pt"] = _sha256(directory / "final-model.pt")
    _check(checksums.get("final-model.pt") == input_hashes["final-model.pt"], case, "final-model.pt 的 SHA-256 不匹配")

    names = (
        "served", "correct", "arrivals", "backlog", "queue", "initial_work_served",
        "q", "beta", "alpha", "gamma", "phi", "psi", "compute_actual", "participation",
        "download", "comm_actual", "aom",
    )
    with cast(NpzFile, np.load(slots_path, allow_pickle=False)) as archive:
        slots: dict[str, FloatArray] = {}
        for name in names:
            _check(name in archive, case, f"逐轮记录缺少 {name}")
            array = np.asarray(archive[name], dtype=np.float64)
            _check(array.shape == (ROUNDS, CLIENTS), case, f"{name} 形状应为 ({ROUNDS}, {CLIENTS})")
            _check(np.all(np.isfinite(array)) and np.all(array >= 0), case, f"{name} 包含负数或非有限值")
            slots[name] = array
        _check("proxy_g" in archive, case, "逐轮记录缺少 proxy_g")
        proxy_g = np.asarray(archive["proxy_g"], dtype=np.float64)
        _check(proxy_g.shape == (ROUNDS,), case, "proxy_g 形状与轮数不符")
        _check(np.all(np.isfinite(proxy_g) | (np.isnan(proxy_g) & (case.method == "baseline"))), case, "代理值无效")
        _check(np.all(proxy_g[np.isfinite(proxy_g)] >= 0), case, "代理值包含负数")

    _audit_slots(case, slots)
    correct = np.cumsum(slots["correct"].sum(axis=1, dtype=np.int64))
    served = np.cumsum(slots["served"].sum(axis=1, dtype=np.int64))
    accuracy = np.divide(correct, served, out=np.full(ROUNDS, np.nan), where=served > 0)
    curves = {
        "accuracy": accuracy,
        "queue": slots["queue"][:, 0].copy(),
    }
    for name in ("phi", "psi", "compute_actual", "comm_actual"):
        curves[name] = np.cumsum(slots[name].mean(axis=1)) / np.arange(1, ROUNDS + 1)

    window = slots["queue"][QUEUE_START : QUEUE_STOP + 1]
    final_backlog = slots["backlog"][-1] - slots["served"][-1] + slots["arrivals"][-1]
    summary: dict[str, Scalar] = {
        "id": case.id,
        "dataset": case.dataset,
        "method": case.method,
        "rate": case.rate,
        "v": case.v,
        "w": case.w,
        "seed": SEED,
        "rounds": ROUNDS,
        "clients": CLIENTS,
        "arrivals": int(slots["arrivals"].sum()),
        "served": int(served[-1]),
        "correct": int(correct[-1]),
        "accuracy": float(accuracy[-1]) if served[-1] else None,
        "queue_p95": float(np.quantile(slots["queue"], 0.95)),
        "queue_window_p95": float(np.quantile(window, 0.95)),
        "queue_client0_window_peak": float(window[:, 0].max()),
        "final_backlog_mean": float(final_backlog.mean()),
        "aom_mean": float(slots["aom"].mean()),
        "participations": int(slots["participation"].sum()),
        "downloads": int(slots["download"].sum()),
        "phi": float(curves["phi"][-1]),
        "psi": float(curves["psi"][-1]),
        "compute_actual": float(curves["compute_actual"][-1]),
        "comm_actual": float(curves["comm_actual"][-1]),
        "proxy_g": float(proxy_g[-1]) if np.isfinite(proxy_g[-1]) else None,
        "compute_avg_budget": AVG_BUDGET,
        "comm_avg_budget": AVG_BUDGET,
        "compute_slot_budget": SLOT_BUDGET,
        "comm_slot_budget": SLOT_BUDGET,
    }
    for name in ("phi", "psi", "compute_actual", "comm_actual"):
        summary[f"{name}_avg_budget_gap"] = float(curves[name][-1]) - AVG_BUDGET
        client_mean = slots[name].mean(axis=0)
        summary[f"{name}_client_avg_max"] = float(client_mean.max())
        summary[f"{name}_clients_over_avg_budget"] = int(np.count_nonzero(client_mean > AVG_BUDGET + 1e-6))
        summary[f"{name}_slot_max"] = float(slots[name].max())
        summary[f"{name}_client_slots_over_max"] = int(np.count_nonzero(slots[name] > SLOT_BUDGET + 1e-6))

    trace_hashes = {
        name: hashlib.sha256(np.ascontiguousarray(slots[name], dtype="<f8").tobytes()).hexdigest()
        for name in ("arrivals", "alpha", "gamma")
    }
    return Result(summary, curves, input_hashes, trace_hashes)


def _audit_slots(case: Case, slots: dict[str, FloatArray]) -> None:
    for name in ("served", "correct", "arrivals", "backlog", "aom"):
        _check(np.all(slots[name] == np.floor(slots[name])), case, f"{name} 包含非整数计数")
    _check(np.all(slots["correct"] <= slots["served"]), case, "正确数超过服务请求数")
    _check(np.all(slots["served"] <= slots["backlog"]), case, "服务请求数超过轮首真实积压")
    _check(np.all(slots["backlog"][0] == 0), case, "首轮真实积压应为零")
    _check(
        np.array_equal(slots["backlog"][1:], (slots["backlog"] - slots["served"] + slots["arrivals"])[:-1]),
        case,
        "真实队列不满足守恒",
    )
    work = slots["queue"] - slots["backlog"]
    _check(np.all(work >= -1e-6) and np.allclose(work[0], case.w), case, "队列初始工作量与 W 不符")
    _check(np.all(slots["initial_work_served"] <= work + 1e-6), case, "已服务的初始工作量超过剩余量")
    _check(
        np.allclose(work[1:], (work - slots["initial_work_served"])[:-1], rtol=1e-6, atol=1e-5),
        case,
        "队列初始工作量不满足守恒",
    )
    q, beta = slots["q"], slots["beta"]
    alpha, gamma = slots["alpha"], slots["gamma"]
    participates, downloads = slots["participation"], slots["download"]
    for name in ("q", "beta", "participation", "download"):
        _check(np.all(slots[name] <= 1), case, f"{name} 超过概率或动作上限")
    for name in ("participation", "download"):
        _check(np.all((slots[name] == 0) | (slots[name] == 1)), case, f"{name} 包含非二值动作")
    _check(np.all(q <= beta), case, "参与训练概率超过模型下载概率")
    _check(np.all(participates <= downloads), case, "参与训练时必须下载模型")
    _check(
        np.all(((beta != 0) | (downloads == 0)) & ((beta != 1) | (downloads == 1))),
        case,
        "下载动作与确定下载概率不一致",
    )
    _check(
        np.all(((q != 0) | (participates == 0)) & ((q != 1) | (participates == 1))),
        case,
        "训练参与动作与确定参与概率不一致",
    )
    timeslots = np.arange(ROUNDS)[:, None]
    latest = np.maximum.accumulate(np.where(downloads == 1, timeslots, 0), axis=0)
    _check(np.array_equal(slots["aom"], timeslots - latest), case, "模型年龄与最近下载版本不一致")

    total_service = slots["served"] + slots["initial_work_served"]
    expected_costs = {
        "phi": alpha * (TRAIN_COST * q + total_service),
        "compute_actual": alpha * (TRAIN_COST * participates + total_service),
        "psi": gamma * beta,
        "comm_actual": gamma * downloads,
    }
    for name, expected in expected_costs.items():
        _check(np.allclose(slots[name], expected, rtol=1e-6, atol=1e-8), case, f"{name} 与独立重算的成本不符")


def _comparison_columns(matrix: tuple[Case, ...], results: dict[str, Result], reference: dict[str, object]) -> None:
    rows = reference["cases"]
    if not isinstance(rows, dict) or set(cast(dict[str, object], rows)) != set(results):
        raise ValueError("原文读数与正式实验矩阵不匹配")
    rows = cast(dict[str, dict[str, float]], rows)

    for case in matrix:
        summary = results[case.id].summary
        paper = rows[case.id]
        for name, paper_name in (
            ("accuracy", "accuracy"), ("phi", "compute"), ("psi", "communication"),
            ("queue_client0_window_peak", "queue_window_peak"),
        ):
            reading = paper.get(paper_name)
            actual = summary[name]
            summary[f"paper_{name}"] = reading
            delta = actual - reading if isinstance(actual, (int, float)) and reading is not None else None
            if name == "accuracy":
                summary["accuracy_gap_to_paper_pp"] = 100 * delta if delta is not None else None
            else:
                summary[f"{name}_gap_to_paper"] = delta

        baseline_case = Case(case.dataset, "baseline", case.rate)
        baseline = results[baseline_case.id].summary["accuracy"]
        accuracy = summary["accuracy"]
        summary["baseline_case"] = baseline_case.id
        summary["baseline_accuracy"] = baseline
        if isinstance(accuracy, (int, float)) and isinstance(baseline, (int, float)):
            summary["accuracy_gain_pp"] = 100 * (accuracy - baseline)
            summary["accuracy_gain_relative_percent"] = 100 * (accuracy - baseline) / baseline if baseline else None
        else:
            summary["accuracy_gain_pp"] = None
            summary["accuracy_gain_relative_percent"] = None


def _plot(
    results: dict[str, Result],
    output: Path,
    figure_number: int,
    panels: list[list[list[tuple[Case, str]]]],
    metrics: list[list[str]],
    titles: tuple[str, ...],
    row_labels: list[list[str]],
) -> None:
    rows, columns = len(panels), len(panels[0])
    fig = Figure(figsize=(3.3 * columns, 2.7 * rows + 0.6), layout="constrained")
    FigureCanvasAgg(fig)
    axes = cast(
        "NDArray[np.object_]",
        fig.subplots(rows, columns, squeeze=False, sharex=True, sharey="row" if figure_number < 6 else False),
    )
    window = slice(QUEUE_START, QUEUE_STOP + 1)
    rounds = np.arange(1, ROUNDS + 1, dtype=np.float64) / 1000
    queue_slots = np.arange(QUEUE_START, QUEUE_STOP + 1, dtype=np.float64)
    colors = ("#265d8d", "#008577", "#8751a3", "#aa3854")

    for row, group in enumerate(panels):
        for column, series in enumerate(group):
            ax = cast(Axes, axes[row, column])
            metric = metrics[row][column]
            for index, (case, label) in enumerate(series):
                values = results[case.id].curves[metric]
                times = rounds
                if metric == "queue":
                    values = values[window]
                    times = queue_slots
                is_baseline = case.method == "baseline"
                ax.plot(  # pyright: ignore[reportUnknownMemberType]
                    times, values, label=label,
                    color="#cb691d" if is_baseline else colors[index % len(colors)],
                    linestyle="--" if is_baseline else "-", linewidth=1.3,
                )
            if metric in ("phi", "psi"):
                ax.axhline(  # pyright: ignore[reportUnknownMemberType]
                    AVG_BUDGET, color="#65717d", linewidth=0.9, linestyle=":", label="平均预算",
                )
            if row == 0:
                ax.set_title(titles[column])  # pyright: ignore[reportUnknownMemberType]
            if row_labels[row][column]:
                ax.set_ylabel(row_labels[row][column])  # pyright: ignore[reportUnknownMemberType]
            if row == rows - 1:
                ax.set_xlabel(  # pyright: ignore[reportUnknownMemberType]
                    "时隙" if metric == "queue" else "联邦学习轮次（千轮）",
                )
            if metric == "accuracy":
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
            if (row, column) == (0, 0) or (figure_number in (6, 7) and metric == "phi"):
                ax.legend(loc="best", fontsize=8, frameon=False)  # pyright: ignore[reportUnknownMemberType]
            ax.grid(axis="y", alpha=0.22, linewidth=0.6)  # pyright: ignore[reportUnknownMemberType]
            ax.spines[["top", "right"]].set_visible(False)

    fig.savefig(output / f"fig{figure_number}.png", dpi=170)  # pyright: ignore[reportUnknownMemberType]
    fig.savefig(  # pyright: ignore[reportUnknownMemberType]
        output / f"fig{figure_number}.pdf", metadata={"CreationDate": None, "ModDate": None},
    )


def _plots(results: dict[str, Result], output: Path) -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    fonts = (
        "Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback", "WenQuanYi Micro Hei",
        "Microsoft YaHei", "SimSun", "AR PL SungtiL GB",
    )
    chinese_fonts = [name for name in fonts if name in available]
    titles = tuple(f"到达率 λ = {rate}" for rate in RATES)
    comparison = [
        [[(Case(dataset, "fedls", rate), "FedLS"), (Case(dataset, "baseline", rate), "基线")] for rate in RATES]
        for dataset in DATASETS
    ]
    context = {"font.family": ["DejaVu Sans", *chinese_fonts], "pdf.fonttype": 42, "axes.unicode_minus": False}
    with matplotlib.rc_context(context):  # pyright: ignore[reportUnknownMemberType]
        _plot(
            results, output, 3, comparison, [["accuracy"] * 4 for _ in DATASETS], titles,
            [[f"{label}\n累计推理准确率", "", "", ""] for label in DATASET_LABELS],
        )
        _plot(
            results, output, 4, [comparison[0], comparison[0]], [["phi"] * 4, ["psi"] * 4], titles,
            [["累计平均计算成本", "", "", ""], ["累计平均通信成本", "", "", ""]],
        )
        _plot(
            results, output, 5, [comparison[0]], [["queue"] * 4], titles,
            [["客户端 0 队列长度", "", "", ""]],
        )
        for number, label, values in ((6, "V", V_VALUES), (7, "W", W_VALUES)):
            series = [
                (Case("cifar10", "fedls", 12, v=value), f"V = {value:g}")
                if label == "V" else (Case("cifar10", "fedls", 12, w=value), f"W = {value:g}")
                for value in values
            ]
            series.append((Case("cifar10", "baseline", 12), "基线"))
            _plot(
                results, output, number, [[series] * 3], [["accuracy", "phi", "psi"]],
                ("累计推理准确率", "累计平均计算成本", "累计平均通信成本"), [["", "", ""]],
            )


def report(results_root: Path, output: Path) -> None:
    """审计全部正式运行并生成图 3–7 与指标汇总。"""
    matrix = cases()
    results = {case.id: _load_case(results_root, case) for case in matrix}
    traces: dict[tuple[str, int], dict[str, str]] = {}
    for case in matrix:
        hashes = results[case.id].trace_hashes
        expected = traces.setdefault((case.dataset, case.rate), hashes)
        _check(hashes == expected, case, "同条件运行的到达流或外生成本轨迹不一致")

    reference = _json_object(REFERENCE_PATH)
    _comparison_columns(matrix, results, reference)
    rows = [results[case.id].summary for case in matrix]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fedls-report-", dir=output) as temporary_dir:
        staged = Path(temporary_dir)
        _plots(results, staged)
        csv_path = staged / "summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        artifacts = sorted(staged.iterdir())
        summary = {
            "seed": SEED,
            "rounds": ROUNDS,
            "clients": CLIENTS,
            "queue_figure": {"client": 0, "first_slot": QUEUE_START, "last_slot": QUEUE_STOP},
            "results_root": str(results_root.resolve()),
            "reference_sha256": _sha256(REFERENCE_PATH),
            "paper_reference": reference,
            "metric_definitions": {
                "accuracy": "累计正确请求数除以累计服务请求数",
                "accuracy_gain_pp": "准确率减去同条件基线准确率，乘以 100",
                "accuracy_gain_relative_percent": "准确率之差除以同条件基线准确率，乘以 100",
                "phi": "论文公式的客户端和时隙平均计算成本 α×(32q+总服务量)",
                "psi": "按论文公式 γβ 计算期望通信成本，再对客户端和时隙求均值",
                "compute_actual": "按当轮实际参与训练、初始工作和服务的支出求均值",
                "comm_actual": "按实际下载动作 J 计算通信成本 γJ，再对客户端和时隙求均值",
                "queue_window_p95": "图 5 时隙范围内所有客户端的轮首队列长度第 95 百分位",
                "queue_p95": "全时段所有客户端的轮首队列长度第 95 百分位",
                "client_slots_over_max": "瞬时成本超过预算 5 的客户端与时隙组合数，数值容差 10⁻⁶",
                "clients_over_avg_budget": "时间平均成本超过预算 0.5 的客户端数，数值容差 10⁻⁶",
                "trace_sha256": "将轨迹转为行主序小端 float64，计算原始字节的 SHA-256",
            },
            "output_sha256": {path.name: _sha256(path) for path in artifacts},
            "cases": [
                {
                    **results[case.id].summary,
                    "input_sha256": results[case.id].input_hashes,
                    "trace_sha256": results[case.id].trace_hashes,
                }
                for case in matrix
            ],
        }
        summary_path = staged / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        for path in [*artifacts, summary_path]:
            path.replace(output / path.name)
