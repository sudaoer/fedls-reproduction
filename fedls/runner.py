from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor

from .cases import Case
from .data import load_data
from .model import Learner
from .schedule import MAX_CHANNEL_PRICE, MIN_PARTICIPATION
from .trace import Trace, build_trace, training_indices


TRAINING_FILES = ("cases.py", "data.py", "model.py", "runner.py", "schedule.py", "trace.py")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def describe_source() -> dict[str, object]:
    directory = Path(__file__).resolve().parent
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=directory.parent, text=True, capture_output=True, check=False,
    )
    return {
        "commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "files": {name: sha256(directory / name) for name in TRAINING_FILES},
        "pixi_lock": sha256(directory.parent / "pixi.lock"),
    }


class Checkpoint(TypedDict):
    identity: str
    next_round: int
    model: dict[str, Tensor]
    correct: Tensor
    backlog: Tensor
    cached_versions: Tensor
    torch_rng: Tensor
    cuda_rng: Tensor | None


def cached_versions(trace: Trace, next_round: int) -> NDArray[np.int64]:
    rounds = np.arange(next_round, dtype=np.int64)[:, None]
    return np.max(np.where(trace.slots["download"][:next_round], rounds, 0), axis=0)


def save_checkpoint(
    path: Path, identity: str, next_round: int, learner: Learner, trace: Trace, device: torch.device,
) -> None:
    slots = trace.slots
    previous_round = next_round - 1
    state: Checkpoint = {
        "identity": identity,
        "next_round": next_round,
        "model": learner.state_dict(),
        "correct": torch.tensor(slots["correct"]),
        "backlog": torch.tensor(
            slots["backlog"][previous_round] + slots["arrivals"][previous_round] - slots["served"][previous_round],
        ),
        "cached_versions": torch.tensor(cached_versions(trace, next_round)),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    os.replace(temporary, path)


def restore_checkpoint(
    path: Path, identity: str, learner: Learner, trace: Trace, device: torch.device, rounds: int,
) -> int:
    if not path.exists():
        return 0
    state = cast(Checkpoint, torch.load(path, map_location="cpu", weights_only=True))
    slots = trace.slots
    next_round = state["next_round"]
    if state["identity"] != identity or not 0 < next_round <= rounds:
        raise ValueError(f"检查点的运行身份或轮次不匹配：{path}")
    previous = next_round - 1
    expected_backlog = slots["backlog"][previous] + slots["arrivals"][previous] - slots["served"][previous]
    expected_versions = cached_versions(trace, next_round)
    if not (
        np.array_equal(state["backlog"].numpy(), expected_backlog)
        and np.array_equal(state["cached_versions"].numpy(), expected_versions)
    ):
        raise ValueError(f"检查点的队列或推理版本与固定轨迹不符：{path}")
    learner.load_state_dict(state["model"])
    correct = state["correct"].numpy()
    if (
        correct.shape != slots["correct"].shape
        or correct.dtype != slots["correct"].dtype
        or np.any((correct < 0) | (correct > slots["served"]))
    ):
        raise ValueError(f"检查点的推理计数无效：{path}")
    np.copyto(slots["correct"], correct)
    torch.set_rng_state(state["torch_rng"])
    cuda_rng = state["cuda_rng"]
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)
    return next_round


def run_case(
    case: Case,
    data_root: Path,
    output: Path,
    checkpoint_root: Path,
    device: torch.device,
    *,
    checkpoint_interval: int = 250,
    stop_after: int | None = None,
) -> None:
    if checkpoint_interval < 1 or (stop_after is not None and not 0 < stop_after <= case.rounds):
        raise ValueError("检查点间隔和停止轮次必须在有效范围内")
    started = time.monotonic()
    data = load_data(data_root, case.dataset)
    learner = Learner(data, case.seed, device)
    source = describe_source()
    environment: dict[str, object] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "precision": learner.precision,
    }
    record: dict[str, object] = {
        "case": case.as_record(),
        "dataset_fingerprint": data.fingerprint,
        "training_probability_floor": MIN_PARTICIPATION if case.method == "fedls" else None,
        "maximum_channel_price": MAX_CHANNEL_PRICE,
        "source": source,
        "environment": environment,
        "random_streams": {"algorithm": "numpy.PCG64", "seed": case.seed},
    }
    content = record | {"source": {key: value for key, value in source.items() if key != "commit"}}
    identity = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
    output_dir = output / case.id
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = checkpoint_root / case.id / identity
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = checkpoint_dir / "state.pt"
    with (checkpoint_dir / "lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"该条件正在运行：{case.id}") from error
        record["identity"] = identity
        try:
            initial_loss = learner.initial_loss()
            if not np.isfinite(initial_loss):
                raise ValueError(f"初始训练损失无效：{initial_loss}")
            record["initial_loss"] = initial_loss
            trace = build_trace(case, initial_loss, len(data.test_labels), clients=len(data.client_indices))
            batches = training_indices(case, data.client_indices)
            start = restore_checkpoint(checkpoint, identity, learner, trace, device, case.rounds)
            stop = case.rounds if stop_after is None else max(start, stop_after)
            record.update(status="running", from_round=start, completed_rounds=start)
            write_json(output_dir / "run.json", record)
            print(f"{case.id} 起始轮次 {start}/{case.rounds}，数据及轨迹就绪耗时 {time.monotonic() - started:.1f} 秒", flush=True)
            train_started = time.monotonic()
            slots = trace.slots
            for round_index in range(start, stop):
                requests = trace.requests_for_version(round_index)
                if requests.image_indices.size:
                    correct = learner.predict_correct(requests.image_indices)
                    group_offsets = np.cumsum(requests.counts) - requests.counts
                    counts = np.add.reduceat(correct, group_offsets, dtype=np.int64)
                    slots["correct"][requests.rounds, requests.clients] = counts

                active = slots["participation"][round_index]
                if np.any(active):
                    indices = batches[round_index, active].astype(np.int64, copy=False)
                    learner.train_round(indices, slots["q"][round_index, active], case.learning_rate)

                completed = round_index + 1
                if completed % checkpoint_interval == 0 or completed == stop:
                    save_checkpoint(checkpoint, identity, completed, learner, trace, device)
                    elapsed = time.monotonic() - train_started
                    record.update(completed_rounds=completed, elapsed_seconds=time.monotonic() - started)
                    write_json(output_dir / "run.json", record)
                    rate = (completed - start) / elapsed
                    print(f"{case.id} {completed}/{case.rounds} 轮，{rate:.1f} 轮/秒", flush=True)

            if stop < case.rounds:
                record.update(status="paused", completed_rounds=stop)
            else:
                slot_path = output_dir / "slots.npz"
                temporary = slot_path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez(stream, allow_pickle=False, **cast(dict[str, NDArray[np.generic]], slots))
                os.replace(temporary, slot_path)
                model_path = output_dir / "final-model.pt"
                temporary = model_path.with_suffix(".tmp")
                torch.save(learner.state_dict(), temporary)
                os.replace(temporary, model_path)
                record.update(
                    status="completed",
                    completed_rounds=case.rounds,
                    elapsed_seconds=time.monotonic() - started,
                    sha256={path.name: sha256(path) for path in (slot_path, model_path)},
                )
            write_json(output_dir / "run.json", record)
        except (OSError, ValueError, RuntimeError, FloatingPointError) as error:
            record.update(status="failed", error=str(error))
            write_json(output_dir / "run.json", record)
            raise


def configure_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前环境无法使用 CUDA")
    threads = min(4, os.cpu_count() or 1) if device.type == "cpu" else 1
    torch.set_num_threads(threads)
    return device
