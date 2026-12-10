from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

from .cases import BATCH_SIZE, CLIENTS, DATASETS, Case
from .schedule import MAX_CHANNEL_PRICE, Scheduler

type Integers = NDArray[np.int64]
type Floats = NDArray[np.float64]
type Booleans = NDArray[np.bool_]

TRAINING_COST = 2 * BATCH_SIZE


class _Stream(IntEnum):
    COMPUTATION = 1
    CHANNEL = 2
    ARRIVALS = 3
    DECISIONS = 4
    REQUESTS = 6
    TRAINING = 7


class Slots(TypedDict):
    served: Integers
    correct: Integers
    arrivals: Integers
    queue: Floats
    backlog: Integers
    q: Floats
    beta: Floats
    phi: Floats
    psi: Floats
    compute_actual: Floats
    participation: Booleans
    download: Booleans
    comm_actual: Floats
    initial_work_served: Floats
    alpha: Floats
    gamma: Floats
    aom: Integers
    proxy_g: Floats


@dataclass(frozen=True, slots=True)
class VersionRequests:
    image_indices: Integers
    rounds: Integers
    clients: Integers
    counts: Integers


@dataclass(slots=True)
class Trace:
    slots: Slots
    _request_indices: NDArray[np.int32]
    _version_offsets: Integers
    _service_rounds: Integers
    _service_clients: Integers
    _request_starts: Integers
    _request_counts: Integers

    def requests_for_version(self, round_index: int) -> VersionRequests:
        if not 0 <= round_index < len(self._version_offsets) - 1:
            raise IndexError(f"模型轮次超出范围：{round_index}")
        start, end = self._version_offsets[round_index : round_index + 2]
        groups = slice(int(start), int(end))
        counts = self._request_counts[groups]
        offsets = np.arange(int(counts.sum()), dtype=np.int64)
        offsets -= np.repeat(np.cumsum(counts) - counts, counts)
        offsets += np.repeat(self._request_starts[groups], counts)
        return VersionRequests(
            self._request_indices[offsets].astype(np.int64),
            self._service_rounds[groups],
            self._service_clients[groups],
            counts,
        )


def _random(case: Case, stream: _Stream, client: int = 0) -> np.random.Generator:
    dataset_index = DATASETS.index(case.dataset)
    rate = 0 if stream == _Stream.TRAINING else case.rate
    return np.random.default_rng(np.random.SeedSequence([case.seed, dataset_index, rate, int(stream), client]))


def training_indices(case: Case, client_indices: Sequence[Integers]) -> NDArray[np.int32]:
    indices = np.empty((case.rounds, len(client_indices), BATCH_SIZE), dtype=np.int32)
    for client, shard in enumerate(client_indices):
        local = _random(case, _Stream.TRAINING, client).integers(
            0, len(shard), size=(case.rounds, BATCH_SIZE), dtype=np.int32,
        )
        indices[:, client, :] = shard[local]
    return indices


def build_trace(case: Case, initial_loss: float, test_size: int, clients: int = CLIENTS) -> Trace:
    if case.rounds < 1 or clients < 1 or test_size < 1:
        raise ValueError("轮数、客户端数和测试集样本数均须为正数")

    slots = _empty_slots(case, clients)
    shape = (case.rounds, clients)
    draws = _random(case, _Stream.DECISIONS).random(shape)
    scheduler = Scheduler(case.method, clients, initial_loss, case.learning_rate, case.v, case.w)
    backlog = np.zeros(clients, dtype=np.int64)
    caches = np.zeros(clients, dtype=np.int64)

    for t in range(case.rounds):
        alpha = slots["alpha"][t]
        gamma = slots["gamma"][t]
        arrivals = slots["arrivals"][t]
        decision = scheduler.step(t, alpha, gamma, arrivals, backlog)
        participation = draws[t] < decision.q
        download = draws[t] < decision.beta
        served = decision.served
        if np.any((served < 0) | (served > backlog)):
            raise RuntimeError(f"第 {t} 轮的服务量超出真实队列")

        caches[download] = t
        slots["served"][t] = served
        slots["queue"][t] = decision.queue
        slots["backlog"][t] = backlog
        slots["q"][t] = decision.q
        slots["beta"][t] = decision.beta
        slots["phi"][t] = decision.phi
        slots["psi"][t] = decision.psi
        slots["initial_work_served"][t] = decision.initial_work_served
        slots["compute_actual"][t] = alpha * (TRAINING_COST * participation + served + decision.initial_work_served)
        slots["participation"][t] = participation
        slots["download"][t] = download
        slots["comm_actual"][t] = gamma * download
        slots["aom"][t] = t - caches
        slots["proxy_g"][t] = np.nan if decision.proxy_g is None else decision.proxy_g

        backlog += arrivals - served

    return _group_requests(case, test_size, slots)


def _empty_slots(case: Case, clients: int) -> Slots:
    shape = (case.rounds, clients)
    alpha = _random(case, _Stream.COMPUTATION).uniform(0.0, 0.06, size=shape)
    snr = _random(case, _Stream.CHANNEL).chisquare(2, size=shape)
    alpha[alpha == 0] = np.finfo(np.float64).eps * 0.06
    log_capacity = np.maximum(np.log1p(snr), np.log(2.0) / MAX_CHANNEL_PRICE)
    gamma = np.log(2.0) / log_capacity
    return Slots(
        served=np.empty(shape, dtype=np.int64),
        correct=np.zeros(shape, dtype=np.int64),
        arrivals=_random(case, _Stream.ARRIVALS).poisson(case.rate, size=shape).astype(np.int64, copy=False),
        queue=np.empty(shape, dtype=np.float64),
        backlog=np.empty(shape, dtype=np.int64),
        q=np.empty(shape, dtype=np.float64),
        beta=np.empty(shape, dtype=np.float64),
        phi=np.empty(shape, dtype=np.float64),
        psi=np.empty(shape, dtype=np.float64),
        compute_actual=np.empty(shape, dtype=np.float64),
        participation=np.empty(shape, dtype=np.bool_),
        download=np.empty(shape, dtype=np.bool_),
        comm_actual=np.empty(shape, dtype=np.float64),
        initial_work_served=np.empty(shape, dtype=np.float64),
        alpha=alpha,
        gamma=gamma,
        aom=np.empty(shape, dtype=np.int64),
        proxy_g=np.empty(case.rounds, dtype=np.float64),
    )


def _group_requests(case: Case, test_size: int, slots: Slots) -> Trace:
    owner_offsets = np.concatenate((np.zeros(1, dtype=np.int64), np.cumsum(slots["arrivals"].sum(axis=0))))
    image_indices = np.empty(int(owner_offsets[-1]), dtype=np.int32)
    for client, (start, end) in enumerate(zip(owner_offsets[:-1], owner_offsets[1:], strict=True)):
        image_indices[start:end] = _random(case, _Stream.REQUESTS, client).integers(
            0, test_size, size=int(end - start), dtype=np.int32,
        )

    served = slots["served"]
    rounds, clients = np.nonzero(served)
    requests_through_slot = np.cumsum(served, axis=0)
    counts = served[rounds, clients]
    starts = owner_offsets[clients] + requests_through_slot[rounds, clients] - counts
    versions = rounds - slots["aom"][rounds, clients]

    # 零参与训练轮沿用完全相同的权重，两个版本可共享一次前向。
    changed = np.concatenate((np.ones(1, dtype=np.bool_), slots["participation"][:-1].any(axis=1)))
    effective_versions = np.maximum.accumulate(np.where(changed, np.arange(case.rounds, dtype=np.int64), 0))
    versions = effective_versions[versions]
    order = np.argsort(versions, kind="stable")
    version_offsets = np.searchsorted(versions[order], np.arange(case.rounds + 1))
    return Trace(
        slots,
        image_indices,
        version_offsets.astype(np.int64, copy=False),
        rounds[order].astype(np.int64, copy=False),
        clients[order].astype(np.int64, copy=False),
        starts[order],
        counts[order],
    )
