from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_array_equal
from numpy.typing import NDArray
from pytest import MonkeyPatch

from fedls import trace
from fedls.cases import Case, cases
from fedls.schedule import MAX_CHANNEL_PRICE, MIN_PARTICIPATION
from fedls.trace import build_trace, training_indices


def test_formal_matrix() -> None:
    records = [case.as_record() for case in cases()]
    assert len(records) == len({case["id"] for case in records}) == 30
    assert sum(case["dataset"] == "cifar10" for case in records) == 14
    assert "cifar10-l12-fedls-v1-w0.1" in {case["id"] for case in records}
    assert {case["seed"] for case in records} == {3407}
    assert {case["rounds"] for case in records} == {10_000}


def test_fifo_service_version_and_aliasing(monkeypatch: MonkeyPatch) -> None:
    class Scheduler:
        def __init__(self, *_args: object) -> None:
            pass

        def step(
            self,
            t: int,
            alpha: NDArray[np.float64],
            gamma: NDArray[np.float64],
            arrivals: NDArray[np.int64],
            backlog: NDArray[np.int64],
        ) -> SimpleNamespace:
            del t, arrivals
            q = np.full(3, 0.2)
            beta = np.full(3, 0.5)
            return SimpleNamespace(
                q=q,
                beta=beta,
                served=backlog.copy(),
                queue=backlog.astype(np.float64),
                phi=alpha * (32 * q + backlog),
                psi=gamma * beta,
                initial_work_served=np.zeros(3),
                proxy_g=1.0,
            )

    monkeypatch.setattr(trace, "Scheduler", Scheduler)
    case = Case("cifar10", "fedls", 10, rounds=5)
    result = build_trace(case, initial_loss=2.3, test_size=101, clients=3)
    slots = result.slots
    assert_array_equal(slots["participation"], [
        [False, False, False], [False, False, True], [False, False, False], [False, False, True], [True, False, False],
    ])
    assert_array_equal(slots["download"], [
        [True, True, False], [False, True, True], [True, False, True], [False, False, True], [True, False, False],
    ])
    assert slots["download"][slots["participation"]].all()
    assert_array_equal(slots["psi"], slots["gamma"] * 0.5)
    assert_array_equal(slots["comm_actual"], slots["gamma"] * slots["download"])
    assert_array_equal(slots["served"][0], [0, 0, 0])
    assert_array_equal(slots["served"][1:], slots["arrivals"][:-1])
    assert_array_equal(slots["aom"], [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 2, 0], [0, 3, 1]])

    requests_by_client: list[list[int]] = [[], [], []]
    requests_by_version: list[list[tuple[int, int]]] = []
    for version in range(case.rounds):
        requests = result.requests_for_version(version)
        groups = [(int(t), int(n)) for t, n in zip(requests.rounds, requests.clients, strict=True)]
        requests_by_version.append(groups)
        cursor = 0
        for (round_index, client), count in zip(groups, requests.counts, strict=True):
            assert count == slots["served"][round_index, client]
            end = cursor + int(count)
            requests_by_client[client].extend(int(index) for index in requests.image_indices[cursor:end])
            cursor = end
        assert cursor == len(requests.image_indices)

    assert requests_by_version == [
        [(1, 0), (1, 1), (1, 2), (2, 1), (3, 1), (4, 1)],
        [],
        [(2, 0), (2, 2), (3, 0), (3, 2), (4, 2)],
        [],
        [(4, 0)],
    ]
    for client, requests in enumerate(requests_by_client):
        expected = trace._random(case, trace._Stream.REQUESTS, client).integers(  # pyright: ignore[reportPrivateUsage]
            0, 101, size=len(requests), dtype=np.int32,
        )
        assert_array_equal(requests, expected)


def test_pairing_and_training_batch_sampling() -> None:
    fedls = Case("svhn", "fedls", 12, rounds=15)
    baseline = replace(fedls, method="baseline")
    first = build_trace(fedls, initial_loss=2.3, test_size=101, clients=2)
    second = build_trace(baseline, initial_loss=2.3, test_size=101, clients=2)
    assert_array_equal(first.slots["alpha"], second.slots["alpha"])
    assert_array_equal(first.slots["gamma"], second.slots["gamma"])
    assert_array_equal(first.slots["arrivals"], second.slots["arrivals"])
    for result in (first, second):
        slots = result.slots
        assert np.all(slots["q"] <= slots["beta"])
        assert slots["download"][slots["participation"]].all()
        assert_array_equal(slots["aom"][1:], np.where(slots["download"][1:], 0, slots["aom"][:-1] + 1))

    shards = [np.array([2, 5, 7], dtype=np.int64), np.array([1, 6], dtype=np.int64)]
    samples = training_indices(fedls, shards)
    assert samples.shape == (15, 2, 16)
    assert_array_equal(samples, training_indices(baseline, shards))
    for client, shard in enumerate(shards):
        assert np.isin(samples[:, client, :], shard).all()


def test_channel_cost_can_fund_minimum_participation() -> None:
    case = Case("cifar10", "fedls", 15, rounds=512)
    slots = build_trace(case, initial_loss=2.9, test_size=101, clients=5).slots

    assert np.float64(slots["gamma"].max()) == MAX_CHANNEL_PRICE
    assert np.all(slots["gamma"] * MIN_PARTICIPATION <= 0.5)
    assert np.all(slots["q"] >= MIN_PARTICIPATION)
