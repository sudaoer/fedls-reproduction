from math import isclose

import numpy as np
import pytest

from fedls.schedule import Scheduler


def test_baseline_uses_current_arrivals_and_average_budgets() -> None:
    scheduler = Scheduler("baseline", clients=1, initial_loss=1.0, learning_rate=0.1, w=0.125)
    first = scheduler.step(0, np.array([0.03125]), np.array([1.0]), np.array([8]), np.array([9]))

    assert first.q.tolist() == [0.25]
    assert first.beta.tolist() == [0.5]
    assert first.queue.tolist() == [10.0]
    assert first.initial_work_served.tolist() == [1.0]
    assert first.served.tolist() == [7]
    assert first.phi.tolist() == [0.5]
    assert first.psi.tolist() == [0.5]
    assert first.proxy_g == 40.0
    assert first.next_proxy_g is not None
    assert isclose(first.next_proxy_g, 40.0 + 4e-6)

    second = scheduler.step(1, np.array([0.125]), np.array([1.0]), np.array([5]), np.array([10]))
    assert second.q.tolist() == [0.0]
    assert second.queue.tolist() == [10.0]
    assert second.initial_work_served.tolist() == [0.0]
    assert second.served.tolist() == [4]
    assert second.phi.tolist() == [0.5]
    assert second.next_proxy_g is None


def test_fedls_slot_lag_and_current_limits() -> None:
    scheduler = Scheduler("fedls", clients=1, initial_loss=0.0, learning_rate=0.1)
    first = scheduler.step(0, np.array([0.03125]), np.array([1.0]), np.array([7]), np.array([0]))
    assert first.planned_service.tolist() == [0.0]
    assert first.initial_work_served.tolist() == [0.0]
    assert first.served.tolist() == [0]
    assert first.q.tolist() == [0.04]
    assert first.beta.tolist() == [0.04]
    assert first.next_proxy_g is not None
    assert isclose(first.next_proxy_g, 0.000025)

    second = scheduler.step(1, np.array([0.03125]), np.array([1.0]), np.array([3]), np.array([7]))
    assert second.planned_service.tolist() == [1.0]
    assert second.planned_beta.tolist() == [0.04]
    assert second.initial_work_served.tolist() == [1.0]
    assert second.queue.tolist() == [8.0]
    assert second.served.tolist() == [0]

    third = scheduler.step(2, np.array([1.0]), np.array([1000.0]), np.array([0]), np.array([10]))
    assert third.queue.tolist() == [10.0]
    assert third.planned_service.tolist() == [8.0]
    assert third.served.tolist() == [4]
    assert third.q.tolist() == [0.005]
    assert third.beta.tolist() == [0.005]
    assert third.psi.tolist() == [5.0]
    assert isclose(third.phi.item(), 4.16)
    assert third.next_proxy_g is not None
    assert isclose(third.next_proxy_g, (0.000025 + 0.000025 + 0.0002) / 3)


def test_fedls_q_stationary_point_and_initial_proxy() -> None:
    scheduler = Scheduler("fedls", clients=2, initial_loss=1.0, learning_rate=0.1, v=250_000.0)
    decision = scheduler.step(
        0, np.full(2, 0.03125), np.ones(2), np.zeros(2, dtype=np.int64), np.zeros(2, dtype=np.int64)
    )

    np.testing.assert_allclose(decision.q, [0.25, 0.25])
    assert decision.proxy_g == 40.0
    assert decision.next_proxy_g is not None
    assert isclose(decision.next_proxy_g, 40.0 + 4e-6)


def test_fedls_download_tie_chooses_upper_limit_and_refits_to_current_cost() -> None:
    scheduler = Scheduler("fedls", clients=1, initial_loss=0.0, learning_rate=0.1, w=0.0)
    first = scheduler.step(0, np.array([0.3125]), np.array([2.0]), np.array([0]), np.array([0]))
    second = scheduler.step(1, np.array([0.03125]), np.array([20.0]), np.array([0]), np.array([0]))

    assert first.q.tolist() == [0.5]
    assert second.planned_beta.tolist() == [1.0]
    assert second.beta.tolist() == [0.25]
    assert second.psi.tolist() == [5.0]


def test_fedls_download_projection_raises_plan_to_current_training_probability() -> None:
    scheduler = Scheduler("fedls", clients=1, initial_loss=0.0, learning_rate=0.1)
    scheduler.step(0, np.array([0.03125]), np.array([1000.0]), np.array([1]), np.array([0]))
    second = scheduler.step(1, np.array([0.03125]), np.array([1.0]), np.array([0]), np.array([1]))

    assert second.planned_beta.tolist() == [0.005]
    assert second.q.tolist() == [0.04]
    assert second.beta.tolist() == [0.04]


@pytest.mark.parametrize("method", ("fedls", "baseline"))
def test_shared_download_draws_cover_training_and_match_expected_cost(method: str) -> None:
    scheduler = Scheduler(method, clients=2, initial_loss=1.0, learning_rate=0.1)
    gamma = np.array([1.0, 1000.0])
    decision = scheduler.step(0, np.full(2, 0.03125), gamma, np.array([8, 8]), np.array([9, 9]))
    uniform = (np.arange(2000, dtype=np.float64)[:, None] + 0.5) / 2000
    participation = uniform < decision.q
    download = uniform < decision.beta

    assert np.all(decision.q <= decision.beta)
    assert np.all(~participation | download)
    np.testing.assert_allclose(np.mean(download * gamma, axis=0), decision.psi)


def test_fedls_service_tie_chooses_upper_limit() -> None:
    scheduler = Scheduler("fedls", clients=1, initial_loss=1.0 - 1e-6, learning_rate=4.0, w=0.0)
    scheduler.step(0, np.array([0.03125]), np.array([1.0]), np.array([0]), np.array([1]))
    second = scheduler.step(1, np.array([0.03125]), np.array([1.0]), np.array([0]), np.array([1]))

    assert second.planned_service.tolist() == [1.0]
    assert second.served.tolist() == [1]


def test_initial_work_can_be_fractional_without_creating_requests() -> None:
    scheduler = Scheduler("baseline", clients=1, initial_loss=1.0, learning_rate=0.1)
    first = scheduler.step(0, np.array([1.0]), np.array([1.0]), np.array([2]), np.array([2]))
    second = scheduler.step(1, np.array([0.2]), np.array([1.0]), np.array([2]), np.array([4]))

    assert first.initial_work_served.tolist() == [0.5]
    assert first.served.tolist() == [0]
    assert second.queue.tolist() == [4.5]
    assert second.initial_work_served.tolist() == [0.5]
    assert second.served.tolist() == [1]
    assert isclose(second.phi.item(), 0.4)


def test_scheduler_rejects_invalid_inputs_without_advancing() -> None:
    scheduler = Scheduler("fedls", clients=1, initial_loss=1.0, learning_rate=0.1)
    alpha = np.array([0.03125])
    gamma = np.array([1.0])
    requests = np.array([0])

    with pytest.raises(ValueError, match="预期轮次"):
        scheduler.step(1, alpha, gamma, requests, requests)
    with pytest.raises(ValueError, match="有限非负数"):
        scheduler.step(0, alpha, np.array([np.nan]), requests, requests)
    with pytest.raises(ValueError, match="非负整数"):
        scheduler.step(0, alpha, gamma, np.array([-1]), requests)

    assert scheduler.step(0, alpha, gamma, requests, requests).q.tolist() == [0.04]
