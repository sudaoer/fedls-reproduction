"""FedLS 与论文基线的逐轮调度。"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray


_FloatArray = NDArray[np.float64]
_IntArray = NDArray[np.int64]

_TRAINING_UNITS = 1 * 16 * 2  # τ B ξ
_AVERAGE_BUDGET = 0.5
_SLOT_BUDGET = 5.0
MIN_PARTICIPATION = 1.0 / 25.0
MAX_CHANNEL_PRICE = _AVERAGE_BUDGET / MIN_PARTICIPATION
_CONVERGENCE_COEFFICIENT = 1e-6
_SERVICE_SEARCH_LIMIT = 20


@dataclass(frozen=True, slots=True)
class SlotDecision:
    """当前轮的有效概率、服务量、资源和代理误差。"""

    q: _FloatArray
    beta: _FloatArray
    served: _IntArray
    initial_work_served: _FloatArray
    queue: _FloatArray
    phi: _FloatArray
    psi: _FloatArray
    proxy_g: float | None
    next_proxy_g: float | None
    planned_beta: _FloatArray
    planned_service: _FloatArray


class Scheduler:
    """使用轮首积压规划联邦训练与服务，由调用方实际训练和出入队。"""

    def __init__(
        self,
        method: str,
        clients: int,
        initial_loss: float,
        learning_rate: float,
        v: float = 1.0,
        w: float = 1.0,
    ) -> None:
        if method not in {"fedls", "baseline"}:
            raise ValueError(f"未知的调度方法 {method!r}")
        if clients < 1:
            raise ValueError("客户端数量必须为正整数")
        if not isfinite(initial_loss) or initial_loss < 0.0:
            raise ValueError("初始损失必须为有限非负数")
        if not isfinite(learning_rate) or learning_rate <= 0.0:
            raise ValueError("学习率必须为有限正数")
        if not isfinite(v) or v <= 0.0 or not isfinite(w) or w < 0.0:
            raise ValueError("V 必须为有限正数，W 必须为有限非负数")

        initial_proxy = 4.0 * initial_loss / learning_rate
        if not isfinite(initial_proxy):
            raise ValueError("初始收敛误差代理超出浮点范围")

        self._fedls = method == "fedls"
        self._clients = clients
        self._v = v
        self._round_index = 0
        self._proxy_sum: float | None = initial_proxy
        self._proxy_g: float | None = initial_proxy
        self._stale_proxy: _FloatArray = np.full(clients, initial_proxy, dtype=np.float64)
        self._compute_queue = np.full(clients, w, dtype=np.float64)
        self._download_queue = np.full(clients, w, dtype=np.float64)
        self._initial_work = np.full(clients, w if self._fedls else 1.0, dtype=np.float64)
        self._planned_beta = np.zeros(clients, dtype=np.float64)
        self._planned_service = np.zeros(clients, dtype=np.float64)

    def step(
        self,
        round_index: int,
        alpha: _FloatArray,
        gamma: _FloatArray,
        arrivals: _IntArray,
        backlog: _IntArray,
    ) -> SlotDecision:
        """先服务已有请求，调用方在轮末加入本轮到达的请求。"""
        if round_index != self._round_index:
            raise ValueError(f"预期轮次 {self._round_index}，收到 {round_index}")
        if any(values.shape != (self._clients,) for values in (alpha, gamma, arrivals, backlog)):
            raise ValueError("每项输入都必须包含每个客户端的一个值")
        if any(not np.all(np.isfinite(costs) & (costs >= 0.0)) for costs in (alpha, gamma)):
            raise ValueError("资源单价必须为有限非负数")
        if any(
            not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0)
            for counts in (arrivals, backlog)
        ):
            raise ValueError("到达量与积压量必须为非负整数")

        queue = backlog + self._initial_work
        budget = _SLOT_BUDGET if self._fedls else _AVERAGE_BUDGET
        compute_limit = np.divide(
            budget, alpha, out=np.full(self._clients, np.inf, dtype=np.float64), where=alpha > 0.0
        )
        download_limit = np.divide(
            budget, gamma, out=np.ones(self._clients, dtype=np.float64), where=gamma > budget
        )

        if self._fedls:
            planned_beta = self._planned_beta
            planned_service = self._planned_service
            feasible_floor = np.minimum(
                MIN_PARTICIPATION, np.minimum(compute_limit / _TRAINING_UNITS, download_limit)
            )
            # 使用当前价格限制前一轮规划的服务量，为训练保留可行的最低概率。
            service_limit = np.maximum(0.0, compute_limit - _TRAINING_UNITS * feasible_floor)
            service = np.minimum(planned_service, np.minimum(queue, service_limit))
            resource_slope = self._compute_queue * alpha * _TRAINING_UNITS + self._download_queue * gamma
            objective_weight = self._v * _CONVERGENCE_COEFFICIENT / (self._clients * (round_index + 1))
            stationary_q = np.sqrt(np.divide(
                objective_weight,
                resource_slope,
                out=np.full(self._clients, np.inf, dtype=np.float64),
                where=resource_slope > 0.0,
            ))
            q = np.maximum(MIN_PARTICIPATION, stationary_q)
        else:
            planned_beta = download_limit
            q = np.clip((compute_limit - arrivals) / _TRAINING_UNITS, 0.0, download_limit)
            planned_service = np.minimum(queue, np.maximum(0.0, compute_limit - _TRAINING_UNITS * q))
            service = planned_service

        initial_work_served = np.minimum(self._initial_work, service)
        served = np.floor(np.minimum(backlog, service - initial_work_served)).astype(np.int64)
        used_service = served + initial_work_served

        if self._fedls:
            upper_q = np.minimum(download_limit, (compute_limit - used_service) / _TRAINING_UNITS)
            q = np.minimum(q, upper_q)
            if np.any(q <= 0.0):
                raise FloatingPointError("FedLS 可行训练概率超出浮点范围")

        beta = np.clip(planned_beta, q, download_limit)
        phi = alpha * (_TRAINING_UNITS * q + used_service)
        psi = gamma * beta
        proxy_g = self._proxy_g
        proxy_sum = self._proxy_sum
        next_proxy_g = None
        if proxy_sum is not None and np.all(q > 0.0):
            proxy_sum += float(np.sum((_CONVERGENCE_COEFFICIENT / self._clients) / q))
            next_proxy_g = proxy_sum / (round_index + 1)
            if not isfinite(next_proxy_g):
                raise FloatingPointError("收敛误差代理超出浮点范围")
        else:
            proxy_sum = None

        if self._fedls:
            assert proxy_g is not None and next_proxy_g is not None
            # 用本轮实际下载概率计算 K_t，再按式（7）展开下一轮未下载的分支。
            local_proxy = proxy_g * beta + self._stale_proxy * (1.0 - beta)
            stale_proxy = proxy_g * q + local_proxy * (1.0 - q)
            next_service_limit = np.minimum(queue, np.maximum(0.0, compute_limit - _TRAINING_UNITS * q))
            self._planned_beta, self._planned_service = self._next_service_controls(
                queue, alpha, gamma, stale_proxy, next_proxy_g, q, download_limit, next_service_limit
            )
            self._stale_proxy = stale_proxy
            self._compute_queue = np.maximum(0.0, self._compute_queue + phi - _AVERAGE_BUDGET)
            self._download_queue = np.maximum(0.0, self._download_queue + psi - _AVERAGE_BUDGET)

        self._proxy_g = next_proxy_g
        self._proxy_sum = proxy_sum
        self._initial_work = self._initial_work - initial_work_served
        self._round_index += 1
        return SlotDecision(
            q=q,
            beta=beta,
            served=served,
            initial_work_served=initial_work_served,
            queue=queue,
            phi=phi,
            psi=psi,
            proxy_g=proxy_g,
            next_proxy_g=next_proxy_g,
            planned_beta=planned_beta,
            planned_service=planned_service,
        )

    def _next_service_controls(
        self,
        queue: _FloatArray,
        alpha: _FloatArray,
        gamma: _FloatArray,
        stale_proxy: _FloatArray,
        next_proxy_g: float,
        download_floor: _FloatArray,
        download_limit: _FloatArray,
        next_service_limit: _FloatArray,
    ) -> tuple[_FloatArray, _FloatArray]:
        refresh_change = self._v * (next_proxy_g - stale_proxy)
        download_cost = self._download_queue * gamma
        service_slope = self._v * stale_proxy - queue + self._compute_queue * alpha
        service = next_service_limit
        beta = download_floor

        for _ in range(_SERVICE_SEARCH_LIMIT):
            next_beta = np.where(service * refresh_change + download_cost > 0.0, download_floor, download_limit)
            next_service = np.where(service_slope + next_beta * refresh_change > 0.0, 0.0, next_service_limit)
            if np.array_equal(next_beta, beta) and np.array_equal(next_service, service):
                return next_beta, next_service
            beta, service = next_beta, next_service
        return beta, service
