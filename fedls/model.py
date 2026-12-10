from __future__ import annotations

from collections.abc import Mapping
import math
import os
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor, nn
from torch.nn import functional as F

if TYPE_CHECKING:
    from .data import DatasetData


TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 2048


class CNN(nn.Module):
    def __init__(self, channels: int, height: int, width: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * (height // 4) * (width // 4), 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc3 = nn.Linear(64, 10)

        for layer in (self.conv1, self.conv2, self.fc1, self.fc2):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = F.max_pool2d(F.relu(self.conv1(inputs)), kernel_size=2)
        hidden = F.max_pool2d(F.relu(self.conv2(hidden)), kernel_size=2)
        hidden = F.relu(self.fc1(torch.flatten(hidden, start_dim=1)))
        return self.fc3(F.relu(self.fc2(hidden)))


class Learner:
    def __init__(self, data: DatasetData, seed: int, device: torch.device) -> None:
        self.device = device
        self.clients = len(data.client_indices)
        self._client_indices = data.client_indices

        if device.type == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.fp32_precision = "tf32"
            torch.backends.cuda.matmul.fp32_precision = "tf32"

        # CPU 上独立初始化，使两种调度策略共享相同的初始权重。
        channels, height, width = data.train_images.shape[1:]
        rng_state = torch.get_rng_state()
        try:
            torch.set_rng_state(torch.Generator(device="cpu").manual_seed(seed).get_state())
            self.model = CNN(channels, height, width)
        finally:
            torch.set_rng_state(rng_state)
        memory_format = torch.channels_last if device.type == "cuda" else torch.contiguous_format
        self.model.to(memory_format=memory_format).to(device)
        self._optimizer = torch.optim.SGD(
            self.model.parameters(), lr=1.0, fused=device.type == "cuda",
        )
        self._finite_objectives = torch.ones((), device=device, dtype=torch.bool)

        self._train_images = self._prepare_images(data.train_images, data.mean, data.std)
        self._test_images = self._prepare_images(data.test_images, data.mean, data.std)
        self._train_labels = torch.tensor(data.train_labels, device=device, dtype=torch.long)
        self._test_labels = torch.tensor(data.test_labels, device=device, dtype=torch.long)

    @property
    def precision(self) -> str:
        return "fp32-channels-last-tf32-deterministic" if self.device.type == "cuda" else "fp32"

    def _prepare_images(
        self,
        images: NDArray[np.uint8],
        mean: tuple[float, ...],
        std: tuple[float, ...],
    ) -> Tensor:
        if self.device.type == "cuda":
            # 在 NHWC 上沿首维取样后再转换成逻辑 NCHW，保留 channels-last 步长。
            values = torch.tensor(
                np.ascontiguousarray(images.transpose(0, 2, 3, 1)),
                device=self.device,
                dtype=torch.float32,
            )
            offset = torch.tensor(mean, device=self.device, dtype=torch.float32)
            scale = torch.tensor(std, device=self.device, dtype=torch.float32)
        else:
            values = torch.tensor(images, device=self.device, dtype=torch.float32)
            offset = torch.tensor(mean, device=self.device, dtype=torch.float32).view(-1, 1, 1)
            scale = torch.tensor(std, device=self.device, dtype=torch.float32).view(-1, 1, 1)
        return values.div_(255.0).sub_(offset).div_(scale)

    def _images_at(self, images: Tensor, indices: Tensor) -> Tensor:
        batch = images.index_select(0, indices)
        return batch.permute(0, 3, 1, 2) if self.device.type == "cuda" else batch

    @torch.no_grad()
    def initial_loss(self) -> float:
        self.model.eval()
        weights = np.empty(len(self._train_labels), dtype=np.float64)
        for members in self._client_indices:
            weights[members] = 1.0 / (self.clients * members.size)
        sample_weights = torch.as_tensor(weights).to(self.device)
        total = torch.zeros((), device=self.device, dtype=torch.float64)
        for begin in range(0, len(self._train_labels), EVAL_BATCH_SIZE):
            end = min(len(self._train_labels), begin + EVAL_BATCH_SIZE)
            images = self._train_images[begin:end]
            if self.device.type == "cuda":
                images = images.permute(0, 3, 1, 2)
            losses = F.cross_entropy(self.model(images), self._train_labels[begin:end], reduction="none")
            total += torch.dot(losses.double(), sample_weights[begin:end])
        initial_loss = float(total.item())
        if not math.isfinite(initial_loss):
            raise FloatingPointError("初始化模型的训练损失不是有限值")
        return initial_loss

    def train_round(
        self,
        indices: NDArray[np.int64],
        q: NDArray[np.float64],
        learning_rate: float,
    ) -> None:
        if indices.shape != (q.size, TRAIN_BATCH_SIZE) or q.ndim != 1:
            raise ValueError("本轮训练索引须按参与客户端给出，每个客户端恰有 16 个样本")
        if q.size == 0:
            return
        if not np.all(np.isfinite(q) & (q > 0.0) & (q <= 1.0)):
            raise ValueError("参与客户端的概率须在 (0, 1] 范围内")

        self.model.train()
        latest_indices = torch.as_tensor(indices.ravel()).to(self.device, non_blocking=True)
        probabilities = torch.as_tensor(q, dtype=torch.float32).to(self.device, non_blocking=True)
        images = self._images_at(self._train_images, latest_indices)
        labels = self._train_labels.index_select(0, latest_indices)
        self._optimizer.zero_grad(set_to_none=True)
        losses = F.cross_entropy(self.model(images), labels, reduction="none")
        local_means = losses.view(-1, TRAIN_BATCH_SIZE).mean(dim=1)
        objective = (local_means / probabilities).sum() / self.clients
        self._finite_objectives.logical_and_(torch.isfinite(objective.detach()))
        objective.backward()  # pyright: ignore[reportUnknownMemberType]
        self._optimizer.param_groups[0]["lr"] = learning_rate
        self._optimizer.step()  # pyright: ignore[reportUnknownMemberType]

    @torch.inference_mode()
    def predict_correct(self, indices: NDArray[np.int64]) -> NDArray[np.bool_]:
        if indices.ndim != 1:
            raise ValueError("推理请求索引须为一维数组")
        if indices.size == 0:
            return np.empty(0, dtype=np.bool_)

        self.model.eval()
        sample_ids, inverse = np.unique(indices, return_inverse=True)
        device_ids = torch.as_tensor(sample_ids).to(self.device, non_blocking=True)
        correct = torch.empty(len(device_ids), device=self.device, dtype=torch.bool)
        for begin in range(0, len(device_ids), EVAL_BATCH_SIZE):
            end = min(len(device_ids), begin + EVAL_BATCH_SIZE)
            batch_ids = device_ids[begin:end]
            images = self._images_at(self._test_images, batch_ids)
            labels = self._test_labels.index_select(0, batch_ids)
            correct[begin:end] = self.model(images).argmax(dim=1) == labels

        answers: NDArray[np.bool_] = correct.cpu().numpy()
        return answers[inverse]

    def state_dict(self) -> dict[str, Tensor]:
        if not bool(self._finite_objectives):
            raise FloatingPointError("联邦训练损失不是有限值")
        weights = {
            name: parameter.detach().to(device="cpu", copy=True)
            for name, parameter in self.model.named_parameters()
        }
        if any(not bool(torch.isfinite(weight).all()) for weight in weights.values()):
            raise FloatingPointError("联邦模型参数不是有限值")
        return weights

    def load_state_dict(self, state: Mapping[str, Tensor]) -> None:
        if any(not bool(torch.isfinite(weight).all()) for weight in state.values()):
            raise FloatingPointError("检查点中的联邦模型参数不是有限值")
        self.model.load_state_dict(state, strict=True)
        self._finite_objectives.fill_(True)
