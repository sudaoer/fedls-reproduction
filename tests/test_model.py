from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pytest
import torch
from torch import Tensor
from torch.nn import functional as F

from fedls.data import DatasetData
from fedls.model import CNN, Learner


def _data() -> DatasetData:
    rng = np.random.default_rng(42)
    return DatasetData(
        train_images=rng.integers(0, 256, size=(60, 1, 28, 28), dtype=np.uint8),
        train_labels=rng.integers(0, 10, size=60, dtype=np.int64),
        test_images=rng.integers(0, 256, size=(9, 1, 28, 28), dtype=np.uint8),
        test_labels=rng.integers(0, 10, size=9, dtype=np.int64),
        client_indices=(
            np.arange(16, dtype=np.int64),
            np.arange(16, 36, dtype=np.int64),
            np.arange(36, 60, dtype=np.int64),
        ),
        mean=(0.324,),
        std=(0.216,),
        fingerprint="test",
    )


def _cnn(weights: Mapping[str, Tensor]) -> CNN:
    model = CNN(1, 28, 28)
    model.load_state_dict(weights)
    return model


def test_weighted_batched_sgd_matches_independent_clients() -> None:
    data = _data()
    learner = Learner(data, seed=3407, device=torch.device("cpu"))
    initial = learner.state_dict()
    indices = np.stack((data.client_indices[0], data.client_indices[2][:16]))
    probabilities = np.array([0.21, 0.7], dtype=np.float64)
    learning_rate = 0.1
    updated = {name: weight.clone() for name, weight in initial.items()}

    for members, probability in zip(indices, probabilities, strict=True):
        local = _cnn(initial)
        optim = torch.optim.SGD(local.parameters(), lr=learning_rate / float(probability))
        images = (torch.as_tensor(data.train_images[members]).float() / 255 - data.mean[0]) / data.std[0]
        targets = torch.as_tensor(data.train_labels[members])
        F.cross_entropy(local(images), targets).backward()  # pyright: ignore[reportUnknownMemberType]
        optim.step()  # pyright: ignore[reportUnknownMemberType]
        for name, weight in local.named_parameters():
            updated[name] += (weight.detach() - initial[name]) / len(data.client_indices)

    learner.train_round(indices, probabilities, learning_rate)
    trained = learner.state_dict()
    for name, expected in updated.items():
        torch.testing.assert_close(trained[name], expected, rtol=1e-5, atol=1e-6)


def test_initial_loss_averages_client_losses() -> None:
    data = _data()
    learner = Learner(data, seed=3407, device=torch.device("cpu"))
    model = _cnn(learner.state_dict()).eval()
    images = (torch.as_tensor(data.train_images).float() / 255 - data.mean[0]) / data.std[0]
    labels = torch.as_tensor(data.train_labels)
    with torch.no_grad():
        per_sample = F.cross_entropy(model(images), labels, reduction="none")
        expected = sum(float(per_sample[members].mean().item()) for members in data.client_indices)
        expected /= len(data.client_indices)
    assert learner.initial_loss() == pytest.approx(expected, rel=1e-6)


def test_prediction_order_duplicates_and_checkpoint() -> None:
    data = _data()
    learner = Learner(data, seed=3407, device=torch.device("cpu"))
    state = learner.state_dict()
    model = _cnn(state).eval()
    learner.train_round(np.empty((0, 16), dtype=np.int64), np.empty(0, dtype=np.float64), 0.1)
    for name, param in learner.state_dict().items():
        assert torch.equal(state[name], param)

    restored = Learner(data, seed=3408, device=torch.device("cpu"))
    restored.load_state_dict(state)
    queries = np.array([7, 0, 7, 4, 1, 0], dtype=np.int64)
    images = (torch.as_tensor(data.test_images[queries]).float() / 255 - data.mean[0]) / data.std[0]
    with torch.no_grad():
        expected = model(images).argmax(1) == torch.as_tensor(data.test_labels[queries])
    np.testing.assert_array_equal(restored.predict_correct(queries), expected.numpy())
