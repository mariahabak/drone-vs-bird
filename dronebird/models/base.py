"""The common interface every drone-vs-bird classifier implements.

Author: Mariah Habak.

The experiment, the evaluation and the demo only ever talk to a
``TargetClassifier``. They never ask which concrete class they hold, so the
majority baseline, the small CNN and the ResNet are interchangeable.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class TargetClassifier(ABC):
    """Abstract base class: image crops in, bird / drone probabilities out."""

    def __init__(self, name: str, num_classes: int = 2) -> None:
        self._name = name
        self._num_classes = num_classes

    @property
    def name(self) -> str:
        return self._name

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @abstractmethod
    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        """Learn from ``train_set``; use ``val_set`` to pick the best checkpoint.

        Returns the training history: one dict per epoch (may be empty).
        """

    @abstractmethod
    def predict_batch(self, images: torch.Tensor) -> np.ndarray:
        """Probabilities (N x num_classes) for a batch of normalised images."""

    @abstractmethod
    def state(self) -> dict:
        """Everything needed to rebuild the trained classifier."""

    @abstractmethod
    def load_state(self, state: dict) -> None:
        """Restore a classifier saved with :meth:`state`."""

    def heatmap(self, images: torch.Tensor) -> np.ndarray:
        """Where the classifier looks (N x H x W, values in [0, 1]).

        Classifiers without spatial features return zeros ("looks nowhere").
        """
        return np.zeros((images.shape[0], images.shape[-2], images.shape[-1]), dtype=np.float32)

    def predict_proba(self, data: Dataset, batch_size: int = 128, num_workers: int = 0) -> np.ndarray:
        loader = DataLoader(data, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        outputs = [self.predict_batch(images) for images, _ in loader]
        if not outputs:
            return np.zeros((0, self._num_classes), dtype=np.float32)
        return np.concatenate(outputs, axis=0)

    def predict(self, data: Dataset, **kwargs) -> np.ndarray:
        return self.predict_proba(data, **kwargs).argmax(axis=1)

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        """Save the trained classifier; ``meta`` holds e.g. input size and class names."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": type(self).__name__, "name": self._name, "state": self.state(),
                    "meta": dict(meta or {})}, path)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self._name!r})"
