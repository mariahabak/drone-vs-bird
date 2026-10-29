"""Baseline 1: always answer the most common class of the training set.

Author: Mariah Habak.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from dronebird.models.base import TargetClassifier


class MajorityClassBaseline(TargetClassifier):
    """Predicts the training class frequencies for every input."""

    def __init__(self, name: str = "majority", num_classes: int = 2) -> None:
        super().__init__(name, num_classes)
        self._priors = np.full(num_classes, 1.0 / num_classes, dtype=np.float32)

    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        labels = np.asarray(train_set.labels()) if hasattr(train_set, "labels") else \
            np.asarray([label for _, label in train_set])
        counts = np.bincount(labels, minlength=self.num_classes).astype(np.float32)
        self._priors = counts / max(counts.sum(), 1.0)
        return []

    def predict_batch(self, images: torch.Tensor) -> np.ndarray:
        # Hard answer: all probability on the majority class.
        probabilities = np.zeros((images.shape[0], self.num_classes), dtype=np.float32)
        probabilities[:, int(self._priors.argmax())] = 1.0
        return probabilities

    def priors(self) -> np.ndarray:
        return self._priors.copy()

    def state(self) -> dict:
        return {"priors": self._priors.tolist(), "num_classes": self.num_classes}

    def load_state(self, state: dict) -> None:
        self._priors = np.asarray(state["priors"], dtype=np.float32)
