"""Baseline 1: always answer the most common class of the training set.

Author: Mariah Habak.
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from dronebird.models.base import TargetClassifier


class MajorityClassBaseline(TargetClassifier):
    """Predicts the most frequent training class for every input."""

    def __init__(self, name: str = "majority", num_classes: int = 2) -> None:
        super().__init__(name, num_classes)
        self._priors = torch.full((num_classes,), 1.0 / num_classes)

    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        labels = torch.tensor(train_set.labels() if hasattr(train_set, "labels")
                              else [label for _, label in train_set])
        counts = torch.bincount(labels, minlength=self.num_classes).float()
        self._priors = counts / counts.sum().clamp(min=1.0)
        return []

    def predict_batch(self, images: torch.Tensor) -> torch.Tensor:
        # Hard answer: all probability on the majority class.
        probabilities = torch.zeros(images.shape[0], self.num_classes)
        probabilities[:, int(self._priors.argmax())] = 1.0
        return probabilities

    def priors(self) -> torch.Tensor:
        return self._priors.clone()

    def state(self) -> dict:
        return {"priors": self._priors.tolist(), "num_classes": self.num_classes}

    def load_state(self, state: dict) -> None:
        self._priors = torch.tensor(state["priors"], dtype=torch.float32)
