"""The new test: accuracy as a function of the target's size in pixels.

Author: Mariah Habak. The same test crops are shown at full size, then shrunk
to 48, 32, 24 and 16 px (``ShrinkTo``) before being fed to the classifier.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dronebird import CLASS_NAMES
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.transforms import build_eval_transform
from dronebird.evaluation.metrics import classification_report
from dronebird.models.base import TargetClassifier


class SizeCurveEvaluator:
    """Evaluates a classifier on size-controlled copies of one test set."""

    def __init__(self, test_set: FlyingObjectCrops, input_size: int, sizes=(0, 48, 32, 24, 16),
                 batch_size: int = 128, num_workers: int = 0) -> None:
        self._test_set = test_set
        self._input_size = input_size
        self._sizes = tuple(sizes)
        self._batch_size = batch_size
        self._num_workers = num_workers

    def evaluate(self, classifier: TargetClassifier) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
        """Returns one row per size and the probabilities for each size."""
        rows, probabilities = [], {}
        labels = np.asarray(self._test_set.labels())
        for size in self._sizes:
            shown = self._test_set.with_transform(build_eval_transform(self._input_size, size))
            probs = classifier.predict_proba(shown, batch_size=self._batch_size,
                                             num_workers=self._num_workers)
            report = classification_report(labels, probs, CLASS_NAMES)
            report.pop("confusion")
            rows.append({"size_px": size if size else "full", **report})
            probabilities[size] = probs
        return pd.DataFrame(rows), probabilities

    def sizes(self) -> tuple[int, ...]:
        return self._sizes
