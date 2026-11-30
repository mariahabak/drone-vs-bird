"""The new test: accuracy and F1 as a function of the target's size in pixels.

Author: Mariah Habak.

Two kinds of test sets, both made from the test split only:

* **synthetic** (one per test degradation, e.g. ``synthetic_area_jpeg``): the
  test crops of the balanced subset, shown at full size and shrunk so that the
  object is 48, 32, 24 and 16 px. The shrink recipe differs from the training
  augmentation (see ``dronebird/data/augmentations.py``).
* **real_small**: test objects that are *naturally* small in the original
  frames (longest box side < 48 px), not shrunk at all, binned by their real
  size: 16 = [min, 20), 24 = [20, 28), 32 = [28, 39), 48 = [39, 48), all = < 48 px.
"""
from __future__ import annotations

from pathlib import Path

import torch

from dronebird import CLASS_NAMES
from dronebird.data.augmentations import make_test_degradation
from dronebird.data.crops import SMALL_TARGET_PX
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.pipeline import CropPipeline
from dronebird.evaluation.metrics import classification_report
from dronebird.evaluation.results import ResultStore
from dronebird.models.base import TargetClassifier

REAL_SMALL_BINS: dict[str, tuple[float, float]] = {
    "all": (0.0, SMALL_TARGET_PX), "48": (39.0, 48.0), "32": (28.0, 39.0),
    "24": (20.0, 28.0), "16": (0.0, 20.0)}


class Evaluator:
    """Builds every size-controlled test set once and evaluates any ``TargetClassifier``."""

    def __init__(self, data_dir: str | Path, pipeline: CropPipeline,
                 sizes=(0, 48, 32, 24, 16), degradations=("area_jpeg", "nearest_shot"),
                 batch_size: int = 128, num_workers: int = 0) -> None:
        self._pipeline = pipeline
        self._batch_size = batch_size
        self._num_workers = num_workers
        self._test_sets: dict[str, dict[str, FlyingObjectCrops]] = {}
        base = FlyingObjectCrops(data_dir, "test", pools=("subset",))
        for name in degradations:
            self._test_sets[f"synthetic_{name}"] = {
                ("full" if not size else str(size)): base.with_transform(pipeline.eval_transform(
                    make_test_degradation(name, size) if size else None))
                for size in sizes}
        self._test_sets["real_small"] = {
            label: FlyingObjectCrops(data_dir, "test", pipeline.eval_transform(),
                                     min_box_px=low or None, max_box_px=high)
            for label, (low, high) in REAL_SMALL_BINS.items()}

    def test_sets(self) -> dict[str, dict[str, FlyingObjectCrops]]:
        """Dictionary: test set -> size -> data set."""
        return self._test_sets

    def evaluate(self, classifier: TargetClassifier, experiment: str, seed: int
                 ) -> tuple[ResultStore, dict[tuple[str, str], torch.Tensor]]:
        """Metrics for every (test set, size), and the probabilities for the error analysis."""
        store = ResultStore()
        probabilities: dict[tuple[str, str], torch.Tensor] = {}
        for test_set, by_size in self._test_sets.items():
            for size, data in by_size.items():
                if len(data) == 0:
                    store.add(experiment, test_set, size, seed,
                              {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")})
                    continue
                probs = classifier.predict_proba(data, batch_size=self._batch_size,
                                                 num_workers=self._num_workers)
                report = classification_report(torch.tensor(data.labels()), probs, CLASS_NAMES)
                store.add(experiment, test_set, size, seed, report)
                probabilities[(test_set, size)] = probs
        return store, probabilities
