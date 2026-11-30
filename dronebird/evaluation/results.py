"""Results of every experiment, kept in a dictionary.

Author: Mariah Habak.

Key: ``(experiment, test_set, size, seed)``, e.g.
``("resnet18_distance", "synthetic_area_jpeg", "16", 2)``.
Value: ``{"accuracy": ..., "macro_f1": ..., "n": ...}``.
The size curves, the tables and the hypothesis check are all built from it.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch

SIZE_ORDER = ("full", "all", "64", "48", "32", "24", "16", "12", "8")
Key = tuple[str, str, str, int]


def size_rank(size: str) -> int:
    return SIZE_ORDER.index(size) if size in SIZE_ORDER else len(SIZE_ORDER)


class ResultStore:
    """Dictionary ``(experiment, test_set, size, seed) -> metrics``."""

    def __init__(self) -> None:
        self._results: dict[Key, dict[str, float]] = {}

    def add(self, experiment: str, test_set: str, size: str, seed: int,
            metrics: dict[str, float]) -> None:
        self._results[(experiment, test_set, str(size), int(seed))] = dict(metrics)

    def merge(self, other: "ResultStore") -> None:
        self._results.update(other._results)

    def __len__(self) -> int:
        return len(self._results)

    # ------------------------------------------------------------- queries
    def experiments(self) -> list[str]:
        return list(dict.fromkeys(key[0] for key in self._results))  # first-seen order

    def test_sets(self) -> list[str]:
        return list(dict.fromkeys(key[1] for key in self._results))

    def sizes(self, test_set: str) -> list[str]:
        found = {key[2] for key in self._results if key[1] == test_set}
        return sorted(found, key=size_rank)

    def values(self, experiment: str, test_set: str, size: str, metric: str) -> dict[int, float]:
        """Dictionary: seed -> value."""
        return {key[3]: metrics[metric] for key, metrics in self._results.items()
                if key[:3] == (experiment, test_set, str(size)) and metric in metrics}

    def mean_std(self, experiment: str, test_set: str, size: str, metric: str
                 ) -> tuple[float, float, int]:
        """Mean and (sample) standard deviation over seeds, with tensor operations."""
        values = torch.tensor([v for v in self.values(experiment, test_set, size, metric).values()
                               if v == v], dtype=torch.float64)       # drop NaN
        if values.numel() == 0:
            return float("nan"), float("nan"), 0
        std = values.std().item() if values.numel() > 1 else 0.0
        return values.mean().item(), std, int(values.numel())

    def curve(self, experiment: str, test_set: str, metric: str = "accuracy"
              ) -> dict[str, tuple[float, float, int]]:
        """The size curve: size -> (mean, std, seeds)."""
        return {size: self.mean_std(experiment, test_set, size, metric)
                for size in self.sizes(test_set)}

    # ------------------------------------------------------------- input / output
    def rows(self) -> list[dict]:
        return [{"experiment": e, "test_set": t, "size": s, "seed": seed, **metrics}
                for (e, t, s, seed), metrics in self._results.items()]

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.rows(), indent=1))

    @classmethod
    def load_json(cls, path: str | Path) -> "ResultStore":
        store = cls()
        for row in json.loads(Path(path).read_text()):
            row = dict(row)
            key = (row.pop("experiment"), row.pop("test_set"), row.pop("size"), row.pop("seed"))
            store.add(*key, row)
        return store


def check_hypothesis(store: ResultStore, treatment: str, control: str,
                     small_sizes=("16", "24"), min_gain_points: float = 5.0,
                     max_full_loss_points: float = 1.0,
                     synthetic_test: str = "synthetic_area_jpeg",
                     real_test: str = "real_small") -> dict:
    """The rule written in the proposal *before* the experiments, on both test sets."""
    small = [str(s) for s in small_sizes]

    def mean_points(experiment: str, test_set: str, sizes: list[str]) -> float:
        per_seed: dict[int, list[float]] = {}
        for size in sizes:
            for seed, value in store.values(experiment, test_set, size, "accuracy").items():
                if value == value:
                    per_seed.setdefault(seed, []).append(value)
        if not per_seed:
            return float("nan")
        means = torch.tensor([sum(v) / len(v) for v in per_seed.values()])
        return means.mean().item() * 100

    loss_full = mean_points(control, synthetic_test, ["full"]) - \
        mean_points(treatment, synthetic_test, ["full"])
    verdict = {
        "rule": (f"{treatment} beats {control} by >= {min_gain_points} accuracy points at "
                 f"{'/'.join(small)} px (mean of seeds) and loses <= {max_full_loss_points} "
                 "point at full size"),
        "loss_at_full_size_points": round(loss_full, 2),
    }
    for label, test_set in (("synthetic", synthetic_test), ("real_small", real_test)):
        gain = mean_points(treatment, test_set, small) - mean_points(control, test_set, small)
        verdict[label] = {
            "test_set": test_set,
            "gain_on_small_targets_points": round(gain, 2),
            "supported": bool(gain >= min_gain_points and loss_full <= max_full_loss_points),
        }
    return verdict
