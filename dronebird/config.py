"""Experiment configuration loaded from JSON files.

Author: Mariah Habak. A new experiment is a new JSON file, never a code change.
"""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DistanceAugmentConfig:
    """Settings of the distance augmentation (the method twist)."""

    enabled: bool = False
    probability: float = 0.7
    min_size: int = 12
    max_size: int = 64
    max_blur_sigma: float = 0.8
    max_noise_std: float = 0.04


@dataclass(frozen=True)
class TrainingConfig:
    """Settings of the training loop."""

    epochs: int = 12
    batch_size: int = 64
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 4
    num_workers: int = 2


@dataclass(frozen=True)
class ExperimentConfig:
    """One experiment: one model kind, trained and tested over several seeds."""

    name: str
    model: str
    data_dir: str = "data/crops"
    results_dir: str = "results"
    input_size: int = 128
    seeds: tuple[int, ...] = (0, 1, 2)
    eval_sizes: tuple[int, ...] = (0, 48, 32, 24, 16)  # object px; 0 means "full size"
    test_degradations: tuple[str, ...] = ("area_jpeg", "nearest_shot")
    pretrained: bool = True
    augment: DistanceAugmentConfig = field(default_factory=DistanceAugmentConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    max_train_samples: int | None = None
    device: str = "auto"

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        raw = copy.deepcopy(raw)
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        raw["augment"] = DistanceAugmentConfig(**raw.get("augment", {}))
        raw["training"] = TrainingConfig(**raw.get("training", {}))
        for key in ("seeds", "eval_sizes", "test_degradations"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(**raw)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_overrides(self, **changes: Any) -> "ExperimentConfig":
        merged = self.to_dict()
        for key, value in changes.items():
            if isinstance(value, dict) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **value}  # nested: only the given keys change
            else:
                merged[key] = value
        return ExperimentConfig.from_dict(merged)


def load_suite(path: str | Path) -> list[ExperimentConfig]:
    """A suite file lists experiment configs (paths relative to the suite file)."""
    path = Path(path)
    with open(path, encoding="utf-8") as handle:
        raw = json.load(handle)
    overrides = raw.get("overrides", {})
    configs = []
    for entry in raw["experiments"]:
        config = ExperimentConfig.from_json(path.parent / entry)
        configs.append(config.with_overrides(**overrides) if overrides else config)
    return configs
