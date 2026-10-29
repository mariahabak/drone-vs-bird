"""Build a classifier from a config, or load a saved one. Author: Mariah Habak."""
from __future__ import annotations

from pathlib import Path

import torch

from dronebird.config import ExperimentConfig
from dronebird.models.base import TargetClassifier
from dronebird.models.majority import MajorityClassBaseline
from dronebird.models.networks import ResNetClassifier, SmallCNNClassifier
from dronebird.seeding import resolve_device

MODEL_KINDS = ("majority", "small_cnn", "resnet18")
_SAVED_KIND = {"MajorityClassBaseline": "majority", "SmallCNNClassifier": "small_cnn",
               "ResNetClassifier": "resnet18"}


def build_classifier(config: ExperimentConfig, checkpoint_path: str | None = None,
                     pretrained: bool | None = None) -> TargetClassifier:
    device = resolve_device(config.device)
    use_pretrained = config.pretrained if pretrained is None else pretrained
    if config.model == "majority":
        return MajorityClassBaseline(config.name)
    if config.model == "small_cnn":
        return SmallCNNClassifier(config.name, config.training, device,
                                  checkpoint_path=checkpoint_path)
    if config.model == "resnet18":
        return ResNetClassifier(config.name, config.training, device,
                                checkpoint_path=checkpoint_path, pretrained=use_pretrained)
    raise ValueError(f"Unknown model {config.model!r}; choose one of {MODEL_KINDS}")


def load_classifier(path: str | Path, device: str = "auto") -> tuple[TargetClassifier, dict]:
    """Load a classifier saved with ``TargetClassifier.save``; returns it and its metadata."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    meta = saved.get("meta", {})
    config = ExperimentConfig.from_dict({
        "name": saved["name"], "model": _SAVED_KIND[saved["kind"]], "device": device,
        "input_size": meta.get("input_size", 128)})
    classifier = build_classifier(config, pretrained=False)
    classifier.load_state(saved["state"])
    return classifier, meta
