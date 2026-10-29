"""Classifiers sharing the ``TargetClassifier`` interface."""
from dronebird.models.base import TargetClassifier
from dronebird.models.majority import MajorityClassBaseline
from dronebird.models.networks import ResNetClassifier, SmallCNNClassifier, TorchClassifier
from dronebird.models.registry import MODEL_KINDS, build_classifier, load_classifier

__all__ = ["TargetClassifier", "MajorityClassBaseline", "TorchClassifier", "SmallCNNClassifier",
           "ResNetClassifier", "MODEL_KINDS", "build_classifier", "load_classifier"]
