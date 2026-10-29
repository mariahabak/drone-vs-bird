"""Neural-network classifiers (PyTorch) sharing one training loop.

Author: Mariah Habak.

* ``SmallCNNClassifier``  - baseline 2, a small CNN trained from scratch.
* ``ResNetClassifier``    - ResNet-18 pretrained on ImageNet (declared,
  torchvision weights) with a new 2-class final layer.
"""
from __future__ import annotations

from abc import abstractmethod

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from dronebird.config import TrainingConfig
from dronebird.evaluation.gradcam import GradCAM
from dronebird.models.base import TargetClassifier
from dronebird.training.trainer import Trainer


class TorchClassifier(TargetClassifier):
    """A ``TargetClassifier`` backed by an ``nn.Module`` and the shared ``Trainer``."""

    def __init__(self, name: str, training: TrainingConfig, device: torch.device,
                 num_classes: int = 2, checkpoint_path: str | None = None) -> None:
        super().__init__(name, num_classes)
        self._training = training
        self._device = device
        self._checkpoint_path = checkpoint_path
        self._network = self._build_network().to(device)

    @abstractmethod
    def _build_network(self) -> nn.Module:
        """Create the network (called once in the constructor)."""

    @abstractmethod
    def _target_layer(self) -> nn.Module:
        """Last convolutional block, used for the Grad-CAM heat map."""

    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        trainer = Trainer(self._network, self._training, self._device,
                          checkpoint_path=self._checkpoint_path)
        history = trainer.fit(train_set, val_set)
        self._network.load_state_dict(trainer.best_state())
        return history

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> np.ndarray:
        self._network.eval()
        logits = self._network(images.to(self._device))
        return torch.softmax(logits, dim=1).cpu().numpy()

    def heatmap(self, images: torch.Tensor, class_index: int | None = None) -> np.ndarray:
        cam = GradCAM(self._network, self._target_layer())
        try:
            return cam(images.to(self._device), class_index)
        finally:
            cam.close()

    def network(self) -> nn.Module:
        return self._network

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self._network.parameters())

    def state(self) -> dict:
        return {"network": {k: v.cpu() for k, v in self._network.state_dict().items()}}

    def load_state(self, state: dict) -> None:
        self._network.load_state_dict(state["network"])
        self._network.to(self._device)


class _SmallCNN(nn.Module):
    """Four conv blocks + global average pooling (about 0.4 M parameters)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(96, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class SmallCNNClassifier(TorchClassifier):
    """Baseline 2: small CNN trained from scratch."""

    def _build_network(self) -> nn.Module:
        return _SmallCNN(self.num_classes)

    def _target_layer(self) -> nn.Module:
        return self._network.features[-1]


class ResNetClassifier(TorchClassifier):
    """ResNet-18 pretrained on ImageNet with a new final layer."""

    def __init__(self, name: str, training: TrainingConfig, device: torch.device,
                 num_classes: int = 2, checkpoint_path: str | None = None,
                 pretrained: bool = True) -> None:
        self._pretrained = pretrained
        super().__init__(name, training, device, num_classes, checkpoint_path)

    def _build_network(self) -> nn.Module:
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if self._pretrained else None
        network = models.resnet18(weights=weights)
        network.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(network.fc.in_features,
                                                              self.num_classes))
        return network

    def _target_layer(self) -> nn.Module:
        return self._network.layer4
