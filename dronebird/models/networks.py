"""Neural networks (``nn.Module``) and the classifiers that wrap them.

Author: Mariah Habak.

* ``SmallCNN``          - baseline 2, a small CNN trained from scratch (``nn.Module``).
* ``ResNet18Network``   - ResNet-18 pretrained on ImageNet (torchvision weights,
  declared) with a new 2-class head (``nn.Module``).
* ``TorchClassifier``   - the ``TargetClassifier`` that trains any of them with
  the shared ``Trainer`` and explains them with Grad-CAM.
"""
from __future__ import annotations

from abc import abstractmethod

import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import models

from dronebird.config import TrainingConfig
from dronebird.evaluation.gradcam import GradCAM
from dronebird.models.base import TargetClassifier
from dronebird.training.trainer import Trainer


# ------------------------------------------------------------------ networks
class SmallCNN(nn.Module):
    """Four conv blocks + global average pooling (about 0.2 M parameters).

    Shapes for a 128 px input: (B, 3, 128, 128) -> blocks -> (B, 96, 8, 8)
    -> pool -> (B, 96) -> (B, 2).
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(self._block(3, 16), self._block(16, 32),
                                      self._block(32, 64), self._block(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(96, num_classes))

    @staticmethod
    def _block(c_in: int, c_out: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True), nn.MaxPool2d(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def last_conv_block(self) -> nn.Module:
        return self.features[-1]


class ResNet18Network(nn.Module):
    """torchvision ResNet-18 body (ImageNet weights) + a new head for 2 classes.

    Shapes for a 128 px input: (B, 3, 128, 128) -> body -> layer4 (B, 512, 4, 4)
    -> average pool (B, 512) -> head (B, 2).
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.body = models.resnet18(weights=weights)
        in_features = self.body.fc.in_features
        self.body.fc = nn.Identity()  # the ImageNet 1000-class layer is removed
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_features, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))

    def last_conv_block(self) -> nn.Module:
        return self.body.layer4


# --------------------------------------------------------------- classifiers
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

    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        trainer = Trainer(self._network, self._training, self._device,
                          checkpoint_path=self._checkpoint_path)
        history = trainer.fit(train_set, val_set)
        self._network.load_state_dict(trainer.best_state())
        return history

    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor) -> torch.Tensor:
        self._network.eval()
        logits = self._network(images.to(self._device))
        return torch.softmax(logits, dim=1).cpu()

    def heatmap(self, images: torch.Tensor, class_index: int | None = None) -> torch.Tensor:
        cam = GradCAM(self._network, self._network.last_conv_block())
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


class SmallCNNClassifier(TorchClassifier):
    """Baseline 2: small CNN trained from scratch."""

    def _build_network(self) -> nn.Module:
        return SmallCNN(self.num_classes)


class ResNetClassifier(TorchClassifier):
    """ResNet-18 pretrained on ImageNet with a new final layer."""

    def __init__(self, name: str, training: TrainingConfig, device: torch.device,
                 num_classes: int = 2, checkpoint_path: str | None = None,
                 pretrained: bool = True) -> None:
        self._pretrained = pretrained
        super().__init__(name, training, device, num_classes, checkpoint_path)

    def _build_network(self) -> nn.Module:
        return ResNet18Network(self.num_classes, self._pretrained)
