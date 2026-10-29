"""Grad-CAM heat maps: where does the network look?

Author: Mariah Habak. Method: Selvaraju et al., "Grad-CAM: Visual Explanations
from Deep Networks via Gradient-based Localization", ICCV 2017.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Hooks a convolutional layer and builds class-activation maps."""

    def __init__(self, network: nn.Module, target_layer: nn.Module) -> None:
        self._network = network
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._save_activation),
            target_layer.register_full_backward_hook(self._save_gradient),
        ]

    def _save_activation(self, module, inputs, output) -> None:
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output) -> None:
        self._gradients = grad_output[0].detach()

    def __call__(self, images: torch.Tensor, class_index: int | None = None) -> np.ndarray:
        """Heat maps (N x H x W in [0, 1]) for the predicted class, or ``class_index``."""
        was_training = self._network.training
        self._network.eval()
        images = images.clone().requires_grad_(True)
        with torch.enable_grad():
            logits = self._network(images)
            targets = logits.argmax(1) if class_index is None else \
                torch.full((images.shape[0],), class_index, device=images.device)
            self._network.zero_grad(set_to_none=True)
            logits.gather(1, targets.view(-1, 1)).sum().backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=images.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(1)
        flat = cam.view(cam.shape[0], -1)
        low, high = flat.min(1)[0].view(-1, 1, 1), flat.max(1)[0].view(-1, 1, 1)
        cam = (cam - low) / (high - low + 1e-8)
        self._network.train(was_training)
        return cam.cpu().numpy().astype(np.float32)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []
