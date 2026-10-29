"""Image transforms, including the project's own twist: ``DistanceAugment``.

Author: Mariah Habak.

``DistanceAugment`` imitates a far-away target: the crop is shrunk to a random
size between ``min_size`` and ``max_size`` pixels (losing detail, as a camera
would), slightly blurred, enlarged back to the network input size and given a
little sensor noise. ``ShrinkTo`` is its deterministic test-time cousin used
to build the size-controlled test sets (no blur, no noise).
"""
from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torchvision import transforms as T
from torchvision.transforms import functional as TF

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _shrink_and_restore(image: torch.Tensor, size: int) -> torch.Tensor:
    """Downscale a CxHxW tensor to size x size, then upscale back."""
    height, width = image.shape[-2:]
    small = F.interpolate(image.unsqueeze(0), size=(size, size), mode="bilinear",
                          align_corners=False, antialias=True)
    restored = F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)
    return restored.squeeze(0).clamp(0.0, 1.0)


class DistanceAugment(torch.nn.Module):
    """Random "move the target further away" augmentation on [0, 1] tensors."""

    def __init__(self, probability: float = 0.7, min_size: int = 12, max_size: int = 64,
                 max_blur_sigma: float = 1.2, max_noise_std: float = 0.04) -> None:
        super().__init__()
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if not 2 <= min_size <= max_size:
            raise ValueError("need 2 <= min_size <= max_size")
        self._probability = probability
        self._min_size = min_size
        self._max_size = max_size
        self._max_blur_sigma = max_blur_sigma
        self._max_noise_std = max_noise_std

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() >= self._probability:
            return image
        # log-uniform: small sizes are as frequent as large ones in ratio terms
        log_size = random.uniform(math.log(self._min_size), math.log(self._max_size))
        size = int(round(math.exp(log_size)))
        image = _shrink_and_restore(image, size)
        sigma = random.uniform(0.0, self._max_blur_sigma)
        if sigma > 0.05:
            kernel = 2 * math.ceil(2 * sigma) + 1
            image = TF.gaussian_blur(image, kernel_size=kernel, sigma=sigma)
        noise_std = random.uniform(0.0, self._max_noise_std)
        if noise_std > 0:
            image = (image + torch.randn_like(image) * noise_std).clamp(0.0, 1.0)
        return image

    def extra_repr(self) -> str:
        return (f"p={self._probability}, size=[{self._min_size}, {self._max_size}], "
                f"blur<={self._max_blur_sigma}, noise<={self._max_noise_std}")


class ShrinkTo(torch.nn.Module):
    """Deterministic test-time shrink: the target is shown at ``size`` pixels."""

    def __init__(self, size: int) -> None:
        super().__init__()
        if size < 2:
            raise ValueError("size must be >= 2")
        self._size = size

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return _shrink_and_restore(image, self._size)

    def extra_repr(self) -> str:
        return f"size={self._size}"


def build_train_transform(input_size: int, distance: DistanceAugment | None) -> T.Compose:
    steps = [
        T.Resize((input_size, input_size), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
    ]
    if distance is not None:
        steps.append(distance)
    steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


def build_eval_transform(input_size: int, shrink_to: int = 0) -> T.Compose:
    """``shrink_to=0`` keeps the full-size crop."""
    steps = [T.Resize((input_size, input_size), antialias=True), T.ToTensor()]
    if shrink_to:
        steps.append(ShrinkTo(shrink_to))
    steps.append(T.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return T.Compose(steps)


def denormalize(batch: torch.Tensor) -> torch.Tensor:
    """Undo the ImageNet normalisation (for plots)."""
    mean = torch.tensor(IMAGENET_MEAN, device=batch.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=batch.device).view(-1, 1, 1)
    return (batch * std + mean).clamp(0.0, 1.0)
