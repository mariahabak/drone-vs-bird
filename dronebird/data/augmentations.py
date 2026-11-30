"""Augmentation (training) and degradations (testing) that imitate a far-away target.

Author: Mariah Habak.

Training and testing deliberately use **different recipes**, so that the
augmented model is never tested on exactly what it was trained on:

=====================  ====================================  ======================================
                       Training: ``DistanceAugment``           Testing (deterministic)
=====================  ====================================  ======================================
when                   with probability p = 0.7, random size  every test crop, fixed size S
resize down            bilinear + antialias                   ``AreaJpegShrink``: area averaging
                                                              ``NearestShotNoiseShrink``: nearest
                                                              neighbour (aliasing, no antialias)
blur                   Gaussian, sigma ~ U(0, 0.8) px         none
noise / artefacts      additive Gaussian, std ~ U(0, 0.04)    ``AreaJpegShrink``: JPEG quality 50
                                                              ``NearestShotNoiseShrink``: signal-
                                                              dependent shot noise, std 0.03*sqrt(x)
resize up              shared ``CropPipeline`` (bilinear)     shared ``CropPipeline`` (bilinear)
=====================  ====================================  ======================================

All of them take a float crop ``(3, H, W)`` in [0, 1] and return a smaller crop
``(3, s, s)`` with ``s = round(1.5 * S)``: the object is ``S`` pixels inside it.
"""
from __future__ import annotations

import io
import math
import random
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from dronebird.data.pipeline import crop_side_for, resize


class Augmentation(ABC):
    """A transform on a float crop ``(3, H, W)`` in [0, 1]."""

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if image.dim() != 3 or image.shape[0] != 3:
            raise ValueError(f"expected a (3, H, W) tensor, got {tuple(image.shape)}")
        return self._apply(image).clamp(0.0, 1.0)

    @abstractmethod
    def _apply(self, image: torch.Tensor) -> torch.Tensor:
        """The transform itself."""

    @abstractmethod
    def recipe(self) -> str:
        """One line for the report: exactly what this transform does."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.recipe()})"


# ------------------------------------------------------------------- training
def gaussian_kernel(sigma: float) -> torch.Tensor:
    """Normalised 2-D Gaussian kernel, shape ``(k, k)`` with ``k = 2*ceil(2*sigma) + 1``."""
    radius = max(1, math.ceil(2 * sigma))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    g = torch.exp(-x ** 2 / (2 * sigma ** 2))
    kernel = g[:, None] * g[None, :]          # outer product by broadcasting
    return kernel / kernel.sum()


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Blur each colour channel with a convolution (``groups=3``)."""
    kernel = gaussian_kernel(sigma).to(image)
    k = kernel.shape[-1]
    weight = kernel.expand(3, 1, k, k)        # one kernel per channel
    pad = k // 2
    batch = image.unsqueeze(0)
    mode = "reflect" if min(image.shape[-2:]) > pad else "replicate"
    batch = F.pad(batch, (pad, pad, pad, pad), mode=mode)
    return F.conv2d(batch, weight, groups=3).squeeze(0)


class DistanceAugment(Augmentation):
    """The twist: randomly show the target as if it were further away (training only)."""

    def __init__(self, probability: float = 0.7, min_size: int = 12, max_size: int = 64,
                 max_blur_sigma: float = 0.8, max_noise_std: float = 0.04) -> None:
        if not 0.0 <= probability <= 1.0:
            raise ValueError("probability must be in [0, 1]")
        if not 2 <= min_size <= max_size:
            raise ValueError("need 2 <= min_size <= max_size")
        self._probability = probability
        self._min_size = min_size
        self._max_size = max_size
        self._max_blur_sigma = max_blur_sigma
        self._max_noise_std = max_noise_std

    def _apply(self, image: torch.Tensor) -> torch.Tensor:
        if random.random() >= self._probability:
            return image
        # log-uniform: 12->24 px is as likely as 32->64 px
        target = math.exp(random.uniform(math.log(self._min_size), math.log(self._max_size)))
        side = crop_side_for(target)
        if side < min(image.shape[-2:]):
            image = resize(image, side, "bilinear")             # F.interpolate, antialias
        sigma = random.uniform(0.0, self._max_blur_sigma)
        if sigma > 0.05:
            image = gaussian_blur(image, sigma)                   # convolution
        noise_std = random.uniform(0.0, self._max_noise_std)
        return image + torch.randn_like(image) * noise_std        # sensor noise

    def recipe(self) -> str:
        return (f"p={self._probability}; object size S ~ log-uniform[{self._min_size}, "
                f"{self._max_size}] px; bilinear+antialias downscale to round(1.5*S); "
                f"Gaussian blur sigma ~ U(0, {self._max_blur_sigma}); additive Gaussian noise "
                f"std ~ U(0, {self._max_noise_std})")


# -------------------------------------------------------------------- testing
class TestDegradation(Augmentation):
    """Deterministic shrink used to build a size-controlled test set."""

    name = "test"
    __test__ = False  # not a pytest test class

    def __init__(self, target_px: int) -> None:
        if target_px < 2:
            raise ValueError("target_px must be >= 2")
        self._target_px = target_px

    @property
    def target_px(self) -> int:
        return self._target_px

    def _side(self, image: torch.Tensor) -> int:
        """Crop side for the target size; never enlarges an already small crop."""
        return min(crop_side_for(self._target_px), min(image.shape[-2:]))


class AreaJpegShrink(TestDegradation):
    """Main synthetic test: area averaging, then JPEG compression."""

    name = "area_jpeg"

    def __init__(self, target_px: int, quality: int = 50) -> None:
        super().__init__(target_px)
        self._quality = quality

    def _apply(self, image: torch.Tensor) -> torch.Tensor:
        small = resize(image, self._side(image), "area")
        as_bytes = (small * 255).round().to(torch.uint8).cpu()
        buffer = io.BytesIO()
        TF.to_pil_image(as_bytes).save(buffer, format="JPEG", quality=self._quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return TF.pil_to_tensor(decoded.convert("RGB")).float().to(image.device) / 255.0

    def recipe(self) -> str:
        return (f"area-average downscale to round(1.5*{self._target_px}) px; "
                f"JPEG quality {self._quality}; no blur, no Gaussian noise")


class NearestShotNoiseShrink(TestDegradation):
    """Second synthetic test: nearest-neighbour shrink (aliasing) and shot noise."""

    name = "nearest_shot"

    def __init__(self, target_px: int, noise_scale: float = 0.03) -> None:
        super().__init__(target_px)
        self._noise_scale = noise_scale

    def _apply(self, image: torch.Tensor) -> torch.Tensor:
        small = resize(image, self._side(image), "nearest")
        # the same crop always gets the same noise, so every model sees the same test set
        generator = torch.Generator().manual_seed(int((small * 255).sum().item()) % (2 ** 31))
        noise = torch.randn(small.shape, generator=generator).to(small.device)
        return small + noise * self._noise_scale * small.clamp(min=0).sqrt()

    def recipe(self) -> str:
        return (f"nearest-neighbour downscale to round(1.5*{self._target_px}) px (no antialias); "
                f"shot noise std {self._noise_scale}*sqrt(pixel), fixed per crop; no blur")


TEST_DEGRADATIONS: dict[str, type[TestDegradation]] = {
    AreaJpegShrink.name: AreaJpegShrink,
    NearestShotNoiseShrink.name: NearestShotNoiseShrink,
}


def make_test_degradation(name: str, target_px: int) -> TestDegradation:
    if name not in TEST_DEGRADATIONS:
        raise ValueError(f"unknown test degradation {name!r}; choose from {sorted(TEST_DEGRADATIONS)}")
    return TEST_DEGRADATIONS[name](target_px)
