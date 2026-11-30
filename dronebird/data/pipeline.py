"""The one crop pipeline shared by every model, the training, the tests and the demo.

Author: Mariah Habak.

How a crop is made (``YoloCropExtractor``, done once in ``prepare``)
--------------------------------------------------------------------
1. The frame is read as a uint8 tensor of shape ``(3, H, W)`` (640 x 640 here).
2. The YOLO box (``cx cy w h``, relative) is turned into pixels. The target size
   is the box's **longest side** ``b`` in pixels.
3. A **square** window of side ``s = round(1.5 * b)`` is centred on the box
   (25 % context on each side of the longest side). A square window keeps the
   aspect ratio of the object: nothing is ever stretched.
4. If the window crosses the frame border it is **shifted** back inside the
   frame (the object stays whole and is just off-centre); a window larger than
   the frame is clipped to the frame's short side.
5. The crop is cut with tensor slicing ``frame[:, top:top+s, left:left+s]``,
   shape ``(3, s, s)``. Crops larger than 160 px are reduced to ``(3, 160, 160)``
   with area averaging (to keep the data small); smaller crops are kept as is.

How a crop is fed to a network (``CropPipeline``, the same for all models)
-------------------------------------------------------------------------
1. PNG -> float tensor in [0, 1], shape ``(3, s, s)``.
2. Optional degradation (training: ``DistanceAugment``; testing: one of the
   test degradations). A degradation that shows the object at ``S`` pixels
   returns a crop of side ``round(1.5 * S)`` (the object is ``S`` px inside it).
3. **Resize to the network input** ``(3, 128, 128)`` with bilinear
   interpolation (``F.interpolate``, antialiasing when shrinking). A 16 px
   target arrives as a 24 x 24 crop and is enlarged x5.3 by this one step,
   exactly like a naturally small 24 x 24 crop from the data set.
4. ImageNet normalisation with broadcasting: ``(x - mean[:, None, None]) / std[:, None, None]``.
5. The DataLoader stacks crops into a batch of shape ``(B, 3, 128, 128)``.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

CONTEXT = 0.25                    # context on each side, as a fraction of the box side
CROP_FACTOR = 1.0 + 2 * CONTEXT   # crop side / object side = 1.5
MAX_STORED_CROP_PX = 160
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_side_for(object_px: float) -> int:
    """Side of the square crop that shows an object of ``object_px`` pixels."""
    return max(2, int(round(CROP_FACTOR * object_px)))


def resize(image: torch.Tensor, size: int, mode: str = "bilinear") -> torch.Tensor:
    """Resize a ``(3, H, W)`` or ``(B, 3, H, W)`` float tensor to ``size x size``."""
    batched = image.dim() == 4
    batch = image if batched else image.unsqueeze(0)
    shrinking = batch.shape[-1] > size or batch.shape[-2] > size
    if mode in ("bilinear", "bicubic"):
        out = F.interpolate(batch, size=(size, size), mode=mode, align_corners=False,
                            antialias=shrinking)
    else:  # "area", "nearest"
        out = F.interpolate(batch, size=(size, size), mode=mode)
    out = out.clamp(0.0, 1.0)
    return out if batched else out.squeeze(0)


class CropPipeline:
    """PIL crop -> normalised network input, with an optional degradation in between."""

    def __init__(self, input_size: int = 128) -> None:
        self._input_size = input_size
        # shape (3, 1, 1): broadcasts over the (3, H, W) image or a (B, 3, H, W) batch
        self._mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    @property
    def input_size(self) -> int:
        return self._input_size

    @staticmethod
    def to_tensor(image: Image.Image) -> torch.Tensor:
        """PIL image -> float tensor ``(3, H, W)`` in [0, 1]."""
        return TF.pil_to_tensor(image.convert("RGB")).float() / 255.0

    def to_network_input(self, image: torch.Tensor) -> torch.Tensor:
        """Any-size crop in [0, 1] -> ``(3, input, input)``, normalised (broadcasting)."""
        image = resize(image, self._input_size, "bilinear")
        return (image - self._mean.to(image.device)) / self._std.to(image.device)

    def denormalize(self, batch: torch.Tensor) -> torch.Tensor:
        """Undo the normalisation (for figures), also by broadcasting."""
        return (batch * self._std.to(batch.device) + self._mean.to(batch.device)).clamp(0.0, 1.0)

    def eval_transform(self, degradation: Callable[[torch.Tensor], torch.Tensor] | None = None
                       ) -> "EvalTransform":
        """Validation / test / demo: crop -> [degradation] -> resize -> normalise."""
        return EvalTransform(self, degradation)

    def train_transform(self, augmentation: Callable[[torch.Tensor], torch.Tensor] | None = None
                        ) -> "TrainTransform":
        """Training: the same steps plus ordinary flips / rotation / colour changes."""
        return TrainTransform(self, augmentation)


class EvalTransform:
    """Picklable (DataLoader workers) evaluation transform."""

    def __init__(self, pipeline: CropPipeline, degradation=None) -> None:
        self._pipeline = pipeline
        self._degradation = degradation

    def __call__(self, image: Image.Image) -> torch.Tensor:
        tensor = self._pipeline.to_tensor(image)
        if self._degradation is not None:
            tensor = self._degradation(tensor)
        return self._pipeline.to_network_input(tensor)


class TrainTransform:
    """Picklable training transform.

    The flip / rotation / colour steps come from torchvision (declared) and are
    used for every model, with and without the distance augmentation.
    """

    def __init__(self, pipeline: CropPipeline, augmentation=None) -> None:
        self._pipeline = pipeline
        self._augmentation = augmentation
        self._ordinary = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(10),
                                    T.ColorJitter(brightness=0.2, contrast=0.2)])

    def __call__(self, image: Image.Image) -> torch.Tensor:
        tensor = self._pipeline.to_tensor(self._ordinary(image.convert("RGB")))
        # the augmentation always starts from the crop at network size, so its
        # random target sizes mean the same thing for every crop
        tensor = resize(tensor, self._pipeline.input_size, "bilinear")
        if self._augmentation is not None:
            tensor = self._augmentation(tensor)
        return self._pipeline.to_network_input(tensor)
