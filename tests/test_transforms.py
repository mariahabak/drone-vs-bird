"""The twist: DistanceAugment and the size-controlled test transform."""
import random

import pytest
import torch

from dronebird.data.transforms import DistanceAugment, ShrinkTo


def _detail(image: torch.Tensor) -> float:
    """Mean absolute difference between neighbouring pixels (high = sharp)."""
    return (image[..., 1:] - image[..., :-1]).abs().mean().item()


def test_shrink_keeps_shape_and_removes_detail():
    torch.manual_seed(0)
    image = torch.rand(3, 128, 128)
    small = ShrinkTo(16)(image)
    assert small.shape == image.shape
    assert 0.0 <= small.min() and small.max() <= 1.0
    assert _detail(small) < 0.25 * _detail(image)
    assert _detail(ShrinkTo(16)(image)) < _detail(ShrinkTo(48)(image))


def test_distance_augment_probability_zero_is_identity():
    image = torch.rand(3, 64, 64)
    assert torch.equal(DistanceAugment(probability=0.0)(image), image)


def test_distance_augment_changes_image_and_stays_in_range():
    random.seed(0)
    torch.manual_seed(0)
    image = torch.rand(3, 64, 64)
    out = DistanceAugment(probability=1.0, min_size=8, max_size=16)(image)
    assert out.shape == image.shape
    assert not torch.equal(out, image)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        DistanceAugment(min_size=40, max_size=20)
    with pytest.raises(ValueError):
        ShrinkTo(1)
