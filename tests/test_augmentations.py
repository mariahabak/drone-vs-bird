"""The twist (DistanceAugment), the test degradations and the shared crop pipeline."""
import random

import pytest
import torch

from dronebird.data.augmentations import (TEST_DEGRADATIONS, AreaJpegShrink, Augmentation,
                                          DistanceAugment, NearestShotNoiseShrink,
                                          gaussian_kernel, make_test_degradation)
from dronebird.data.pipeline import CropPipeline, crop_side_for


def _detail(image: torch.Tensor) -> float:
    """Mean absolute difference between neighbouring pixels (high = sharp)."""
    return (image[..., 1:] - image[..., :-1]).abs().mean().item()


def test_every_transform_is_an_augmentation():
    assert isinstance(DistanceAugment(), Augmentation)
    for cls in TEST_DEGRADATIONS.values():
        assert isinstance(cls(16), Augmentation)


@pytest.mark.parametrize("name", sorted(TEST_DEGRADATIONS))
def test_test_degradation_shows_object_at_target_size(name):
    image = torch.rand(3, 120, 120)
    out = make_test_degradation(name, 16)(image)
    assert out.shape == (3, crop_side_for(16), crop_side_for(16)) == (3, 24, 24)
    assert 0.0 <= out.min() and out.max() <= 1.0


@pytest.mark.parametrize("name", sorted(TEST_DEGRADATIONS))
def test_test_degradation_is_deterministic(name):
    image = torch.rand(3, 96, 96)
    degradation = make_test_degradation(name, 24)
    assert torch.equal(degradation(image), degradation(image))


def test_test_degradation_never_enlarges_a_small_crop():
    image = torch.rand(3, 20, 20)
    assert AreaJpegShrink(48)(image).shape == (3, 20, 20)


def test_test_recipes_differ_from_training_recipe():
    """The professor's rule: never test with the same degradation as in training."""
    torch.manual_seed(0)
    random.seed(0)
    image = torch.rand(3, 128, 128)
    train = DistanceAugment(probability=1.0, min_size=16, max_size=16, max_blur_sigma=0.0,
                            max_noise_std=0.0)(image)
    for degradation in (AreaJpegShrink(16), NearestShotNoiseShrink(16)):
        test = degradation(image)
        assert test.shape == train.shape
        assert (test - train).abs().mean() > 0.01


def test_distance_augment_probability_zero_is_identity():
    image = torch.rand(3, 64, 64)
    assert torch.equal(DistanceAugment(probability=0.0)(image), image)


def test_distance_augment_shrinks_and_stays_in_range():
    random.seed(0)
    torch.manual_seed(0)
    image = torch.rand(3, 128, 128)
    out = DistanceAugment(probability=1.0, min_size=12, max_size=16)(image)
    assert crop_side_for(12) <= out.shape[-1] <= crop_side_for(16)
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_blur_kernel_is_normalised_and_blur_removes_detail():
    kernel = gaussian_kernel(1.0)
    assert kernel.shape == (5, 5) and torch.isclose(kernel.sum(), torch.tensor(1.0))
    from dronebird.data.augmentations import gaussian_blur
    image = torch.rand(3, 32, 32)
    assert _detail(gaussian_blur(image, 1.0)) < 0.5 * _detail(image)


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        DistanceAugment(min_size=40, max_size=20)
    with pytest.raises(ValueError):
        AreaJpegShrink(1)
    with pytest.raises(ValueError):
        make_test_degradation("unknown", 16)


def test_pipeline_gives_network_input_and_normalises_by_broadcasting():
    pipeline = CropPipeline(64)
    for side in (24, 64, 160):  # a 16 px target, a medium and a large crop
        out = pipeline.to_network_input(torch.full((3, side, side), 0.5))
        assert out.shape == (3, 64, 64)
    expected = (0.5 - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(out[:, 0, 0], expected, atol=1e-5)
    assert torch.allclose(pipeline.denormalize(out), torch.full_like(out, 0.5), atol=1e-5)
