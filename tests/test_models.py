"""The classifiers are interchangeable through TargetClassifier."""
import pytest
import torch
from torch import nn

from dronebird.config import ExperimentConfig
from dronebird.data.augmentations import DistanceAugment
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.pipeline import CropPipeline
from dronebird.evaluation.size_curve import Evaluator
from dronebird.models import MODEL_KINDS, TargetClassifier, build_classifier, load_classifier
from dronebird.models.networks import ResNet18Network, SmallCNN
from dronebird.seeding import set_seed


def _config(kind, epochs=1):
    return ExperimentConfig.from_dict({
        "name": f"test_{kind}", "model": kind, "pretrained": False, "input_size": 48,
        "device": "cpu", "training": {"epochs": epochs, "batch_size": 16, "num_workers": 0}})


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_every_model_fits_predicts_and_reloads(kind, crops_dir, tmp_path):
    set_seed(0)
    pipeline = CropPipeline(48)
    train = FlyingObjectCrops(crops_dir, "train", pipeline.train_transform(DistanceAugment()))
    val = FlyingObjectCrops(crops_dir, "val", pipeline.eval_transform())
    classifier = build_classifier(_config(kind))
    assert isinstance(classifier, TargetClassifier)
    classifier.fit(train, val)
    probs = classifier.predict_proba(val)
    assert probs.shape == (len(val), 2)
    assert torch.allclose(probs.sum(dim=1), torch.ones(len(val)), atol=1e-5)
    batch = torch.stack([val[i][0] for i in range(2)])
    heat = classifier.heatmap(batch)
    assert heat.shape == (2, 48, 48) and heat.min() >= 0 and heat.max() <= 1
    classifier.save(tmp_path / "model.pt", meta={"input_size": 48})
    reloaded, meta = load_classifier(tmp_path / "model.pt", device="cpu")
    assert meta["input_size"] == 48
    assert torch.allclose(reloaded.predict_proba(val), probs, atol=1e-5)


def test_majority_baseline_answers_most_common_class(crops_dir):
    train = FlyingObjectCrops(crops_dir, "train", CropPipeline(32).eval_transform())
    baseline = build_classifier(_config("majority"))
    baseline.fit(train, train)
    expected = int(torch.bincount(torch.tensor(train.labels())).argmax())
    assert set(baseline.predict(train).tolist()) == {expected}


@pytest.mark.parametrize("network", [SmallCNN(), ResNet18Network(pretrained=False)])
def test_networks_are_nn_modules_with_two_outputs(network):
    assert isinstance(network, nn.Module)
    assert network(torch.rand(2, 3, 128, 128)).shape == (2, 2)


def test_evaluator_builds_synthetic_and_real_small_test_sets(crops_dir):
    evaluator = Evaluator(crops_dir, CropPipeline(32), sizes=(0, 24, 16))
    sets = evaluator.test_sets()
    assert set(sets) == {"synthetic_area_jpeg", "synthetic_nearest_shot", "real_small"}
    assert set(sets["synthetic_area_jpeg"]) == {"full", "24", "16"}
    assert set(sets["real_small"]) == {"all", "48", "32", "24", "16"}
    store, probabilities = evaluator.evaluate(build_classifier(_config("majority")), "m", 0)
    assert set(store.test_sets()) == set(sets)
    image, _ = sets["synthetic_area_jpeg"]["16"][0]
    assert image.shape == (3, 32, 32)
