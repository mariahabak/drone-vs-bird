"""The classifiers are interchangeable through TargetClassifier."""
import numpy as np
import pytest
import torch

from dronebird.config import ExperimentConfig
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.transforms import build_eval_transform, build_train_transform
from dronebird.models import MODEL_KINDS, TargetClassifier, build_classifier, load_classifier
from dronebird.seeding import set_seed


def _config(kind, epochs=1):
    return ExperimentConfig.from_dict({
        "name": f"test_{kind}", "model": kind, "pretrained": False, "input_size": 48,
        "device": "cpu", "training": {"epochs": epochs, "batch_size": 16, "num_workers": 0}})


@pytest.mark.parametrize("kind", MODEL_KINDS)
def test_every_model_fits_predicts_and_reloads(kind, crops_dir, tmp_path):
    set_seed(0)
    train = FlyingObjectCrops(crops_dir, "train", build_train_transform(48, None))
    val = FlyingObjectCrops(crops_dir, "val", build_eval_transform(48))
    classifier = build_classifier(_config(kind))
    assert isinstance(classifier, TargetClassifier)
    classifier.fit(train, val)
    probs = classifier.predict_proba(val)
    assert probs.shape == (len(val), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    batch = torch.stack([val[i][0] for i in range(2)])
    heat = classifier.heatmap(batch)
    assert heat.shape == (2, 48, 48) and heat.min() >= 0 and heat.max() <= 1
    classifier.save(tmp_path / "model.pt", meta={"input_size": 48})
    reloaded, meta = load_classifier(tmp_path / "model.pt", device="cpu")
    assert meta["input_size"] == 48
    assert np.allclose(reloaded.predict_proba(val), probs, atol=1e-5)


def test_majority_baseline_answers_most_common_class(crops_dir):
    train = FlyingObjectCrops(crops_dir, "train", build_eval_transform(32))
    baseline = build_classifier(_config("majority"))
    baseline.fit(train, train)
    expected = int(np.bincount(train.labels()).argmax())
    assert set(baseline.predict(train)) == {expected}
