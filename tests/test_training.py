"""The training loop keeps the best checkpoint; configs load from JSON."""
import json

import pytest
import torch
from torch.utils.data import TensorDataset

from dronebird.config import ExperimentConfig, TrainingConfig, load_suite
from dronebird.evaluation.metrics import classification_report, confusion_matrix
from dronebird.evaluation.results import ResultStore, check_hypothesis
from dronebird.training import Trainer


def test_trainer_keeps_best_checkpoint(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(64, 4)
    y = (x[:, 0] > 0).long()
    data = TensorDataset(x, y)
    network = torch.nn.Linear(4, 2)
    trainer = Trainer(network, TrainingConfig(epochs=5, batch_size=16, num_workers=0, patience=10,
                                              learning_rate=0.05),
                      torch.device("cpu"), checkpoint_path=tmp_path / "best.pt")
    history = trainer.fit(data, data)
    best = max(history, key=lambda r: (r["val_acc"], -r["val_loss"]))
    assert trainer.best_epoch == best["epoch"]
    assert (tmp_path / "best.pt").exists()
    saved = torch.load(tmp_path / "best.pt")
    assert torch.equal(saved["weight"], trainer.best_state()["weight"])


def test_config_rejects_unknown_keys_and_suite_overrides(tmp_path):
    with pytest.raises(ValueError):
        ExperimentConfig.from_dict({"name": "x", "model": "majority", "lerning_rate": 1})
    (tmp_path / "a.json").write_text(json.dumps({"name": "a", "model": "small_cnn"}))
    (tmp_path / "suite.json").write_text(json.dumps({
        "experiments": ["a.json"], "overrides": {"seeds": [5], "training": {"epochs": 1}}}))
    config = load_suite(tmp_path / "suite.json")[0]
    assert config.seeds == (5,)
    assert config.training.epochs == 1 and config.training.batch_size == 64


def test_metrics_with_tensors():
    labels = torch.tensor([0, 0, 1, 1, 1])
    predictions = torch.tensor([0, 1, 1, 1, 0])
    assert confusion_matrix(labels, predictions).tolist() == [[1, 1], [1, 2]]
    probs = torch.nn.functional.one_hot(predictions, 2).float()
    report = classification_report(labels, probs, ("bird", "drone"))
    assert report["accuracy"] == pytest.approx(0.6)
    # bird: p=0.5 r=0.5 f1=0.5; drone: p=2/3 r=2/3 f1=2/3
    assert report["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_result_store_mean_std_and_json(tmp_path):
    store = ResultStore()
    for seed, acc in enumerate((0.8, 0.9, 1.0)):
        store.add("m", "synthetic_area_jpeg", "16", seed, {"accuracy": acc, "macro_f1": acc})
    mean, std, seeds = store.mean_std("m", "synthetic_area_jpeg", "16", "accuracy")
    assert (mean, seeds) == (pytest.approx(0.9), 3) and std == pytest.approx(0.1)
    store.save_json(tmp_path / "r.json")
    again = ResultStore.load_json(tmp_path / "r.json")
    assert again.curve("m", "synthetic_area_jpeg") == store.curve("m", "synthetic_area_jpeg")


def test_hypothesis_rule_on_both_test_sets():
    store = ResultStore()
    for seed in (0, 1, 2):
        for size, plain, aug in (("full", 0.98, 0.975), ("24", 0.70, 0.80), ("16", 0.60, 0.70)):
            store.add("plain", "synthetic_area_jpeg", size, seed, {"accuracy": plain})
            store.add("aug", "synthetic_area_jpeg", size, seed, {"accuracy": aug})
        for size, plain, aug in (("24", 0.70, 0.72), ("16", 0.60, 0.62)):
            store.add("plain", "real_small", size, seed, {"accuracy": plain})
            store.add("aug", "real_small", size, seed, {"accuracy": aug})
    verdict = check_hypothesis(store, treatment="aug", control="plain")
    assert verdict["synthetic"]["supported"] is True
    assert verdict["synthetic"]["gain_on_small_targets_points"] == pytest.approx(10.0)
    assert verdict["real_small"]["supported"] is False
    assert verdict["loss_at_full_size_points"] == pytest.approx(0.5)
