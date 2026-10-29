"""The training loop keeps the best checkpoint; configs load from JSON."""
import json

import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from dronebird.config import ExperimentConfig, TrainingConfig, load_suite
from dronebird.experiment import check_hypothesis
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


def test_hypothesis_rule():
    rows = []
    for seed in (0, 1, 2):
        for size, plain, aug in (("full", 0.98, 0.975), ("24", 0.70, 0.80), ("16", 0.60, 0.70)):
            rows.append({"experiment": "plain", "seed": seed, "size_px": size, "accuracy": plain})
            rows.append({"experiment": "aug", "seed": seed, "size_px": size, "accuracy": aug})
    verdict = check_hypothesis(pd.DataFrame(rows), treatment="aug", control="plain")
    assert verdict["supported"] is True
    assert verdict["gain_on_small_targets_points"] == pytest.approx(10.0)
