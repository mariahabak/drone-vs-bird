"""Training loop: checks validation every epoch and keeps the best checkpoint.

Author: Mariah Habak. Loop structure follows the official PyTorch tutorial
"Training a Classifier" (pytorch.org/tutorials), adapted.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from dronebird.config import TrainingConfig


class Trainer:
    """Trains an ``nn.Module`` with AdamW + cosine schedule and early stopping."""

    def __init__(self, network: nn.Module, config: TrainingConfig, device: torch.device,
                 checkpoint_path: str | Path | None = None) -> None:
        self._network = network
        self._config = config
        self._device = device
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._best_state: dict | None = None
        self._best_epoch = -1
        self._history: list[dict] = []

    def fit(self, train_set: Dataset, val_set: Dataset) -> list[dict]:
        cfg = self._config
        pin = self._device.type == "cuda"
        train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                                  num_workers=cfg.num_workers, pin_memory=pin, drop_last=False)
        val_loader = DataLoader(val_set, batch_size=cfg.batch_size, shuffle=False,
                                num_workers=cfg.num_workers, pin_memory=pin)
        optimizer = torch.optim.AdamW(self._network.parameters(), lr=cfg.learning_rate,
                                      weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
        loss_fn = nn.CrossEntropyLoss()
        best_val_acc, best_val_loss, epochs_without_gain = -1.0, float("inf"), 0
        self._best_state = copy.deepcopy(self._network.state_dict())

        for epoch in range(1, cfg.epochs + 1):
            start = time.time()
            train_loss, train_acc = self._run_epoch(train_loader, loss_fn, optimizer)
            val_loss, val_acc = self._run_epoch(val_loader, loss_fn, None)
            scheduler.step()
            improved = (val_acc > best_val_acc) or (val_acc == best_val_acc and val_loss < best_val_loss)
            if improved:
                best_val_acc, best_val_loss = val_acc, val_loss
                self._best_epoch = epoch
                self._best_state = copy.deepcopy(self._network.state_dict())
                epochs_without_gain = 0
                if self._checkpoint_path is not None:
                    self._checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(self._best_state, self._checkpoint_path)
            else:
                epochs_without_gain += 1
            record = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                      "val_loss": val_loss, "val_acc": val_acc, "best": improved,
                      "seconds": round(time.time() - start, 1)}
            self._history.append(record)
            print(f"  epoch {epoch:2d}  train loss {train_loss:.4f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.3f}{'  *' if improved else ''}",
                  flush=True)
            if epochs_without_gain >= cfg.patience:
                print(f"  early stop: no gain for {cfg.patience} epochs", flush=True)
                break
        return list(self._history)

    def _run_epoch(self, loader: DataLoader, loss_fn: nn.Module,
                   optimizer: torch.optim.Optimizer | None) -> tuple[float, float]:
        training = optimizer is not None
        self._network.train(training)
        total_loss, correct, seen = 0.0, 0, 0
        with torch.set_grad_enabled(training):
            for images, labels in loader:
                images, labels = images.to(self._device), labels.to(self._device)
                logits = self._network(images)
                loss = loss_fn(logits, labels)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()
                seen += labels.size(0)
        return total_loss / max(seen, 1), correct / max(seen, 1)

    def best_state(self) -> dict:
        if self._best_state is None:
            raise RuntimeError("fit() has not been called")
        return copy.deepcopy(self._best_state)

    @property
    def best_epoch(self) -> int:
        return self._best_epoch

    def history(self) -> list[dict]:
        return list(self._history)
