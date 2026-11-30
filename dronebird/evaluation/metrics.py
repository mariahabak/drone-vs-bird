"""Metrics computed with tensor operations. Author: Mariah Habak."""
from __future__ import annotations

import torch


def confusion_matrix(labels: torch.Tensor, predictions: torch.Tensor,
                     num_classes: int = 2) -> torch.Tensor:
    """``matrix[true, predicted]`` counts, built with one ``bincount``."""
    labels, predictions = torch.as_tensor(labels).long(), torch.as_tensor(predictions).long()
    flat = torch.bincount(labels * num_classes + predictions, minlength=num_classes ** 2)
    return flat.view(num_classes, num_classes)


def classification_report(labels, probabilities: torch.Tensor, class_names) -> dict[str, float]:
    """Accuracy, per-class precision / recall / F1, macro F1 (all from the confusion matrix)."""
    labels = torch.as_tensor(labels).long()
    probabilities = torch.as_tensor(probabilities)
    count = len(class_names)
    if labels.numel() == 0:
        return {"n": 0, "accuracy": float("nan"), "macro_f1": float("nan")}
    predictions = probabilities.argmax(dim=1)
    matrix = confusion_matrix(labels, predictions, count).float()
    true_pos = matrix.diagonal()
    recall = true_pos / matrix.sum(dim=1).clamp(min=1)      # per true class (rows)
    precision = true_pos / matrix.sum(dim=0).clamp(min=1)   # per predicted class (columns)
    f1 = 2 * precision * recall / (precision + recall).clamp(min=1e-12)
    report: dict[str, float] = {
        "n": int(labels.numel()),
        "accuracy": (true_pos.sum() / matrix.sum()).item(),
        "macro_f1": f1.mean().item(),
    }
    for index, name in enumerate(class_names):
        report[f"precision_{name}"] = precision[index].item()
        report[f"recall_{name}"] = recall[index].item()
        report[f"f1_{name}"] = f1[index].item()
    return report
