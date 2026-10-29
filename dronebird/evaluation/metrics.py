"""Metrics computed with NumPy only. Author: Mariah Habak."""
from __future__ import annotations

import numpy as np


def confusion_matrix(labels, predictions, num_classes: int = 2) -> np.ndarray:
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    matrix = np.zeros((num_classes, num_classes), dtype=int)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def classification_report(labels, probabilities, class_names) -> dict:
    """Accuracy, per-class recall/precision, macro F1 and the confusion matrix."""
    labels = np.asarray(labels)
    predictions = np.asarray(probabilities).argmax(axis=1)
    matrix = confusion_matrix(labels, predictions, len(class_names))
    report = {"n": int(len(labels)),
              "accuracy": float((predictions == labels).mean()) if len(labels) else float("nan")}
    f1_scores = []
    for index, name in enumerate(class_names):
        true_pos = matrix[index, index]
        recall = true_pos / max(matrix[index].sum(), 1)
        precision = true_pos / max(matrix[:, index].sum(), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        report[f"recall_{name}"] = float(recall)
        report[f"precision_{name}"] = float(precision)
        f1_scores.append(f1)
    report["macro_f1"] = float(np.mean(f1_scores))
    report["confusion"] = matrix.tolist()
    return report
