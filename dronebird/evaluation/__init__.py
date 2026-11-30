"""Evaluation: metrics, result store, Grad-CAM. ``Evaluator`` lives in ``size_curve``."""
from dronebird.evaluation.gradcam import GradCAM
from dronebird.evaluation.metrics import classification_report, confusion_matrix
from dronebird.evaluation.results import ResultStore, check_hypothesis

__all__ = ["GradCAM", "classification_report", "confusion_matrix", "ResultStore",
           "check_hypothesis"]
