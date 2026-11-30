"""Load a trained classifier and answer "drone or bird?" for a new picture.

Author: Mariah Habak. Used by the demo web page and the command-line script.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from matplotlib import colormaps
from PIL import Image

from dronebird import CLASS_NAMES
from dronebird.data.augmentations import AreaJpegShrink
from dronebird.data.pipeline import CropPipeline
from dronebird.models.registry import load_classifier


class DroneBirdPredictor:
    """Wraps a model saved with ``torch.save`` (``TargetClassifier.save``) for single pictures.

    The picture goes through the same ``CropPipeline`` as in the experiments; the
    distance slider uses the main test degradation (``AreaJpegShrink``).
    """

    def __init__(self, model_path: str | Path, device: str = "auto") -> None:
        self._classifier, meta = load_classifier(model_path, device=device)
        self._pipeline = CropPipeline(int(meta.get("input_size", 128)))
        self._class_names = tuple(meta.get("class_names", CLASS_NAMES))

    @property
    def model_name(self) -> str:
        return self._classifier.name

    def predict(self, image: Image.Image, size: int = 0) -> dict:
        """``size`` = 0 keeps the picture as is; otherwise the object is shown at ``size`` px.

        The picture should be a crop around the object (the object about 2/3 of its side).
        """
        degradation = AreaJpegShrink(size) if size else None
        batch = self._pipeline.eval_transform(degradation)(image.convert("RGB")).unsqueeze(0)
        probabilities = self._classifier.predict_batch(batch)[0]
        heat = self._classifier.heatmap(batch)[0].numpy()
        shown = (self._pipeline.denormalize(batch)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        best = int(probabilities.argmax())
        return {
            "label": self._class_names[best],
            "confidence": float(probabilities[best]),
            "probabilities": {n: float(p) for n, p in zip(self._class_names, probabilities.tolist())},
            "size_px": size,
            "shown": shown,
            "heatmap": heat,
        }

    @staticmethod
    def overlay(shown: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
        coloured = colormaps["jet"](heat)[..., :3] * 255
        return (shown * (1 - alpha) + coloured * alpha).astype(np.uint8)

    @staticmethod
    def to_data_url(array: np.ndarray, scale: int = 2) -> str:
        image = Image.fromarray(array)
        image = image.resize((image.width * scale, image.height * scale), Image.NEAREST)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def predict_file(model_path: str | Path, image_path: str | Path, sizes=(0, 48, 32, 24, 16)) -> list[dict]:
    predictor = DroneBirdPredictor(model_path)
    with Image.open(image_path) as image:
        return [predictor.predict(image, size) for size in sizes]

