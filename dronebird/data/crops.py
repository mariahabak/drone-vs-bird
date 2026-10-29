"""Turn the YOLO-format "Bird vs Drone" images into labelled object crops.

Author: Mariah Habak.

The public data set gives full 640x640 frames with YOLO boxes
(``class cx cy w h``, all relative). This module cuts every labelled object
out of its frame (with some context around it), saves it as a PNG and writes a
manifest CSV. The manifest keeps a *group* key per crop so that frames that
come from the same source (same video, or augmented copies of one picture)
can be kept on the same side of the train / validation / test split.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

from dronebird import CLASS_NAMES

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}

# Roboflow exports add ".rf.<hash>" and keep augmented copies of the same
# picture under the same prefix: "frame_12_jpg.rf.ab12.jpg".
_ROBOFLOW = re.compile(r"(_jpg|_jpeg|_png)?\.rf\.[0-9a-f]+$", re.IGNORECASE)
# Trailing frame numbers: "video3_frame_0042" -> "video3_frame".
_TRAILING_NUMBER = re.compile(r"[\s_\-()]*\d+\)?$")


def group_key(stem: str) -> str:
    """Best guess of the source a frame comes from.

    Frames of one video, or augmented copies of one picture, get the same key.
    When nothing can be traced the frame is its own group.
    """
    base = _ROBOFLOW.sub("", stem)
    if base != stem:  # Roboflow copy: the prefix identifies the source picture
        return base.lower()
    trimmed = _TRAILING_NUMBER.sub("", base)
    # Names such as "BT (12)" carry only a counter: they cannot be traced.
    if len(trimmed) <= 3:
        return base.lower()
    return trimmed.lower()


@dataclass(frozen=True)
class Box:
    label: int
    cx: float
    cy: float
    w: float
    h: float


class YoloCropExtractor:
    """Reads a YOLO data set folder and writes square object crops."""

    def __init__(self, source_dir: str | Path, output_dir: str | Path,
                 class_map: dict[int, str], context: float = 0.25,
                 min_box_px: int = 10, max_crop_px: int = 160) -> None:
        self._source = Path(source_dir)
        self._output = Path(output_dir)
        self._class_map = dict(class_map)
        self._context = context
        self._min_box_px = min_box_px
        self._max_crop_px = max_crop_px
        for name in self._class_map.values():
            if name not in CLASS_NAMES:
                raise ValueError(f"Unknown class name {name!r}; expected {CLASS_NAMES}")

    def find_pairs(self) -> list[tuple[Path, Path]]:
        """All (image, label file) pairs under the source folder."""
        pairs = []
        for image in sorted(self._source.rglob("*")):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = self._label_path(image)
            if label is not None and label.exists():
                pairs.append((image, label))
        return pairs

    @staticmethod
    def _label_path(image: Path) -> Path | None:
        parts = list(image.parts)
        for i in range(len(parts) - 1, -1, -1):
            if parts[i].lower() == "images":  # "images" or "Images"
                parts[i] = "Labels" if parts[i][0] == "I" else "labels"
                candidate = Path(*parts).with_suffix(".txt")
                if not candidate.exists():
                    parts[i] = "labels" if parts[i] == "Labels" else "Labels"
                    candidate = Path(*parts).with_suffix(".txt")
                return candidate
        return image.with_suffix(".txt")

    def read_boxes(self, label_file: Path) -> list[Box]:
        boxes = []
        for line in label_file.read_text().splitlines():
            values = line.split()
            if len(values) < 5:
                continue
            label = int(float(values[0]))
            if label not in self._class_map:
                continue
            coords = [float(v) for v in values[1:]]
            if len(coords) == 4:  # detection label: cx cy w h
                cx, cy, w, h = coords
            elif len(coords) >= 6 and len(coords) % 2 == 0:  # segmentation polygon: x1 y1 x2 y2 ...
                xs, ys = coords[0::2], coords[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            else:
                continue
            boxes.append(Box(label, cx, cy, w, h))
        return boxes

    def extract(self, max_images_per_class: int | None = None, seed: int = 0) -> pd.DataFrame:
        """Cut the crops and return the manifest (also saved as manifest.csv)."""
        pairs = self.find_pairs()
        if not pairs:
            raise FileNotFoundError(f"No YOLO image/label pairs found in {self._source}")
        pairs = self._balanced_subset(pairs, max_images_per_class, seed)
        (self._output / "images").mkdir(parents=True, exist_ok=True)
        rows = []
        for image_path, label_path in pairs:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
                for index, box in enumerate(self.read_boxes(label_path)):
                    row = self._save_crop(image, image_path, box, index)
                    if row is not None:
                        rows.append(row)
        manifest = pd.DataFrame(rows)
        if manifest.empty:
            raise RuntimeError("No crops were extracted; check class_map and min_box_px.")
        manifest.to_csv(self._output / "manifest.csv", index=False)
        return manifest

    def _balanced_subset(self, pairs, max_per_class, seed):
        if max_per_class is None:
            return pairs
        by_class: dict[int, list] = {}
        for pair in pairs:
            labels = {b.label for b in self.read_boxes(pair[1])}
            if len(labels) == 1:  # keep frames with a single class for balance
                by_class.setdefault(labels.pop(), []).append(pair)
        rng = random.Random(seed)
        chosen = []
        for label in sorted(by_class):
            items = by_class[label]
            rng.shuffle(items)
            chosen.extend(items[:max_per_class])
        return sorted(chosen)

    def _save_crop(self, image: Image.Image, image_path: Path, box: Box, index: int):
        width, height = image.size
        box_w, box_h = box.w * width, box.h * height
        if max(box_w, box_h) < self._min_box_px:
            return None
        side = max(box_w, box_h) * (1 + 2 * self._context)
        left = box.cx * width - side / 2
        top = box.cy * height - side / 2
        crop = image.crop((round(left), round(top), round(left + side), round(top + side)))
        if crop.width > self._max_crop_px:
            crop = crop.resize((self._max_crop_px, self._max_crop_px), Image.LANCZOS)
        name = self._class_map[box.label]
        file_name = f"{name}_{image_path.stem}_{index}.png".replace(" ", "_")
        crop.save(self._output / "images" / file_name)
        return {
            "path": f"images/{file_name}",
            "label": CLASS_NAMES.index(name),
            "label_name": name,
            "group": group_key(image_path.stem),
            "source_image": str(image_path.relative_to(self._source)),
            "box_px": round(max(box_w, box_h), 1),
        }
