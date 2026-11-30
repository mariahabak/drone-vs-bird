"""Turn the YOLO-format "Bird vs Drone" frames into labelled object crops.

Author: Mariah Habak.

The public data set gives 640x640 frames with YOLO boxes (``class cx cy w h``,
relative) or polygons. Every labelled object is cut out of its frame with
**tensor slicing** and saved as a PNG; the exact recipe is in
``dronebird/data/pipeline.py``. Each crop keeps:

* ``video``: best guess of the source video / picture, from the file name;
* ``pool``:  ``subset`` (the balanced subset) or ``small_extra`` (extra frames
  whose objects are all naturally small, for the real small-target test set);
* ``box_px``: the object's longest side in the original frame, in pixels.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from dronebird import CLASS_NAMES
from dronebird.data.duplicates import NearDuplicateFinder
from dronebird.data.pipeline import CROP_FACTOR, MAX_STORED_CROP_PX, resize

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
SMALL_TARGET_PX = 48  # "naturally small": longest box side below this, in the original frame

# Roboflow exports add ".rf.<hash>" and keep augmented copies of the same
# picture under the same prefix: "frame_12_jpg.rf.ab12.jpg".
_ROBOFLOW = re.compile(r"(_jpg|_jpeg|_png)?\.rf\.[0-9a-f]+$", re.IGNORECASE)
# Trailing frame numbers: "video3_frame_0042" -> "video3_frame".
_TRAILING_NUMBER = re.compile(r"[\s_\-()]*\d+\)?$")


def group_key(stem: str) -> str:
    """Best guess of the source a frame comes from.

    Frames of one video, or augmented copies of one picture, get the same key.
    When nothing can be traced the frame is its own group (the near-duplicate
    search then catches look-alike frames).
    """
    base = _ROBOFLOW.sub("", stem)
    if base != stem:  # Roboflow copy: the prefix identifies the source picture
        return base.lower()
    trimmed = _TRAILING_NUMBER.sub("", base)
    # Names such as "BT (12)" carry only a counter: they cannot be traced.
    if len(trimmed) <= 3:
        return base.lower()
    return trimmed.lower()


def group_frames_by_video(frames: list[str]) -> dict[str, list[str]]:
    """Dictionary: traced source video -> its frames."""
    videos: dict[str, list[str]] = {}
    for frame in frames:
        videos.setdefault(group_key(Path(frame).stem), []).append(frame)
    return videos


@dataclass(frozen=True)
class Box:
    """One YOLO box, relative coordinates."""

    label: int
    cx: float
    cy: float
    w: float
    h: float

    def longest_side_px(self, width: int, height: int) -> float:
        return max(self.w * width, self.h * height)


def crop_window(box: Box, width: int, height: int) -> tuple[int, int, int]:
    """``(top, left, side)`` of the square crop window, kept inside the frame."""
    side = int(round(CROP_FACTOR * box.longest_side_px(width, height)))
    side = max(2, min(side, width, height))
    left = int(round(box.cx * width - side / 2))
    top = int(round(box.cy * height - side / 2))
    left = min(max(left, 0), width - side)   # shift back inside the frame
    top = min(max(top, 0), height - side)
    return top, left, side


def cut_crop(frame: torch.Tensor, box: Box) -> torch.Tensor:
    """Cut the object out of a ``(3, H, W)`` frame with slicing -> ``(3, s, s)``."""
    _, height, width = frame.shape
    top, left, side = crop_window(box, width, height)
    return frame[:, top:top + side, left:left + side]


class YoloCropExtractor:
    """Reads a YOLO data set folder and writes square object crops."""

    def __init__(self, source_dir: str | Path, output_dir: str | Path,
                 class_map: dict[int, str], min_box_px: int = 10) -> None:
        self._source = Path(source_dir)
        self._output = Path(output_dir)
        self._class_map = dict(class_map)
        self._min_box_px = min_box_px
        self._fingerprints: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name in self._class_map.values():
            if name not in CLASS_NAMES:
                raise ValueError(f"Unknown class name {name!r}; expected {CLASS_NAMES}")

    # ------------------------------------------------------------ reading
    def find_pairs(self) -> dict[str, Path]:
        """Dictionary: frame (relative path) -> its label file."""
        pairs: dict[str, Path] = {}
        for image in sorted(self._source.rglob("*")):
            if image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = self._label_path(image)
            if label is not None and label.exists():
                pairs[image.relative_to(self._source).as_posix()] = label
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
            elif len(coords) >= 6 and len(coords) % 2 == 0:  # polygon: x1 y1 x2 y2 ...
                xs, ys = coords[0::2], coords[1::2]
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                w, h = max(xs) - min(xs), max(ys) - min(ys)
            else:
                continue
            boxes.append(Box(label, cx, cy, w, h))
        return boxes

    def read_all_boxes(self, pairs: dict[str, Path]) -> dict[str, list[Box]]:
        """Dictionary: frame -> list of its boxes (frames without a usable box are dropped)."""
        boxes = {frame: self.read_boxes(label) for frame, label in pairs.items()}
        return {frame: found for frame, found in boxes.items() if found}

    # ---------------------------------------------------------- selection
    def select_frames(self, boxes: dict[str, list[Box]], max_per_class: int | None,
                      small_per_class: int = 0, seed: int = 0) -> dict[str, str]:
        """Dictionary: chosen frame -> pool (``subset`` or ``small_extra``).

        Only frames showing a single class are used, so the subset is balanced.
        """
        by_class: dict[int, list[str]] = {}
        for frame, found in boxes.items():
            labels = {box.label for box in found}
            if len(labels) == 1:
                by_class.setdefault(labels.pop(), []).append(frame)
        rng = random.Random(seed)
        chosen: dict[str, str] = {}
        leftovers: dict[int, list[str]] = {}
        for label in sorted(by_class):
            frames = sorted(by_class[label])
            rng.shuffle(frames)
            limit = len(frames) if max_per_class is None else max_per_class
            for frame in frames[:limit]:
                chosen[frame] = "subset"
            leftovers[label] = frames[limit:]
        # extra small targets only from videos the subset does not use (no leak, no pull)
        subset_videos = {group_key(Path(f).stem) for f in chosen}
        for label in sorted(leftovers):
            taken = 0
            for frame in leftovers[label]:
                if taken >= small_per_class:
                    break
                if group_key(Path(frame).stem) in subset_videos:
                    continue
                if self._all_boxes_small(frame, boxes[frame]):
                    chosen[frame] = "small_extra"
                    taken += 1
        return dict(sorted(chosen.items()))

    def _all_boxes_small(self, frame: str, found: list[Box]) -> bool:
        with Image.open(self._source / frame) as image:  # reads the header only
            width, height = image.size
        return all(self._min_box_px <= box.longest_side_px(width, height) < SMALL_TARGET_PX
                   for box in found)

    # ---------------------------------------------------------- cutting
    def extract(self, frames: dict[str, str], boxes: dict[str, list[Box]]) -> pd.DataFrame:
        """Cut the crops of the chosen frames; returns the manifest (also saved as CSV)."""
        if not frames:
            raise FileNotFoundError(f"No usable YOLO image/label pairs found in {self._source}")
        (self._output / "images").mkdir(parents=True, exist_ok=True)
        rows = []
        for frame_name, pool in frames.items():
            with Image.open(self._source / frame_name) as image:
                frame = TF.pil_to_tensor(image.convert("RGB"))       # uint8 (3, H, W)
            for index, box in enumerate(boxes[frame_name]):
                row = self._save_crop(frame, frame_name, pool, box, index)
                if row is not None:
                    rows.append(row)
        manifest = pd.DataFrame(rows)
        if manifest.empty:
            raise RuntimeError("No crops were extracted; check class_map and min_box_px.")
        manifest.to_csv(self._output / "manifest.csv", index=False)
        return manifest

    def _save_crop(self, frame: torch.Tensor, frame_name: str, pool: str, box: Box,
                   index: int) -> dict | None:
        _, height, width = frame.shape
        box_px = box.longest_side_px(width, height)
        if box_px < self._min_box_px:
            return None
        crop = cut_crop(frame, box)                                   # uint8 (3, s, s)
        crop_px = crop.shape[-1]
        if crop_px > MAX_STORED_CROP_PX:
            crop = (resize(crop.float() / 255, MAX_STORED_CROP_PX, "area") * 255).round().to(torch.uint8)
        name = self._class_map[box.label]
        stem = Path(frame_name).stem
        file_name = re.sub(r"[^\w.-]", "_", f"{name}_{stem}_{index}.png")
        TF.to_pil_image(crop).save(self._output / "images" / file_name)
        path = f"images/{file_name}"
        self._fingerprints[path] = NearDuplicateFinder.fingerprint(crop)
        return {
            "path": path,
            "label": CLASS_NAMES.index(name),
            "label_name": name,
            "frame": frame_name,
            "video": group_key(stem),
            "pool": pool,
            "box_px": round(box_px, 1),
            "box_w_px": round(box.w * width, 1),
            "box_h_px": round(box.h * height, 1),
            "crop_px": crop_px,
            "stored_px": crop.shape[-1],
        }

    def fingerprints(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Dictionary: crop path -> (hash bits, thumbnail), for the near-duplicate search."""
        return dict(self._fingerprints)
