"""PyTorch data set of flying-object crops. Author: Mariah Habak."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from dronebird.data.splits import SPLITS


class FlyingObjectCrops(Dataset):
    """Crops listed in ``split_manifest.csv`` for one split (train / val / test)."""

    MANIFEST = "split_manifest.csv"

    def __init__(self, root: str | Path, split: str, transform: Callable | None = None,
                 max_samples: int | None = None, seed: int = 0) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self._root = Path(root)
        manifest_path = self._root / self.MANIFEST
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"{manifest_path} not found: run `python -m dronebird prepare` first")
        table = pd.read_csv(manifest_path)
        table = table[table["split"] == split].reset_index(drop=True)
        if max_samples is not None and len(table) > max_samples:
            table = table.sample(n=max_samples, random_state=seed).reset_index(drop=True)
        self._table = table
        self._split = split
        self._transform = transform

    def __len__(self) -> int:
        return len(self._table)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self._table.iloc[index]
        with Image.open(self._root / row["path"]) as image:
            image = image.convert("RGB")
        if self._transform is not None:
            image = self._transform(image)
        return image, int(row["label"])

    @property
    def split(self) -> str:
        return self._split

    def labels(self) -> list[int]:
        return self._table["label"].astype(int).tolist()

    def paths(self) -> list[str]:
        return [str(self._root / p) for p in self._table["path"]]

    def box_sizes(self) -> list[float]:
        return self._table["box_px"].astype(float).tolist() if "box_px" in self._table else []

    def with_transform(self, transform: Callable | None) -> "FlyingObjectCrops":
        """Same rows, another transform (used for the size-controlled test sets)."""
        clone = object.__new__(FlyingObjectCrops)
        clone._root, clone._split = self._root, self._split
        clone._table, clone._transform = self._table, transform
        return clone
