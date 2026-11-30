"""Find near-duplicate crops so that they always land in the same split.

Author: Mariah Habak.

Frames of one video look almost identical, and the file names do not always
tell which video a frame comes from. Each crop is reduced to two small
"downscaled images", and two crops are **near-duplicates** when both agree:

1. *shape*: the crop in grey, shrunk to 16 x 16 by area averaging, minus its
   mean and divided by its norm (256 values). The dot product of two such
   vectors is their correlation; it must be >= ``min_correlation`` (0.95).
   It ignores brightness and contrast changes.
2. *colour*: the crop shrunk to 8 x 8 in colour (3 x 8 x 8 = 192 values in
   [0, 1]); the mean absolute difference must be <= ``max_colour_diff`` (0.035).
   It stops two different crops with a similar outline from being merged.

(A 64-bit difference hash was tried first: on smooth sky crops 12-19 of its
bits flipped between a frame and its re-encoded copy, so it missed most copies.)
All comparisons are done in blocks with tensor operations: a matrix product for
the correlations and ``torch.cdist`` for the colour distances.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

_GREY = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)


class DisjointSets:
    """Union-find over string keys, stored in dictionaries."""

    def __init__(self, keys=()) -> None:
        self._parent: dict[str, str] = {}
        for key in keys:
            self.add(key)

    def add(self, key: str) -> None:
        self._parent.setdefault(key, key)

    def find(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[key] != root:  # path compression
            self._parent[key], key = root, self._parent[key]
        return root

    def union(self, a: str, b: str) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            # the smaller name becomes the root, so the result does not depend on order
            low, high = sorted((root_a, root_b))
            self._parent[high] = low

    def groups(self) -> dict[str, list[str]]:
        """Dictionary: group root -> members."""
        members: dict[str, list[str]] = {}
        for key in self._parent:
            members.setdefault(self.find(key), []).append(key)
        return members

    def mapping(self) -> dict[str, str]:
        """Dictionary: key -> its group root."""
        return {key: self.find(key) for key in self._parent}


class NearDuplicateFinder:
    """Fingerprints crops and links the near-identical ones."""

    def __init__(self, min_correlation: float = 0.95, max_colour_diff: float = 0.035,
                 block: int = 512) -> None:
        self._min_correlation = min_correlation
        self._max_colour_diff = max_colour_diff
        self._block = block

    @staticmethod
    def fingerprint(crop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(3, H, W)`` crop (uint8 or float) -> (256-value shape vector, 192-value colour thumbnail)."""
        image = crop.float() / 255.0 if crop.dtype == torch.uint8 else crop.float()
        grey = (image * _GREY).sum(dim=0)[None, None]                       # (1, 1, H, W)
        shape = F.interpolate(grey, size=(16, 16), mode="area").flatten()   # (256,)
        shape = shape - shape.mean()
        shape = shape / shape.norm().clamp(min=1e-6)                        # unit length
        colour = F.interpolate(image[None], size=(8, 8), mode="area").flatten()  # (192,)
        return shape, colour

    def find_pairs(self, shapes: torch.Tensor, colours: torch.Tensor) -> list[tuple[int, int]]:
        """All index pairs ``(i, j)``, ``i < j``, that pass both tests.

        ``shapes``: ``(N, 256)`` unit vectors, ``colours``: ``(N, 192)``.
        """
        count = shapes.shape[0]
        pairs: list[tuple[int, int]] = []
        for start in range(0, count, self._block):
            stop = min(start + self._block, count)
            correlation = shapes[start:stop] @ shapes.T                     # (b, N)
            colour_diff = torch.cdist(colours[start:stop], colours, p=1) / colours.shape[1]
            close = (correlation >= self._min_correlation) & (colour_diff <= self._max_colour_diff)
            rows, cols = close.nonzero(as_tuple=True)
            rows = rows + start
            keep = rows < cols
            pairs.extend(zip(rows[keep].tolist(), cols[keep].tolist()))
        return pairs

    def group(self, fingerprints: dict[str, tuple[torch.Tensor, torch.Tensor]]
              ) -> tuple[dict[str, str], list[tuple[str, str]]]:
        """Returns (crop -> near-duplicate group, list of duplicate pairs)."""
        keys = sorted(fingerprints)
        sets = DisjointSets(keys)
        if not keys:
            return {}, []
        shapes = torch.stack([fingerprints[k][0] for k in keys])
        colours = torch.stack([fingerprints[k][1] for k in keys])
        pairs = [(keys[i], keys[j]) for i, j in self.find_pairs(shapes, colours)]
        for a, b in pairs:
            sets.union(a, b)
        return sets.mapping(), pairs

    def settings(self) -> dict:
        return {"min_correlation": self._min_correlation, "max_colour_diff": self._max_colour_diff}
