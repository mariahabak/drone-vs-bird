"""Train / validation / test split made once, with a fixed seed, before training.

Author: Mariah Habak. Whole groups (same source video or picture) go to one
side only, so near-identical frames cannot leak from training into testing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SPLITS = ("train", "val", "test")


def group_split(manifest: pd.DataFrame, fractions=(0.70, 0.15, 0.15), seed: int = 42,
                group_column: str = "group", label_column: str = "label") -> pd.DataFrame:
    """Return a copy of the manifest with a ``split`` column.

    Groups are shuffled per class and assigned greedily so that each split
    gets close to its fraction of *crops* for every class.
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1")
    rng = np.random.default_rng(seed)
    result = manifest.copy()
    # A group is assigned with the class of its majority label.
    group_label = result.groupby(group_column)[label_column].agg(lambda s: s.mode().iloc[0])
    group_size = result.groupby(group_column).size()
    assignment: dict[str, str] = {}
    for label in sorted(group_label.unique()):
        groups = np.array(sorted(group_label[group_label == label].index))
        rng.shuffle(groups)
        total = group_size[groups].sum()
        targets = np.array(fractions) * total
        filled = np.zeros(3)
        for group in groups:
            # put the group where the remaining need is largest
            need = (targets - filled) / np.maximum(targets, 1e-9)
            choice = int(np.argmax(need))
            filled[choice] += group_size[group]
            assignment[group] = SPLITS[choice]
    result["split"] = result[group_column].map(assignment)
    return result


def check_no_leak(manifest: pd.DataFrame, group_column: str = "group") -> bool:
    """True when every group sits in exactly one split."""
    return bool((manifest.groupby(group_column)["split"].nunique() == 1).all())
