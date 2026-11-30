"""Train / validation / test split made once, with a fixed seed, before training.

Author: Mariah Habak.

A crop's final ``group`` joins everything that must stay together: crops of the
same frame, frames of the same traced video, and near-duplicate crops. Whole
groups go to one split only. Groups that contain a ``small_extra`` frame (the
naturally small targets added for the real small-target test) all go to the
test split.
"""
from __future__ import annotations

import random

import pandas as pd

from dronebird.data.duplicates import DisjointSets

SPLITS = ("train", "val", "test")
LEAK_COLUMNS = ("frame", "video", "dup_group", "group")


def merge_groups(manifest: pd.DataFrame, duplicate_of: dict[str, str]) -> pd.DataFrame:
    """Add ``dup_group`` and the final ``group`` columns.

    ``duplicate_of``: crop path -> near-duplicate group (from ``NearDuplicateFinder``).
    """
    result = manifest.copy()
    paths = result["path"].tolist()
    # near-duplicate groups also join the crops of one frame
    dup_sets = DisjointSets(paths)
    first_of_frame: dict[str, str] = {}
    for path, frame in zip(paths, result["frame"]):
        dup_sets.union(path, first_of_frame.setdefault(frame, path))
        dup_sets.union(path, duplicate_of.get(path, path))
    result["dup_group"] = [dup_sets.find(p) for p in paths]
    # final group: near-duplicate group + traced video
    final = DisjointSets(paths)
    first_of_key: dict[str, str] = {}
    for path, video, dup in zip(paths, result["video"], result["dup_group"]):
        final.union(path, first_of_key.setdefault("video:" + video, path))
        final.union(path, first_of_key.setdefault("dup:" + dup, path))
    result["group"] = [final.find(p) for p in paths]
    return result


def drop_linked_extras(manifest: pd.DataFrame, extra_pool: str = "small_extra"
                       ) -> tuple[pd.DataFrame, int]:
    """Drop extra small-target crops whose group also holds subset crops.

    Such a crop is a near-duplicate of (or shares a video with) a training
    candidate; keeping it would either leak or drag subset frames into the test
    split. Returns the cleaned manifest and the number of crops dropped.
    """
    if "pool" not in manifest:
        return manifest, 0
    subset_groups = set(manifest.loc[manifest["pool"] != extra_pool, "group"])
    linked = (manifest["pool"] == extra_pool) & manifest["group"].isin(subset_groups)
    return manifest[~linked].reset_index(drop=True), int(linked.sum())


def group_split(manifest: pd.DataFrame, fractions=(0.70, 0.15, 0.15), seed: int = 42,
                group_column: str = "group", label_column: str = "label",
                forced_test_pool: str = "small_extra") -> pd.DataFrame:
    """Return a copy of the manifest with a ``split`` column.

    Groups are shuffled per class and assigned greedily so that each split
    gets close to its fraction of crops for every class.
    """
    if abs(sum(fractions) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1")
    rng = random.Random(seed)
    sizes: dict[str, int] = {}
    labels: dict[str, list[int]] = {}
    forced: set[str] = set()
    pools = manifest["pool"] if "pool" in manifest else ["subset"] * len(manifest)
    for group, label, pool in zip(manifest[group_column], manifest[label_column], pools):
        sizes[group] = sizes.get(group, 0) + 1
        labels.setdefault(group, []).append(int(label))
        if pool == forced_test_pool:
            forced.add(group)

    assignment: dict[str, str] = {group: "test" for group in forced}
    by_class: dict[int, list[str]] = {}
    for group, group_labels in labels.items():
        if group not in forced:
            majority = max(set(group_labels), key=lambda l: (group_labels.count(l), -l))
            by_class.setdefault(majority, []).append(group)
    for label in sorted(by_class):
        groups = sorted(by_class[label])
        rng.shuffle(groups)
        total = sum(sizes[g] for g in groups)
        targets = [f * total for f in fractions]
        filled = [0.0, 0.0, 0.0]
        for group in groups:
            # put the group where the remaining need is largest
            need = [(t - f) / max(t, 1e-9) for t, f in zip(targets, filled)]
            choice = need.index(max(need))
            filled[choice] += sizes[group]
            assignment[group] = SPLITS[choice]
    result = manifest.copy()
    result["split"] = result[group_column].map(assignment)
    return result


def find_leaks(manifest: pd.DataFrame, columns=LEAK_COLUMNS) -> dict[str, set[str]]:
    """For each column, the values found in more than one split (empty = no leak).

    Built with one set per split and set intersections.
    """
    leaks: dict[str, set[str]] = {}
    for column in columns:
        if column not in manifest:
            continue
        per_split: dict[str, set[str]] = {
            split: set(manifest.loc[manifest["split"] == split, column]) for split in SPLITS}
        shared = (per_split["train"] & per_split["val"]) | (per_split["train"] & per_split["test"]) \
            | (per_split["val"] & per_split["test"])
        leaks[column] = shared
    return leaks


def check_no_leak(manifest: pd.DataFrame, columns=LEAK_COLUMNS) -> bool:
    """True when no frame, video, near-duplicate group or group appears in two splits."""
    return not any(find_leaks(manifest, columns).values())
