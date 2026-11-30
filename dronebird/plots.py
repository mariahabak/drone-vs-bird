"""All figures of the project (matplotlib). Author: Mariah Habak."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from dronebird import CLASS_NAMES  # noqa: E402

COLORS = {"majority": "#9a9a9a", "small_cnn": "#e08a2c", "resnet18_plain": "#3b6fb6",
          "resnet18_distance": "#c0392b"}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- data (C2)
def plot_class_balance(manifest: pd.DataFrame, path: Path) -> Path:
    table = manifest.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    table = table.reindex(["train", "val", "test"])
    fig, ax = plt.subplots(figsize=(5, 3.2))
    table.plot.bar(ax=ax, color=["#4c9a2a", "#3b6fb6"], rot=0)
    ax.set_ylabel("number of crops")
    ax.set_title("Crops per split and class")
    for container in ax.containers:
        ax.bar_label(container, fontsize=7)
    return _save(fig, path)


def plot_box_sizes(manifest: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5, 3.2))
    bins = np.logspace(np.log10(max(manifest["box_px"].min(), 4)),
                       np.log10(manifest["box_px"].max() + 1), 30)
    for name, colour in zip(CLASS_NAMES, ["#4c9a2a", "#3b6fb6"]):
        ax.hist(manifest.loc[manifest["label_name"] == name, "box_px"], bins=bins, alpha=0.6,
                label=name, color=colour)
    ax.set_xscale("log")
    for size in (16, 24, 32):
        ax.axvline(size, color="k", lw=0.6, ls=":")
    ax.axvline(48, color="#c0392b", lw=1.0, ls="--", label="< 48 px: real small-target test")
    ax.set_xlabel("object size in the original frame (px, longest side)")
    ax.set_ylabel("crops")
    ax.set_title("Most objects are large: few are really far away")
    ax.legend()
    return _save(fig, path)


def plot_sample_grid(manifest: pd.DataFrame, root: Path, path: Path, per_class: int = 8,
                     seed: int = 0) -> Path:
    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(per_class * 1.2, 2.8))
    for row, name in enumerate(CLASS_NAMES):
        subset = manifest[manifest["label_name"] == name]
        sample = subset.sample(n=min(per_class, len(subset)), random_state=seed)
        for col in range(per_class):
            ax = axes[row, col]
            ax.axis("off")
            if col < len(sample):
                ax.imshow(Image.open(root / sample.iloc[col]["path"]).convert("RGB"))
        axes[row, 0].set_title(name, loc="left", fontsize=9)
    fig.suptitle("Sample crops", fontsize=10)
    return _save(fig, path)


def plot_degradation_examples(image: Image.Image, sizes, input_size: int, path: Path,
                              seed: int = 0) -> Path:
    """One crop as the network sees it: training augmentation vs the two test recipes."""
    import random

    import torch

    from dronebird.data.augmentations import DistanceAugment, make_test_degradation
    from dronebird.data.pipeline import CropPipeline, resize
    pipeline = CropPipeline(input_size)
    crop = pipeline.to_tensor(image)
    rows = {"train: DistanceAugment": None, "test: area_jpeg": "area_jpeg",
            "test: nearest_shot": "nearest_shot"}
    fig, axes = plt.subplots(len(rows), len(sizes) + 1,
                             figsize=(1.5 * (len(sizes) + 1), 1.6 * len(rows) + 0.4), squeeze=False)
    random.seed(seed)
    torch.manual_seed(seed)
    for r, (title, recipe) in enumerate(rows.items()):
        for c, size in enumerate((0, *sizes)):
            if not size:
                shown = resize(crop, input_size)
            elif recipe is None:  # one random draw of the training augmentation at this size
                augment = DistanceAugment(probability=1.0, min_size=size, max_size=size)
                shown = augment(resize(crop, input_size))
            else:
                shown = make_test_degradation(recipe, size)(crop)
            shown = pipeline.denormalize(pipeline.to_network_input(shown))
            ax = axes[r, c]
            ax.imshow(shown.permute(1, 2, 0).numpy())
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title("full" if not size else f"object {size} px", fontsize=8)
            if c == 0:
                ax.set_ylabel(title, fontsize=7)
    fig.suptitle("Training and test degradations are different recipes", fontsize=9)
    return _save(fig, path)


def plot_duplicate_pairs(pairs, root: Path, path: Path, count: int = 8, seed: int = 0) -> Path:
    """Some of the near-duplicate pairs found (top and bottom rows)."""
    import random
    chosen = random.Random(seed).sample(list(pairs), min(count, len(pairs))) if pairs else []
    columns = max(len(chosen), 1)
    fig, axes = plt.subplots(2, columns, figsize=(1.4 * columns, 3.0), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for col, (a, b) in enumerate(chosen):
        axes[0, col].imshow(Image.open(root / a).convert("RGB"))
        axes[1, col].imshow(Image.open(root / b).convert("RGB"))
    fig.suptitle(f"Near-duplicate pairs found: {len(pairs)} (each column is one pair)", fontsize=9)
    return _save(fig, path)


def plot_label_check_page(rows: pd.DataFrame, root: Path, first_number: int, path: Path,
                          columns: int = 10) -> Path:
    """A numbered page of crops with their labels, to check by hand."""
    count = len(rows)
    lines = max(1, -(-count // columns))
    fig, axes = plt.subplots(lines, columns, figsize=(1.3 * columns, 1.5 * lines), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (_, row) in enumerate(rows.iterrows()):
        ax = axes[k // columns, k % columns]
        ax.imshow(Image.open(root / row["path"]).convert("RGB"))
        ax.set_title(f"{first_number + k}: {row['label_name']}", fontsize=7)
    return _save(fig, path)


# ---------------------------------------------------------------- training
def plot_loss_curves(histories: dict[str, list[pd.DataFrame]], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, runs in histories.items():
        colour = COLORS.get(name)
        for i, history in enumerate(runs):
            label = name if i == 0 else None
            axes[0].plot(history["epoch"], history["train_loss"], color=colour, alpha=0.35, ls="--")
            axes[0].plot(history["epoch"], history["val_loss"], color=colour, label=label)
            axes[1].plot(history["epoch"], history["val_acc"], color=colour, label=label)
    axes[0].set_title("Loss (dashed: train, solid: validation)")
    axes[1].set_title("Validation accuracy")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(fontsize=8)
    return _save(fig, path)


# ---------------------------------------------------------------- results
def plot_size_curves(store, path: Path, metric: str = "accuracy") -> Path:
    """One panel per test set: mean +/- std over seeds, one line per experiment."""
    from dronebird.evaluation.results import size_rank
    test_sets = store.test_sets()
    fig, axes = plt.subplots(1, len(test_sets), figsize=(4.6 * len(test_sets), 3.8), squeeze=False)
    for ax, test_set in zip(axes[0], test_sets):
        sizes = store.sizes(test_set)
        for experiment in store.experiments():
            curve = store.curve(experiment, test_set, metric)
            xs = [i for i, s in enumerate(sizes) if curve[s][2] > 0]
            ax.errorbar(xs, [curve[sizes[i]][0] * 100 for i in xs],
                        yerr=[curve[sizes[i]][1] * 100 for i in xs], marker="o", capsize=3,
                        label=experiment, color=COLORS.get(experiment))
        ax.set_xticks(range(len(sizes)),
                      [s if s in ("full", "all") else f"{s} px" for s in sizes])
        ax.set_title(test_set, fontsize=9)
        ax.set_xlabel("object size" + (" in the original frame" if test_set == "real_small"
                                       else " shown to the model"))
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel(f"test {metric.replace('_', ' ')} (%)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Test {metric.replace('_', ' ')} as the target shrinks (mean ± std over seeds)",
                 fontsize=10)
    return _save(fig, path)


def plot_prediction_grid(images, titles, path: Path, heatmaps=None, suptitle: str = "") -> Path:
    """Images (and optional Grad-CAM overlays underneath)."""
    count = len(images)
    rows = 2 if heatmaps is not None else 1
    fig, axes = plt.subplots(rows, max(count, 1), figsize=(1.6 * max(count, 1), 2.0 * rows + 0.3),
                             squeeze=False)
    for col in range(max(count, 1)):
        for row in range(rows):
            axes[row, col].axis("off")
        if col >= count:
            continue
        axes[0, col].imshow(images[col])
        axes[0, col].set_title(titles[col], fontsize=6.5)
        if heatmaps is not None:
            axes[1, col].imshow(images[col])
            axes[1, col].imshow(heatmaps[col], cmap="jet", alpha=0.45, vmin=0, vmax=1)
    if suptitle:
        fig.suptitle(suptitle, fontsize=9)
    return _save(fig, path)
