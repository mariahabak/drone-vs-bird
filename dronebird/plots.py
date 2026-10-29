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
    for size in (16, 24, 32, 48):
        ax.axvline(size, color="k", lw=0.6, ls=":")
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


def plot_distance_examples(image: Image.Image, sizes, input_size: int, path: Path) -> Path:
    """One crop shown as the network sees it at each test size."""
    from dronebird.data.transforms import ShrinkTo
    from torchvision.transforms import functional as TF
    tensor = TF.to_tensor(image.convert("RGB").resize((input_size, input_size)))
    fig, axes = plt.subplots(1, len(sizes), figsize=(1.6 * len(sizes), 1.9))
    for ax, size in zip(np.atleast_1d(axes), sizes):
        shown = ShrinkTo(size)(tensor) if size else tensor
        ax.imshow(shown.permute(1, 2, 0).numpy())
        ax.set_title("full" if not size else f"{size} px", fontsize=8)
        ax.axis("off")
    fig.suptitle("The same crop at each test size", fontsize=9)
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
def plot_size_curve(summary: pd.DataFrame, path: Path, metric: str = "accuracy") -> Path:
    """Mean +/- std over seeds, one line per experiment, x = target size."""
    fig, ax = plt.subplots(figsize=(6, 3.8))
    order = summary["size_order"].drop_duplicates().sort_values()
    labels = summary.drop_duplicates("size_order").sort_values("size_order")["size_px"].astype(str)
    for name, group in summary.groupby("experiment", sort=False):
        group = group.sort_values("size_order")
        ax.errorbar(group["size_order"], group[f"{metric}_mean"] * 100,
                    yerr=group[f"{metric}_std"] * 100, marker="o", capsize=3, label=name,
                    color=COLORS.get(name))
    ax.set_xticks(list(order), [f"{l} px" if l != "full" else "full" for l in labels])
    ax.set_xlabel("target size shown to the model")
    ax.set_ylabel(f"test {metric} (%)")
    ax.set_title("Accuracy as the target shrinks (mean ± std over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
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
