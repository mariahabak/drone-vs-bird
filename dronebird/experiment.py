"""Run an experiment over several seeds, analyse errors and summarise a suite.

Author: Mariah Habak.

The experiment code only uses the ``TargetClassifier`` interface: it never
checks which classifier it holds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dronebird import CLASS_NAMES
from dronebird.config import ExperimentConfig
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.transforms import (DistanceAugment, build_eval_transform,
                                       build_train_transform, denormalize)
from dronebird.evaluation.size_curve import SizeCurveEvaluator
from dronebird.models.base import TargetClassifier
from dronebird.models.registry import build_classifier
from dronebird.plots import plot_loss_curves, plot_prediction_grid, plot_size_curve
from dronebird.seeding import set_seed


class Experiment:
    """Train and test one configuration for every seed in the config."""

    def __init__(self, config: ExperimentConfig) -> None:
        self._config = config
        self._out_dir = Path(config.results_dir) / config.name

    @property
    def out_dir(self) -> Path:
        return self._out_dir

    def run(self) -> pd.DataFrame:
        cfg = self._config
        self._out_dir.mkdir(parents=True, exist_ok=True)
        (self._out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        curves = []
        for seed in cfg.seeds:
            print(f"[{cfg.name}] seed {seed}", flush=True)
            curves.append(self._run_seed(seed))
        result = pd.concat(curves, ignore_index=True)
        result.to_csv(self._out_dir / "size_curve_all_seeds.csv", index=False)
        return result

    # ------------------------------------------------------------------ one seed
    def _run_seed(self, seed: int) -> pd.DataFrame:
        cfg = self._config
        set_seed(seed)
        seed_dir = self._out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)

        distance = DistanceAugment(**{k: v for k, v in cfg.augment.__dict__.items()
                                      if k != "enabled"}) if cfg.augment.enabled else None
        train_set = FlyingObjectCrops(cfg.data_dir, "train",
                                      build_train_transform(cfg.input_size, distance),
                                      max_samples=cfg.max_train_samples, seed=seed)
        val_set = FlyingObjectCrops(cfg.data_dir, "val", build_eval_transform(cfg.input_size))
        # The test set is only touched here, after training, for the final numbers.
        test_set = FlyingObjectCrops(cfg.data_dir, "test")

        classifier = build_classifier(cfg, checkpoint_path=str(seed_dir / "best_weights.pt"))
        history = classifier.fit(train_set, val_set)
        classifier.save(seed_dir / "model.pt", meta={"input_size": cfg.input_size,
                                                     "class_names": list(CLASS_NAMES),
                                                     "seed": seed, "config": cfg.name})
        pd.DataFrame(history).to_csv(seed_dir / "history.csv", index=False)

        evaluator = SizeCurveEvaluator(test_set, cfg.input_size, cfg.eval_sizes,
                                       num_workers=cfg.training.num_workers)
        curve, probabilities = evaluator.evaluate(classifier)
        curve.insert(0, "seed", seed)
        curve.insert(0, "experiment", cfg.name)
        curve.to_csv(seed_dir / "size_curve.csv", index=False)
        print(curve[["size_px", "accuracy", "macro_f1"]].to_string(index=False), flush=True)

        if seed == cfg.seeds[0]:
            ErrorAnalysis(classifier, test_set, cfg.input_size).run(
                probabilities, seed_dir / "errors")
        return curve


class ErrorAnalysis:
    """Saves the wrong predictions (CSV) and a picture of 10 of them with heat maps."""

    def __init__(self, classifier: TargetClassifier, test_set: FlyingObjectCrops,
                 input_size: int, count: int = 10) -> None:
        self._classifier = classifier
        self._test_set = test_set
        self._input_size = input_size
        self._count = count

    def run(self, probabilities: dict[int, np.ndarray], out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        labels = np.asarray(self._test_set.labels())
        paths = self._test_set.paths()
        boxes = self._test_set.box_sizes() or [np.nan] * len(labels)
        for size, probs in probabilities.items():
            tag = f"{size}px" if size else "full"
            predicted = probs.argmax(1)
            wrong = np.flatnonzero(predicted != labels)
            table = pd.DataFrame({
                "path": [paths[i] for i in wrong],
                "true": [CLASS_NAMES[labels[i]] for i in wrong],
                "predicted": [CLASS_NAMES[predicted[i]] for i in wrong],
                "confidence": [float(probs[i].max()) for i in wrong],
                "box_px": [boxes[i] for i in wrong],
                "group_by_hand": "",  # fill in: e.g. tiny, dark sky, bird with spread wings...
            }).sort_values("confidence", ascending=False)
            table.to_csv(out_dir / f"wrong_{tag}.csv", index=False)
            if len(wrong):
                self._figure(wrong, labels, probs, size, out_dir / f"wrong_{tag}.png")

    def _figure(self, wrong, labels, probs, size, path) -> None:
        import torch
        rng = np.random.default_rng(0)
        chosen = rng.choice(wrong, size=min(self._count, len(wrong)), replace=False)
        shown = self._test_set.with_transform(build_eval_transform(self._input_size, size))
        batch = torch.stack([shown[int(i)][0] for i in chosen])
        heatmaps = self._classifier.heatmap(batch)
        images = denormalize(batch).permute(0, 2, 3, 1).numpy()
        titles = [f"{CLASS_NAMES[labels[i]]}→{CLASS_NAMES[probs[i].argmax()]} "
                  f"{probs[i].max():.2f}" for i in chosen]
        tag = f"{size} px" if size else "full size"
        plot_prediction_grid(images, titles, path, heatmaps=heatmaps,
                             suptitle=f"{self._classifier.name}: wrong predictions at {tag} "
                                      "(true→predicted, confidence; heat map below)")


# ---------------------------------------------------------------------- summary
def summarize(configs: list[ExperimentConfig], out_dir: Path,
              hypothesis: dict | None = None) -> pd.DataFrame:
    """Mean ± std over seeds for every experiment, plots, and the hypothesis check."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, histories = [], {}
    for cfg in configs:
        exp_dir = Path(cfg.results_dir) / cfg.name
        curve_file = exp_dir / "size_curve_all_seeds.csv"
        if not curve_file.exists():
            print(f"skip {cfg.name}: no results yet")
            continue
        frames.append(pd.read_csv(curve_file))
        runs = [pd.read_csv(p) for p in sorted(exp_dir.glob("seed_*/history.csv"))
                if p.stat().st_size > 1]
        runs = [r for r in runs if not r.empty]
        if runs:
            histories[cfg.name] = runs
    if not frames:
        raise RuntimeError("No results found: run the experiments first")
    allruns = pd.concat(frames, ignore_index=True)
    allruns["size_px"] = allruns["size_px"].astype(str)
    order = {s: i for i, s in enumerate(["full", "64", "48", "32", "24", "16", "12", "8"])}
    allruns["size_order"] = allruns["size_px"].map(lambda s: order.get(s, 99))
    summary = (allruns.groupby(["experiment", "size_px", "size_order"], sort=False)
               .agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                    macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
                    seeds=("seed", "nunique"))
               .reset_index().fillna({"accuracy_std": 0.0, "macro_f1_std": 0.0}))
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "summary.md").write_text(_markdown_table(summary))
    plot_size_curve(summary, out_dir / "size_curve.png")
    if histories:
        plot_loss_curves(histories, out_dir / "loss_curves.png")
    if hypothesis:
        verdict = check_hypothesis(allruns, **hypothesis)
        (out_dir / "hypothesis.json").write_text(json.dumps(verdict, indent=2))
        print(json.dumps(verdict, indent=2))
    print(_markdown_table(summary))
    return summary


def _markdown_table(summary: pd.DataFrame) -> str:
    sizes = summary.drop_duplicates("size_px").sort_values("size_order")["size_px"].tolist()
    header = "| Experiment | " + " | ".join(f"{s} px" if s != "full" else "full" for s in sizes) + " |"
    lines = [header, "|" + " --- |" * (len(sizes) + 1)]
    for name, group in summary.groupby("experiment", sort=False):
        cells = []
        for size in sizes:
            row = group[group["size_px"] == size]
            cells.append("" if row.empty else
                         f"{row['accuracy_mean'].iloc[0]*100:.1f} ± {row['accuracy_std'].iloc[0]*100:.1f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "Test accuracy (%), mean ± std over seeds\n\n" + "\n".join(lines) + "\n"


def check_hypothesis(allruns: pd.DataFrame, treatment: str, control: str,
                     small_sizes=(16, 24), min_gain_points: float = 5.0,
                     max_full_loss_points: float = 1.0) -> dict:
    """The result written in the proposal *before* the experiments."""
    def mean_acc(name: str, sizes) -> float:
        rows = allruns[(allruns["experiment"] == name) & (allruns["size_px"].isin(sizes))]
        return float(rows.groupby("seed")["accuracy"].mean().mean() * 100)

    small = [str(s) for s in small_sizes]
    gain_small = mean_acc(treatment, small) - mean_acc(control, small)
    loss_full = mean_acc(control, ["full"]) - mean_acc(treatment, ["full"])
    return {
        "rule": (f"{treatment} beats {control} by >= {min_gain_points} points on "
                 f"{'/'.join(small)} px and loses <= {max_full_loss_points} point at full size"),
        "gain_on_small_targets_points": round(gain_small, 2),
        "loss_at_full_size_points": round(loss_full, 2),
        "supported": bool(gain_small >= min_gain_points and loss_full <= max_full_loss_points),
    }
