"""Run an experiment over several seeds, analyse errors and summarise a suite.

Author: Mariah Habak.

The experiment code only uses the ``TargetClassifier`` interface: it never
checks which classifier it holds.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd
import torch

from dronebird import CLASS_NAMES
from dronebird.config import ExperimentConfig
from dronebird.data.augmentations import DistanceAugment
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.pipeline import CropPipeline
from dronebird.evaluation.results import ResultStore, check_hypothesis, size_rank
from dronebird.evaluation.size_curve import Evaluator
from dronebird.models.base import TargetClassifier
from dronebird.models.registry import build_classifier
from dronebird.plots import plot_loss_curves, plot_prediction_grid, plot_size_curves
from dronebird.seeding import set_seed

RESULTS_FILE = "results.json"


class Experiment:
    """Train and test one configuration for every seed in the config."""

    def __init__(self, config: ExperimentConfig) -> None:
        self._config = config
        self._out_dir = Path(config.results_dir) / config.name
        self._pipeline = CropPipeline(config.input_size)

    @property
    def out_dir(self) -> Path:
        return self._out_dir

    def run(self) -> ResultStore:
        cfg = self._config
        self._out_dir.mkdir(parents=True, exist_ok=True)
        (self._out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
        distance = self._distance_augment()
        (self._out_dir / "recipes.txt").write_text(
            "train: " + (distance.recipe() if distance else "no distance augmentation") + "\n")
        evaluator = Evaluator(cfg.data_dir, self._pipeline, cfg.eval_sizes, cfg.test_degradations,
                              num_workers=cfg.training.num_workers)
        store = ResultStore()
        for seed in cfg.seeds:
            print(f"[{cfg.name}] seed {seed}", flush=True)
            store.merge(self._run_seed(seed, distance, evaluator))
        store.save_json(self._out_dir / RESULTS_FILE)
        return store

    def _distance_augment(self) -> DistanceAugment | None:
        settings = self._config.augment
        if not settings.enabled:
            return None
        return DistanceAugment(settings.probability, settings.min_size, settings.max_size,
                               settings.max_blur_sigma, settings.max_noise_std)

    def _run_seed(self, seed: int, distance: DistanceAugment | None,
                  evaluator: Evaluator) -> ResultStore:
        cfg = self._config
        set_seed(seed)
        seed_dir = self._out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        train_set = FlyingObjectCrops(cfg.data_dir, "train", self._pipeline.train_transform(distance),
                                      max_samples=cfg.max_train_samples, seed=seed)
        val_set = FlyingObjectCrops(cfg.data_dir, "val", self._pipeline.eval_transform())

        classifier = build_classifier(cfg, checkpoint_path=str(seed_dir / "best_weights.pt"))
        history = classifier.fit(train_set, val_set)
        classifier.save(seed_dir / "model.pt", meta={"input_size": cfg.input_size,
                                                     "class_names": list(CLASS_NAMES),
                                                     "seed": seed, "config": cfg.name})
        pd.DataFrame(history).to_csv(seed_dir / "history.csv", index=False)

        # The test sets are only touched here, after training, for the final numbers.
        store, probabilities = evaluator.evaluate(classifier, cfg.name, seed)
        for test_set in store.test_sets():
            line = "  ".join(f"{size}: {mean * 100:.1f}" for size, (mean, _, _)
                             in store.curve(cfg.name, test_set).items())
            print(f"  {test_set:<22} acc  {line}", flush=True)
        if seed == cfg.seeds[0]:
            ErrorAnalysis(classifier, self._pipeline).run(
                evaluator.test_sets(), probabilities, seed_dir / "errors")
        return store


class ErrorAnalysis:
    """Wrong predictions as CSV files, and pictures of some of them with Grad-CAM maps."""

    SHOWN = (("synthetic_area_jpeg", "full"), ("synthetic_area_jpeg", "24"),
             ("synthetic_area_jpeg", "16"), ("real_small", "all"))

    def __init__(self, classifier: TargetClassifier, pipeline: CropPipeline, count: int = 10) -> None:
        self._classifier = classifier
        self._pipeline = pipeline
        self._count = count

    def run(self, test_sets: dict[str, dict[str, FlyingObjectCrops]],
            probabilities: dict[tuple[str, str], torch.Tensor], out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        for (test_set, size), probs in probabilities.items():
            data = test_sets[test_set][size]
            labels = torch.tensor(data.labels())
            predicted = probs.argmax(dim=1)
            wrong = (predicted != labels).nonzero(as_tuple=True)[0]
            confidence = probs.max(dim=1).values
            order = wrong[confidence[wrong].argsort(descending=True)]  # most confident first
            paths, boxes = data.paths(), data.box_sizes()
            tag = f"{test_set}_{size}"
            with open(out_dir / f"wrong_{tag}.csv", "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                writer.writerow(["path", "true", "predicted", "confidence", "box_px", "group_by_hand"])
                for i in order.tolist():  # group_by_hand: fill in, e.g. tiny, dark sky, spread wings
                    writer.writerow([paths[i], CLASS_NAMES[labels[i]], CLASS_NAMES[predicted[i]],
                                     f"{confidence[i]:.3f}", boxes[i] if boxes else "", ""])
            if (test_set, size) in self.SHOWN and len(order):
                self._figure(data, order[:self._count], labels, probs, test_set, size,
                             out_dir / f"wrong_{tag}.png")

    def _figure(self, data, chosen, labels, probs, test_set, size, path) -> None:
        batch = torch.stack([data[int(i)][0] for i in chosen])
        heatmaps = self._classifier.heatmap(batch)
        images = self._pipeline.denormalize(batch).permute(0, 2, 3, 1)
        titles = [f"{CLASS_NAMES[labels[i]]}→{CLASS_NAMES[probs[i].argmax()]} "
                  f"{probs[i].max():.2f}" for i in chosen.tolist()]
        where = f"{size} px" if size not in ("full", "all") else size
        plot_prediction_grid(images.numpy(), titles, path, heatmaps=heatmaps.numpy(),
                             suptitle=f"{self._classifier.name}: wrong predictions, {test_set} "
                                      f"{where} (true→predicted, confidence; Grad-CAM below)")


# ---------------------------------------------------------------------- summary
def load_results(configs: list[ExperimentConfig]) -> ResultStore:
    store = ResultStore()
    for cfg in configs:
        path = Path(cfg.results_dir) / cfg.name / RESULTS_FILE
        if path.exists():
            store.merge(ResultStore.load_json(path))
        else:
            print(f"skip {cfg.name}: no results yet")
    return store


def results_table(store: ResultStore, test_set: str, metric: str) -> str:
    """Markdown table: one row per experiment, one column per size, mean ± std over seeds."""
    sizes = store.sizes(test_set)
    header = "| Experiment | " + " | ".join(s if s in ("full", "all") else f"{s} px"
                                             for s in sizes) + " |"
    lines = [header, "|" + " --- |" * (len(sizes) + 1)]
    for experiment in store.experiments():
        cells = []
        for size in sizes:
            mean, std, seeds = store.mean_std(experiment, test_set, size, metric)
            cells.append("–" if seeds == 0 else f"{mean * 100:.1f} ± {std * 100:.1f}")
        lines.append(f"| {experiment} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def summarize(configs: list[ExperimentConfig], out_dir: Path,
              hypothesis: dict | None = None) -> ResultStore:
    """Mean ± std over seeds for every experiment, test set and size; plots; hypothesis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    store = load_results(configs)
    if not len(store):
        raise RuntimeError("No results found: run the experiments first")

    rows = []
    for experiment in store.experiments():
        for test_set in store.test_sets():
            for size in store.sizes(test_set):
                acc = store.mean_std(experiment, test_set, size, "accuracy")
                f1 = store.mean_std(experiment, test_set, size, "macro_f1")
                n = store.values(experiment, test_set, size, "n")
                rows.append({"experiment": experiment, "test_set": test_set, "size": size,
                             "n_crops": int(max(n.values(), default=0)),
                             "accuracy_mean": acc[0], "accuracy_std": acc[1],
                             "macro_f1_mean": f1[0], "macro_f1_std": f1[1], "seeds": acc[2]})
    rows.sort(key=lambda r: (r["test_set"], r["experiment"], size_rank(r["size"])))
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    parts = ["# Results (mean ± std over seeds, %)\n"]
    for test_set in store.test_sets():
        counts = {size: max(store.values(store.experiments()[0], test_set, size, "n").values(),
                            default=0) for size in store.sizes(test_set)}
        count_text = ", ".join(f"{s}: {int(c)}" for s, c in counts.items())
        for metric, title in (("accuracy", "Accuracy"), ("macro_f1", "Macro F1")):
            parts.append(f"## {test_set} — {title}\n\nTest crops per size: {count_text}\n\n"
                         + results_table(store, test_set, metric) + "\n")
    text = "\n".join(parts)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    store.save_json(out_dir / "all_results.json")

    plot_size_curves(store, out_dir / "size_curve.png", "accuracy")
    plot_size_curves(store, out_dir / "size_curve_f1.png", "macro_f1")
    histories: dict[str, list[pd.DataFrame]] = {}
    for cfg in configs:
        runs = []
        for history in sorted((Path(cfg.results_dir) / cfg.name).glob("seed_*/history.csv")):
            try:
                runs.append(pd.read_csv(history))
            except pd.errors.EmptyDataError:  # models without a training loop (majority)
                continue
        runs = [r for r in runs if not r.empty]
        if runs:
            histories[cfg.name] = runs
    if histories:
        plot_loss_curves(histories, out_dir / "loss_curves.png")
    if hypothesis:
        verdict = check_hypothesis(store, **hypothesis)
        (out_dir / "hypothesis.json").write_text(json.dumps(verdict, indent=2))
        print(json.dumps(verdict, indent=2))
    print(text)
    return store
