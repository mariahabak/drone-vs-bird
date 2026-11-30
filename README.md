# Drone or Bird? A size-aware classifier for small flying targets

**Mariah Habak** · mariah.habak@net.usj.edu.lb · Programming for AI and ML, Master in AI, ESIB-USJ (2026)

## The idea in 5 lines

1. A crop of a flying object goes in; **drone** or **bird** comes out (PyTorch).
2. Real drones are tiny in a surveillance frame, but public classifiers are trained and tested on large close-ups.
3. **Twist (new method + new test):** `DistanceAugment` imitates far-away targets (shrink, blur, noise) during training. Every model is tested on the same crops with the object shown at full size, 48, 32, 24 and 16 px, using **different** shrink recipes from the training one (area + JPEG; nearest neighbour + shot noise). Every model is also tested on objects that are **naturally small** (< 48 px) in the original frames.
4. **Hypothesis:** distance augmentation improves accuracy on small targets because it shows the network the low-detail views it will meet far away.
5. **Convincing result (written before the experiments):** at 16–24 px the augmented ResNet-18 beats the same network without it by ≥ 5 points (mean of 3 seeds) and loses ≤ 1 point at full size.

## Install

Python 3.10+.

```bash
git clone <this repo> && cd drone-vs-bird
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                  # 35 tests, about 2 minutes on CPU
```

**Compute:** experiments were run on a free **Google Colab GPU** (T4); see `notebooks/colab_run.ipynb`.
Each ResNet-18 run takes a few minutes; the whole suite (4 models × 3 seeds) under one hour.
On Colab, keep its pre-installed PyTorch (the notebook installs only the other packages).

## Run

**One command for a quick end-to-end check** (synthetic sample data, CPU, about 2–3 minutes, *not* a real result):

```bash
bash run_smoke.sh
```

**The main experiment:**

```bash
# 1. data: download "Bird vs Drone" from Mendeley Data (link in DATASHEET.md) and unzip into data/raw
#    crops + near-duplicate search + split (seed 42) + extra naturally small targets for the test
python -m dronebird prepare --source data/raw --out data/crops --max-per-class 2000 --small-per-class 400 --seed 42
python -m dronebird labelcheck --crops data/crops        # 200 crops to check by hand
# 2. one command reruns everything: 2 baselines + ResNet-18 without / with the twist, 3 seeds each
python -m dronebird suite configs/suite_main.json
```

A new experiment is a new JSON file in `configs/` (`python -m dronebird run configs/<file>.json`).

**Demo** (needs a trained model, path set in `configs/demo.json`):

```bash
python demo/app.py                    # web page at http://127.0.0.1:8000
python demo/predict.py my_photo.jpg --save results/demo_example.png   # command-line version
```

Upload a photo, drag a square around the flying object, read the answer and the Grad-CAM heat map, then move the **distance** slider to see where the model starts to fail (the slider uses the main test recipe, `AreaJpegShrink`).

## What is where

| Path | Content |
| --- | --- |
| `dronebird/data/` | `CropPipeline` (the one crop → network recipe), `YoloCropExtractor` (crops by tensor slicing), `NearDuplicateFinder`, `group_split` / `find_leaks` (fixed-seed split, set-based leak checks), `FlyingObjectCrops` (data set class), `Augmentation` → `DistanceAugment` (train) and `AreaJpegShrink`, `NearestShotNoiseShrink` (test) |
| `dronebird/models/` | `TargetClassifier` (abstract base) and three interchangeable implementations: `MajorityClassBaseline`, `SmallCNNClassifier` (from scratch), `ResNetClassifier` (ResNet-18 pretrained on ImageNet, new 2-class layer) |
| `dronebird/training/` | `Trainer`: validation every epoch, best checkpoint kept, early stopping |
| `dronebird/evaluation/` | `Evaluator` (synthetic and real small-target size curves), `ResultStore` (results dictionary), tensor metrics, `GradCAM` (own code) |
| `dronebird/experiment.py` | `Experiment` (one config over its seeds), `ErrorAnalysis`, `summarize` |
| `dronebird/cli.py` | `CommandLine` (`__main__.py` has no logic) |
| `configs/` | one JSON file per experiment, suites, demo settings |
| `tests/` | pytest tests |
| `results/` | tables, figures, logs (models `*.pt` are not committed) |
| `demo/` | web page and command-line prototype |
| `report/` | report outline, exact recipes and shapes, course-requirement map, final PDF |

Class design: the experiment, the evaluation and the demo use classifiers **only** through `TargetClassifier`
(`fit`, `predict_batch`, `predict_proba`, `heatmap`, `save`); nothing asks which class it holds.
The exact crop recipe, the training vs test degradation recipes and the tensor shapes are in `report/README.md`.

## Results

Filled in after the Colab run. `results/summary/summary.md` holds accuracy **and** macro F1, mean ± std over
3 seeds, at every size, for three test sets: `synthetic_area_jpeg` (main), `synthetic_nearest_shot` and
`real_small` (naturally small objects). `hypothesis.json` checks the pre-registered rule on both kinds of test sets.

Accuracy (%), `synthetic_area_jpeg`:

| Experiment | full | 48 px | 32 px | 24 px | 16 px |
| --- | --- | --- | --- | --- | --- |
| majority | | | | | |
| small_cnn | | | | | |
| resnet18_plain (ablation) | | | | | |
| resnet18_distance | | | | | |

Accuracy (%), `real_small` (size of the object in the original frame):

| Experiment | all < 48 px | 39–48 px | 28–39 px | 20–28 px | < 20 px |
| --- | --- | --- | --- | --- | --- |
| majority | | | | | |
| small_cnn | | | | | |
| resnet18_plain (ablation) | | | | | |
| resnet18_distance | | | | | |

![size curve](results/summary/size_curve.png)

## Declared external material

- **torchvision** (approved): ResNet-18 ImageNet weights (`ResNet18_Weights.IMAGENET1K_V1`) and image tools:
  `pil_to_tensor` / `to_pil_image`, and the ordinary training augmentations `RandomHorizontalFlip`,
  `RandomRotation`, `ColorJitter`. The distance augmentation, the test degradations, the resizing,
  the normalisation and the metrics are my own tensor code.
- **Pillow** for reading / writing images and the JPEG step of the test degradation.
- Training loop adapted from the official PyTorch tutorial "Training a Classifier".
- Grad-CAM: method of Selvaraju et al., ICCV 2017; **implemented by me** with PyTorch hooks (no Grad-CAM library).
- Data: Shandilya et al., *Data in Brief* 2023, CC BY 4.0 (see `DATASHEET.md`).

## Limits

A student project, not a safety or surveillance system. It classifies crops; it does not find objects in full frames.
Shrinking a crop imitates distance but not real atmosphere, motion blur or sensor effects; this is why the
naturally small test set is reported separately. The near-duplicate search uses fixed thresholds; it can
merge look-alike crops (harmless for leaks, but it makes groups larger) — check `plots/near_duplicates.png`.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, by its authors.
