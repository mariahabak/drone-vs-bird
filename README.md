# Drone or Bird? A size-aware classifier for small flying targets

**Mariah Habak** · mariah.habak@net.usj.edu.lb · Programming for AI and ML, Master in AI, ESIB-USJ (2026)

## The idea in 5 lines

1. A crop of a flying object goes in; **drone** or **bird** comes out (PyTorch).
2. Real drones are tiny in a surveillance frame, but public classifiers are trained and tested on large close-ups.
3. **Twist (new method + new test):** `DistanceAugment` imitates far-away targets (shrink, blur, noise), and every model is tested on the same crops shown at full size, 48, 32, 24 and 16 px.
4. **Hypothesis:** distance augmentation improves accuracy on small targets because it shows the network the low-detail views it will meet far away.
5. **Convincing result (written before the experiments):** at 16–24 px the augmented ResNet-18 beats the same network without it by ≥ 5 points (mean of 3 seeds) and loses ≤ 1 point at full size.

## Install

Python 3.10+.

```bash
git clone <this repo> && cd drone-vs-bird
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                                  # 16 tests, under 1 minute on CPU
```

**Compute:** experiments were run on a free **Google Colab GPU** (T4); see `notebooks/colab_run.ipynb`.
Each ResNet-18 run takes a few minutes; the whole suite (4 models × 3 seeds) under one hour.
On Colab, keep its pre-installed PyTorch (the notebook installs only the other packages).

## Run

**One command for a quick end-to-end check** (synthetic sample data, CPU, about 2 minutes, *not* a real result):

```bash
python -m dronebird sample --out data/sample_yolo && \
python -m dronebird prepare --source data/sample_yolo --out data/sample_crops --max-per-class 0 && \
python -m dronebird suite configs/suite_smoke.json
```

**The main experiment:**

```bash
# 1. data: download "Bird vs Drone" from Mendeley Data (link in DATASHEET.md) and unzip into data/raw
python -m dronebird prepare --source data/raw --out data/crops --max-per-class 2000 --seed 42
# 2. one command reruns everything: 2 baselines + ResNet-18 without / with the twist, 3 seeds each
python -m dronebird suite configs/suite_main.json
```

A new experiment is a new JSON file in `configs/` (`python -m dronebird run configs/<file>.json`).

**Demo** (needs a trained model, path set in `configs/demo.json`):

```bash
python demo/app.py                    # web page at http://127.0.0.1:8000
python demo/predict.py my_photo.jpg --save results/demo_example.png   # command-line version
```

Upload a photo, drag a square around the flying object, read the answer and the Grad-CAM heat map, then move the **distance** slider to see where the model starts to fail.

## What is where

| Path | Content |
| --- | --- |
| `dronebird/data/` | `YoloCropExtractor` (crops from YOLO boxes or polygons), `group_split` (fixed-seed split, whole source groups on one side), `FlyingObjectCrops` (data set class), `DistanceAugment` and `ShrinkTo` (the twist) |
| `dronebird/models/` | `TargetClassifier` (abstract base) and three interchangeable implementations: `MajorityClassBaseline`, `SmallCNNClassifier` (from scratch), `ResNetClassifier` (ResNet-18 pretrained on ImageNet, new 2-class layer) |
| `dronebird/training/` | `Trainer`: validation every epoch, best checkpoint kept, early stopping |
| `dronebird/evaluation/` | `SizeCurveEvaluator` (the new test), metrics, `GradCAM` |
| `dronebird/experiment.py` | `Experiment` (one config over its seeds), `ErrorAnalysis`, `summarize`, `check_hypothesis` |
| `configs/` | one JSON file per experiment, suites, demo settings |
| `tests/` | pytest tests |
| `results/` | tables, figures, logs (models `*.pt` are not committed) |
| `demo/` | web page and command-line prototype |
| `report/` | report outline and final PDF |

Class design: the experiment, the evaluation and the demo use classifiers **only** through `TargetClassifier`
(`fit`, `predict_batch`, `predict_proba`, `heatmap`, `save`); nothing asks which class it holds.

## Results

Filled in after the Colab run (`results/summary/summary.md`, `size_curve.png`, `hypothesis.json`).

| Experiment | full | 48 px | 32 px | 24 px | 16 px |
| --- | --- | --- | --- | --- | --- |
| majority | | | | | |
| small_cnn | | | | | |
| resnet18_plain (ablation) | | | | | |
| resnet18_distance | | | | | |

![size curve](results/summary/size_curve.png)

## Declared external material

- ResNet-18 ImageNet weights from torchvision (`ResNet18_Weights.IMAGENET1K_V1`).
- Training loop adapted from the official PyTorch tutorial "Training a Classifier".
- Grad-CAM: Selvaraju et al., ICCV 2017 (implemented here with PyTorch hooks).
- Data: Shandilya et al., *Data in Brief* 2023, CC BY 4.0 (see `DATASHEET.md`).

## Limits

A student project, not a safety or surveillance system. It classifies crops; it does not find objects in full frames.
Shrinking a crop imitates distance but not real atmosphere, motion blur or sensor effects.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, by its authors.
