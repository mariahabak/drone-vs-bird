# Report (max 8 pages, A4) — outline and material

Final PDF: `report/report.pdf`. Deadline: **Tuesday 15 December 2026**.
Everything in *italics with <…>* is filled in from the files named after the Colab run.

## 1. Introduction
Problem, subject (Section 4, "Spot the drone"), twist, two similar projects, hypothesis and
the convincing result written before the experiments (+5 points at 16–24 px, ≤ 1 point lost at full size, 3 seeds).

## 2. Data
- Source, licence, subset: `DATASHEET.md`; counts per split: `data/crops/data_report.json → crops_per_split`.
- **Near-duplicates** (required change 3): method below; numbers from `data_report.json`:
  *<near_duplicate_pairs>* pairs, *<pairs_not_caught_by_file_names>* not caught by the file names,
  *<near_duplicate_groups_spanning_2_or_more_frames>* groups; examples: `plots/near_duplicates.png`.
- No leak, checked with **sets**: `leaks_checked_with_sets` = 0 for frame, video, near-duplicate group and final group.
- Label check: 200 crops by hand (`python -m dronebird labelcheck`), error rate *<x / 200>*.
- Plots: `class_balance.png`, `object_sizes.png`, `sample_crops.png`.

## 3. Method

### 3.1 Crop pipeline (required change 2) — identical for every model
| Step | What | Shape |
| --- | --- | --- |
| frame | read as uint8 tensor | `(3, 640, 640)` |
| box | YOLO `cx cy w h` → pixels; target size `b` = longest side | – |
| window | **square**, side `s = round(1.5·b)` (25 % context per side), centred on the box; shifted back inside the frame at borders (no padding); aspect ratio is never changed | – |
| crop | tensor **slicing** `frame[:, top:top+s, left:left+s]` | `(3, s, s)` |
| storage | if `s > 160`: area-average to 160 | `(3, min(s,160), min(s,160))` |
| to tensor | PNG → float in [0, 1] | `(3, s, s)` |
| degradation | none / `DistanceAugment` (train) / a test degradation; object `S` px → crop side `round(1.5·S)` | `(3, 24, 24)` for S = 16 |
| resize | bilinear `F.interpolate` to the network input (antialias when shrinking). A 16 px target (24 px crop) is enlarged ×5.3 in this single step, exactly like a naturally small crop | `(3, 128, 128)` |
| normalise | ImageNet mean/std with **broadcasting**: `(x - mean.view(3,1,1)) / std.view(3,1,1)` | `(3, 128, 128)` |
| batch | DataLoader | `(B, 3, 128, 128)` |
| ResNet-18 | layer4 → pool → head | `(B, 512, 4, 4)` → `(B, 512)` → `(B, 2)` |
| small CNN | 4 blocks → pool → head | `(B, 96, 8, 8)` → `(B, 96)` → `(B, 2)` |

Code: `dronebird/data/pipeline.py`, `dronebird/data/crops.py`.

### 3.2 Training vs test degradations (required change 1) — two different recipes
| | Training: `DistanceAugment` | Test: `AreaJpegShrink` (main) | Test: `NearestShotNoiseShrink` |
| --- | --- | --- | --- |
| applied | p = 0.7, random S ~ log-uniform[12, 64] | every crop, fixed S | every crop, fixed S |
| downscale | **bilinear + antialias** (`F.interpolate`) | **area averaging** | **nearest neighbour** (aliasing) |
| blur | Gaussian **convolution**, σ ~ U(0, 0.8) px | none | none |
| noise | **additive Gaussian** (`randn_like`), std ~ U(0, 0.04) | **JPEG quality 50** | **shot noise** std 0.03·√x, fixed per crop |
| upscale | shared pipeline (bilinear) | shared pipeline | shared pipeline |

Figure: `data/crops/plots/train_vs_test_degradations.png`. Code: `dronebird/data/augmentations.py`.
Each experiment folder also writes its training recipe to `recipes.txt`.

### 3.3 Real small-target test set (required change 1)
Test-split objects that are **naturally** < 48 px in the original frame, not shrunk, binned by real size:
16 = [10, 20), 24 = [20, 28), 32 = [28, 39), 48 = [39, 48) px, plus "all". Extra frames whose objects are
all small (up to 400 per class) are taken from videos not used by the subset and go only to the test split;
any that a near-duplicate links to the subset is dropped (`extra_small_crops_dropped_as_linked_to_subset`).
Counts: `data_report.json → real_small_test`.

### 3.4 Near-duplicate search (required change 3)
Each crop → (a) 16×16 grey thumbnail, mean-centred, unit length; (b) 8×8 colour thumbnail.
Near-duplicates: correlation (dot product) ≥ 0.95 **and** mean colour difference ≤ 0.035.
Computed in blocks with a matrix product and `torch.cdist`; groups joined with a dictionary-based
union-find, then merged with same-frame and same-video groups. *Honest note:* a 64-bit difference hash
was tried first and missed most re-encoded copies on smooth sky (12–19 bits flipped).

### 3.5 Models, class diagram, training loop
`TargetClassifier` (ABC) ← `MajorityClassBaseline`, `TorchClassifier` ← `SmallCNNClassifier`, `ResNetClassifier`;
networks `SmallCNN(nn.Module)`, `ResNet18Network(nn.Module)`. `Augmentation` (ABC) ← `DistanceAugment`,
`TestDegradation` ← `AreaJpegShrink`, `NearestShotNoiseShrink`. `Trainer`, `Evaluator`, `ResultStore`,
`FlyingObjectCrops`, `CropPipeline`, `NearDuplicateFinder`, `CommandLine`.

### 3.6 Grad-CAM (required change 4) — written by me
`dronebird/evaluation/gradcam.py`: hooks on the last conv block; mean of the gradients per channel,
weighted sum of the activations, ReLU, bilinear upscaling, min–max per map. No Grad-CAM library used.

## 4. Experiments (required change 5)
For each model (majority, small CNN, ResNet-18 without / with augmentation), **accuracy and macro F1,
mean ± std over 3 seeds**, at full, 48, 32, 24, 16 px, on `synthetic_area_jpeg`, `synthetic_nearest_shot`
and `real_small`: `results/summary/summary.md` (tables), `summary.csv`, `size_curve.png`, `size_curve_f1.png`,
`loss_curves.png`. Hypothesis on both test sets: `results/summary/hypothesis.json`.

## 5. A closer look
Wrong predictions with Grad-CAM: `results/<model>/seed_0/errors/wrong_synthetic_area_jpeg_{full,24,16}.png`,
`wrong_real_small_all.png`; group 10 errors by hand in the `group_by_hand` column of the CSV files.

## 6. Discussion — what worked, what did not, limits, ethics
## 7. Contributions and declared external material (see README)

---

## How the code uses the course (for the grader)

| Requirement | Where |
| --- | --- |
| dict image → list of boxes | `YoloCropExtractor.read_all_boxes` (`data/crops.py`) |
| frames grouped by video with dicts | `group_frames_by_video`, `merge_groups`, `DisjointSets` |
| sets: no video / near-duplicate group in two splits | `find_leaks`, `check_no_leak` (`data/splits.py`) |
| results in dictionaries | `ResultStore`: `(model, test set, size, seed) → {accuracy, macro_f1, …}` |
| `FlyingObjectCrops` dataset class | `data/dataset.py` |
| abstract `Augmentation`, `DistanceAugment`, one class per test degradation | `data/augmentations.py` |
| abstract `TargetClassifier` shared by all models | `models/base.py` (experiment code never checks the type) |
| `Trainer`, `Evaluator` | `training/trainer.py`, `evaluation/size_curve.py` |
| private attributes, no logic in main | `_attributes` everywhere; `__main__.py` only calls `CommandLine` |
| crops by slicing, shapes | `cut_crop`; table 3.1 |
| distance augmentation with tensors | `F.interpolate`, `F.conv2d` Gaussian blur, `randn_like` |
| normalisation with broadcasting | `CropPipeline.to_network_input` |
| Grad-CAM with tensor ops | `evaluation/gradcam.py` |
| metrics with tensors | `evaluation/metrics.py` (`bincount` confusion matrix, F1) |
| `nn.Module` networks | `SmallCNN`, `ResNet18Network` |
| own training loop (zero_grad, backward, step), validation each epoch, best checkpoint | `Trainer.fit` / `_run_epoch` |
| `torch.save` / load in the web page | `TargetClassifier.save`, `load_classifier`, `demo/app.py` |
