# Data sheet — Drone or Bird?

Author: Mariah Habak · mariah.habak@net.usj.edu.lb

1. **Source:** "Segmented Dataset Based on YOLOv7 for Drone vs. Bird Identification for Deep and Machine Learning Algorithms", Shandilya, Srivastav, Yemets, Datta and Nagar, *Data in Brief* (2023), [Mendeley Data 6ghdz52pd7](https://data.mendeley.com/datasets/6ghdz52pd7/5) (also mirrored on Kaggle as "Bird vs Drone"). Images come from Pexels video frames.
2. **Licence:** CC BY 4.0 — free use with attribution (given here, in the README and in the report). No personal data; no images taken by me. Public data only, perception only (course rule for defence and security subjects).
3. **Size:** the source has 20,925 frames of 640×640 px. I use a balanced subset of up to 2,000 frames per class and cut every labelled object into a square crop with 25 % context (`python -m dronebird prepare`). Final counts: `<fill in from data/crops/split_manifest.csv>` crops (bird / drone per split, see `plots/class_balance.png`).
4. **Labelling:** labels and boxes (or segmentation polygons, converted to boxes) come from the data set. I check 200 crops by hand and report the error rate: `<fill in>`.
5. **Known limitation:** most objects are large and close-up (`plots/object_sizes.png`), unlike real surveillance; this is why every model is also tested on crops shrunk to 48–16 px. Frames from one video look alike, so the split keeps whole source groups (same video / same picture) on one side where the file names allow it.

**Split:** 70 / 15 / 15 train / validation / test, by group, fixed seed 42, made once before any training (`split_manifest.csv`). The test set is used once, at the end.

**Plots** (in `data/crops/plots/`, copied to `results/data_plots/`): class balance per split, object-size histogram, sample crops, one crop at every test size.
