# Data sheet — Drone or Bird?

Author: Mariah Habak · mariah.habak@net.usj.edu.lb

1. **Source:** "Segmented Dataset Based on YOLOv7 for Drone vs. Bird Identification for Deep and Machine Learning Algorithms", Shandilya, Srivastav, Yemets, Datta and Nagar, *Data in Brief* (2023), [Mendeley Data 6ghdz52pd7](https://data.mendeley.com/datasets/6ghdz52pd7/5) (also mirrored on Kaggle as "Bird vs Drone"). Images come from Pexels video frames.
2. **Licence:** CC BY 4.0 — free use with attribution (given here, in the README and in the report). No personal data; no images taken by me. Public data only, perception only (course rule for defence and security subjects).
3. **Size:** the source has 20,925 frames of 640×640 px. I use a balanced subset of up to 2,000 single-class frames per class, plus up to 400 extra frames per class whose objects are all naturally small (< 48 px), taken from videos the subset does not use; these go to the test split only. Every labelled object becomes a square crop with 25 % context (recipe in `report/README.md`). Final counts: `<fill in from data/crops/data_report.json>` crops (bird / drone per split, see `plots/class_balance.png`); real small-target test: `<fill in>`.
4. **Labelling:** labels and boxes (or segmentation polygons, converted to boxes) come from the data set. I check 200 crops by hand and report the error rate: `<fill in>`.
5. **Known limitation:** most objects are large and close-up (`plots/object_sizes.png`), unlike real surveillance; this is why every model is also tested on crops shrunk to 48–16 px **and** on the naturally small objects.
6. **Near-duplicates:** frames from one video look alike and the file names do not always tell the video. Crops are compared by 16×16 grey-thumbnail correlation (≥ 0.95) and 8×8 colour-thumbnail difference (≤ 0.035); near-duplicates, crops of the same frame and frames of the same traced video form one group. Found: `<fill in near_duplicate_pairs / pairs_not_caught_by_file_names from data_report.json>`; examples in `plots/near_duplicates.png`.

**Split:** 70 / 15 / 15 train / validation / test, by group, fixed seed 42, made once before any training (`split_manifest.csv`). Checked with sets: no frame, video, near-duplicate group or group appears in two splits (`data_report.json → leaks_checked_with_sets`). The test set is used once, at the end.

**Plots** (in `data/crops/plots/`): class balance per split, object-size histogram, sample crops, near-duplicate pairs, one crop under the training augmentation and the two test recipes at every size.
