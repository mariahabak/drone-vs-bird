# Results

Written by `python -m dronebird suite configs/suite_main.json`:

- `<experiment>/results.json` — every result of that experiment: `(test_set, size, seed) → accuracy, macro F1, per-class precision / recall / F1, n`
- `<experiment>/recipes.txt` — the training degradation recipe used
- `<experiment>/seed_<k>/` — `history.csv` (loss curves), `best_weights.pt` and `model.pt` (not committed), `errors/` (first seed only: wrong predictions as CSV for every test set and size, and pictures of 10 of them with Grad-CAM maps for `synthetic_area_jpeg` full / 24 / 16 px and `real_small`)
- `summary/` — `summary.md` (accuracy and macro F1 tables, mean ± std over seeds, for `synthetic_area_jpeg`, `synthetic_nearest_shot` and `real_small`), `summary.csv`, `all_results.json`, `size_curve.png`, `size_curve_f1.png`, `loss_curves.png`, `hypothesis.json` (pre-registered rule on the synthetic and the real small-target test sets)
