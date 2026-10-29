# Results

Written by `python -m dronebird suite configs/suite_main.json`:

- `<experiment>/seed_<k>/` — `history.csv` (loss curves), `size_curve.csv`, `best_weights.pt` and `model.pt` (not committed), `errors/` (wrong predictions as CSV + picture of 10 with heat maps, at full size and at every test size; first seed only)
- `summary/` — `summary.csv`, `summary.md` (mean ± std over seeds), `size_curve.png`, `loss_curves.png`, `hypothesis.json`
