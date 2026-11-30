#!/usr/bin/env bash
# Fast end-to-end check on synthetic data (CPU, a few minutes). Not a real result.
set -euo pipefail
python -m dronebird sample --out data/sample_yolo
python -m dronebird prepare --source data/sample_yolo --out data/sample_crops --max-per-class 60 --small-per-class 15
python -m dronebird suite configs/suite_smoke.json
