#!/usr/bin/env bash
# One command that reruns the main experiment (after the data is in data/raw).
set -euo pipefail
python -m dronebird prepare --source data/raw --out data/crops --max-per-class 2000 --small-per-class 400 --seed 42
python -m dronebird labelcheck --crops data/crops --count 200
python -m dronebird suite configs/suite_main.json
