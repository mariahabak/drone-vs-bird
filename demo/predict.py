"""Command-line prototype: classify one picture at several distances.

Author: Mariah Habak.

    python demo/predict.py path/to/photo.jpg
    python demo/predict.py photo.jpg --model results/resnet18_plain/seed_0/model.pt --save out.png
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dronebird.plots import plot_prediction_grid  # noqa: E402
from dronebird.predictor import DroneBirdPredictor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--model", default=None)
    parser.add_argument("--sizes", default="0,48,32,24,16", help="0 = full size")
    parser.add_argument("--save", default=None, help="save a picture of the results")
    args = parser.parse_args()
    model = args.model or json.loads((ROOT / "configs" / "demo.json").read_text())["model_path"]
    predictor = DroneBirdPredictor(ROOT / model if not Path(model).is_absolute() else model)
    from PIL import Image
    image = Image.open(args.image)
    results = [predictor.predict(image, int(s)) for s in args.sizes.split(",")]
    for r in results:
        size = f"{r['size_px']} px" if r["size_px"] else "full"
        print(f"{size:>7}: {r['label']:<5}  confidence {r['confidence']:.2f}")
    if args.save:
        plot_prediction_grid([r["shown"] for r in results],
                             [f"{(str(r['size_px']) + ' px') if r['size_px'] else 'full'}: "
                              f"{r['label']} {r['confidence']:.2f}" for r in results],
                             Path(args.save), heatmaps=[r["heatmap"] for r in results],
                             suptitle=f"{predictor.model_name} on {Path(args.image).name}")
        print(f"saved {args.save}")


if __name__ == "__main__":
    main()
