"""Command line: ``python -m dronebird <command> ...``

Author: Mariah Habak. No logic here: read the arguments / JSON configuration,
build the objects and call them.

  prepare    cut crops from the YOLO data set, split with a fixed seed, plots
  run        run one experiment config over its seeds
  suite      run every experiment of a suite file, then summarise
  summarize  summarise a suite whose experiments have already run
  sample     write a small synthetic YOLO data set (smoke tests)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dronebird", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="crops + split + data plots")
    prep.add_argument("--source", required=True, help="folder of the YOLO data set")
    prep.add_argument("--out", default="data/crops")
    prep.add_argument("--class-map", default=None, help='e.g. \'{"0": "bird", "1": "drone"}\'')
    prep.add_argument("--max-per-class", type=int, default=2000,
                      help="frames per class in the balanced subset (0 = all)")
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--min-box-px", type=int, default=10)

    run = sub.add_parser("run", help="run one experiment config")
    run.add_argument("config")

    suite = sub.add_parser("suite", help="run all experiments of a suite, then summarise")
    suite.add_argument("suite")

    summ = sub.add_parser("summarize", help="summarise a suite")
    summ.add_argument("suite")

    sample = sub.add_parser("sample", help="write a synthetic YOLO data set")
    sample.add_argument("--out", default="data/sample_yolo")
    sample.add_argument("--images", type=int, default=240)

    args = parser.parse_args(argv)

    if args.command == "prepare":
        from dronebird.data.prepare import prepare_dataset
        class_map = ({int(k): v for k, v in json.loads(args.class_map).items()}
                     if args.class_map else None)
        prepare_dataset(args.source, args.out, class_map,
                        max_images_per_class=args.max_per_class or None,
                        split_seed=args.seed, min_box_px=args.min_box_px)
    elif args.command == "run":
        from dronebird.config import ExperimentConfig
        from dronebird.experiment import Experiment
        Experiment(ExperimentConfig.from_json(args.config)).run()
    elif args.command in ("suite", "summarize"):
        from dronebird.config import load_suite
        from dronebird.experiment import Experiment, summarize
        configs = load_suite(args.suite)
        suite_raw = json.loads(Path(args.suite).read_text())
        if args.command == "suite":
            for config in configs:
                Experiment(config).run()
        out_dir = Path(suite_raw.get("summary_dir", "results/summary"))
        summarize(configs, out_dir, suite_raw.get("hypothesis"))
    elif args.command == "sample":
        from dronebird.data.synthetic import make_synthetic_yolo
        print(make_synthetic_yolo(args.out, images=args.images))


if __name__ == "__main__":
    main()
