"""Command line: ``python -m dronebird <command> ...``

Author: Mariah Habak.

  prepare     cut crops, find near-duplicates, split with a fixed seed, data plots
  labelcheck  pages of 200 random crops + a CSV, to check the labels by hand
  run         run one experiment config over its seeds
  suite       run every experiment of a suite file, then summarise
  summarize   summarise a suite whose experiments have already run
  sample      write a small synthetic YOLO data set (smoke tests)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


class CommandLine:
    """Reads the arguments and calls the matching command."""

    def __init__(self) -> None:
        self._parser = self._build_parser()
        self._commands = {"prepare": self._prepare, "labelcheck": self._labelcheck,
                          "run": self._run, "suite": self._suite,
                          "summarize": self._summarize, "sample": self._sample}

    def main(self, argv: list[str] | None = None) -> None:
        args = self._parser.parse_args(argv)
        self._commands[args.command](args)

    @staticmethod
    def _build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="dronebird", description=__doc__,
                                         formatter_class=argparse.RawDescriptionHelpFormatter)
        sub = parser.add_subparsers(dest="command", required=True)

        prep = sub.add_parser("prepare", help="crops + near-duplicates + split + data plots")
        prep.add_argument("--source", required=True, help="folder of the YOLO data set")
        prep.add_argument("--out", default="data/crops")
        prep.add_argument("--class-map", default=None, help='e.g. \'{"0": "bird", "1": "drone"}\'')
        prep.add_argument("--max-per-class", type=int, default=2000,
                          help="frames per class in the balanced subset (0 = all)")
        prep.add_argument("--small-per-class", type=int, default=400,
                          help="extra frames per class whose objects are all < 48 px (test only)")
        prep.add_argument("--seed", type=int, default=42)
        prep.add_argument("--min-box-px", type=int, default=10)
        prep.add_argument("--min-correlation", type=float, default=0.95)
        prep.add_argument("--max-colour-diff", type=float, default=0.035)

        check = sub.add_parser("labelcheck", help="200 random crops to check by hand")
        check.add_argument("--crops", default="data/crops")
        check.add_argument("--count", type=int, default=200)

        run = sub.add_parser("run", help="run one experiment config")
        run.add_argument("config")
        suite = sub.add_parser("suite", help="run all experiments of a suite, then summarise")
        suite.add_argument("suite")
        summ = sub.add_parser("summarize", help="summarise a suite")
        summ.add_argument("suite")

        sample = sub.add_parser("sample", help="write a synthetic YOLO data set")
        sample.add_argument("--out", default="data/sample_yolo")
        sample.add_argument("--images", type=int, default=320)
        sample.add_argument("--videos", type=int, default=64)
        return parser

    @staticmethod
    def _prepare(args) -> None:
        from dronebird.data.duplicates import NearDuplicateFinder
        from dronebird.data.prepare import prepare_dataset
        class_map = ({int(k): v for k, v in json.loads(args.class_map).items()}
                     if args.class_map else None)
        prepare_dataset(args.source, args.out, class_map,
                        max_images_per_class=args.max_per_class or None,
                        small_per_class=args.small_per_class, split_seed=args.seed,
                        min_box_px=args.min_box_px,
                        finder=NearDuplicateFinder(args.min_correlation, args.max_colour_diff))

    @staticmethod
    def _labelcheck(args) -> None:
        from dronebird.data.prepare import label_check_sheet
        print(label_check_sheet(args.crops, args.count))

    @staticmethod
    def _run(args) -> None:
        from dronebird.config import ExperimentConfig
        from dronebird.experiment import Experiment
        Experiment(ExperimentConfig.from_json(args.config)).run()

    def _suite(self, args) -> None:
        from dronebird.config import load_suite
        from dronebird.experiment import Experiment
        for config in load_suite(args.suite):
            Experiment(config).run()
        self._summarize(args)

    @staticmethod
    def _summarize(args) -> None:
        from dronebird.config import load_suite
        from dronebird.experiment import summarize
        raw = json.loads(Path(args.suite).read_text())
        summarize(load_suite(args.suite), Path(raw.get("summary_dir", "results/summary")),
                  raw.get("hypothesis"))

    @staticmethod
    def _sample(args) -> None:
        from dronebird.data.synthetic import make_synthetic_yolo
        print(make_synthetic_yolo(args.out, images=args.images, videos=args.videos))
