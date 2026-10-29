"""Week-2 data preparation: crops, fixed-seed split and data plots.

Author: Mariah Habak.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from PIL import Image

from dronebird import CLASS_NAMES
from dronebird.data.crops import YoloCropExtractor
from dronebird.data.splits import check_no_leak, group_split
from dronebird.plots import (plot_box_sizes, plot_class_balance, plot_distance_examples,
                             plot_sample_grid)


def read_class_map(source: Path) -> dict[int, str]:
    """Map YOLO class ids to "bird"/"drone" using the data set's data.yaml."""
    for yaml_file in sorted(source.rglob("data.yaml")):
        text = yaml_file.read_text()
        match = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
        if match:
            names = [n.strip().strip("'\"") for n in match.group(1).split(",") if n.strip()]
        else:  # block style:  names:\n  0: bird\n  1: drone   or  - bird
            block = text.split("names:", 1)[-1]
            names = [re.sub(r"^\s*(-|\d+\s*:)\s*", "", line).strip().strip("'\"")
                     for line in block.splitlines() if re.match(r"^\s*(-|\d+\s*:)", line)]
        mapping = {}
        for index, name in enumerate(names):
            lowered = name.lower()
            if "drone" in lowered or "uav" in lowered:
                mapping[index] = "drone"
            elif "bird" in lowered:
                mapping[index] = "bird"
        if mapping:
            return mapping
    inferred = _infer_class_map_from_names(source)
    if inferred:
        print("No usable data.yaml: class ids inferred from file names "
              "(BT/bird... = bird, DT/drone... = drone). Check them on the sample plot!")
        return inferred
    raise FileNotFoundError("No data.yaml with bird/drone names found; pass --class-map")


def _infer_class_map_from_names(source: Path, limit: int = 3000) -> dict[int, str]:
    """Vote: which class id appears in files named like birds / like drones."""
    votes: dict[int, dict[str, int]] = {}
    seen = 0
    for label_file in source.rglob("*.txt"):
        if label_file.parent.name.lower() != "labels":
            continue
        stem = label_file.stem.lower()
        if stem.startswith(("bt", "bird", "b ")):
            kind = "bird"
        elif stem.startswith(("dt", "drone", "d ", "uav")):
            kind = "drone"
        else:
            continue
        for line in label_file.read_text().splitlines():
            if line.split():
                class_id = int(float(line.split()[0]))
                votes.setdefault(class_id, {"bird": 0, "drone": 0})[kind] += 1
        seen += 1
        if seen >= limit:
            break
    mapping = {cid: max(v, key=v.get) for cid, v in votes.items() if sum(v.values())}
    return mapping if set(mapping.values()) == {"bird", "drone"} else {}


def prepare_dataset(source: str | Path, output: str | Path, class_map: dict[int, str] | None = None,
                    max_images_per_class: int | None = 2000, split_seed: int = 42,
                    min_box_px: int = 10) -> pd.DataFrame:
    source, output = Path(source), Path(output)
    class_map = class_map or read_class_map(source)
    print(f"class map: {class_map}")
    extractor = YoloCropExtractor(source, output, class_map, min_box_px=min_box_px)
    manifest = extractor.extract(max_images_per_class=max_images_per_class, seed=split_seed)
    manifest = group_split(manifest, seed=split_seed)
    if not check_no_leak(manifest):
        raise RuntimeError("A source group appears in more than one split")
    manifest.to_csv(output / "split_manifest.csv", index=False)

    plots = output / "plots"
    plot_class_balance(manifest, plots / "class_balance.png")
    plot_box_sizes(manifest, plots / "object_sizes.png")
    plot_sample_grid(manifest, output, plots / "sample_crops.png")
    example = manifest[manifest["label_name"] == CLASS_NAMES[1]].iloc[0]
    plot_distance_examples(Image.open(output / example["path"]), (0, 48, 32, 24, 16), 128,
                           plots / "test_sizes_example.png")

    counts = manifest.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    print(counts.to_string())
    print(f"groups: {manifest['group'].nunique()}  crops: {len(manifest)}  -> {output}")
    return manifest
