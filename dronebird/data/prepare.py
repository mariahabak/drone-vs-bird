"""Week-2 data preparation: crops, near-duplicates, fixed-seed split, data plots.

Author: Mariah Habak.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from dronebird import CLASS_NAMES
from dronebird.data.crops import SMALL_TARGET_PX, YoloCropExtractor, group_frames_by_video
from dronebird.data.duplicates import NearDuplicateFinder
from dronebird.data.splits import (SPLITS, drop_linked_extras, find_leaks, group_split,
                                   merge_groups)
from dronebird.plots import (plot_box_sizes, plot_class_balance, plot_degradation_examples,
                             plot_duplicate_pairs, plot_label_check_page, plot_sample_grid)


_BIRD_WORDS = ("bird",)
_DRONE_WORDS = ("drone", "uav")


def _kind_of(name: str) -> str | None:
    lowered = name.lower()
    if any(word in lowered for word in _DRONE_WORDS):
        return "drone"
    if any(word in lowered for word in _BIRD_WORDS):
        return "bird"
    return None


def _names_from_yaml(text: str) -> list[str]:
    match = re.search(r"names\s*:\s*\[(.*?)\]", text, re.S)
    if match:
        return [n.strip().strip("'\"") for n in match.group(1).split(",") if n.strip()]
    if "names:" not in text:
        return []
    block = text.split("names:", 1)[-1]  # block style:  0: bird  /  - bird
    names = []
    for line in block.splitlines()[1:]:
        if not line.strip():
            continue
        if not re.match(r"^\s+(-|\d+\s*:)", line):
            break
        names.append(re.sub(r"^\s*(-|\d+\s*:)\s*", "", line).strip().strip("'\""))
    return names


def read_class_map(source: Path) -> dict[int, str]:
    """Map YOLO class ids to "bird"/"drone".

    1. a YAML file of the data set (``data.yaml`` or any ``*.yaml``/``*.yml``) with ``names``;
    2. otherwise a vote: class ids found in label files whose name or folder says bird / drone.
    """
    yaml_files = sorted(list(source.rglob("*.yaml")) + list(source.rglob("*.yml")))
    yaml_files.sort(key=lambda f: f.name.lower() != "data.yaml")  # data.yaml first
    for yaml_file in yaml_files:
        names = _names_from_yaml(yaml_file.read_text(errors="ignore"))
        mapping = {i: kind for i, name in enumerate(names) if (kind := _kind_of(name))}
        if set(mapping.values()) == {"bird", "drone"}:
            print(f"Class map from {yaml_file}: {mapping}")
            return mapping
    inferred = _infer_class_map_from_names(source)
    if inferred:
        print(f"No usable YAML file: class map inferred from file/folder names: {inferred}. "
              "Check it on sample_crops.png!")
        return inferred
    raise FileNotFoundError(_describe_source(source, yaml_files))


def _bird_or_drone(label_file: Path, source: Path) -> str | None:
    stem = label_file.stem.lower()
    if stem.startswith(("bt", "b ", "b_", "b-")):
        return "bird"
    if stem.startswith(("dt", "d ", "d_", "d-")):
        return "drone"
    # file name or any folder below the source, e.g. ".../Bird/labels/x.txt"
    for part in reversed(label_file.relative_to(source).with_suffix("").parts):
        kind = _kind_of(part)
        if kind:
            return kind
    return None


def _label_files(source: Path):
    for label_file in source.rglob("*.txt"):
        if any(part.lower() == "labels" for part in label_file.parts) or                 label_file.with_suffix(".jpg").exists() or label_file.with_suffix(".png").exists():
            yield label_file


def _infer_class_map_from_names(source: Path, limit: int = 5000) -> dict[int, str]:
    """Vote: which class id appears in label files named / filed like birds or drones."""
    votes: dict[int, dict[str, int]] = {}
    seen = 0
    for label_file in _label_files(source):
        kind = _bird_or_drone(label_file, source)
        if kind is None:
            continue
        for line in label_file.read_text(errors="ignore").splitlines():
            if line.split():
                class_id = int(float(line.split()[0]))
                votes.setdefault(class_id, {"bird": 0, "drone": 0})[kind] += 1
        seen += 1
        if seen >= limit:
            break
    mapping = {cid: max(v, key=v.get) for cid, v in votes.items() if sum(v.values())}
    return mapping if set(mapping.values()) == {"bird", "drone"} else {}


def _describe_source(source: Path, yaml_files: list[Path]) -> str:
    """Error message that says what the folder holds, so the class map can be given by hand."""
    images = [f for f in source.rglob("*") if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    labels = list(_label_files(source))
    class_ids: dict[int, int] = {}
    for label_file in labels[:5000]:
        for line in label_file.read_text(errors="ignore").splitlines():
            if line.split():
                cid = int(float(line.split()[0]))
                class_ids[cid] = class_ids.get(cid, 0) + 1
    examples = "\n    ".join(str(f.relative_to(source)) for f in labels[:8]) or "(none)"
    return (f"Could not tell which YOLO class id is bird and which is drone in {source}.\n"
            f"  images: {len(images)}, label files: {len(labels)}, class ids used: {class_ids}\n"
            f"  YAML files: {[str(f) for f in yaml_files] or 'none'}\n"
            f"  example label files:\n    {examples}\n"
            "Open one bird picture and its label file to see its class id, then pass e.g.\n"
            "  --class-map '{\"0\": \"bird\", \"1\": \"drone\"}'")


def duplicate_report(manifest: pd.DataFrame, pairs: list[tuple[str, str]],
                     finder: NearDuplicateFinder) -> dict:
    """Numbers for the report: how many near-duplicates were found."""
    video_of = dict(zip(manifest["path"], manifest["video"]))
    frame_of = dict(zip(manifest["path"], manifest["frame"]))
    across_videos = [(a, b) for a, b in pairs if video_of[a] != video_of[b]]
    frames_per_dup_group = manifest.groupby("dup_group")["frame"].nunique()
    groups = manifest.groupby("group").size()
    return {
        "settings": finder.settings(),
        "crops": int(len(manifest)),
        "frames": int(manifest["frame"].nunique()),
        "traced_videos": int(manifest["video"].nunique()),
        "near_duplicate_pairs": len(pairs),
        "pairs_between_different_frames": sum(frame_of[a] != frame_of[b] for a, b in pairs),
        "pairs_not_caught_by_file_names": len(across_videos),
        "crops_with_a_near_duplicate": len({p for pair in pairs for p in pair}),
        "near_duplicate_groups_spanning_2_or_more_frames": int((frames_per_dup_group > 1).sum()),
        "final_groups": int(len(groups)),
        "largest_final_group": int(groups.max()),
    }


def prepare_dataset(source: str | Path, output: str | Path, class_map: dict[int, str] | None = None,
                    max_images_per_class: int | None = 2000, small_per_class: int = 400,
                    split_seed: int = 42, min_box_px: int = 10,
                    finder: NearDuplicateFinder | None = None) -> pd.DataFrame:
    source, output = Path(source), Path(output)
    class_map = class_map or read_class_map(source)
    print(f"class map: {class_map}")
    extractor = YoloCropExtractor(source, output, class_map, min_box_px=min_box_px)

    boxes = extractor.read_all_boxes(extractor.find_pairs())       # frame -> list of boxes
    videos = group_frames_by_video(list(boxes))                      # video -> frames
    print(f"frames with boxes: {len(boxes)}  traced videos: {len(videos)}")
    frames = extractor.select_frames(boxes, max_images_per_class, small_per_class, split_seed)
    manifest = extractor.extract(frames, boxes)

    finder = finder or NearDuplicateFinder()
    duplicate_of, pairs = finder.group(extractor.fingerprints())
    manifest = merge_groups(manifest, duplicate_of)
    manifest, dropped = drop_linked_extras(manifest)
    kept = set(manifest["path"])
    pairs = [(a, b) for a, b in pairs if a in kept and b in kept]
    manifest = group_split(manifest, seed=split_seed)
    leaks = find_leaks(manifest)
    if any(leaks.values()):
        raise RuntimeError(f"Leak between splits: { {k: len(v) for k, v in leaks.items()} }")
    manifest.to_csv(output / "split_manifest.csv", index=False)

    report = duplicate_report(manifest, pairs, finder)
    report["extra_small_crops_dropped_as_linked_to_subset"] = dropped
    report["leaks_checked_with_sets"] = {column: len(found) for column, found in leaks.items()}
    report["crops_per_split"] = {
        split: {name: int(((manifest["split"] == split) & (manifest["label_name"] == name)).sum())
                for name in CLASS_NAMES} for split in SPLITS}
    small_test = manifest[(manifest["split"] == "test") & (manifest["box_px"] < SMALL_TARGET_PX)]
    report["real_small_test"] = {name: int((small_test["label_name"] == name).sum())
                                 for name in CLASS_NAMES}
    (output / "data_report.json").write_text(json.dumps(report, indent=2))

    plots = output / "plots"
    plot_class_balance(manifest, plots / "class_balance.png")
    plot_box_sizes(manifest, plots / "object_sizes.png")
    plot_sample_grid(manifest, output, plots / "sample_crops.png")
    plot_duplicate_pairs(pairs, output, plots / "near_duplicates.png")
    example = manifest[manifest["label_name"] == CLASS_NAMES[1]]
    example = example.sort_values("box_px", ascending=False).iloc[0]
    with Image.open(output / example["path"]) as image:
        plot_degradation_examples(image.convert("RGB"), (48, 32, 24, 16), 128,
                                  plots / "train_vs_test_degradations.png")

    print(json.dumps(report, indent=2))
    return manifest


def label_check_sheet(crops_dir: str | Path, count: int = 200, seed: int = 0,
                      per_page: int = 50) -> Path:
    """Pages of ``count`` random crops + a CSV to fill in by hand (the label check)."""
    crops_dir = Path(crops_dir)
    manifest = pd.read_csv(crops_dir / "split_manifest.csv")
    rows = manifest.sample(n=min(count, len(manifest)), random_state=seed).reset_index(drop=True)
    out = crops_dir / "label_check"
    out.mkdir(parents=True, exist_ok=True)
    table = rows[["path", "label_name", "box_px", "split"]].copy()
    table.insert(0, "number", range(1, len(table) + 1))
    table["label_is_correct"] = ""   # fill in: yes / no / unsure
    table["note"] = ""
    table.to_csv(out / "label_check.csv", index=False)
    for page, start in enumerate(range(0, len(rows), per_page), 1):
        part = rows.iloc[start:start + per_page]
        plot_label_check_page(part, crops_dir, start + 1, out / f"page_{page}.png")
    return out

