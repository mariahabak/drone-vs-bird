"""Data preparation: crops, near-duplicates, grouping and the fixed-seed split."""
import json

import pandas as pd
import torch

from dronebird.data.crops import Box, crop_window, cut_crop, group_frames_by_video, group_key
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.duplicates import DisjointSets, NearDuplicateFinder
from dronebird.data.prepare import read_class_map
from dronebird.data.splits import (check_no_leak, drop_linked_extras, find_leaks, group_split,
                                   merge_groups)


def test_group_key_keeps_frames_of_one_source_together():
    assert group_key("video03_frame_0042") == group_key("video03_frame_0107")
    assert group_key("pic_12_jpg.rf.abc123") == group_key("pic_12_jpg.rf.ffe001")
    assert group_key("pic_12_jpg.rf.abc123") != group_key("pic_13_jpg.rf.abc123")
    assert group_key("BT (1)") != group_key("BT (2)")  # untraceable: own group
    videos = group_frames_by_video(["a/vid_frame_1.jpg", "a/vid_frame_2.jpg", "a/BT (1).jpg"])
    assert sorted(len(v) for v in videos.values()) == [1, 2]


def test_crop_is_square_sliced_and_kept_inside_the_frame():
    frame = torch.arange(3 * 100 * 200).view(3, 100, 200)
    box = Box(0, cx=0.5, cy=0.5, w=0.1, h=0.2)       # 20 x 20 px -> crop side 30
    crop = cut_crop(frame, box)
    assert crop.shape == (3, 30, 30)
    top, left, side = crop_window(box, 200, 100)
    assert torch.equal(crop, frame[:, top:top + side, left:left + side])
    corner = Box(0, cx=0.01, cy=0.99, w=0.1, h=0.1)  # at the border: shifted, not padded
    top, left, side = crop_window(corner, 200, 100)
    assert left == 0 and top + side == 100 and side == 30


def test_near_duplicates_are_found_and_different_crops_are_not():
    torch.manual_seed(0)
    base = torch.rand(3, 64, 64)
    copy = (base * 1.03).clamp(0, 1)             # slightly brighter copy
    other = torch.rand(3, 64, 64)
    prints = {name: NearDuplicateFinder.fingerprint(image)
              for name, image in (("a", base), ("b", copy), ("c", other))}
    groups, pairs = NearDuplicateFinder().group(prints)
    assert pairs == [("a", "b")]
    assert groups["a"] == groups["b"] != groups["c"]


def test_disjoint_sets():
    sets = DisjointSets("abcd")
    sets.union("a", "b")
    sets.union("c", "b")
    assert sets.find("c") == sets.find("a") != sets.find("d")
    assert sorted(len(g) for g in sets.groups().values()) == [1, 3]


def _manifest():
    return pd.DataFrame({
        "path": [f"p{i}" for i in range(8)],
        "frame": ["f0", "f0", "f1", "f2", "f3", "f4", "f5", "f6"],
        "video": ["v0", "v0", "v1", "v2", "v2", "v3", "v4", "v5"],
        "label": [0, 0, 1, 0, 0, 1, 1, 0],
        "pool": ["subset"] * 6 + ["small_extra", "small_extra"],
    })


def test_groups_join_frames_videos_and_duplicates():
    merged = merge_groups(_manifest(), {"p2": "p5"})  # p2 and p5 are near-duplicates
    group = dict(zip(merged["path"], merged["group"]))
    assert group["p0"] == group["p1"]                 # same frame
    assert group["p3"] == group["p4"]                 # same video
    assert group["p2"] == group["p5"]                 # near-duplicates
    assert group["p0"] != group["p2"]


def test_extras_linked_to_subset_are_dropped_and_others_go_to_test():
    merged = merge_groups(_manifest(), {"p6": "p0"})
    cleaned, dropped = drop_linked_extras(merged)
    assert dropped == 1 and "p6" not in set(cleaned["path"])
    split = group_split(cleaned, seed=1)
    assert split.loc[split["path"] == "p7", "split"].item() == "test"
    assert check_no_leak(split)


def test_split_is_deterministic_and_has_no_leak(crops_dir):
    manifest = pd.read_csv(crops_dir / "split_manifest.csv")
    first = group_split(manifest.drop(columns="split"), seed=3)
    second = group_split(manifest.drop(columns="split"), seed=3)
    assert first["split"].tolist() == second["split"].tolist()
    assert check_no_leak(first)
    assert set(first["split"]) == {"train", "val", "test"}


def test_leak_check_uses_sets_and_finds_a_leak():
    table = pd.DataFrame({"split": ["train", "test", "val"], "video": ["v1", "v1", "v2"],
                          "group": ["g1", "g2", "g3"]})
    leaks = find_leaks(table, columns=("video", "group"))
    assert leaks == {"video": {"v1"}, "group": set()}
    assert not check_no_leak(table, columns=("video", "group"))


def test_prepare_writes_report_and_dataset_reads_crops(crops_dir):
    report = json.loads((crops_dir / "data_report.json").read_text())
    assert all(count == 0 for count in report["leaks_checked_with_sets"].values())
    assert report["near_duplicate_pairs"] >= 1      # the synthetic copies "DUP (k)"
    train = FlyingObjectCrops(crops_dir, "train")
    image, label = train[0]
    assert image.mode == "RGB" and label in (0, 1)
    assert set(train.labels()) == {0, 1}
    small = FlyingObjectCrops(crops_dir, "test", max_box_px=48)
    assert all(size < 48 for size in small.box_sizes())


def test_class_map_from_data_yaml(tmp_path):
    (tmp_path / "data.yaml").write_text("nc: 2\nnames: ['Bird', 'drone']\n")
    assert read_class_map(tmp_path) == {0: "bird", 1: "drone"}
    (tmp_path / "data.yaml").write_text("names:\n  0: drone\n  1: bird\n")
    assert read_class_map(tmp_path) == {0: "drone", 1: "bird"}


def test_reads_boxes_and_segmentation_polygons(tmp_path):
    from dronebird.data.crops import YoloCropExtractor
    label = tmp_path / "frame.txt"
    label.write_text("1 0.5 0.5 0.2 0.1\n0 0.1 0.1 0.3 0.1 0.3 0.3 0.1 0.3\n7 0.5 0.5 0.1 0.1\n")
    extractor = YoloCropExtractor(tmp_path, tmp_path / "out", {0: "bird", 1: "drone"})
    boxes = extractor.read_boxes(label)
    assert len(boxes) == 2  # class 7 is not mapped
    assert (boxes[0].label, boxes[0].w, boxes[0].h) == (1, 0.2, 0.1)
    assert boxes[1].label == 0
    assert abs(boxes[1].cx - 0.2) < 1e-9 and abs(boxes[1].w - 0.2) < 1e-9
    assert extractor.read_all_boxes({"frame.jpg": label}) == {"frame.jpg": boxes}
