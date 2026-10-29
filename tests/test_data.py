"""Data preparation: crops, grouping and the fixed-seed split."""
import pandas as pd

from dronebird.data.crops import group_key
from dronebird.data.dataset import FlyingObjectCrops
from dronebird.data.prepare import read_class_map
from dronebird.data.splits import check_no_leak, group_split


def test_group_key_keeps_frames_of_one_source_together():
    assert group_key("video03_frame_0042") == group_key("video03_frame_0107")
    assert group_key("pic_12_jpg.rf.abc123") == group_key("pic_12_jpg.rf.ffe001")
    assert group_key("pic_12_jpg.rf.abc123") != group_key("pic_13_jpg.rf.abc123")
    assert group_key("BT (1)") != group_key("BT (2)")  # untraceable: own group


def test_split_is_deterministic_and_has_no_group_leak(crops_dir):
    manifest = pd.read_csv(crops_dir / "manifest.csv")
    first = group_split(manifest, seed=3)
    second = group_split(manifest, seed=3)
    assert first["split"].tolist() == second["split"].tolist()
    assert check_no_leak(first)
    assert set(first["split"]) == {"train", "val", "test"}


def test_dataset_reads_crops_with_labels(crops_dir):
    train = FlyingObjectCrops(crops_dir, "train")
    image, label = train[0]
    assert image.mode == "RGB" and label in (0, 1)
    assert set(train.labels()) == {0, 1}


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
