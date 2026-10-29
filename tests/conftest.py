"""Shared fixtures: a small synthetic data set prepared once per test session."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dronebird.data.prepare import prepare_dataset  # noqa: E402
from dronebird.data.synthetic import make_synthetic_yolo  # noqa: E402


@pytest.fixture(scope="session")
def crops_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    source = make_synthetic_yolo(root / "yolo", images=64, size=160, seed=1, videos=16)
    prepare_dataset(source, root / "crops", max_images_per_class=None, split_seed=7)
    return root / "crops"
