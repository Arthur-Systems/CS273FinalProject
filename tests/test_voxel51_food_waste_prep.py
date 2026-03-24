from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.prepare_voxel51_food_waste_dataset import (
    label_from_waste_ratio,
    prepare_voxel51_food_waste_dataset,
)


def make_sample(image_path: str, split: str, weight_before: float, weight_after: float) -> dict[str, object]:
    return {
        "filepath": image_path,
        "split": split,
        "weight_before": weight_before,
        "weight_after": weight_after,
    }


def create_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (32, 32), color=(120, 80, 40))
    image.save(path)


def test_label_from_waste_ratio_threshold_boundaries() -> None:
    assert label_from_waste_ratio(0.19, low_threshold=0.2, medium_threshold=0.5) == "low"
    assert label_from_waste_ratio(0.2, low_threshold=0.2, medium_threshold=0.5) == "medium"
    assert label_from_waste_ratio(0.49, low_threshold=0.2, medium_threshold=0.5) == "medium"
    assert label_from_waste_ratio(0.5, low_threshold=0.2, medium_threshold=0.5) == "high"


def test_prepare_voxel51_food_waste_dataset_materializes_csv_and_images(tmp_path: Path) -> None:
    source_root = tmp_path / "source_repo"

    samples = [
        make_sample("data/train_000.jpg", "train", 100, 10),   # low
        make_sample("data/train_001.jpg", "train", 100, 15),   # low
        make_sample("data/train_002.jpg", "train", 100, 18),   # low
        make_sample("data/train_003.jpg", "train", 100, 30),   # medium
        make_sample("data/train_004.jpg", "train", 100, 35),   # medium
        make_sample("data/train_005.jpg", "train", 100, 45),   # medium
        make_sample("data/train_006.jpg", "train", 100, 60),   # high
        make_sample("data/train_007.jpg", "train", 100, 75),   # high
        make_sample("data/train_008.jpg", "train", 100, 90),   # high
        make_sample("data/test_000.jpg", "test", 100, 12),     # low
        make_sample("data/test_001.jpg", "test", 100, 32),     # medium
        make_sample("data/test_002.jpg", "test", 100, 80),     # high
    ]

    for sample in samples:
        create_image(source_root / str(sample["filepath"]))

    def fake_download(source_image_path: str) -> Path:
        return source_root / source_image_path

    output_dir = tmp_path / "prepared"
    labels_csv = prepare_voxel51_food_waste_dataset(
        samples=samples,
        output_dir=output_dir,
        dataset_name="Voxel51/food-waste-dataset",
        seed=42,
        val_ratio=0.3,
        low_threshold=0.2,
        medium_threshold=0.5,
        download_image=fake_download,
    )

    assert labels_csv.exists()

    frame = pd.read_csv(labels_csv)
    assert set(frame.columns) == {
        "image_path",
        "label",
        "split",
        "waste_ratio",
        "source_split",
        "source_image_path",
    }
    assert set(frame["split"]) == {"train", "val", "test"}
    assert set(frame["label"]) == {"low", "medium", "high"}

    test_source_splits = set(frame[frame["split"] == "test"]["source_split"].tolist())
    assert test_source_splits == {"test"}

    train_val_source_splits = set(frame[frame["split"] != "test"]["source_split"].tolist())
    assert train_val_source_splits == {"train"}

    for rel_path in frame["image_path"].tolist():
        assert (output_dir / rel_path).exists()
