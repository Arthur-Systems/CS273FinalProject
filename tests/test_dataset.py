from pathlib import Path

from src.dataset import create_dataloaders


def test_csv_dataset_loader_split_integrity() -> None:
    cfg = {
        "mode": "csv",
        "root_dir": "data/sample_data",
        "csv_path": "data/sample_data/labels.csv",
        "image_col": "image_path",
        "label_col": "label",
        "split_col": "split",
        "class_names": ["low", "medium", "high"],
        "image_size": 128,
        "batch_size": 4,
        "num_workers": 0,
        "augmentation": True,
    }

    loaders, split_frames, class_names = create_dataloaders(cfg, seed=42)

    assert class_names == ["low", "medium", "high"]
    assert set(split_frames.keys()) == {"train", "val", "test"}
    assert len(split_frames["train"]) > 0
    assert len(split_frames["val"]) > 0
    assert len(split_frames["test"]) > 0

    seen_paths = set()
    for split in ["train", "val", "test"]:
        assert set(split_frames[split]["label"].unique()).issubset(set(class_names))
        for path in split_frames[split]["image_path"].tolist():
            assert Path(path).exists()
            assert path not in seen_paths
            seen_paths.add(path)

    assert len(loaders["train"]) >= 1
