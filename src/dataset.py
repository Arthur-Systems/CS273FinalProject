from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .utils import DEFAULT_CLASS_NAMES

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".ppm"}
SPLITS = ("train", "val", "test")


class WasteImageDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        transform: transforms.Compose,
        image_col: str = "image_path",
        label_col: str = "label_idx",
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.image_col = image_col
        self.label_col = label_col

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.frame.iloc[index]
        image_path = Path(row[self.image_col])
        with Image.open(image_path) as img:
            image = img.convert("RGB")
        image_tensor = self.transform(image)
        label_idx = int(row[self.label_col])
        return image_tensor, label_idx, str(image_path)


def build_transforms(image_size: int, augmentation: bool) -> tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    if augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(int(image_size * 1.14)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ]
        )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def create_dataloaders(
    data_cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, DataLoader], dict[str, pd.DataFrame], list[str]]:
    class_names = data_cfg.get("class_names", DEFAULT_CLASS_NAMES)
    label_col = data_cfg.get("label_col", "label")
    image_col = data_cfg.get("image_col", "image_path")
    split_col = data_cfg.get("split_col", "split")
    mode = data_cfg.get("mode", "folder").lower()

    if mode == "folder":
        split_frames = _load_from_folder(
            root_dir=Path(data_cfg["root_dir"]),
            class_names=class_names,
            seed=seed,
            train_ratio=float(data_cfg.get("train_ratio", 0.7)),
            val_ratio=float(data_cfg.get("val_ratio", 0.15)),
            test_ratio=float(data_cfg.get("test_ratio", 0.15)),
        )
    elif mode == "csv":
        split_frames = _load_from_csv(
            csv_path=Path(data_cfg["csv_path"]),
            root_dir=Path(data_cfg.get("root_dir", ".")),
            class_names=class_names,
            image_col=image_col,
            label_col=label_col,
            split_col=split_col,
            seed=seed,
            train_ratio=float(data_cfg.get("train_ratio", 0.7)),
            val_ratio=float(data_cfg.get("val_ratio", 0.15)),
            test_ratio=float(data_cfg.get("test_ratio", 0.15)),
        )
    else:
        raise ValueError(f"Unsupported data mode '{mode}'. Expected 'folder' or 'csv'.")

    class_to_idx = {name: i for i, name in enumerate(class_names)}
    for split in SPLITS:
        split_frames[split]["label_idx"] = split_frames[split][label_col].map(class_to_idx)

    image_size = int(data_cfg.get("image_size", 224))
    augmentation = bool(data_cfg.get("augmentation", True))
    train_transform, eval_transform = build_transforms(image_size=image_size, augmentation=augmentation)

    batch_size = int(data_cfg.get("batch_size", 16))
    num_workers = int(data_cfg.get("num_workers", 0))

    datasets = {
        "train": WasteImageDataset(split_frames["train"], train_transform, image_col=image_col),
        "val": WasteImageDataset(split_frames["val"], eval_transform, image_col=image_col),
        "test": WasteImageDataset(split_frames["test"], eval_transform, image_col=image_col),
    }

    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for split, ds in datasets.items()
    }

    return loaders, split_frames, class_names


def _load_from_folder(
    root_dir: Path,
    class_names: list[str],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, pd.DataFrame]:
    label_col = "label"
    image_col = "image_path"

    if _has_explicit_split_folders(root_dir, class_names):
        split_frames: dict[str, pd.DataFrame] = {}
        for split in SPLITS:
            rows: list[dict[str, str]] = []
            for label in class_names:
                label_dir = root_dir / split / label
                for image_path in _iter_images(label_dir):
                    rows.append({image_col: str(image_path), label_col: label})
            split_frames[split] = pd.DataFrame(rows)
        _validate_split_frames(split_frames, class_names, label_col)
        return split_frames

    rows = []
    for label in class_names:
        class_dir = root_dir / label
        for image_path in _iter_images(class_dir):
            rows.append({image_col: str(image_path), label_col: label})

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError(f"No images found under {root_dir}")

    _validate_labels(frame, class_names, label_col)
    return _stratified_split(frame, label_col, train_ratio, val_ratio, test_ratio, seed)


def _load_from_csv(
    csv_path: Path,
    root_dir: Path,
    class_names: list[str],
    image_col: str,
    label_col: str,
    split_col: str,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, pd.DataFrame]:
    frame = pd.read_csv(csv_path)

    required = {image_col, label_col}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    frame[image_col] = frame[image_col].map(lambda x: str((root_dir / str(x)).resolve()) if not Path(str(x)).is_absolute() else str(x))

    _validate_labels(frame, class_names, label_col)

    if split_col in frame.columns:
        split_values = set(frame[split_col].dropna().unique())
        if split_values.issuperset(set(SPLITS)):
            split_frames = {split: frame[frame[split_col] == split].copy() for split in SPLITS}
            _validate_split_frames(split_frames, class_names, label_col)
            return split_frames

    return _stratified_split(frame, label_col, train_ratio, val_ratio, test_ratio, seed)


def _iter_images(directory: Path):
    if not directory.exists():
        return []
    return [p for p in sorted(directory.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]


def _has_explicit_split_folders(root_dir: Path, class_names: list[str]) -> bool:
    for split in SPLITS:
        split_dir = root_dir / split
        if not split_dir.exists():
            return False
        if not any((split_dir / cls).exists() for cls in class_names):
            return False
    return True


def _validate_labels(frame: pd.DataFrame, class_names: list[str], label_col: str) -> None:
    invalid = sorted(set(frame[label_col].dropna().unique()) - set(class_names))
    if invalid:
        raise ValueError(
            "Found labels not in class_names: "
            f"{invalid}. Allowed labels: {class_names}."
        )


def _validate_split_frames(
    split_frames: dict[str, pd.DataFrame],
    class_names: list[str],
    label_col: str,
) -> None:
    for split in SPLITS:
        if split not in split_frames:
            raise ValueError(f"Missing split '{split}'")
        if split_frames[split].empty:
            raise ValueError(f"Split '{split}' is empty")
        _validate_labels(split_frames[split], class_names, label_col)


def _stratified_split(
    frame: pd.DataFrame,
    label_col: str,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, pd.DataFrame]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    stratify = frame[label_col] if frame[label_col].nunique() > 1 else None

    try:
        train_val, test = train_test_split(
            frame,
            test_size=test_ratio,
            random_state=seed,
            stratify=stratify,
        )
        train_size = train_ratio / (train_ratio + val_ratio)
        stratify_tv = train_val[label_col] if train_val[label_col].nunique() > 1 else None
        train, val = train_test_split(
            train_val,
            train_size=train_size,
            random_state=seed,
            stratify=stratify_tv,
        )
    except ValueError:
        shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, n - n_train - n_val)
        train = shuffled.iloc[:n_train]
        val = shuffled.iloc[n_train : n_train + n_val]
        test = shuffled.iloc[n_train + n_val : n_train + n_val + n_test]

    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
