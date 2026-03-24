#!/usr/bin/env python3
"""Prepare the Hugging Face TrashNet dataset for WasteFusion.

This script downloads `garythung/trashnet` from Hugging Face Datasets, splits the
single source split into train/val/test, copies the images into a self-contained
directory tree, and writes a `labels.csv` file that matches the existing CSV
pipeline in `src.dataset`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

TRASHNET_DATASET_NAME = "garythung/trashnet"
TRASHNET_DEFAULT_CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a local TrashNet export for WasteFusion.")
    parser.add_argument("--dataset_name", type=str, default=TRASHNET_DATASET_NAME)
    parser.add_argument("--output_dir", type=str, default="data/trashnet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    return parser.parse_args()


def infer_class_names(dataset: Any) -> list[str]:
    label_feature = None
    if hasattr(dataset, "features") and hasattr(dataset.features, "get"):
        label_feature = dataset.features.get("label")

    names = getattr(label_feature, "names", None)
    return list(names) if names else TRASHNET_DEFAULT_CLASS_NAMES


def build_index_frame(dataset: Any, class_names: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dataset_index in range(len(dataset)):
        label_idx = int(dataset[dataset_index]["label"])
        rows.append(
            {
                "dataset_index": dataset_index,
                "label": class_names[label_idx],
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("TrashNet dataset is empty.")
    return frame


def split_frame(
    frame: pd.DataFrame,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> dict[str, pd.DataFrame]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_val, test = train_test_split(
        frame,
        test_size=test_ratio,
        random_state=seed,
        stratify=frame["label"],
    )

    train_size = train_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        train_size=train_size,
        random_state=seed,
        stratify=train_val["label"],
    )

    return {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def materialize_split(
    dataset: Any,
    frame: pd.DataFrame,
    output_dir: Path,
    split: str,
) -> pd.DataFrame:
    rows: list[dict[str, str]] = []

    for split_index, row in enumerate(frame.itertuples(index=False)):
        example = dataset[int(row.dataset_index)]
        label = str(row.label)
        image = example["image"].convert("RGB")

        image_dir = output_dir / "images" / split / label
        image_dir.mkdir(parents=True, exist_ok=True)
        image_path = image_dir / f"{split}_{label}_{split_index:06d}.png"
        image.save(image_path)

        rows.append(
            {
                "image_path": str(image_path.relative_to(output_dir)),
                "label": label,
                "split": split,
            }
        )

    return pd.DataFrame(rows)


def prepare_trashnet_dataset(
    dataset: Any,
    output_dir: Path,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = infer_class_names(dataset)
    frame = build_index_frame(dataset, class_names)
    split_frames = split_frame(frame, seed, train_ratio, val_ratio, test_ratio)

    final_frames = []
    for split in ("train", "val", "test"):
        final_frames.append(materialize_split(dataset, split_frames[split], output_dir, split))

    labels_df = pd.concat(final_frames, ignore_index=True)
    labels_csv = output_dir / "labels.csv"
    labels_df.to_csv(labels_csv, index=False)
    return labels_csv


def main() -> None:
    args = parse_args()

    dataset = load_dataset(args.dataset_name, split="train")
    labels_csv = prepare_trashnet_dataset(
        dataset=dataset,
        output_dir=Path(args.output_dir),
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    print("Prepared TrashNet dataset.")
    print(f"Rows: {len(dataset)}")
    print(f"Labels CSV: {labels_csv}")


if __name__ == "__main__":
    main()
