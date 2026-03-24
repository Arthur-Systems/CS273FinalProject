#!/usr/bin/env python3
"""Prepare a Food-101 subset for WasteFusion with heuristic severity labels.

This script downloads Food-101 via torchvision, selects a subset of source classes,
maps them to waste-severity labels (low/medium/high), creates stratified splits,
and writes `labels.csv` plus an optional copied image folder structure.
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision.datasets import Food101

HEURISTIC_CLASS_TO_SEVERITY = {
    # low waste potential (lighter foods or produce-heavy)
    "caesar_salad": "low",
    "greek_salad": "low",
    "edamame": "low",
    "sashimi": "low",
    "seaweed_salad": "low",
    "bruschetta": "low",
    "fruit_tart": "low",
    "strawberry_shortcake": "low",
    "caprese_salad": "low",
    "ceviche": "low",
    # medium waste potential
    "pizza": "medium",
    "club_sandwich": "medium",
    "grilled_cheese_sandwich": "medium",
    "hamburger": "medium",
    "hot_dog": "medium",
    "omelette": "medium",
    "french_toast": "medium",
    "spaghetti_bolognese": "medium",
    "ramen": "medium",
    "dumplings": "medium",
    # high waste potential (heavy/fried/dessert-rich)
    "nachos": "high",
    "french_fries": "high",
    "fried_calamari": "high",
    "donuts": "high",
    "apple_pie": "high",
    "cheesecake": "high",
    "ice_cream": "high",
    "poutine": "high",
    "macaroni_and_cheese": "high",
    "ribs": "high",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create Food-101 waste-severity subset.")
    parser.add_argument("--data_root", type=str, default="data/food101_raw")
    parser.add_argument("--output_dir", type=str, default="data/food101_waste")
    parser.add_argument("--max_per_source_class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--copy_images", action="store_true", help="Copy selected images into output_dir/images.")
    parser.add_argument(
        "--manual_corrections",
        type=str,
        default=None,
        help="Optional CSV with columns: image_path,label to override heuristic labels.",
    )
    return parser.parse_args()


def load_food101_records(data_root: Path) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        dataset = Food101(root=str(data_root), split=split, download=True)
        rows = []
        for image_path, class_idx in zip(dataset._image_files, dataset._labels):
            class_name = dataset.classes[class_idx]
            rows.append(
                {
                    "source_split": split,
                    "source_class": class_name,
                    "source_image_path": str(image_path),
                }
            )
        frames.append(pd.DataFrame(rows))

    return pd.concat(frames, ignore_index=True)


def stratified_split(df: pd.DataFrame, seed: int, train_ratio: float, val_ratio: float, test_ratio: float) -> pd.DataFrame:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    train_val, test = train_test_split(
        df,
        test_size=test_ratio,
        random_state=seed,
        stratify=df["label"],
    )

    train_size = train_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val,
        train_size=train_size,
        random_state=seed,
        stratify=train_val["label"],
    )

    train = train.copy()
    val = val.copy()
    test = test.copy()
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"

    return pd.concat([train, val, test], ignore_index=True)


def apply_manual_corrections(df: pd.DataFrame, corrections_csv: Path) -> pd.DataFrame:
    corrections = pd.read_csv(corrections_csv)
    required = {"image_path", "label"}
    missing = required - set(corrections.columns)
    if missing:
        raise ValueError(f"manual_corrections missing columns: {sorted(missing)}")

    updated = df.copy()
    correction_map = dict(zip(corrections["image_path"], corrections["label"]))

    def maybe_override(row):
        key = row["image_path"]
        return correction_map.get(key, row["label"])

    updated["label"] = updated.apply(maybe_override, axis=1)
    return updated


def write_heuristic_rubric(path: Path) -> None:
    path.write_text(
        "# Food-101 Heuristic Labeling Rubric\n\n"
        "This dataset is a bootstrap approximation for waste severity.\n"
        "Each source Food-101 class is mapped to low/medium/high based on a rough\n"
        "waste-potential heuristic (portion heaviness, fried/dessert density, and\n"
        "typical leftover patterns).\n\n"
        "Manual corrections should be recorded in a CSV and applied with\n"
        "`--manual_corrections`.\n\n"
        "## Mapping\n"
        f"{pd.Series(HEURISTIC_CLASS_TO_SEVERITY).sort_index().to_string()}\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records = load_food101_records(Path(args.data_root))
    records = records[records["source_class"].isin(HEURISTIC_CLASS_TO_SEVERITY.keys())].copy()

    sampled = (
        records.groupby("source_class", group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), args.max_per_source_class), random_state=args.seed))
        .reset_index(drop=True)
    )

    sampled["label"] = sampled["source_class"].map(HEURISTIC_CLASS_TO_SEVERITY)

    image_root = output_dir / "images"
    image_root.mkdir(parents=True, exist_ok=True)

    if args.copy_images:
        relative_paths = []
        for idx, row in sampled.iterrows():
            src = Path(row["source_image_path"])
            label = row["label"]
            dst_dir = image_root / label
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst_name = f"{row['source_split']}_{row['source_class']}_{idx:06d}{src.suffix.lower()}"
            dst = dst_dir / dst_name
            shutil.copy2(src, dst)
            relative_paths.append(str(dst.relative_to(output_dir)))
        sampled["image_path"] = relative_paths
    else:
        sampled["image_path"] = sampled["source_image_path"]

    final_df = stratified_split(
        sampled[["image_path", "label"]].copy(),
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    if args.manual_corrections:
        final_df = apply_manual_corrections(final_df, Path(args.manual_corrections))

    labels_csv = output_dir / "labels.csv"
    final_df.to_csv(labels_csv, index=False)
    write_heuristic_rubric(output_dir / "heuristic_rubric.md")

    print("Prepared Food-101 subset.")
    print(f"Rows: {len(final_df)}")
    print(f"Labels CSV: {labels_csv}")


if __name__ == "__main__":
    main()
