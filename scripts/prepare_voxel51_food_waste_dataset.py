#!/usr/bin/env python3
"""Prepare the Voxel51 food-waste dataset for WasteFusion.

This script downloads metadata from `Voxel51/food-waste-dataset`, derives
`low`/`medium`/`high` severity labels from per-sample waste ratios, copies
images into a local train/val/test folder tree, and writes `labels.csv`
compatible with the existing `src.dataset` CSV pipeline.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

VOXEL51_DATASET_NAME = "Voxel51/food-waste-dataset"
DEFAULT_CLASS_NAMES = ["low", "medium", "high"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Voxel51 food-waste dataset for WasteFusion.")
    parser.add_argument("--dataset_name", type=str, default=VOXEL51_DATASET_NAME)
    parser.add_argument("--output_dir", type=str, default="data/voxel51_food_waste")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="Validation fraction carved from source-train samples.",
    )
    parser.add_argument(
        "--low_threshold",
        type=float,
        default=0.2,
        help="Waste ratio threshold for low->medium boundary.",
    )
    parser.add_argument(
        "--medium_threshold",
        type=float,
        default=0.5,
        help="Waste ratio threshold for medium->high boundary.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional cap for quick debugging.",
    )
    return parser.parse_args()


def parse_numeric(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if not text:
        return None

    if "." in text and "," in text:
        normalized = text.replace(".", "").replace(",", ".")
    elif "," in text:
        normalized = text.replace(",", ".")
    else:
        normalized = text

    try:
        return float(normalized)
    except ValueError:
        return None


def compute_waste_ratio(sample: dict[str, Any]) -> float:
    weight_before = parse_numeric(sample.get("weight_before"))
    weight_after = parse_numeric(sample.get("weight_after"))
    if weight_before is not None and weight_before > 0 and weight_after is not None:
        ratio = weight_after / weight_before
        return max(0.0, min(1.0, ratio))

    return_percentages = sample.get("return_percentage")
    if isinstance(return_percentages, list):
        parsed = [parse_numeric(v) for v in return_percentages]
        values = [v for v in parsed if v is not None]
        if values:
            ratio = (sum(values) / len(values)) / 100.0
            return max(0.0, min(1.0, ratio))

    raise ValueError("Unable to compute waste ratio from sample (missing weight and return data).")


def label_from_waste_ratio(ratio: float, low_threshold: float, medium_threshold: float) -> str:
    if not (0.0 <= low_threshold < medium_threshold <= 1.0):
        raise ValueError("Expected thresholds to satisfy 0 <= low_threshold < medium_threshold <= 1.")

    if ratio < low_threshold:
        return "low"
    if ratio < medium_threshold:
        return "medium"
    return "high"


def load_samples_json(dataset_name: str) -> list[dict[str, Any]]:
    metadata_path = hf_hub_download(
        repo_id=dataset_name,
        repo_type="dataset",
        filename="samples.json",
    )
    with Path(metadata_path).open("r", encoding="utf-8") as f:
        payload = json.load(f)

    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected non-empty 'samples' list in samples.json.")
    return samples


def build_index_frame(
    samples: list[dict[str, Any]],
    seed: int,
    low_threshold: float,
    medium_threshold: float,
    max_samples: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sample in samples:
        source_image_path = sample.get("filepath")
        if not source_image_path:
            continue

        source_split = str(sample.get("split", "train")).lower()
        if source_split not in {"train", "test"}:
            source_split = "train"

        waste_ratio = compute_waste_ratio(sample)
        rows.append(
            {
                "source_image_path": str(source_image_path),
                "source_split": source_split,
                "waste_ratio": waste_ratio,
                "label": label_from_waste_ratio(waste_ratio, low_threshold, medium_threshold),
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No valid samples found in dataset metadata.")

    if max_samples is not None and max_samples > 0 and max_samples < len(frame):
        frame = frame.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    return frame


def stratified_or_random_split(
    frame: pd.DataFrame,
    test_size: float,
    seed: int,
    label_col: str = "label",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(frame) < 2:
        raise ValueError("Need at least 2 samples to split.")

    stratify = frame[label_col] if frame[label_col].nunique() > 1 else None
    try:
        left, right = train_test_split(
            frame,
            test_size=test_size,
            random_state=seed,
            stratify=stratify,
        )
        return left.reset_index(drop=True), right.reset_index(drop=True)
    except ValueError:
        shuffled = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n_right = max(1, int(round(len(shuffled) * test_size)))
        n_right = min(n_right, len(shuffled) - 1)
        right = shuffled.iloc[:n_right].reset_index(drop=True)
        left = shuffled.iloc[n_right:].reset_index(drop=True)
        return left, right


def assign_final_splits(frame: pd.DataFrame, val_ratio: float, seed: int) -> pd.DataFrame:
    if not (0.0 < val_ratio < 1.0):
        raise ValueError("val_ratio must satisfy 0 < val_ratio < 1.")

    source_test = frame[frame["source_split"] == "test"].copy()
    source_train = frame[frame["source_split"] != "test"].copy()

    if source_train.empty:
        raise ValueError("No source train samples found.")

    if source_test.empty:
        source_train, source_test = stratified_or_random_split(source_train, test_size=0.2, seed=seed)

    train_frame, val_frame = stratified_or_random_split(source_train, test_size=val_ratio, seed=seed)

    train_frame["split"] = "train"
    val_frame["split"] = "val"
    source_test["split"] = "test"

    result = pd.concat([train_frame, val_frame, source_test], ignore_index=True)
    for split_name in ("train", "val", "test"):
        if result[result["split"] == split_name].empty:
            raise ValueError(f"Split '{split_name}' is empty after processing.")
    return result


def default_download_image(dataset_name: str, source_image_path: str) -> Path:
    local_path = hf_hub_download(
        repo_id=dataset_name,
        repo_type="dataset",
        filename=source_image_path,
    )
    return Path(local_path)


def materialize_dataset(
    frame: pd.DataFrame,
    output_dir: Path,
    download_image: Callable[[str], Path],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for split in ("train", "val", "test"):
        split_frame = frame[frame["split"] == split].reset_index(drop=True)
        for split_index, row in enumerate(split_frame.itertuples(index=False)):
            source_image_path = str(row.source_image_path)
            label = str(row.label)
            local_source = Path(download_image(source_image_path))
            suffix = local_source.suffix.lower() or ".jpg"

            image_dir = output_dir / "images" / split / label
            image_dir.mkdir(parents=True, exist_ok=True)
            image_path = image_dir / f"{split}_{label}_{split_index:06d}{suffix}"
            shutil.copy2(local_source, image_path)

            rows.append(
                {
                    "image_path": str(image_path.relative_to(output_dir)),
                    "label": label,
                    "split": split,
                    "waste_ratio": float(row.waste_ratio),
                    "source_split": str(row.source_split),
                    "source_image_path": source_image_path,
                }
            )

    return pd.DataFrame(rows)


def write_labeling_policy(path: Path, low_threshold: float, medium_threshold: float) -> None:
    path.write_text(
        "# Voxel51 Food-Waste Severity Labeling Policy\n\n"
        "Labels are derived from `waste_ratio = weight_after / weight_before`.\n\n"
        "Thresholds:\n"
        f"- `low`: waste_ratio < {low_threshold}\n"
        f"- `medium`: {low_threshold} <= waste_ratio < {medium_threshold}\n"
        f"- `high`: waste_ratio >= {medium_threshold}\n",
        encoding="utf-8",
    )


def prepare_voxel51_food_waste_dataset(
    samples: list[dict[str, Any]],
    output_dir: Path,
    dataset_name: str,
    seed: int,
    val_ratio: float,
    low_threshold: float,
    medium_threshold: float,
    max_samples: int | None = None,
    download_image: Callable[[str], Path] | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    index_frame = build_index_frame(
        samples=samples,
        seed=seed,
        low_threshold=low_threshold,
        medium_threshold=medium_threshold,
        max_samples=max_samples,
    )
    split_frame = assign_final_splits(index_frame, val_ratio=val_ratio, seed=seed)

    image_downloader = download_image or (lambda source_path: default_download_image(dataset_name, source_path))
    labels_frame = materialize_dataset(split_frame, output_dir=output_dir, download_image=image_downloader)

    labels_csv = output_dir / "labels.csv"
    labels_frame.to_csv(labels_csv, index=False)
    write_labeling_policy(output_dir / "labeling_policy.md", low_threshold, medium_threshold)
    return labels_csv


def main() -> None:
    args = parse_args()

    samples = load_samples_json(args.dataset_name)
    labels_csv = prepare_voxel51_food_waste_dataset(
        samples=samples,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
        seed=args.seed,
        val_ratio=args.val_ratio,
        low_threshold=args.low_threshold,
        medium_threshold=args.medium_threshold,
        max_samples=args.max_samples,
    )

    frame = pd.read_csv(labels_csv)
    print("Prepared Voxel51 food-waste dataset.")
    print(f"Rows: {len(frame)}")
    print(f"Split counts: {frame['split'].value_counts().to_dict()}")
    print(f"Class counts: {frame['label'].value_counts().to_dict()}")
    print(f"Labels CSV: {labels_csv}")
    print(f"Class names: {DEFAULT_CLASS_NAMES}")


if __name__ == "__main__":
    main()
