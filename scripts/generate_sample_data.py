#!/usr/bin/env python3
"""Generate a tiny synthetic sample dataset for WasteFusion smoke tests.

The generated images are simple RGB patterns saved as .ppm files to avoid
external image dependencies during bootstrapping.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

CLASS_NAMES = ["low", "medium", "high"]
SPLITS_PER_CLASS = {
    "train": 6,
    "val": 2,
    "test": 2,
}
IMAGE_SIZE = 96
SEED = 42


def base_color(label: str) -> tuple[int, int, int]:
    if label == "low":
        return (70, 170, 80)
    if label == "medium":
        return (210, 180, 80)
    if label == "high":
        return (180, 70, 70)
    raise ValueError(label)


def generate_pixels(label: str, width: int, height: int, rng: random.Random) -> list[tuple[int, int, int]]:
    br, bg, bb = base_color(label)
    pixels = []
    for y in range(height):
        for x in range(width):
            noise = rng.randint(-25, 25)
            stripe = 10 if (x // 8) % 2 == 0 else -10
            r = max(0, min(255, br + noise + stripe))
            g = max(0, min(255, bg + noise - stripe // 2))
            b = max(0, min(255, bb + noise))
            pixels.append((r, g, b))
    return pixels


def write_ppm(path: Path, width: int, height: int, pixels: list[tuple[int, int, int]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write("P3\n")
        f.write(f"{width} {height}\n")
        f.write("255\n")
        for r, g, b in pixels:
            f.write(f"{r} {g} {b}\n")


def main() -> None:
    root = Path("data/sample_data")
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    rows = []
    for label in CLASS_NAMES:
        label_dir = root / label
        label_dir.mkdir(parents=True, exist_ok=True)

        idx = 0
        for split, count in SPLITS_PER_CLASS.items():
            for _ in range(count):
                idx += 1
                file_name = f"{label}_{idx:03d}.ppm"
                path = label_dir / file_name
                pixels = generate_pixels(label, IMAGE_SIZE, IMAGE_SIZE, rng)
                write_ppm(path, IMAGE_SIZE, IMAGE_SIZE, pixels)
                rows.append(
                    {
                        "image_path": str(path.relative_to(root)),
                        "label": label,
                        "split": split,
                    }
                )

    labels_csv = root / "labels.csv"
    with labels_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "label", "split"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Generated {len(rows)} images at {root}")


if __name__ == "__main__":
    main()
