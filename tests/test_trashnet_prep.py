from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image

from scripts.prepare_trashnet_dataset import prepare_trashnet_dataset


class FakeTrashNetDataset:
    def __init__(self, examples: list[dict[str, object]], class_names: list[str]) -> None:
        self._examples = examples
        self.features = {"label": SimpleNamespace(names=class_names)}

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, object]:
        return self._examples[index]


def make_example(label_idx: int, color: tuple[int, int, int]) -> dict[str, object]:
    image = Image.new("RGB", (16, 16), color=color)
    return {"image": image, "label": label_idx}


def test_prepare_trashnet_dataset_writes_split_csv_and_images(tmp_path: Path) -> None:
    class_names = ["cardboard", "glass", "metal"]
    examples = [
        make_example(0, (255, 0, 0)),
        make_example(0, (250, 10, 10)),
        make_example(0, (245, 20, 20)),
        make_example(0, (240, 30, 30)),
        make_example(1, (0, 255, 0)),
        make_example(1, (10, 250, 10)),
        make_example(1, (20, 245, 20)),
        make_example(1, (30, 240, 30)),
        make_example(2, (0, 0, 255)),
        make_example(2, (10, 10, 250)),
        make_example(2, (20, 20, 245)),
        make_example(2, (30, 30, 240)),
    ]
    dataset = FakeTrashNetDataset(examples, class_names)

    labels_csv = prepare_trashnet_dataset(
        dataset=dataset,
        output_dir=tmp_path,
        seed=42,
        train_ratio=0.5,
        val_ratio=0.25,
        test_ratio=0.25,
    )

    assert labels_csv.exists()

    frame = pd.read_csv(labels_csv)
    assert set(frame.columns) == {"image_path", "label", "split"}
    assert set(frame["split"]) == {"train", "val", "test"}
    assert set(frame["label"]) == set(class_names)

    for rel_path in frame["image_path"].tolist():
        assert (tmp_path / rel_path).exists()
