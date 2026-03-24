from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.checkpointing import load_checkpoint, restore_model_state
from src.dataset import create_dataloaders
from src.engine import evaluate_loader
from src.metrics import save_confusion_matrix, save_misclassified_grid, save_per_class_report
from src.models import create_model
from src.runtime import ensure_supported_python
from src.utils import (
    apply_overrides,
    load_yaml,
    resolve_config_relative_paths,
    resolve_existing_path,
    save_json,
    save_yaml,
    select_device,
    set_seed,
    setup_eval_dirs,
    timestamp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained WasteFusion checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pt/.pth checkpoint.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--output_dir", type=str, default="outputs", help="Root output directory.")
    parser.add_argument("--override", nargs="*", default=None)
    return parser.parse_args()


def persist_eval_outputs(
    result: dict[str, Any],
    class_names: list[str],
    split: str,
    metrics_dir: Path,
    plots_dir: Path,
) -> None:
    metrics_payload = {
        "split": split,
        "loss": result.get("loss"),
        "accuracy": result["accuracy"],
        "macro_precision": result["macro_precision"],
        "macro_recall": result["macro_recall"],
        "macro_f1": result["macro_f1"],
        "confusion_matrix": result["confusion_matrix"],
        "classification_report": result["classification_report"],
    }
    save_json(metrics_payload, metrics_dir / f"{split}_metrics.json")

    save_per_class_report(
        result["classification_report"],
        metrics_dir / f"{split}_per_class_report.csv",
    )

    cm = np.array(result["confusion_matrix"], dtype=int)
    save_confusion_matrix(
        cm,
        class_names,
        plots_dir / f"{split}_confusion_matrix.png",
        title=f"{split.title()} Confusion Matrix",
    )

    save_misclassified_grid(
        image_paths=result["image_paths"],
        y_true=result["y_true"],
        y_pred=result["y_pred"],
        class_names=class_names,
        output_path=plots_dir / f"{split}_misclassified_grid.png",
        max_items=16,
    )


def main() -> None:
    ensure_supported_python()
    args = parse_args()

    repo_root = Path(__file__).resolve().parent
    config_path = resolve_existing_path(args.config, base_dir=repo_root)
    checkpoint_path = resolve_existing_path(args.checkpoint, base_dir=repo_root)

    config = load_yaml(config_path)
    config = apply_overrides(config, args.override)
    config = resolve_config_relative_paths(config, config_path)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    ckpt_class_names = checkpoint.get("class_names")
    if ckpt_class_names:
        config.setdefault("data", {})["class_names"] = ckpt_class_names

    model_name = str(checkpoint.get("model_name", config.get("model", {}).get("name", "resnet18")))
    class_names = config["data"].get("class_names", ckpt_class_names)
    if class_names is None:
        raise ValueError("Could not infer class names from config or checkpoint.")

    loaders, _, class_names = create_dataloaders(config["data"], seed=seed)
    device = select_device(config.get("training", {}).get("device"))

    model = create_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
    ).to(device)

    restore_model_state(model, checkpoint, strict=False)

    criterion = nn.CrossEntropyLoss()

    result = evaluate_loader(
        model=model,
        loader=loaders[args.split],
        criterion=criterion,
        device=device,
        class_names=class_names,
        desc=f"evaluate {args.split}",
    )

    eval_name = f"{checkpoint_path.stem}_{args.split}_{timestamp()}"
    eval_dirs = setup_eval_dirs(args.output_dir, eval_name)

    persist_eval_outputs(result, class_names, args.split, eval_dirs["metrics_dir"], eval_dirs["plots_dir"])

    eval_summary = {
        "split": args.split,
        "checkpoint": str(checkpoint_path.resolve()),
        "model_name": model_name,
        "device": str(device),
        "accuracy": result["accuracy"],
        "macro_f1": result["macro_f1"],
        "macro_precision": result["macro_precision"],
        "macro_recall": result["macro_recall"],
    }
    save_json(eval_summary, eval_dirs["eval_dir"] / "summary.json")
    save_yaml(config, eval_dirs["eval_dir"] / "config_resolved.yaml")

    print("Evaluation complete.")
    print(f"Artifacts written to: {eval_dirs['eval_dir']}")
    print(f"Accuracy: {result['accuracy']:.4f} | Macro F1: {result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
