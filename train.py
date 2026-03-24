from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.checkpointing import load_checkpoint, restore_model_state
from src.dataset import create_dataloaders
from src.engine import evaluate_loader, fit
from src.metrics import save_confusion_matrix, save_misclassified_grid, save_per_class_report
from src.models import create_model, trainable_parameters
from src.runtime import ensure_supported_python
from src.utils import (
    apply_overrides,
    compute_class_weights,
    load_yaml,
    plot_training_curves,
    resolve_config_relative_paths,
    save_json,
    save_yaml,
    select_device,
    set_seed,
    setup_run_dirs,
    resolve_existing_path,
    timestamp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train WasteFusion models.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--run_name", type=str, default=None, help="Custom run name.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=None,
        help="Optional key=value overrides, e.g., model.name=efficientnet_b0 training.epochs=5",
    )
    return parser.parse_args()


def build_optimizer(model: torch.nn.Module, training_cfg: dict[str, Any]):
    name = str(training_cfg.get("optimizer", "adamw")).lower()
    lr = float(training_cfg.get("learning_rate", 3e-4))
    weight_decay = float(training_cfg.get("weight_decay", 1e-4))

    params = trainable_parameters(model)
    if not params:
        raise ValueError("No trainable parameters found. Check freeze_backbone settings.")

    if name == "adamw":
        return AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        momentum = float(training_cfg.get("momentum", 0.9))
        return SGD(params, lr=lr, weight_decay=weight_decay, momentum=momentum)
    raise ValueError(f"Unsupported optimizer '{name}'")


def build_scheduler(optimizer, training_cfg: dict[str, Any]):
    scheduler_name = str(training_cfg.get("scheduler", "cosine")).lower()
    epochs = int(training_cfg.get("epochs", 10))

    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if scheduler_name == "plateau":
        return ReduceLROnPlateau(optimizer, mode="max", patience=2, factor=0.5)

    raise ValueError(f"Unsupported scheduler '{scheduler_name}'")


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

    config = load_yaml(config_path)
    config = apply_overrides(config, args.override)
    config = resolve_config_relative_paths(config, config_path)

    seed = int(config.get("seed", 42))
    set_seed(seed)

    output_root = Path(config.get("output", {}).get("root_dir", "outputs"))
    experiment_tag = str(config.get("experiment", {}).get("tag", "baseline"))
    run_name = args.run_name or f"{experiment_tag}_{timestamp()}"
    run_dirs = setup_run_dirs(output_root=output_root, run_name=run_name)

    config["runtime"] = {
        "run_name": run_name,
        "config_path": str(config_path.resolve()),
    }
    save_yaml(config, run_dirs["run_dir"] / "config_resolved.yaml")

    device = select_device(config.get("training", {}).get("device"))

    loaders, split_frames, class_names = create_dataloaders(config["data"], seed=seed)

    model_cfg = config.get("model", {})
    model_name = str(model_cfg.get("name", "resnet18"))
    model = create_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=bool(model_cfg.get("pretrained", True)),
        freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
    )
    model = model.to(device)

    training_cfg = config.get("training", {})

    if bool(training_cfg.get("use_weighted_loss", False)):
        class_weights = compute_class_weights(
            split_frames["train"]["label_idx"].astype(int).tolist(),
            num_classes=len(class_names),
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, training_cfg)
    scheduler = build_scheduler(optimizer, training_cfg)

    checkpoint_path = run_dirs["checkpoints_dir"] / "best_model.pt"
    history, best_state = fit(
        model=model,
        loaders=loaders,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        class_names=class_names,
        epochs=int(training_cfg.get("epochs", 10)),
        patience=int(training_cfg.get("early_stopping_patience", 4)),
        checkpoint_path=checkpoint_path,
        checkpoint_dir=run_dirs["checkpoints_dir"],
        save_every_epoch=bool(training_cfg.get("save_every_epoch", False)),
        gradient_clip_norm=training_cfg.get("gradient_clip_norm", None),
        run_name=run_name,
        model_name=model_name,
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(run_dirs["metrics_dir"] / "training_history.csv", index=False)
    save_json({"history": history}, run_dirs["metrics_dir"] / "training_history.json")
    plot_training_curves(history, run_dirs["plots_dir"] / "training_curves.png")

    if not best_state:
        raise RuntimeError("Training ended without a saved best checkpoint.")

    best_checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    restore_model_state(model, best_checkpoint, strict=True)

    val_result = evaluate_loader(model, loaders["val"], criterion, device, class_names, desc="final val")
    test_result = evaluate_loader(model, loaders["test"], criterion, device, class_names, desc="final test")

    persist_eval_outputs(val_result, class_names, "val", run_dirs["metrics_dir"], run_dirs["plots_dir"])
    persist_eval_outputs(test_result, class_names, "test", run_dirs["metrics_dir"], run_dirs["plots_dir"])

    summary = {
        "run_name": run_name,
        "model_name": model_name,
        "device": str(device),
        "best_epoch": int(best_checkpoint.get("epoch", -1)),
        "best_val_macro_f1": float(best_checkpoint.get("val_macro_f1", 0.0)),
        "best_val_accuracy": float(best_checkpoint.get("val_accuracy", 0.0)),
        "final_val_macro_f1": float(val_result["macro_f1"]),
        "final_test_macro_f1": float(test_result["macro_f1"]),
        "final_test_accuracy": float(test_result["accuracy"]),
        "checkpoint_path": str(checkpoint_path),
    }
    save_json(summary, run_dirs["run_dir"] / "summary.json")

    print("Training complete.")
    print(f"Run directory: {run_dirs['run_dir']}")
    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Final test accuracy: {test_result['accuracy']:.4f}")
    print(f"Final test macro F1: {test_result['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
