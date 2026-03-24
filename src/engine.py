from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from .checkpointing import save_checkpoint
from .metrics import compute_classification_metrics


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    gradient_clip_norm: float | None = None,
    desc: str | None = None,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    image_paths: list[str] = []

    iterator = tqdm(loader, desc=desc, leave=False)

    for images, labels, paths in iterator:
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                if gradient_clip_norm:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()

        preds = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())
        image_paths.extend(paths)

    denom = max(1, len(loader.dataset))
    avg_loss = float(total_loss / denom)

    return {
        "loss": avg_loss,
        "y_true": y_true,
        "y_pred": y_pred,
        "image_paths": image_paths,
    }


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: list[str],
    desc: str = "evaluate",
) -> dict[str, Any]:
    output = run_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        device=device,
        optimizer=None,
        desc=desc,
    )
    metrics = compute_classification_metrics(output["y_true"], output["y_pred"], class_names)
    metrics["loss"] = output["loss"]
    metrics["y_true"] = output["y_true"]
    metrics["y_pred"] = output["y_pred"]
    metrics["image_paths"] = output["image_paths"]
    return metrics


def fit(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    class_names: list[str],
    epochs: int,
    patience: int,
    checkpoint_path: str | Path,
    run_name: str,
    model_name: str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    gradient_clip_norm: float | None = None,
    save_every_epoch: bool = False,
    checkpoint_dir: str | Path | None = None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    history: list[dict[str, float]] = []
    best_state: dict[str, Any] = {}
    best_metric = -np.inf
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        train_output = run_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            gradient_clip_norm=gradient_clip_norm,
            desc=f"train {epoch}/{epochs}",
        )
        train_metrics = compute_classification_metrics(
            train_output["y_true"], train_output["y_pred"], class_names
        )

        val_output = run_epoch(
            model=model,
            loader=loaders["val"],
            criterion=criterion,
            device=device,
            optimizer=None,
            desc=f"val {epoch}/{epochs}",
        )
        val_metrics = compute_classification_metrics(
            val_output["y_true"], val_output["y_pred"], class_names
        )

        epoch_row = {
            "epoch": float(epoch),
            "train_loss": float(train_output["loss"]),
            "val_loss": float(val_output["loss"]),
            "train_accuracy": float(train_metrics["accuracy"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_macro_f1": float(val_metrics["macro_f1"]),
        }
        history.append(epoch_row)

        current_metric = val_metrics["macro_f1"]

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(current_metric)
            else:
                scheduler.step()

        payload = {
            "epoch": epoch,
            "run_name": run_name,
            "model_name": model_name,
            "num_classes": len(class_names),
            "class_names": class_names,
            "val_macro_f1": float(val_metrics["macro_f1"]),
            "val_accuracy": float(val_metrics["accuracy"]),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        }

        if save_every_epoch and checkpoint_dir is not None:
            epoch_ckpt = Path(checkpoint_dir) / f"epoch_{epoch:03d}.pt"
            save_checkpoint(payload, epoch_ckpt)

        if current_metric > best_metric:
            best_metric = current_metric
            best_state = payload
            save_checkpoint(payload, checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    return history, best_state
