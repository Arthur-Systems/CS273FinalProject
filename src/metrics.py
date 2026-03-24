from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: list[str],
) -> dict[str, Any]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(class_names))),
        average="macro",
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=list(range(len(class_names))))
    report = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def save_confusion_matrix(
    cm: np.ndarray,
    class_names: list[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_per_class_report(classification_report_dict: dict[str, Any], output_path: str | Path) -> None:
    rows = []
    for label, values in classification_report_dict.items():
        if not isinstance(values, dict):
            continue
        rows.append(
            {
                "label": label,
                "precision": values.get("precision", 0.0),
                "recall": values.get("recall", 0.0),
                "f1-score": values.get("f1-score", 0.0),
                "support": values.get("support", 0.0),
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(output_path, index=False)


def save_misclassified_grid(
    image_paths: list[str],
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: str | Path,
    max_items: int = 16,
) -> int:
    selected = [
        (path, true_idx, pred_idx)
        for path, true_idx, pred_idx in zip(image_paths, y_true, y_pred)
        if true_idx != pred_idx
    ]
    selected = selected[:max_items]

    if not selected:
        return 0

    n = len(selected)
    cols = 4
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    if isinstance(axes, np.ndarray):
        axes = axes.reshape(rows, cols)
    else:
        axes = np.array([[axes]])

    for idx, ax in enumerate(axes.flat):
        ax.axis("off")
        if idx >= n:
            continue
        path, true_idx, pred_idx = selected[idx]
        with Image.open(path) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(
            f"true={class_names[true_idx]}\\npred={class_names[pred_idx]}",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return n
