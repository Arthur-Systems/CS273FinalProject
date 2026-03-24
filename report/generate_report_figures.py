#!/usr/bin/env python3
"""Generate publication-style figures for the WasteFusion report.

The script is rerunnable and only reads local repository artifacts:
- configs/*.yaml
- outputs/runs/*
- data/sample_data/labels.csv

It writes PNG files into report/figures/ and never fabricates metrics.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = ROOT / "report" / "figures"
CONFIG_DIR = ROOT / "configs"
RUNS_DIR = ROOT / "outputs" / "runs"
SAMPLE_LABELS_CSV = ROOT / "data" / "sample_data" / "labels.csv"
BASELINE_HISTORY_CSV = RUNS_DIR / "e1_baseline" / "metrics" / "training_history.csv"
BASELINE_TEST_METRICS_JSON = RUNS_DIR / "e1_baseline" / "metrics" / "test_metrics.json"
VOXEL51_LOCAL_LABELS_CSV = ROOT / "data" / "voxel51_food_waste" / "labels.csv"
VOXEL51_DATASET_NAME = "Voxel51/food-waste-dataset"


STATUS_COLORS = {
    "complete": "#1b9e77",
    "pending": "#d95f02",
    "info": "#4c78a8",
}

CLASS_COLORS = {
    "low": "#2a9d8f",
    "medium": "#e9c46a",
    "high": "#e76f51",
}

SPLIT_COLORS = {
    "train": "#4c78a8",
    "val": "#f58518",
    "test": "#54a24b",
}


@dataclass
class ExperimentSpec:
    label: str
    config_name: str
    run_name: str | None
    status: str
    loss: str
    augmentation: str
    model: str
    note: str


def run_is_complete(run_name: str | None) -> bool:
    if not run_name:
        return False
    run_dir = RUNS_DIR / run_name
    required = [
        run_dir / "summary.json",
        run_dir / "checkpoints" / "best_model.pt",
        run_dir / "metrics" / "test_metrics.json",
        run_dir / "metrics" / "val_metrics.json",
    ]
    return all(path.exists() for path in required)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 240,
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 15,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d0d0d0",
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
        }
    )


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"YAML at {path} must be a mapping.")
    return payload


def load_run_summary(run_name: str) -> dict[str, Any]:
    summary_path = RUNS_DIR / run_name / "summary.json"
    if not summary_path.exists():
        return {}
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_experiment_specs() -> list[ExperimentSpec]:
    configs = {
        "baseline.yaml": load_yaml(CONFIG_DIR / "baseline.yaml"),
        "e2_efficientnet.yaml": load_yaml(CONFIG_DIR / "e2_efficientnet.yaml"),
        "a1_no_augmentation.yaml": load_yaml(CONFIG_DIR / "a1_no_augmentation.yaml"),
        "a2_weighted_loss.yaml": load_yaml(CONFIG_DIR / "a2_weighted_loss.yaml"),
        "trashnet.yaml": load_yaml(CONFIG_DIR / "trashnet.yaml"),
        "voxel51_food_waste.yaml": load_yaml(CONFIG_DIR / "voxel51_food_waste.yaml"),
    }

    def loss_name(cfg: dict[str, Any]) -> str:
        return "weighted CE" if cfg.get("training", {}).get("use_weighted_loss", False) else "cross-entropy"

    def aug_name(cfg: dict[str, Any]) -> str:
        return "on" if cfg.get("data", {}).get("augmentation", False) else "off"

    specs = [
        ExperimentSpec(
            label="E1 Baseline",
            config_name="baseline.yaml",
            run_name="e1_baseline",
            status="complete" if run_is_complete("e1_baseline") else "pending",
            loss=loss_name(configs["baseline.yaml"]),
            augmentation=aug_name(configs["baseline.yaml"]),
            model=str(configs["baseline.yaml"].get("model", {}).get("name", "resnet18")),
            note="main baseline",
        ),
        ExperimentSpec(
            label="Quick smoke",
            config_name="baseline.yaml",
            run_name="quick_test",
            status="complete" if run_is_complete("quick_test") else "pending",
            loss=loss_name(configs["baseline.yaml"]),
            augmentation=aug_name(configs["baseline.yaml"]),
            model=str(configs["baseline.yaml"].get("model", {}).get("name", "resnet18")),
            note="sanity run",
        ),
        ExperimentSpec(
            label="E2 Architecture comparison",
            config_name="e2_efficientnet.yaml",
            run_name="e2_efficientnet_aug_ce",
            status="complete" if run_is_complete("e2_efficientnet_aug_ce") else "pending",
            loss=loss_name(configs["e2_efficientnet.yaml"]),
            augmentation=aug_name(configs["e2_efficientnet.yaml"]),
            model=str(configs["e2_efficientnet.yaml"].get("model", {}).get("name", "efficientnet_b0")),
            note="pending execution",
        ),
        ExperimentSpec(
            label="A1 No augmentation",
            config_name="a1_no_augmentation.yaml",
            run_name="a1_no_aug",
            status="complete" if run_is_complete("a1_no_aug") else "pending",
            loss=loss_name(configs["a1_no_augmentation.yaml"]),
            augmentation=aug_name(configs["a1_no_augmentation.yaml"]),
            model=str(configs["a1_no_augmentation.yaml"].get("model", {}).get("name", "resnet18")),
            note="ablation",
        ),
        ExperimentSpec(
            label="A2 Weighted loss",
            config_name="a2_weighted_loss.yaml",
            run_name="a2_weighted_ce",
            status="complete" if run_is_complete("a2_weighted_ce") else "pending",
            loss=loss_name(configs["a2_weighted_loss.yaml"]),
            augmentation=aug_name(configs["a2_weighted_loss.yaml"]),
            model=str(configs["a2_weighted_loss.yaml"].get("model", {}).get("name", "resnet18")),
            note="ablation",
        ),
        ExperimentSpec(
            label="TrashNet transfer",
            config_name="trashnet.yaml",
            run_name="trashnet_efficientnet_weighted",
            status="complete" if run_is_complete("trashnet_efficientnet_weighted") else "pending",
            loss=loss_name(configs["trashnet.yaml"]),
            augmentation=aug_name(configs["trashnet.yaml"]),
            model=str(configs["trashnet.yaml"].get("model", {}).get("name", "efficientnet_b0")),
            note="dataset extension",
        ),
        ExperimentSpec(
            label="Voxel51 severity export",
            config_name="voxel51_food_waste.yaml",
            run_name="voxel51_efficientnet",
            status="complete" if run_is_complete("voxel51_efficientnet") else "pending",
            loss=loss_name(configs["voxel51_food_waste.yaml"]),
            augmentation=aug_name(configs["voxel51_food_waste.yaml"]),
            model=str(configs["voxel51_food_waste.yaml"].get("model", {}).get("name", "efficientnet_b0")),
            note="new HF export",
        ),
    ]
    return specs


def add_card(ax: plt.Axes, spec: ExperimentSpec) -> None:
    ax.set_axis_off()
    color = STATUS_COLORS[spec.status]
    face = "#f8fafc" if spec.status == "complete" else "#fff8f1"

    card = patches.FancyBboxPatch(
        (0.02, 0.03),
        0.96,
        0.94,
        boxstyle="round,pad=0.018,rounding_size=0.03",
        linewidth=1.2,
        edgecolor="#d4d8de",
        facecolor=face,
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(card)
    ribbon = patches.FancyBboxPatch(
        (0.03, 0.885),
        0.94,
        0.07,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        linewidth=0,
        facecolor=color,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(ribbon)

    ax.text(
        0.06,
        0.915,
        spec.status.upper(),
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="white",
        zorder=3,
    )
    ax.text(
        0.06,
        0.82,
        spec.label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color="#132238",
        zorder=3,
        wrap=True,
    )
    ax.text(
        0.06,
        0.72,
        f"config: {spec.config_name}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.3,
        color="#56616f",
        zorder=3,
    )

    lines = [
        ("model", spec.model),
        ("augmentation", spec.augmentation),
        ("loss", spec.loss),
        ("run", spec.run_name or "n/a"),
        ("note", spec.note),
    ]
    y = 0.62
    for key, value in lines:
        ax.text(
            0.07,
            y,
            f"{key}",
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=9.0,
            color="#7b8794",
        )
        ax.text(
            0.34,
            y,
            str(value),
            transform=ax.transAxes,
            ha="left",
            va="center",
            fontsize=9.4,
            color="#1f2937",
            fontweight="semibold",
        )
        y -= 0.10

    if spec.status == "complete":
        summary = load_run_summary(spec.run_name or "")
        if summary:
            ax.text(
                0.06,
                0.12,
                f"best val F1: {summary.get('best_val_macro_f1', 'n/a')}",
                transform=ax.transAxes,
                ha="left",
                va="center",
                fontsize=9.2,
                color=color,
                fontweight="bold",
            )


def figure_experiment_matrix() -> Path:
    specs = build_experiment_specs()
    ncols = 2
    nrows = 4
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15.5, 16.5))
    axes = axes.flatten()

    for ax, spec in zip(axes, specs):
        add_card(ax, spec)

    for ax in axes[len(specs):]:
        ax.set_axis_off()

    fig.suptitle("Experiment Matrix and Run Status", x=0.02, ha="left", fontsize=20, fontweight="bold")
    fig.text(
        0.02,
        0.968,
        "Completed runs are backed by artifacts in outputs/runs; pending rows correspond to configs that are wired but not yet executed.",
        ha="left",
        va="top",
        fontsize=11,
        color="#5b6572",
    )
    legend_handles = [
        patches.Patch(color=STATUS_COLORS["complete"], label="complete"),
        patches.Patch(color=STATUS_COLORS["pending"], label="pending"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])

    out = FIGURES_DIR / "experiment_matrix_status.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_baseline_training() -> Path:
    history = pd.read_csv(BASELINE_HISTORY_CSV)
    history["epoch"] = history["epoch"].astype(int)
    best_idx = history["val_macro_f1"].idxmax()
    best_epoch = int(history.loc[best_idx, "epoch"])
    best_val_f1 = float(history.loc[best_idx, "val_macro_f1"])

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, constrained_layout=True)
    metrics = [
        ("train_loss", "val_loss", "Loss", ("#4c78a8", "#f58518")),
        ("train_accuracy", "val_accuracy", "Accuracy", ("#4c78a8", "#f58518")),
        ("train_accuracy", "val_macro_f1", "Macro F1", ("#7f7f7f", "#54a24b")),
    ]

    for ax, (train_col, val_col, title, colors) in zip(axes, metrics):
        ax.plot(history["epoch"], history[train_col], marker="o", lw=2.2, color=colors[0], label=f"train {title.lower()}")
        ax.plot(history["epoch"], history[val_col], marker="o", lw=2.2, color=colors[1], label=f"val {title.lower()}")
        ax.axvline(best_epoch, color="#8c8c8c", ls="--", lw=1.2, alpha=0.8)
        ax.scatter([best_epoch], [history.loc[best_idx, val_col]], s=55, color="#111827", zorder=4)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, axis="y")
        ax.set_xticks(history["epoch"].tolist())
        ax.margins(x=0.05)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, loc="best")

    axes[0].set_ylabel("Loss")
    axes[1].set_ylabel("Accuracy")
    axes[2].set_ylabel("Score")
    fig.suptitle("Baseline Training Dynamics", x=0.02, y=1.08, ha="left", fontsize=18, fontweight="bold")
    out = FIGURES_DIR / "baseline_training_dynamics.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_class_distribution() -> Path:
    labels = pd.read_csv(SAMPLE_LABELS_CSV)
    class_order = ["low", "medium", "high"]
    split_order = ["train", "val", "test"]

    class_split = (
        labels.groupby(["label", "split"]).size().reset_index(name="count").pivot(index="label", columns="split", values="count")
        .reindex(index=class_order, columns=split_order)
        .fillna(0)
        .astype(int)
    )
    class_totals = labels["label"].value_counts().reindex(class_order).fillna(0).astype(int)
    split_totals = labels["split"].value_counts().reindex(split_order).fillna(0).astype(int)

    fig = plt.figure(figsize=(14.5, 5.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1.0], wspace=0.18)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    sns.heatmap(
        class_split,
        ax=ax_heat,
        cmap="YlGnBu",
        annot=True,
        fmt="d",
        linewidths=1.2,
        linecolor="white",
        cbar_kws={"label": "sample count"},
        square=True,
    )
    ax_heat.set_title("Class distribution by split", pad=12)
    ax_heat.set_xlabel("split")
    ax_heat.set_ylabel("class")
    ax_heat.tick_params(axis="both", labelrotation=0)

    ax_bar.barh(class_totals.index, class_totals.values, color=[CLASS_COLORS[k] for k in class_totals.index], edgecolor="none")
    for y, value in enumerate(class_totals.values):
        ax_bar.text(value + 0.18, y, str(value), va="center", ha="left", fontsize=10, fontweight="bold")
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("count")
    ax_bar.set_title("Overall class totals", pad=12)
    ax_bar.grid(True, axis="x")
    ax_bar.set_xlim(0, max(class_totals.max(), split_totals.max()) + 2)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    fig.suptitle("Sample Data Distribution", x=0.02, y=1.01, ha="left", fontsize=20, fontweight="bold")
    out = FIGURES_DIR / "sample_data_class_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def artifact_counts(run_dir: Path) -> dict[str, int]:
    metrics = run_dir / "metrics"
    plots = run_dir / "plots"
    return {
        "checkpoint": int((run_dir / "checkpoints" / "best_model.pt").exists()),
        "config": int((run_dir / "config_resolved.yaml").exists()),
        "history": int((metrics / "training_history.csv").exists()) + int((metrics / "training_history.json").exists()),
        "validation": int((metrics / "val_metrics.json").exists()) + int((metrics / "val_per_class_report.csv").exists()),
        "test": int((metrics / "test_metrics.json").exists()) + int((metrics / "test_per_class_report.csv").exists()),
        "plots": int((plots / "training_curves.png").exists())
        + int((plots / "val_confusion_matrix.png").exists())
        + int((plots / "test_confusion_matrix.png").exists()),
        "summary": int((run_dir / "summary.json").exists()),
    }


def figure_artifact_map() -> Path:
    run_names = [d.name for d in RUNS_DIR.iterdir() if d.is_dir()]
    preferred_order = ["e1_baseline", "quick_test", "pathresolvecheck", "pytest_smoke", "pyvercheck"]
    run_names = [name for name in preferred_order if name in run_names] + [name for name in sorted(run_names) if name not in preferred_order]

    rows = []
    for run_name in run_names:
        counts = artifact_counts(RUNS_DIR / run_name)
        rows.append(
            {
                "run": run_name,
                "checkpoint": counts["checkpoint"],
                "config": counts["config"],
                "history": counts["history"],
                "validation": counts["validation"],
                "test": counts["test"],
                "plots": counts["plots"],
                "summary": counts["summary"],
                "total": sum(counts.values()),
            }
        )

    frame = pd.DataFrame(rows).set_index("run")
    heat = frame.drop(columns=["total"]).astype(int)

    fig = plt.figure(figsize=(15.5, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[4.3, 0.8], wspace=0.14)
    ax = fig.add_subplot(gs[0, 0])
    ax_total = fig.add_subplot(gs[0, 1])

    sns.heatmap(
        heat,
        ax=ax,
        cmap="Blues",
        annot=True,
        fmt="d",
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "files present per artifact group"},
        vmin=0,
        vmax=max(heat.max().max(), 1),
    )
    ax.set_title("Reproducibility Artifact Map", pad=12)
    ax.set_xlabel("artifact group")
    ax.set_ylabel("run")
    ax.tick_params(axis="both", labelrotation=0)

    ax_total.barh(frame.index, frame["total"], color="#4c78a8", edgecolor="none")
    for y, value in enumerate(frame["total"].values):
        ax_total.text(value + 0.12, y, str(int(value)), va="center", ha="left", fontsize=10, fontweight="bold")
    ax_total.set_title("Total files", pad=12)
    ax_total.set_xlim(0, frame["total"].max() + 2)
    ax_total.invert_yaxis()
    ax_total.grid(True, axis="x")
    ax_total.spines["top"].set_visible(False)
    ax_total.spines["right"].set_visible(False)
    ax_total.spines["left"].set_visible(False)
    ax_total.set_yticks([])
    ax_total.set_xlabel("count")

    fig.suptitle("Run Output Structure", x=0.02, y=1.01, ha="left", fontsize=20, fontweight="bold")
    fig.text(
        0.02,
        0.01,
        "Counts reflect current on-disk artifacts under outputs/runs and make it easy to spot the repeated structure across runs.",
        ha="left",
        va="bottom",
        fontsize=10.5,
        color="#5b6572",
    )
    out = FIGURES_DIR / "reproducibility_artifact_map.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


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


def load_voxel51_waste_ratios() -> tuple[np.ndarray, str]:
    if VOXEL51_LOCAL_LABELS_CSV.exists():
        local = pd.read_csv(VOXEL51_LOCAL_LABELS_CSV)
        if "waste_ratio" in local.columns:
            values = pd.to_numeric(local["waste_ratio"], errors="coerce").dropna().to_numpy(dtype=float)
            if len(values) > 0:
                return np.clip(values, 0.0, 1.0), "local export (`data/voxel51_food_waste/labels.csv`)"

    try:
        samples_path = hf_hub_download(
            repo_id=VOXEL51_DATASET_NAME,
            repo_type="dataset",
            filename="samples.json",
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load Voxel51 samples for threshold sensitivity. "
            "Run the Voxel51 prep script first or ensure internet access."
        ) from exc

    payload = json.loads(Path(samples_path).read_text(encoding="utf-8"))
    samples = payload.get("samples", [])
    ratios: list[float] = []
    for sample in samples:
        before = parse_numeric(sample.get("weight_before"))
        after = parse_numeric(sample.get("weight_after"))
        if before is not None and before > 0 and after is not None:
            ratios.append(float(np.clip(after / before, 0.0, 1.0)))
            continue

        return_percentages = sample.get("return_percentage")
        if isinstance(return_percentages, list):
            parsed = [parse_numeric(v) for v in return_percentages]
            valid = [x for x in parsed if x is not None]
            if valid:
                ratios.append(float(np.clip((sum(valid) / len(valid)) / 100.0, 0.0, 1.0)))

    if not ratios:
        raise RuntimeError("Voxel51 metadata loaded but no valid waste ratios were parsed.")

    return np.asarray(ratios, dtype=float), "HF metadata (`Voxel51/food-waste-dataset/samples.json`)"


def count_classes_from_thresholds(ratios: np.ndarray, low_threshold: float, medium_threshold: float) -> dict[str, int]:
    low = int(np.sum(ratios < low_threshold))
    medium = int(np.sum((ratios >= low_threshold) & (ratios < medium_threshold)))
    high = int(np.sum(ratios >= medium_threshold))
    return {"low": low, "medium": medium, "high": high}


def figure_confusion_matrix_deep_dive() -> Path:
    metrics = json.loads(BASELINE_TEST_METRICS_JSON.read_text(encoding="utf-8"))
    cm = np.asarray(metrics["confusion_matrix"], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, np.where(row_sums == 0, 1, row_sums))

    report = metrics.get("classification_report", {})
    class_names = [name for name, value in report.items() if isinstance(value, dict) and name not in {"macro avg", "weighted avg"}]
    if not class_names:
        class_names = ["low", "medium", "high"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)

    sns.heatmap(
        cm,
        ax=axes[0],
        annot=True,
        fmt=".0f",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "count"},
    )
    axes[0].set_title("Absolute Confusion Matrix")
    axes[0].set_xlabel("Predicted label")
    axes[0].set_ylabel("True label")

    sns.heatmap(
        cm_norm,
        ax=axes[1],
        annot=True,
        fmt=".2f",
        cmap="Greens",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "row-normalized ratio"},
    )
    axes[1].set_title("Normalized Confusion Matrix")
    axes[1].set_xlabel("Predicted label")
    axes[1].set_ylabel("True label")

    fig.suptitle("Confusion Matrix Deep-Dive (E1 Baseline Test Split)", x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.text(
        0.02,
        0.01,
        f"Accuracy={metrics['accuracy']:.3f} | Macro-F1={metrics['macro_f1']:.3f} | Test loss={metrics['loss']:.4f}",
        ha="left",
        fontsize=10.5,
        color="#5b6572",
    )

    out = FIGURES_DIR / "confusion_matrix_deep_dive.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_voxel51_threshold_sensitivity() -> Path:
    ratios, source = load_voxel51_waste_ratios()

    fixed_medium = 0.5
    low_grid = np.linspace(0.05, 0.45, 9)
    low_counts = [count_classes_from_thresholds(ratios, low_t, fixed_medium) for low_t in low_grid]

    fixed_low = 0.2
    medium_grid = np.linspace(0.30, 0.85, 12)
    medium_counts = [count_classes_from_thresholds(ratios, fixed_low, med_t) for med_t in medium_grid]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), constrained_layout=True)

    for cls, color in CLASS_COLORS.items():
        axes[0].plot(
            low_grid,
            [item[cls] for item in low_counts],
            marker="o",
            lw=2.0,
            color=color,
            label=cls,
        )
    axes[0].axvline(0.2, color="#6b7280", linestyle="--", linewidth=1.3)
    axes[0].set_title("Sensitivity to low_threshold (medium fixed at 0.5)")
    axes[0].set_xlabel("low_threshold")
    axes[0].set_ylabel("class count")
    axes[0].grid(True, axis="y")
    axes[0].legend(frameon=False)

    for cls, color in CLASS_COLORS.items():
        axes[1].plot(
            medium_grid,
            [item[cls] for item in medium_counts],
            marker="o",
            lw=2.0,
            color=color,
            label=cls,
        )
    axes[1].axvline(0.5, color="#6b7280", linestyle="--", linewidth=1.3)
    axes[1].set_title("Sensitivity to medium_threshold (low fixed at 0.2)")
    axes[1].set_xlabel("medium_threshold")
    axes[1].set_ylabel("class count")
    axes[1].grid(True, axis="y")
    axes[1].legend(frameon=False)

    fig.suptitle("Voxel51 Threshold Sensitivity (Class Balance Impact)", x=0.02, ha="left", fontsize=18, fontweight="bold")
    fig.text(
        0.02,
        0.01,
        f"Ratios parsed: n={len(ratios)} | Source: {source} | Dashed lines show current defaults (low=0.2, medium=0.5).",
        ha="left",
        fontsize=10.2,
        color="#5b6572",
    )

    out = FIGURES_DIR / "voxel51_threshold_sensitivity.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_data_lineage_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16, 6.8))
    ax.set_axis_off()

    src1 = draw_node(ax, 0.03, 0.68, "Raw/Source Datasets\\nFood-101 / TrashNet / Voxel51\\n+ sample_data", width=0.19, height=0.16, facecolor="#eaf6ff")
    src2 = draw_node(ax, 0.27, 0.68, "Prep Scripts\\nprepare_*_dataset.py", width=0.16, height=0.16, facecolor="#fff8e8", edgecolor="#f4a261")
    src3 = draw_node(ax, 0.48, 0.68, "Unified Data Contract\\nlabels.csv + image tree\\n(image_path,label,split)", width=0.20, height=0.16, facecolor="#eefcf2", edgecolor="#2a9d8f")
    src4 = draw_node(ax, 0.73, 0.68, "create_dataloaders()\\nCSV/folder modes\\ntrain/val/test", width=0.18, height=0.16, facecolor="#f7efff", edgecolor="#7b61a9")

    tr1 = draw_node(ax, 0.16, 0.36, "train.py + src/engine.py\\nfit + early stopping\\ncheckpoint selection", width=0.21, height=0.17, facecolor="#fff1f1", edgecolor="#d55d5d")
    tr2 = draw_node(ax, 0.43, 0.36, "outputs/runs/<run_name>/\\ncheckpoints / metrics / plots\\nsummary + resolved config", width=0.23, height=0.17, facecolor="#eef4ff")
    tr3 = draw_node(ax, 0.72, 0.36, "evaluate.py / predict.py\\nextra metrics + predictions\\nreport-ready artifacts", width=0.20, height=0.17, facecolor="#eefcf2", edgecolor="#2a9d8f")

    rp1 = draw_node(ax, 0.36, 0.08, "report/final_report.md\\nfigures + tables + analysis", width=0.24, height=0.15, facecolor="#fff8e8", edgecolor="#f4a261")

    connect(ax, (0.22, 0.76), (0.27, 0.76))
    connect(ax, (0.43, 0.76), (0.48, 0.76))
    connect(ax, (0.68, 0.76), (0.73, 0.76))
    connect(ax, (0.79, 0.68), (0.32, 0.53))
    connect(ax, (0.79, 0.68), (0.54, 0.53))
    connect(ax, (0.79, 0.68), (0.82, 0.53))
    connect(ax, (0.37, 0.44), (0.43, 0.44))
    connect(ax, (0.66, 0.44), (0.72, 0.44))
    connect(ax, (0.55, 0.36), (0.48, 0.23))
    connect(ax, (0.82, 0.36), (0.58, 0.23))

    ax.text(
        0.02,
        0.95,
        "Data Lineage Diagram",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="#132238",
    )
    ax.text(
        0.02,
        0.90,
        "Traces how source data become training artifacts and then become report evidence.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#5b6572",
    )

    out = FIGURES_DIR / "data_lineage_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def draw_node(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    width: float = 0.22,
    height: float = 0.12,
    facecolor: str = "#eef4ff",
    edgecolor: str = "#4c78a8",
) -> tuple[float, float]:
    patch = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=1.6,
        edgecolor=edgecolor,
        facecolor=facecolor,
        transform=ax.transAxes,
    )
    ax.add_patch(patch)
    ax.text(
        x + width / 2.0,
        y + height / 2.0,
        text,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10.2,
        color="#132238",
        wrap=True,
    )
    return x + width / 2.0, y + height / 2.0


def connect(ax: plt.Axes, src: tuple[float, float], dst: tuple[float, float], color: str = "#516174") -> None:
    ax.annotate(
        "",
        xy=dst,
        xytext=src,
        xycoords=ax.transAxes,
        textcoords=ax.transAxes,
        arrowprops={"arrowstyle": "-|>", "lw": 1.8, "color": color, "shrinkA": 8, "shrinkB": 8},
    )


def figure_system_pipeline_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.set_axis_off()

    n1 = draw_node(
        ax,
        0.03,
        0.40,
        "Dataset Prep Scripts\nprepare_food101_subset.py\nprepare_trashnet_dataset.py\nprepare_voxel51_food_waste_dataset.py",
        width=0.23,
        height=0.24,
        facecolor="#eaf6ff",
    )
    n2 = draw_node(
        ax,
        0.31,
        0.43,
        "CSV Manifest + Image Files\nimage_path, label, split",
        width=0.17,
        height=0.18,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )
    n3 = draw_node(
        ax,
        0.53,
        0.43,
        "create_dataloaders()\ntrain / val / test",
        width=0.15,
        height=0.18,
        facecolor="#fff8e8",
        edgecolor="#f4a261",
    )
    n4 = draw_node(
        ax,
        0.72,
        0.43,
        "create_model()\nResNet18 / EfficientNet-B0",
        width=0.17,
        height=0.18,
        facecolor="#f7efff",
        edgecolor="#7b61a9",
    )
    n5 = draw_node(
        ax,
        0.31,
        0.11,
        "fit() in src/engine.py\noptimizer + scheduler\nearly stopping on val macro F1",
        width=0.20,
        height=0.20,
        facecolor="#fff1f1",
        edgecolor="#d55d5d",
    )
    n6 = draw_node(
        ax,
        0.57,
        0.10,
        "Run Artifacts\ncheckpoints / metrics / plots /\nsummary / config_resolved",
        width=0.20,
        height=0.22,
        facecolor="#eef4ff",
        edgecolor="#4c78a8",
    )
    n7 = draw_node(
        ax,
        0.82,
        0.10,
        "evaluate.py + predict.py\nconfusion matrix / per-class /\nprediction CSV + grids",
        width=0.15,
        height=0.22,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )

    connect(ax, (0.26, 0.52), (0.31, 0.52))
    connect(ax, (0.48, 0.52), (0.53, 0.52))
    connect(ax, (0.68, 0.52), (0.72, 0.52))
    connect(ax, (0.80, 0.43), (0.49, 0.31))
    connect(ax, (0.41, 0.40), (0.41, 0.31))
    connect(ax, (0.51, 0.20), (0.57, 0.20))
    connect(ax, (0.77, 0.20), (0.82, 0.20))

    ax.text(
        0.02,
        0.95,
        "WasteFusion End-to-End System Diagram",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="#132238",
    )
    ax.text(
        0.02,
        0.90,
        "Matches repository flow from dataset preparation to training, evaluation, and reproducible artifacts.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#5b6572",
    )

    out = FIGURES_DIR / "system_pipeline_diagram.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_dataset_labeling_flow() -> Path:
    fig, ax = plt.subplots(figsize=(16, 7))
    ax.set_axis_off()

    s1 = draw_node(
        ax,
        0.03,
        0.70,
        "data/sample_data\nsynthetic smoke dataset\n(30 balanced images)",
        width=0.21,
        height=0.18,
        facecolor="#eef4ff",
    )
    s2 = draw_node(
        ax,
        0.28,
        0.70,
        "Food-101 subset\nheuristic class->severity\n+ optional manual corrections",
        width=0.22,
        height=0.18,
        facecolor="#fff8e8",
        edgecolor="#f4a261",
    )
    s3 = draw_node(
        ax,
        0.54,
        0.70,
        "TrashNet HF dataset\nnative 6-class labels",
        width=0.18,
        height=0.18,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )
    s4 = draw_node(
        ax,
        0.76,
        0.70,
        "Voxel51 food-waste\nwaste_ratio = after/before\nthresholded to low/med/high",
        width=0.21,
        height=0.18,
        facecolor="#f7efff",
        edgecolor="#7b61a9",
    )

    u1 = draw_node(
        ax,
        0.31,
        0.43,
        "Unified Export Format\nlabels.csv + images/\nwith split and label",
        width=0.38,
        height=0.16,
        facecolor="#fff1f1",
        edgecolor="#d55d5d",
    )
    u2 = draw_node(
        ax,
        0.18,
        0.18,
        "Config Layer\nbaseline/e2/a1/a2/\ntrashnet/voxel51 YAML",
        width=0.24,
        height=0.16,
        facecolor="#eef4ff",
    )
    u3 = draw_node(
        ax,
        0.48,
        0.18,
        "create_dataloaders()\nCSV or folder mode\nwith augmentation policy",
        width=0.24,
        height=0.16,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )
    u4 = draw_node(
        ax,
        0.78,
        0.18,
        "Train / Eval / Predict\nconsistent metrics and plots",
        width=0.18,
        height=0.16,
        facecolor="#fff8e8",
        edgecolor="#f4a261",
    )

    for x in (0.14, 0.39, 0.63, 0.86):
        connect(ax, (x, 0.70), (0.50, 0.59))
    connect(ax, (0.50, 0.43), (0.30, 0.34))
    connect(ax, (0.50, 0.43), (0.60, 0.34))
    connect(ax, (0.42, 0.26), (0.48, 0.26))
    connect(ax, (0.72, 0.26), (0.78, 0.26))

    ax.text(
        0.02,
        0.95,
        "Dataset and Labeling Strategy Diagram",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="#132238",
    )
    ax.text(
        0.02,
        0.90,
        "Shows how multiple data sources are normalized into one training contract used across all experiments.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#5b6572",
    )

    out = FIGURES_DIR / "dataset_labeling_flow.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_training_evaluation_flow() -> Path:
    fig, ax = plt.subplots(figsize=(16, 6.5))
    ax.set_axis_off()

    a1 = draw_node(
        ax,
        0.05,
        0.62,
        "train.py\nloads config + seed\nresolves paths",
        width=0.18,
        height=0.17,
        facecolor="#eef4ff",
    )
    a2 = draw_node(
        ax,
        0.28,
        0.62,
        "Epoch Loop\ntrain step + val step\nmetric computation",
        width=0.18,
        height=0.17,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )
    a3 = draw_node(
        ax,
        0.51,
        0.62,
        "Model Selection\nmaximize val macro F1\nsave best checkpoint",
        width=0.18,
        height=0.17,
        facecolor="#fff8e8",
        edgecolor="#f4a261",
    )
    a4 = draw_node(
        ax,
        0.74,
        0.62,
        "Persist Run Outputs\nhistory, metrics, plots,\nsummary, config snapshot",
        width=0.21,
        height=0.17,
        facecolor="#fff1f1",
        edgecolor="#d55d5d",
    )

    b1 = draw_node(
        ax,
        0.12,
        0.26,
        "evaluate.py\nreload checkpoint\ncompute split metrics",
        width=0.20,
        height=0.17,
        facecolor="#f7efff",
        edgecolor="#7b61a9",
    )
    b2 = draw_node(
        ax,
        0.40,
        0.26,
        "predict.py\nsingle image or directory\nprediction CSV + grid",
        width=0.20,
        height=0.17,
        facecolor="#eef4ff",
    )
    b3 = draw_node(
        ax,
        0.68,
        0.26,
        "Report Assets\nfigures + tables +\nreproducible evidence",
        width=0.24,
        height=0.17,
        facecolor="#eefcf2",
        edgecolor="#2a9d8f",
    )

    connect(ax, (0.23, 0.70), (0.28, 0.70))
    connect(ax, (0.46, 0.70), (0.51, 0.70))
    connect(ax, (0.69, 0.70), (0.74, 0.70))
    connect(ax, (0.84, 0.62), (0.22, 0.43))
    connect(ax, (0.84, 0.62), (0.50, 0.43))
    connect(ax, (0.84, 0.62), (0.80, 0.43))
    connect(ax, (0.32, 0.34), (0.40, 0.34))
    connect(ax, (0.60, 0.34), (0.68, 0.34))

    ax.text(
        0.02,
        0.95,
        "Training, Evaluation, and Reporting Flow",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=20,
        fontweight="bold",
        color="#132238",
    )
    ax.text(
        0.02,
        0.90,
        "Captures the model-selection criterion and how run artifacts become report-ready evidence.",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        color="#5b6572",
    )

    out = FIGURES_DIR / "training_evaluation_flow.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    outputs = [
        figure_experiment_matrix(),
        figure_baseline_training(),
        figure_class_distribution(),
        figure_artifact_map(),
        figure_confusion_matrix_deep_dive(),
        figure_voxel51_threshold_sensitivity(),
        figure_data_lineage_diagram(),
        figure_system_pipeline_diagram(),
        figure_dataset_labeling_flow(),
        figure_training_evaluation_flow(),
    ]

    for path in outputs:
        if not path.exists():
            raise FileNotFoundError(path)

    print("Generated figures:")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
