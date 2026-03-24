from __future__ import annotations

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml


DEFAULT_CLASS_NAMES = ["low", "medium", "high"]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve_existing_path(path: str | Path, base_dir: str | Path | None = None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return candidate

    tried: list[Path] = []

    cwd_path = (Path.cwd() / candidate).resolve()
    tried.append(cwd_path)
    if cwd_path.exists():
        return cwd_path

    if base_dir is not None:
        base_path = (Path(base_dir).expanduser() / candidate).resolve()
        tried.append(base_path)
        if base_path.exists():
            return base_path

    tried_str = ", ".join(str(p) for p in tried)
    raise FileNotFoundError(f"Could not find path '{path}'. Tried: {tried_str}")


def resolve_config_relative_paths(config: dict[str, Any], config_path: str | Path) -> dict[str, Any]:
    cfg_path = Path(config_path).resolve()
    cfg_dir = cfg_path.parent
    repo_like_root = cfg_dir.parent

    def _resolve_rel(raw: str, must_exist: bool) -> str:
        p = Path(str(raw)).expanduser()
        if p.is_absolute():
            return str(p)

        candidates = [
            (Path.cwd() / p).resolve(),
            (cfg_dir / p).resolve(),
            (repo_like_root / p).resolve(),
        ]

        if must_exist:
            for cand in candidates:
                if cand.exists():
                    return str(cand)
            return str(candidates[-1])

        return str(candidates[-1])

    data_cfg = config.get("data", {})
    if isinstance(data_cfg, dict):
        for key in ("root_dir", "csv_path"):
            raw = data_cfg.get(key)
            if not raw:
                continue
            data_cfg[key] = _resolve_rel(str(raw), must_exist=True)

    output_cfg = config.get("output", {})
    if isinstance(output_cfg, dict):
        raw = output_cfg.get("root_dir")
        if raw:
            output_cfg["root_dir"] = _resolve_rel(str(raw), must_exist=False)

    return config


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config at {path} must be a mapping.")
    return data


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def apply_overrides(config: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    if not overrides:
        return config

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'. Expected format key=value.")
        key_path, raw_value = override.split("=", 1)
        value = yaml.safe_load(raw_value)
        _set_nested(config, key_path.split("."), value)
    return config


def _set_nested(target: dict[str, Any], keys: list[str], value: Any) -> None:
    cursor = target
    for key in keys[:-1]:
        if key not in cursor or not isinstance(cursor[key], dict):
            cursor[key] = {}
        cursor = cursor[key]
    cursor[keys[-1]] = value


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preferred: str | None = None) -> torch.device:
    if preferred:
        preferred_lower = preferred.lower()
        if preferred_lower == "mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if preferred_lower == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        if preferred_lower == "cpu":
            return torch.device("cpu")

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def setup_run_dirs(output_root: str | Path, run_name: str) -> dict[str, Path]:
    root = ensure_dir(Path(output_root) / "runs" / run_name)
    dirs = {
        "run_dir": root,
        "checkpoints_dir": ensure_dir(root / "checkpoints"),
        "plots_dir": ensure_dir(root / "plots"),
        "metrics_dir": ensure_dir(root / "metrics"),
        "predictions_dir": ensure_dir(root / "predictions"),
    }
    return dirs


def setup_eval_dirs(output_root: str | Path, eval_name: str) -> dict[str, Path]:
    root = ensure_dir(Path(output_root) / "evaluations" / eval_name)
    return {
        "eval_dir": root,
        "plots_dir": ensure_dir(root / "plots"),
        "metrics_dir": ensure_dir(root / "metrics"),
        "predictions_dir": ensure_dir(root / "predictions"),
    }


def compute_class_weights(label_indices: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(label_indices, minlength=num_classes).astype(np.float64)
    counts = np.clip(counts, a_min=1.0, a_max=None)
    weights = counts.sum() / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32)


def plot_training_curves(history: list[dict[str, float]], output_path: str | Path) -> None:
    if not history:
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_accuracy"] for row in history]
    val_acc = [row["val_accuracy"] for row in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, train_loss, label="train_loss")
    axes[0].plot(epochs, val_loss, label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, train_acc, label="train_accuracy")
    axes[1].plot(epochs, val_acc, label="val_accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
