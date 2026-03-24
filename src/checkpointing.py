from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def save_checkpoint(state: dict[str, Any], path: str | Path) -> None:
    torch.save(state, Path(path))


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data["checkpoint_format"] = "json"
        return data

    payload = torch.load(path, map_location=map_location)
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint at {path} is not a dict payload.")
    payload["checkpoint_format"] = "torch"
    return payload


def restore_model_state(model: torch.nn.Module, checkpoint: dict[str, Any], strict: bool = True) -> None:
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict")
    if state_dict is None:
        return
    model.load_state_dict(state_dict, strict=strict)
