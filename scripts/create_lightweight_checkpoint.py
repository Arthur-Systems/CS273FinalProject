#!/usr/bin/env python3
"""Create a small classifier-only checkpoint from a full training checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create lightweight classifier-only checkpoint.")
    parser.add_argument("--input", type=str, required=True, help="Full checkpoint path.")
    parser.add_argument("--output", type=str, required=True, help="Output lightweight checkpoint path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = torch.load(args.input, map_location="cpu")

    model_name = payload.get("model_name", "resnet18")
    state_dict = payload.get("model_state_dict", {})

    if model_name.startswith("resnet"):
        keep_prefix = "fc."
    elif model_name.startswith("efficientnet"):
        keep_prefix = "classifier."
    else:
        keep_prefix = ""

    slim_state = {
        k: v
        for k, v in state_dict.items()
        if not keep_prefix or k.startswith(keep_prefix)
    }

    light_payload = {
        "checkpoint_type": "classifier_only",
        "model_name": model_name,
        "num_classes": payload.get("num_classes"),
        "class_names": payload.get("class_names"),
        "epoch": payload.get("epoch"),
        "val_macro_f1": payload.get("val_macro_f1"),
        "val_accuracy": payload.get("val_accuracy"),
        "model_state_dict": slim_state,
        "notes": "Classifier-head only checkpoint for lightweight demo inference.",
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(light_payload, output_path)

    size_kb = output_path.stat().st_size / 1024
    print(f"Saved lightweight checkpoint: {output_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
