from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image

from src.checkpointing import load_checkpoint, restore_model_state
from src.dataset import IMAGE_EXTENSIONS, build_transforms
from src.models import create_model
from src.runtime import ensure_supported_python
from src.utils import ensure_dir, load_yaml, resolve_existing_path, select_device, timestamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with a WasteFusion checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Path to image file or directory of images.")
    parser.add_argument("--output_dir", type=str, default="outputs/predictions")
    parser.add_argument("--config", type=str, default=None, help="Optional config for image_size/class_names fallback.")
    parser.add_argument("--device", type=str, default=None, choices=["mps", "cuda", "cpu"])
    return parser.parse_args()


def collect_image_paths(input_path: Path) -> list[Path]:
    if input_path.is_file() and input_path.suffix.lower() in IMAGE_EXTENSIONS:
        return [input_path]
    if input_path.is_dir():
        return [p for p in sorted(input_path.rglob("*")) if p.suffix.lower() in IMAGE_EXTENSIONS]
    raise ValueError(f"No image file(s) found under '{input_path}'.")


def create_prediction_grid(results: pd.DataFrame, output_path: Path, max_items: int = 12) -> None:
    rows = results.head(max_items)
    if rows.empty:
        return

    cols = 4
    num_items = len(rows)
    r = (num_items + cols - 1) // cols

    fig, axes = plt.subplots(r, cols, figsize=(4 * cols, 3.5 * r))
    if not hasattr(axes, "flat"):
        axes = [axes]
    else:
        axes = list(axes.flat)

    for ax_idx, ax in enumerate(axes):
        ax.axis("off")
        if ax_idx >= num_items:
            continue
        row = rows.iloc[ax_idx]
        with Image.open(row["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(f"pred={row['pred_label']}\\nconf={row['confidence']:.2f}", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    ensure_supported_python()
    args = parse_args()

    repo_root = Path(__file__).resolve().parent
    checkpoint_path = resolve_existing_path(args.checkpoint, base_dir=repo_root)
    input_path = resolve_existing_path(args.input, base_dir=repo_root)

    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")

    cfg = {}
    if args.config:
        config_path = resolve_existing_path(args.config, base_dir=repo_root)
        cfg = load_yaml(config_path)

    class_names = checkpoint.get("class_names") or cfg.get("data", {}).get("class_names") or ["low", "medium", "high"]
    model_name = checkpoint.get("model_name") or cfg.get("model", {}).get("name", "resnet18")
    image_size = int(cfg.get("data", {}).get("image_size", 224))

    device = select_device(args.device)
    model = create_model(
        model_name=model_name,
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
    ).to(device)
    restore_model_state(model, checkpoint, strict=False)
    model.eval()

    _, eval_transform = build_transforms(image_size=image_size, augmentation=False)
    image_paths = collect_image_paths(input_path)

    rows = []
    with torch.no_grad():
        for image_path in image_paths:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
            tensor = eval_transform(image).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

            pred_idx = int(torch.argmax(logits, dim=1).item())
            pred_label = class_names[pred_idx]
            confidence = float(probs[pred_idx])

            row = {
                "image_path": str(image_path),
                "pred_idx": pred_idx,
                "pred_label": pred_label,
                "confidence": confidence,
            }
            for idx, class_name in enumerate(class_names):
                row[f"prob_{class_name}"] = float(probs[idx])
            rows.append(row)

    output_dir = ensure_dir(args.output_dir)
    stamp = timestamp()

    pred_df = pd.DataFrame(rows)
    csv_path = output_dir / f"predictions_{stamp}.csv"
    pred_df.to_csv(csv_path, index=False)

    grid_path = output_dir / f"predictions_grid_{stamp}.png"
    create_prediction_grid(pred_df, grid_path)

    print("Inference complete.")
    print(f"Saved predictions CSV: {csv_path}")
    print(f"Saved visualization: {grid_path}")


if __name__ == "__main__":
    main()
