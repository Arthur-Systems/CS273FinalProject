# WasteFusion: Food Waste Severity Classification with Deep Learning

WasteFusion is a reproducible PyTorch project for classifying food-waste severity from images into three classes:
- `low`
- `medium`
- `high`

The repository is designed for a graduate ML final project and includes a full training/evaluation pipeline, experiment configurations, a demo notebook, and report artifacts under `report/`.

## Why this project
Food waste is a practical sustainability problem. This project shows how transfer learning can be adapted to estimate waste severity from images in a simple and reproducible way.

## Contribution summary
This project's meaningful contribution is:
- Adapting pretrained CNN backbones to a food-waste severity task.
- Building an end-to-end PyTorch training + evaluation pipeline.
- Running controlled architecture and ablation experiments.
- Reporting quantitative metrics plus failure-case analysis artifacts.

## Repository structure

```text
wastefusion/
├── README.md
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── notebook/
│   └── demo.ipynb
├── src/
│   ├── __init__.py
│   ├── checkpointing.py
│   ├── dataset.py
│   ├── engine.py
│   ├── metrics.py
│   ├── models.py
│   └── utils.py
├── scripts/
│   ├── generate_sample_data.py
│   ├── prepare_food101_subset.py
│   ├── prepare_trashnet_dataset.py
│   ├── prepare_voxel51_food_waste_dataset.py
│   └── create_lightweight_checkpoint.py
├── configs/
│   ├── baseline.yaml
│   ├── e2_efficientnet.yaml
│   ├── a1_no_augmentation.yaml
│   ├── a2_weighted_loss.yaml
│   ├── trashnet.yaml
│   └── voxel51_food_waste.yaml
├── data/
│   └── sample_data/
├── outputs/
│   └── checkpoints/
│       ├── demo_checkpoint.pt
│       └── demo_checkpoint.json
└── report/
    ├── final_report.md
    ├── generate_report_figures.py
    ├── figures/
    │   ├── baseline_training_dynamics.png
    │   ├── dataset_labeling_flow.png
    │   ├── experiment_matrix_status.png
    │   ├── reproducibility_artifact_map.png
    │   ├── sample_data_class_distribution.png
    │   ├── system_pipeline_diagram.png
    │   └── training_evaluation_flow.png
    └── report_outline.md
```

## Environment setup

Supported Python versions: `>=3.11, <3.14`  
Recommended: Python `3.11` for the broadest ML package compatibility.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If your default interpreter is unsupported, the CLI scripts fail fast with a clear runtime error.

## Reproducibility Quickstart

If you want the shortest path from clone to a working run:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/generate_sample_data.py
python train.py --config configs/baseline.yaml --run_name e1_baseline
python evaluate.py --config configs/baseline.yaml --checkpoint outputs/runs/e1_baseline/checkpoints/best_model.pt --split test
python report/generate_report_figures.py
```

That path uses the included sample dataset and the existing baseline artifact layout, so it is the most reliable smoke test for a TA or reviewer.

## Dataset setup

### Option A (quickstart): built-in sample data
A tiny synthetic sample dataset is already included at `data/sample_data` with a `labels.csv` split file.

To regenerate it:

```bash
python scripts/generate_sample_data.py
```

### Option B (project dataset): Food-101 subset with heuristic labels
Generate a larger dataset from Food-101:

The prep script downloads the raw Food-101 data automatically through `torchvision` on first run. Use a local cache directory such as `data/food101_raw`:

```bash
python scripts/prepare_food101_subset.py \
  --data_root data/food101_raw \
  --output_dir data/food101_waste \
  --max_per_source_class 80 \
  --copy_images
```

This creates `data/food101_waste/labels.csv` with columns:
- `image_path`
- `label`
- `split`

Class labels must be one of `low`, `medium`, `high`.

To apply manual label corrections:

```bash
python scripts/prepare_food101_subset.py \
  --output_dir data/food101_waste \
  --manual_corrections path/to/corrections.csv
```

`corrections.csv` format:
- `image_path,label`

### Option C: Hugging Face TrashNet
TrashNet is available on Hugging Face as [`garythung/trashnet`](https://huggingface.co/datasets/garythung/trashnet).
The repo includes a prep script that downloads the dataset, stratifies the single source split into train/val/test, and writes a self-contained CSV export:

```bash
python scripts/prepare_trashnet_dataset.py --output_dir data/trashnet
```

This export uses TrashNet's native classes:
- `cardboard`
- `glass`
- `metal`
- `paper`
- `plastic`
- `trash`

After preparing the dataset, train with the dedicated config:

```bash
python train.py --config configs/trashnet.yaml --run_name trashnet_efficientnet_weighted
```

### Option D: Voxel51 food-waste dataset
The Voxel51 dataset is available on Hugging Face as
[`Voxel51/food-waste-dataset`](https://huggingface.co/datasets/Voxel51/food-waste-dataset).
This dataset includes meal-level waste measurements. The prep script converts
those measurements into severity labels (`low`, `medium`, `high`) using
`waste_ratio = weight_after / weight_before`:

```bash
python scripts/prepare_voxel51_food_waste_dataset.py \
  --output_dir data/voxel51_food_waste \
  --val_ratio 0.2 \
  --low_threshold 0.2 \
  --medium_threshold 0.5
```

The export writes:
- `data/voxel51_food_waste/labels.csv`
- `data/voxel51_food_waste/images/<split>/<label>/*`
- `data/voxel51_food_waste/labeling_policy.md`

Then train with:

```bash
python train.py --config configs/voxel51_food_waste.yaml --run_name voxel51_efficientnet
```

## Training

General command:

```bash
python train.py --config configs/baseline.yaml --run_name e1_baseline
```

With inline overrides:

```bash
python train.py --config configs/baseline.yaml --run_name quick_test \
  --override training.epochs=1 data.batch_size=4
```

### Required experiment matrix

1. E1 Baseline (ResNet18 + augmentation + CE)
```bash
python train.py --config configs/baseline.yaml --run_name e1_resnet18_aug_ce
```

2. E2 Architecture comparison (EfficientNet-B0 + augmentation + CE)
```bash
python train.py --config configs/e2_efficientnet.yaml --run_name e2_efficientnet_aug_ce
```

3. A1 Ablation: no augmentation
```bash
python train.py --config configs/a1_no_augmentation.yaml --run_name a1_no_aug
```

4. A2 Ablation: weighted CE
```bash
python train.py --config configs/a2_weighted_loss.yaml --run_name a2_weighted_ce
```

## Evaluation

Evaluate a trained checkpoint:

```bash
python evaluate.py \
  --config configs/baseline.yaml \
  --checkpoint outputs/runs/e1_baseline/checkpoints/best_model.pt \
  --split test
```

## Inference

Run predictions on one image or a directory:

```bash
python predict.py \
  --checkpoint outputs/runs/e1_baseline/checkpoints/best_model.pt \
  --input data/sample_data \
  --output_dir outputs/predictions \
  --config configs/baseline.yaml
```

For a smoke-run demo without full training, a lightweight classifier-only checkpoint is included:

```bash
python predict.py \
  --checkpoint outputs/checkpoints/demo_checkpoint.pt \
  --input data/sample_data \
  --output_dir outputs/predictions \
  --config configs/baseline.yaml

# Optional: regenerate a lightweight checkpoint from any trained run
python scripts/create_lightweight_checkpoint.py \
  --input outputs/runs/e1_baseline/checkpoints/best_model.pt \
  --output outputs/checkpoints/demo_checkpoint.pt
```

## Expected outputs

Each training run writes to `outputs/runs/<run_name>/`:
- `checkpoints/best_model.pt`
- `metrics/training_history.csv`
- `metrics/val_metrics.json`
- `metrics/test_metrics.json`
- `metrics/*_per_class_report.csv`
- `plots/training_curves.png`
- `plots/*_confusion_matrix.png`
- `plots/*_misclassified_grid.png`
- `predictions/`
- `summary.json`
- `config_resolved.yaml`

## Reproducibility checklist
- Fixed random seed in config (`seed: 42`).
- Config-driven pipeline with override support.
- Saved resolved config and run-level artifacts.
- Stratified splitting for train/val/test.
- Explicit experiment configs for required comparisons.

## Demo notebook
See [`notebook/demo.ipynb`](notebook/demo.ipynb). It:
- loads sample data,
- loads a checkpoint,
- runs inference,
- visualizes predictions,
- reproduces one key result artifact.

## Testing
Run unit + smoke-style tests:

```bash
pytest -q
```

## Borrowed code and acknowledgments
- Model architectures and pretrained weights are from `torchvision.models`.
- Metric APIs rely on `scikit-learn` (`classification_report`, `confusion_matrix`, `precision_recall_fscore_support`).
- No external starter repository code was copied.

What was reused:
- Public library APIs (PyTorch, torchvision, scikit-learn, matplotlib).

What was built in this repository:
- Data contracts and loaders for folder/CSV workflows.
- Training/evaluation orchestration with early stopping/checkpointing.
- Experiment configuration matrix and artifact management.
- Failure-case visualization and project documentation.
