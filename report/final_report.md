# WasteFusion Final Report

## 1. Problem Definition and Motivation

Food waste is a high-impact sustainability problem, but operational measurement is often manual and inconsistent. WasteFusion formulates this as a computer-vision classification task: given a meal image, predict one of three food-waste severity labels:

- `low`
- `medium`
- `high`

The project objective is to build a reproducible deep-learning pipeline that can be trained, evaluated, and analyzed end to end, while remaining practical for course-level experimentation. The central research question is:

- Can transfer learning with compact CNN backbones provide reliable macro-F1 performance for food-waste severity classification under limited data?

A secondary question is whether standard ablations (architecture choice, augmentation, and class-weighted loss) provide measurable gains under the same data contract.

## 2. Related Work

This project is grounded in transfer learning for image classification. Instead of training from scratch, it adapts pretrained ImageNet models to a downstream food-waste task. In this repository, the comparison scope is intentionally controlled:

- `resnet18` baseline
- `efficientnet_b0` architecture comparison
- augmentation on/off ablation
- cross-entropy vs weighted cross-entropy ablation

This setup reflects common practice in applied ML: start from robust pretrained visual features, replace the task head, and isolate training decisions with reproducible configurations.

## 3. Dataset Description

### 3.1 Included reproducible dataset

The repository ships with `data/sample_data`, a synthetic but fully local dataset intended for smoke tests and reproducible demos.

Observed dataset statistics (`data/sample_data/labels.csv`):

- Total samples: **30**
- Class counts: `low=10`, `medium=10`, `high=10`
- Split counts: `train=18`, `val=6`, `test=6`
- Per-class split balance: each class has `train=6`, `val=2`, `test=2`

This dataset is useful for pipeline validation but too small to claim real-world generalization.

### 3.2 Additional dataset preparation paths

The repo provides dataset preparation scripts that export into a unified manifest format:

- `scripts/prepare_food101_subset.py`
  - Downloads Food-101 via `torchvision`
  - Applies heuristic class-to-severity mapping
  - Supports optional manual correction CSV
- `scripts/prepare_trashnet_dataset.py`
  - Downloads `garythung/trashnet` from Hugging Face
  - Creates stratified train/val/test splits
- `scripts/prepare_voxel51_food_waste_dataset.py`
  - Uses `Voxel51/food-waste-dataset` metadata
  - Computes `waste_ratio = weight_after / weight_before`
  - Maps ratio to `low/medium/high` with configurable thresholds

### 3.3 Data interface contract

All training/evaluation flows use the same contract:

- `labels.csv` with columns `image_path`, `label`, `split`
- Class names passed through config (`data.class_names`)
- Loader supports `csv` and `folder` modes (`src/dataset.py`)

This decouples model/training code from dataset source.

## 4. Model Design

Model construction is implemented in `src/models.py`.

Supported backbones:

- `resnet18`
- `resnet50`
- `efficientnet_b0`

For each backbone, the classifier head is replaced with a task-specific linear layer of size `num_classes`.

Design choices:

- Pretrained weights (`pretrained: true`) for transfer learning
- Optional backbone freezing (`freeze_backbone`) for controlled fine-tuning studies
- Config-driven model selection via YAML files in `configs/`

Loss design:

- Standard cross-entropy
- Optional weighted cross-entropy using inverse-frequency weights from training labels (`src/utils.py:compute_class_weights`)

## 5. Training Procedure

Training is orchestrated by `train.py` and `src/engine.py`.

Pipeline:

1. Load YAML config and resolve relative paths.
2. Set deterministic seed (`seed: 42` by default).
3. Build train/val/test dataloaders.
4. Create model and optimizer.
5. Train by epochs with validation at each epoch.
6. Select best checkpoint by **validation macro-F1**.
7. Reload best checkpoint and run final val/test evaluation.
8. Persist artifacts (metrics, plots, checkpoint, summary, resolved config).

### 5.1 Preprocessing and augmentation

From `src/dataset.py`:

- Train (augmentation ON):
  - `RandomResizedCrop`
  - `RandomHorizontalFlip`
  - `ColorJitter`
  - `RandomRotation`
  - ImageNet normalization
- Eval/val/test:
  - `Resize`
  - `CenterCrop`
  - ImageNet normalization

### 5.2 Optimization and model selection

Default baseline settings (`configs/baseline.yaml`):

- Optimizer: `AdamW`
- LR: `3e-4`
- Weight decay: `1e-4`
- Scheduler: cosine annealing
- Early stopping patience: `4`
- Gradient clipping: `1.0`

Selection criterion:

- Maximize validation macro-F1 (not just accuracy)

## 6. Evaluation Metrics

Implemented in `src/metrics.py`:

- Accuracy
- Macro precision
- Macro recall
- Macro F1
- Confusion matrix
- Per-class report (precision/recall/F1/support)

Macro-F1 is emphasized because it weights classes equally and is more informative than raw accuracy when class balance may vary across datasets.

Additional outputs include:

- Training history CSV/JSON
- Val/test metrics JSON
- Confusion matrix plots
- Misclassified-image grid (when misclassifications exist)

## 7. Experimental Results

### 7.1 Configured experiment matrix

Configured in repo:

- E1: `configs/baseline.yaml` (ResNet18 + augmentation + CE)
- E2: `configs/e2_efficientnet.yaml` (EfficientNet-B0 + augmentation + CE)
- A1: `configs/a1_no_augmentation.yaml` (ResNet18 + no augmentation + CE)
- A2: `configs/a2_weighted_loss.yaml` (ResNet18 + augmentation + weighted CE)

### 7.2 Executed results (artifact-backed)

Current completed run artifacts exist for:

- `e1_baseline`
- `quick_test`
- utility/smoke runs: `pytest_smoke`, `pyvercheck`, `pathresolvecheck`

Primary reportable result (`outputs/runs/e1_baseline`):

- Model: `resnet18`
- Device: `mps`
- Best epoch: `2`
- Best validation macro-F1: `1.000`
- Final test accuracy: `1.000`
- Final test macro-F1: `1.000`
- Test loss: `0.0574`
- Test confusion matrix:
  - `[[2,0,0],[0,2,0],[0,0,2]]`

### 7.3 Results table (current status)

| Experiment | Config | Status in Artifacts | Val Macro-F1 | Test Macro-F1 | Notes |
| --- | --- | --- | --- | --- | --- |
| E1 baseline | `configs/baseline.yaml` | complete (`e1_baseline`) | 1.000 | 1.000 | main reported run |
| Quick smoke | `configs/baseline.yaml` + overrides | complete (`quick_test`) | 1.000 | 1.000 | fast sanity run |
| E2 architecture | `configs/e2_efficientnet.yaml` | pending | n/a | n/a | not yet executed |
| A1 no augmentation | `configs/a1_no_augmentation.yaml` | pending | n/a | n/a | not yet executed |
| A2 weighted loss | `configs/a2_weighted_loss.yaml` | pending | n/a | n/a | not yet executed |
| TrashNet transfer | `configs/trashnet.yaml` | pending | n/a | n/a | dataset prep + run pending |
| Voxel51 transfer | `configs/voxel51_food_waste.yaml` | pending | n/a | n/a | dataset prep + run pending |

### 7.4 Visual results

![Experiment matrix and run status](figures/experiment_matrix_status.png)

![Baseline training dynamics](figures/baseline_training_dynamics.png)

![Sample data distribution](figures/sample_data_class_distribution.png)

![Reproducibility artifact map](figures/reproducibility_artifact_map.png)

![WasteFusion end-to-end system diagram](figures/system_pipeline_diagram.png)

![Dataset and labeling strategy diagram](figures/dataset_labeling_flow.png)

![Training, evaluation, and reporting flow](figures/training_evaluation_flow.png)

### Additional requested diagrams

**(1) Confusion Matrix Deep-Dive**

![Confusion matrix deep dive](figures/confusion_matrix_deep_dive.png)

This figure shows both absolute and row-normalized confusion views for the E1 baseline test split, making class-wise behavior explicit beyond scalar macro-F1.

**(7) Voxel51 Threshold Sensitivity**

![Voxel51 threshold sensitivity](figures/voxel51_threshold_sensitivity.png)

This plot shows how changing `low_threshold` and `medium_threshold` changes class balance for Voxel51-derived severity labels, supporting threshold selection transparency.

**(5) Data Lineage Diagram**

![Data lineage diagram](figures/data_lineage_diagram.png)

This diagram traces data from source datasets through preparation scripts, training artifacts, and final report evidence, clarifying reproducibility and file-level traceability.

## 8. Analysis and Discussion

The current artifact-backed conclusion is clear: the full training/evaluation stack works and converges rapidly on the included sample dataset. However, this dataset is intentionally tiny and balanced, which explains the perfect metrics and limits external validity.

What is strong in the current project state:

- Reproducible, config-driven experimentation pipeline
- Consistent artifact emission for reporting
- Clear extension path to larger datasets (TrashNet, Voxel51, Food-101 subset)

What is not yet scientifically complete:

- Core ablation matrix is not fully executed
- No multi-seed uncertainty quantification
- Realistic-data results are not yet the primary reported benchmark

Interpretation: this repo is at a strong “engineering-complete, experimentation-partial” stage.

## 9. Limitations and Future Work

### Limitations

- Reported best numbers are from a 30-image synthetic dataset.
- Several planned experiments are still pending execution.
- Current reports are primarily single-seed (`seed=42`) and lack variance estimates.
- Heuristic labeling in Food-101/Voxel51 pipelines introduces label-noise risk.

### Future work

1. Execute and report full E2/A1/A2 matrix on non-toy datasets.
2. Add multi-seed runs (e.g., 3 seeds) and report mean ± std for macro-F1 and accuracy.
3. Promote TrashNet/Voxel51 results to primary tables and keep sample-data results as smoke checks only.
4. Add label-quality audit artifacts for heuristic datasets (threshold sensitivity, correction statistics).
5. Expand failure analysis with qualitative confusion patterns on realistic data.

---

## Appendix: Reproduction Commands

```bash
# Environment
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Sample-data baseline run
python scripts/generate_sample_data.py
python train.py --config configs/baseline.yaml --run_name e1_baseline
python evaluate.py --config configs/baseline.yaml --checkpoint outputs/runs/e1_baseline/checkpoints/best_model.pt --split test

# Generate report visuals
python report/generate_report_figures.py

# Pending core experiments
python train.py --config configs/e2_efficientnet.yaml --run_name e2_efficientnet_aug_ce
python train.py --config configs/a1_no_augmentation.yaml --run_name a1_no_aug
python train.py --config configs/a2_weighted_loss.yaml --run_name a2_weighted_ce

# Larger datasets (optional but recommended)
python scripts/prepare_trashnet_dataset.py --output_dir data/trashnet
python train.py --config configs/trashnet.yaml --run_name trashnet_efficientnet_weighted

python scripts/prepare_voxel51_food_waste_dataset.py --output_dir data/voxel51_food_waste
python train.py --config configs/voxel51_food_waste.yaml --run_name voxel51_efficientnet
```
