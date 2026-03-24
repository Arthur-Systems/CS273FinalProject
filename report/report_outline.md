# WasteFusion Final Report Outline

## 1. Problem Definition and Motivation
- Define food waste severity classification as a 3-class image classification task (`low`, `medium`, `high`).
- Explain practical motivation: scalable food-waste auditing and intervention prioritization.
- State research questions:
  - Can transfer learning classify food waste severity reliably with limited data?
  - Which architecture/training choices improve macro F1 under class imbalance?

## 2. Related Work
- Brief survey of food image classification and transfer learning for sustainability-oriented vision tasks.
- Positioning: adaptation of general-purpose pretrained models to a new severity-label task.

## 3. Dataset Description
- Data source strategy:
  - Food-101 subset with heuristic bootstrap labels.
  - Optional manual label corrections.
- Label definition rubric for `low`, `medium`, `high`.
- Split protocol (stratified train/val/test).
- Class balance summary and example images.

## 4. Model Design
- Baseline: pretrained ResNet18 with replaced 3-class head.
- Improved model: pretrained EfficientNet-B0 with replaced 3-class head.
- Training modes: full fine-tuning (required), optional frozen backbone.

## 5. Training Procedure
- Input preprocessing and augmentations.
- Losses: standard cross entropy and weighted cross entropy.
- Optimization: AdamW, LR scheduler, early stopping, checkpoint selection by validation macro F1.
- Reproducibility controls: fixed seed, config-driven pipeline, artifact logging.

## 6. Evaluation Metrics
- Overall: accuracy, macro precision, macro recall, macro F1.
- Detailed: per-class precision/recall/F1 and confusion matrix.
- Error analysis: curated misclassified examples.

## 7. Experimental Results
- Required experiment matrix:
  - E1: ResNet18 + augmentation + CE.
  - E2: EfficientNet-B0 + augmentation + CE.
  - A1: ResNet18 + no augmentation + CE.
  - A2: ResNet18 + augmentation + weighted CE.
- Report table template:
  - Model / Ablation / Val Accuracy / Test Accuracy / Macro F1 / Notes.
- Include training curves and confusion matrices.

## 8. Analysis and Discussion
- What works and what fails by class.
- Common failure modes (e.g., visually ambiguous portions, cluttered backgrounds, plating bias).
- Tradeoffs between architecture complexity and laptop-friendly runtime.

## 9. Limitations and Future Work
- Label-noise risk from heuristic bootstrapping.
- Domain shift across kitchens/cameras.
- Next steps: stronger annotation protocol, larger dataset, temporal context, deployment considerations.

## 10. Contribution Statement
- Built an end-to-end PyTorch pipeline for food waste severity classification.
- Adapted and compared transfer-learning backbones under controlled ablations.
- Added reproducible evaluation artifacts and failure-case analysis for practical insight.
