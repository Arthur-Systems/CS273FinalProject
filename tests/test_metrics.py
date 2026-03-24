from src.metrics import compute_classification_metrics


def test_metrics_on_controlled_predictions() -> None:
    y_true = [0, 1, 2, 0, 1, 2]
    y_pred = [0, 1, 1, 0, 2, 2]
    class_names = ["low", "medium", "high"]

    metrics = compute_classification_metrics(y_true, y_pred, class_names)

    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert "classification_report" in metrics
    assert len(metrics["confusion_matrix"]) == 3
    assert 0.0 <= metrics["accuracy"] <= 1.0
