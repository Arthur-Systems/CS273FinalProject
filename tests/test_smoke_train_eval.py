from pathlib import Path
import subprocess
import sys


def test_smoke_train_and_evaluate(tmp_path: Path) -> None:
    run_name = "pytest_smoke"

    train_cmd = [
        sys.executable,
        "train.py",
        "--config",
        "configs/baseline.yaml",
        "--run_name",
        run_name,
        "--override",
        "training.epochs=1",
        "training.early_stopping_patience=1",
        "model.pretrained=false",
        "data.batch_size=4",
        "data.image_size=128",
        "output.root_dir=outputs",
    ]
    subprocess.run(train_cmd, check=True)

    checkpoint_path = Path("outputs") / "runs" / run_name / "checkpoints" / "best_model.pt"
    assert checkpoint_path.exists()

    eval_cmd = [
        sys.executable,
        "evaluate.py",
        "--config",
        "configs/baseline.yaml",
        "--checkpoint",
        str(checkpoint_path),
        "--split",
        "test",
        "--override",
        "model.pretrained=false",
        "data.image_size=128",
    ]
    subprocess.run(eval_cmd, check=True)
