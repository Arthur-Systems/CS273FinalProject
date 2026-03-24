import torch

from src.models import create_model


def test_model_head_outputs_three_classes() -> None:
    model = create_model("resnet18", num_classes=3, pretrained=False, freeze_backbone=False)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 3)
