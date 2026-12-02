"""Shared MultiTaskResNet architecture and checkpoint/transform helpers."""

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
from torchvision import models, transforms


class MultiTaskResNet(nn.Module):
    """ResNet-18 backbone with dual heads for behavior classification and herd count."""

    def __init__(self, num_classes: int = 3, pretrained: bool = False):
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        num_ft = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.class_head = nn.Linear(num_ft, num_classes)
        self.count_head = nn.Linear(num_ft, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return self.class_head(feat), self.count_head(feat)


def get_inference_transform(image_size: int = 224) -> transforms.Compose:
    """Build ImageNet-normalized resize transform matching the inference scripts."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


def load_model(
    model_path: Union[str, Path],
    device: torch.device,
    num_classes: int = 3,
) -> MultiTaskResNet:
    """Load trained MultiTaskResNet weights onto the target device in eval mode."""
    model = MultiTaskResNet(num_classes=num_classes, pretrained=False).to(device)
    state_dict = torch.load(str(model_path), map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model
