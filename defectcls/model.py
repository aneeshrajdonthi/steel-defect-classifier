import torch.nn as nn
from torchvision import models

from defectcls import CLASSES


def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet-18 with its ImageNet head replaced by a 6-way defect classifier."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m
