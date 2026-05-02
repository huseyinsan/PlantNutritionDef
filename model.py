"""
model.py — ResNet-50 transfer-learning architecture.

Loads ImageNet-pretrained weights, optionally freezes the convolutional
backbone, and replaces the final fully-connected layer with a lightweight
classification head suited to the nutrient-deficiency task.
"""

import torch.nn as nn
from torchvision import models

import config


def build_model(num_classes: int) -> nn.Module:
    """
    Construct a ResNet-50 with a custom classification head.

    Parameters
    ----------
    num_classes : int
        Number of target classes (e.g. 4 for
        Healthy / Nitrogen / Phosphorus / Potassium).

    Returns
    -------
    nn.Module
        The modified ResNet-50 ready for training / inference.
    """
    # --- Load pretrained backbone ---
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
    except AttributeError:
        # Fallback for older torchvision versions
        model = models.resnet50(pretrained=True)  # noqa: W0612

    # --- Freeze backbone layers if configured ---
    if config.FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

    # --- Custom classification head ---
    #   ResNet-50's default fc: Linear(2048 → 1000)
    #   We replace it with:  Dropout → Linear(2048 → num_classes)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=config.DROPOUT_RATE),
        nn.Linear(in_features, num_classes),
    )

    return model