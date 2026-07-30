"""CNN architecture for CIFAR-100 classification."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm2d -> ReLU, with optional MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = False):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CIFAR100CNN(nn.Module):
    """
    Compact but strong CNN for 32x32 CIFAR-100 images.

    Architecture:
      - 4 convolutional stages (channels: 64 -> 128 -> 256 -> 512)
      - Each stage: two ConvBlocks, last of pair pools (except we pool every stage)
      - AdaptiveAvgPool -> FC classifier with Dropout
    """

    def __init__(self, num_classes: int = 100, dropout: float = 0.5):
        super().__init__()

        self.features = nn.Sequential(
            # Stage 1: 32x32 -> 16x16
            ConvBlock(3, 64),
            ConvBlock(64, 64, pool=True),
            # Stage 2: 16x16 -> 8x8
            ConvBlock(64, 128),
            ConvBlock(128, 128, pool=True),
            # Stage 3: 8x8 -> 4x4
            ConvBlock(128, 256),
            ConvBlock(256, 256, pool=True),
            # Stage 4: 4x4 -> 2x2
            ConvBlock(256, 512),
            ConvBlock(512, 512, pool=True),
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.6),
            nn.Linear(256, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


def create_model(num_classes: int = 100, device: torch.device | str | None = None) -> CIFAR100CNN:
    """Instantiate the model and optionally move it to a device."""
    model = CIFAR100CNN(num_classes=num_classes)
    if device is not None:
        model = model.to(device)
    return model
