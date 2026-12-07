#!/usr/bin/env python3
"""1D-CNN architecture for encrypted TLS traffic fingerprinting."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock1D(nn.Module):
    """Standard 1D convolutional block: Conv1d + BatchNorm1d + GELU + MaxPool1d."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TrafficCNN1D(nn.Module):
    """3-layer 1D-CNN with concatenated AdaptiveMaxPool1d + AdaptiveAvgPool1d head."""

    def __init__(self, in_channels: int = 1, num_classes: int = 6, dropout: float = 0.3) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be positive, got {in_channels}.")
        if num_classes <= 1:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.in_channels = in_channels
        self.num_classes = num_classes

        self.features = nn.Sequential(
            ConvBlock1D(in_channels, 64, kernel_size=7),
            ConvBlock1D(64, 128, kernel_size=5),
            ConvBlock1D(128, 256, kernel_size=3),
        )
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256 * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (B, C, L), got shape {tuple(x.shape)}.")
        if x.size(-1) < 8:
            raise ValueError(
                f"Input sequence length {x.size(-1)} is too short for 3x MaxPool1d(2); need >= 8."
            )
        feat_map = self.features(x)
        max_pooled = self.global_max_pool(feat_map).squeeze(-1)
        avg_pooled = self.global_avg_pool(feat_map).squeeze(-1)
        pooled = torch.cat([max_pooled, avg_pooled], dim=1)
        logits = self.classifier(pooled)
        return logits


def count_params(model: nn.Module) -> int:
    """Count total trainable parameters in ``model``."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


if __name__ == "__main__":
    for ch in (1, 2):
        net = TrafficCNN1D(in_channels=ch, num_classes=6)
        dummy = torch.randn(4, ch, 128)
        out = net(dummy)
        print(
            f"[Model] in_channels={ch} | input={tuple(dummy.shape)} -> "
            f"logits={tuple(out.shape)} | trainable_params={count_params(net):,}"
        )
