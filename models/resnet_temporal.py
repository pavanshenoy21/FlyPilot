"""Phase 10.2: Frozen ResNet-18 backbone + GRU temporal head (secondary baseline)."""

from __future__ import annotations

import torch
from torch import nn

from models.window import FRAMES_IN_WINDOW


def _make_basic_block(in_c: int, out_c: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


def _offline_resnet18_features() -> nn.Module:
    """Fallback 512-d backbone when torchvision is not installed (for offline shape tests)."""
    return nn.Sequential(
        nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(3, stride=2, padding=1),
        _make_basic_block(64, 64, stride=1),
        _make_basic_block(64, 128, stride=2),
        _make_basic_block(128, 256, stride=2),
        _make_basic_block(256, 512, stride=2),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(1),
    )


class ResNet18Temporal(nn.Module):
    """Frozen ResNet-18 per frame (grey copied to 3 channels) -> 1-layer GRU -> trigger/side heads."""

    def __init__(self, pretrained: bool = True, hidden_dim: int = 64, frames: int = FRAMES_IN_WINDOW):
        super().__init__()
        self.frames = frames
        try:
            import torchvision.models as tvm

            weights = tvm.ResNet18_Weights.DEFAULT if pretrained else None
            net = tvm.resnet18(weights=weights)
            net.fc = nn.Identity()
            self.backbone = net
        except ImportError:
            if pretrained:
                raise ImportError(
                    "torchvision is required for pretrained=True ResNet18Temporal"
                ) from None
            self.backbone = _offline_resnet18_features()

        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()

        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )
        self.gru = nn.GRU(512, hidden_dim, batch_first=True)
        self.trigger_head = nn.Linear(hidden_dim, 1)
        self.side_head = nn.Linear(hidden_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()  # keep frozen BN stats fixed
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, H, W]
        b, t, h, w = x.shape
        rgb = x.reshape(b * t, 1, h, w).repeat(1, 3, 1, 1)
        rgb = (rgb - self.mean) / self.std
        with torch.no_grad():
            feats = self.backbone(rgb).reshape(b, t, 512)
        out, _ = self.gru(feats)
        last = out[:, -1, :]
        return self.trigger_head(last).squeeze(-1), self.side_head(last).squeeze(-1)
