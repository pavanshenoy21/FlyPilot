"""Phase 10.1: From-scratch SmallCNN baseline and closed-loop Controller wrapper."""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

from models.window import FRAME_STRIDE, FRAMES_IN_WINDOW, HISTORY_SPAN


class SmallCNN(nn.Module):
    """Compact 4-block CNN taking 6 stacked greyscale frames [B, 6, 128, 128].

    Outputs:
        trigger_logit: [B] raw logit for impending collision
        side_logit: [B] raw logit for threat side (>= 0 => 'right', < 0 => 'left')
    """

    def __init__(self, in_frames: int = FRAMES_IN_WINDOW):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_frames, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.drop = nn.Dropout(0.1)
        self.trigger_head = nn.Linear(64, 1)
        self.side_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x).flatten(1)
        h = self.drop(h)
        return self.trigger_head(h).squeeze(-1), self.side_head(h).squeeze(-1)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


class TorchWindowController:
    """Streaming controller wrapping any 6-frame PyTorch model (SmallCNN or ResNet18Temporal)."""

    def __init__(
        self,
        model: nn.Module,
        threshold: float = 0.5,
        device: str | torch.device = "cpu",
    ):
        self.model = model.to(device).eval()
        self.threshold = float(threshold)
        self.device = torch.device(device)
        self._buf: deque[np.ndarray] = deque(maxlen=HISTORY_SPAN + 1)
        self._triggered = False
        self._threat_side: str | None = None

    def reset(self) -> None:
        self._buf.clear()
        self._triggered = False
        self._threat_side = None

    @torch.no_grad()
    def predict_window(self, window: np.ndarray) -> tuple[float, float]:
        """Return (trigger_prob, side_prob_right) for a single [6, H, W] window."""
        x = torch.from_numpy(window[None, ...]).to(self.device, dtype=torch.float32)
        trig_logit, side_logit = self.model(x)
        # float64: in float32 a confident model's scores all round to exactly 1.0
        return (
            float(torch.sigmoid(trig_logit.double()).item()),
            float(torch.sigmoid(side_logit.double()).item()),
        )

    def step(self, frame: np.ndarray) -> tuple[bool, str | None]:
        self._buf.append(frame.astype(np.float32))
        if self._triggered or len(self._buf) < HISTORY_SPAN + 1:
            return self._triggered, self._threat_side
        buf_list = list(self._buf)
        window = np.stack([buf_list[i] for i in range(0, HISTORY_SPAN + 1, FRAME_STRIDE)], axis=0)
        p_trig, p_right = self.predict_window(window)
        if p_trig >= self.threshold:
            self._triggered = True
            self._threat_side = "right" if p_right >= 0.5 else "left"
        return self._triggered, self._threat_side
