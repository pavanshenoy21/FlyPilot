"""Phase 10.3-10.5: Pre-registered training loop for SmallCNN and ResNet18Temporal.

Implements configs/prereg.yaml -> cnn.tuning:
  - grid: lr in [1e-4, 3e-4, 1e-3], wd in [1e-4, 1e-2]
  - early stopping on 20% internal validation split
  - small-budget rule (10, 30): fixed setting (lr=3e-4, wd=1e-4) with 5-fold CV
  - reproducible given seed
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.cnn import SmallCNN, count_parameters
from models.resnet_temporal import ResNet18Temporal
from models.window import FRAME_STRIDE, HISTORY_SPAN, TRIGGER_TTC_S
from sim.episodes import Episode

LR_GRID = (1e-4, 3e-4, 1e-3)
WD_GRID = (1e-4, 1e-2)
SMALL_BUDGETS = (10, 30)
SMALL_LR = 3e-4
SMALL_WD = 1e-4
SMALL_KFOLDS = 5
VAL_FRACTION = 0.20


@dataclass
class TrainResult:
    model_name: str
    budget: int
    seed: int
    lr: float
    weight_decay: float
    total_params: int
    trainable_params: int
    best_val_loss: float
    epochs_ran: int
    val_curve: list[float]


class EpisodeWindowDataset(Dataset):
    """Memory-efficient sliding-window dataset (stores compact uint8 frames, slices lazily)."""

    def __init__(self, episodes: list[Episode]):
        self.frames_u8: list[np.ndarray] = []
        self.index: list[tuple[int, int, float, float, float]] = []
        offsets = np.arange(0, HISTORY_SPAN + 1, FRAME_STRIDE)
        self._offsets = offsets

        for ep in episodes:
            t_len = len(ep.frames)
            if t_len <= HISTORY_SPAN:
                continue
            ep_idx = len(self.frames_u8)
            u8 = np.clip(np.rint(ep.frames * 255.0), 0, 255).astype(np.uint8)
            self.frames_u8.append(u8)
            ends = np.arange(HISTORY_SPAN, t_len)
            if ep.kind == "approaching":
                end_ttc = ep.ttc_s[ends]
                side_val = 1.0 if ep.params.get("path_side") == "right" else 0.0
                for end_i, ttc in zip(ends, end_ttc, strict=True):
                    y_t = 1.0 if ttc <= TRIGGER_TTC_S else 0.0
                    self.index.append((ep_idx, int(end_i), y_t, side_val, y_t))
            else:
                for end_i in ends:
                    self.index.append((ep_idx, int(end_i), 0.0, 0.0, 0.0))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        ep_idx, end_i, y_t, y_s, mask = self.index[idx]
        frame_indices = end_i - HISTORY_SPAN + self._offsets
        win = self.frames_u8[ep_idx][frame_indices].astype(np.float32) / 255.0
        return (
            torch.from_numpy(win),
            torch.tensor(y_t, dtype=torch.float32),
            torch.tensor(y_s, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )


def _compute_loss(
    model: nn.Module,
    bx: torch.Tensor,
    by_t: torch.Tensor,
    by_s: torch.Tensor,
    bmask: torch.Tensor,
    bce: nn.BCEWithLogitsLoss,
) -> torch.Tensor:
    trig_logit, side_logit = model(bx)
    loss_t = bce(trig_logit, by_t).mean()
    if bmask.sum() > 0:
        loss_s = (bce(side_logit, by_s) * bmask).sum() / bmask.sum()
        return loss_t + loss_s
    return loss_t


def _eval_loss(
    model: nn.Module,
    loader: DataLoader,
    bce: nn.BCEWithLogitsLoss,
    device: str,
) -> float:
    model.eval()
    trig_sum = 0.0
    trig_n = 0
    side_sum = 0.0
    side_w = 0.0
    with torch.no_grad():
        for bx, by_t, by_s, bmask in loader:
            bx, by_t, by_s, bmask = (
                bx.to(device),
                by_t.to(device),
                by_s.to(device),
                bmask.to(device),
            )
            trig_logit, side_logit = model(bx)
            trig_sum += float(bce(trig_logit, by_t).sum().item())
            trig_n += len(by_t)
            w = float(bmask.sum().item())
            if w > 0:
                side_sum += float((bce(side_logit, by_s) * bmask).sum().item())
                side_w += w
    loss_t = trig_sum / max(1, trig_n)
    loss_s = (side_sum / side_w) if side_w > 0 else 0.0
    return loss_t + loss_s


def _fit_one(
    make_model: Callable[[], nn.Module],
    train_eps: list[Episode],
    val_eps: list[Episode],
    lr: float,
    wd: float,
    seed: int,
    max_epochs: int = 30,
    patience: int = 5,
    batch_size: int = 32,
    device: str = "cpu",
) -> tuple[nn.Module, float, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    loader = DataLoader(EpisodeWindowDataset(train_eps), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EpisodeWindowDataset(val_eps), batch_size=batch_size, shuffle=False)

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    val_curve: list[float] = []
    bad_epochs = 0

    for _ in range(max_epochs):
        model.train()
        for bx, by_t, by_s, bmask in loader:
            bx, by_t, by_s, bmask = (
                bx.to(device),
                by_t.to(device),
                by_s.to(device),
                bmask.to(device),
            )
            opt.zero_grad()
            loss = _compute_loss(model, bx, by_t, by_s, bmask, bce)
            loss.backward()
            opt.step()

        vloss = _eval_loss(model, val_loader, bce, device)
        val_curve.append(vloss)
        if vloss < best_loss - 1e-4:
            best_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_loss, val_curve


def train_budget(
    episodes: list[Episode],
    model_name: str = "cnn_from_scratch",
    seed: int = 0,
    max_epochs: int = 30,
    patience: int = 5,
    device: str = "cpu",
    save_dir: Path | None = None,
) -> tuple[nn.Module, TrainResult]:
    """Train SmallCNN or ResNet18Temporal on a budget of episodes per prereg.yaml."""
    if model_name == "cnn_from_scratch":
        make_model = SmallCNN
    elif model_name == "resnet18_temporal":
        make_model = lambda: ResNet18Temporal(pretrained=True)
    else:
        raise ValueError(f"unknown model_name {model_name!r}")

    budget = len(episodes)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(budget)
    shuffled = [episodes[i] for i in perm]

    if budget in SMALL_BUDGETS:
        lr, wd = SMALL_LR, SMALL_WD
        folds = np.array_split(np.arange(budget), SMALL_KFOLDS)
        fold_losses: list[float] = []
        fold_curves: list[list[float]] = []
        best_model: nn.Module | None = None
        best_fold_loss = float("inf")
        for f_idx in range(SMALL_KFOLDS):
            val_idx = set(folds[f_idx].tolist())
            tr = [shuffled[i] for i in range(budget) if i not in val_idx]
            va = [shuffled[i] for i in range(budget) if i in val_idx]
            m, vl, curve = _fit_one(
                make_model, tr, va, lr, wd, seed + f_idx, max_epochs, patience, device=device
            )
            fold_losses.append(vl)
            fold_curves.append(curve)
            if vl < best_fold_loss:
                best_fold_loss = vl
                best_model = m
        assert best_model is not None
        final_model = best_model
        best_val_loss = float(np.mean(fold_losses))
        val_curve = fold_curves[int(np.argmin(fold_losses))]
    else:
        n_val = max(1, round(VAL_FRACTION * budget))
        val_eps = shuffled[:n_val]
        train_eps = shuffled[n_val:]
        best_val_loss = float("inf")
        best_pair = (LR_GRID[0], WD_GRID[0])
        final_model = None
        val_curve = []
        for lr in LR_GRID:
            for wd in WD_GRID:
                m, vl, curve = _fit_one(
                    make_model, train_eps, val_eps, lr, wd, seed, max_epochs, patience, device=device
                )
                if vl < best_val_loss:
                    best_val_loss = vl
                    best_pair = (lr, wd)
                    final_model = m
                    val_curve = curve
        assert final_model is not None
        lr, wd = best_pair

    res = TrainResult(
        model_name=model_name,
        budget=budget,
        seed=seed,
        lr=lr,
        weight_decay=wd,
        total_params=count_parameters(final_model, trainable_only=False),
        trainable_params=count_parameters(final_model, trainable_only=True),
        best_val_loss=best_val_loss,
        epochs_ran=len(val_curve),
        val_curve=val_curve,
    )

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{model_name}_b{budget}_s{seed}"
        torch.save(final_model.state_dict(), save_dir / f"{stem}.pt")
        (save_dir / f"{stem}.json").write_text(json.dumps(res.__dict__, indent=2) + "\n")

    return final_model, res
