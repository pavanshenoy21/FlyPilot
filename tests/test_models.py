"""Tests for Phase 10: sliding windows, SmallCNN, ResNet18Temporal, and training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from models.cnn import SmallCNN, TorchWindowController, count_parameters
from models.resnet_temporal import ResNet18Temporal
from models.train import stratified_folds, train_budget
from models.window import episode_windows, extract_windows
from sim.episodes import Episode, plan_episode


def _synthetic_episode(kind: str, seed: int, n_frames: int = 30) -> Episode:
    subset = "off_centre" if kind == "approaching" else None
    plan = plan_episode(kind, seed, subset=subset)
    # Trim or pad plan times/pos for fast synthetic unit tests
    t = min(n_frames, len(plan.times_s))
    frames = np.full((t, 128, 128), 0.8, dtype=np.float32)
    if kind == "approaching":
        frames[-10:, 50:78, 50:78] = 0.1
    trimmed_plan = type(plan)(
        kind=plan.kind,
        seed=plan.seed,
        params=plan.params,
        times_s=plan.times_s[:t],
        pos=plan.pos[:t],
        ttc_s=plan.ttc_s[:t],
        azimuth_deg=plan.azimuth_deg[:t],
        elevation_deg=plan.elevation_deg[:t],
        angular_radius_deg=plan.angular_radius_deg[:t],
        version=plan.version,
    )
    return Episode(plan=trimmed_plan, frames=frames)


def test_window_extraction_shapes():
    frames = np.zeros((30, 128, 128), dtype=np.float32)
    w, ends = extract_windows(frames)
    assert w.shape == (15, 6, 128, 128)
    assert ends[0] == 15 and ends[-1] == 29

    ep = _synthetic_episode("approaching", 20000, n_frames=30)
    lbl = episode_windows(ep)
    assert lbl["x"].shape[0] == 15
    assert lbl["y_trigger"].shape == (15,)
    assert lbl["y_side"].shape == (15,)


def test_small_cnn_forward_and_controller():
    model = SmallCNN()
    assert count_parameters(model) > 10_000
    x = torch.randn(2, 6, 128, 128)
    trig, side = model(x)
    assert trig.shape == (2,)
    assert side.shape == (2,)

    ctrl = TorchWindowController(model, threshold=0.99)
    for _ in range(20):
        triggered, tside = ctrl.step(np.zeros((128, 128), dtype=np.float32))
        assert isinstance(triggered, bool)
        assert tside in (None, "left", "right")


def test_resnet_temporal_offline_frozen_backbone():
    model = ResNet18Temporal(pretrained=False)
    assert count_parameters(model, trainable_only=True) < count_parameters(model, trainable_only=False)
    for p in model.backbone.parameters():
        assert not p.requires_grad
    x = torch.randn(2, 6, 128, 128)
    trig, side = model(x)
    assert trig.shape == (2,)
    assert side.shape == (2,)


def test_train_budget_small_kfold_reproducible(tmp_path: Path):
    eps = [_synthetic_episode("approaching", 20000 + i, n_frames=25) for i in range(5)] + [
        _synthetic_episode("passing", 20334 + i, n_frames=25) for i in range(5)
    ]
    _m1, r1 = train_budget(eps, "cnn_from_scratch", seed=0, max_epochs=2, save_dir=tmp_path)
    _m2, r2 = train_budget(eps, "cnn_from_scratch", seed=0, max_epochs=2)
    assert r1.budget == 10
    assert r1.best_val_loss == r2.best_val_loss
    assert 1 <= r1.epochs_ran <= 2
    assert (tmp_path / "cnn_from_scratch_b10_s0.pt").exists()
    assert (tmp_path / "cnn_from_scratch_b10_s0.json").exists()


def test_small_budget_folds_are_stratified():
    eps = [_synthetic_episode(k, 20000 + i, n_frames=20) for k, n in
           (("approaching", 4), ("passing", 3), ("receding", 3)) for i in range(n)]
    folds = stratified_folds(eps)
    assert sorted(i for f in folds for i in f) == list(range(10))
    assert all(len(f) == 2 for f in folds)
    assert all(len({eps[i].kind for i in f}) == 2 for f in folds)  # never one kind only
    assert sum(any(eps[i].kind == "approaching" for i in f) for f in folds) == 4
