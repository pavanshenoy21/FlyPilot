"""Tests for Phase 11-12: thresholding, evaluation metrics, match rule, shifts, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval.metrics import evaluate_controller, match_rule
from eval.plots import plot_data_efficiency, plot_robustness_heatmap
from eval.shifts import SHIFT_CONDITIONS, apply_shift
from eval.threshold import find_fly_threshold_gain, find_torch_threshold, measure_controller_fa
from fly.circuit import load_circuit
from models.cnn import SmallCNN, TorchWindowController
from sim.episodes import Episode, plan_episode


def _dummy_ep(kind: str, seed: int, subset: str | None = None) -> Episode:
    if subset is None and kind == "approaching":
        subset = "off_centre"
    plan = plan_episode(kind, seed, subset=subset)
    t = min(30, len(plan.times_s))
    frames = np.full((t, 128, 128), 0.8, dtype=np.float32)
    trimmed = type(plan)(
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
    return Episode(plan=trimmed, frames=frames)


def test_threshold_and_evaluation():
    model = SmallCNN()
    no_dodge = [_dummy_ep("passing", 40000 + i) for i in range(5)]
    thr, fa = find_torch_threshold(model, no_dodge, max_fa_rate=0.05)
    assert fa <= 0.05
    ctrl = TorchWindowController(model, threshold=thr)
    assert measure_controller_fa(ctrl, no_dodge) <= 0.05

    eps = [_dummy_ep("approaching", 50000 + i) for i in range(3)] + no_dodge[:2]
    summary = evaluate_controller(ctrl, eps)
    assert summary.n_episodes == 5
    assert 0.0 <= summary.false_alarm_rate <= 1.0


def test_fly_threshold_gain():
    c = load_circuit()
    no_dodge = [_dummy_ep("passing", 40000 + i) for i in range(5)]
    gain, fa = find_fly_threshold_gain(c, no_dodge, ratio_a=1.02658, max_fa_rate=0.05)
    assert fa <= 0.05
    assert gain["right"] > gain["left"] > 0.0


def test_match_rule():
    assert match_rule({10: 120.0, 30: 150.0, 100: 185.0}, (175.0, 200.0)) == "matched_at_100_episodes"
    assert match_rule({10: 100.0, 1000: 150.0}, (175.0, 200.0)) == "didn't match within 1000"


def test_all_robustness_shifts():
    ep = _dummy_ep("approaching", 50000)
    severities = {
        "lower_contrast": 0.4,
        "pixel_noise": 0.08,
        "motion_blur": 5,
        "new_background_texture": 0.35,
        "non_approaching_distractors": 2,
    }
    for cond in SHIFT_CONDITIONS:
        shifted = apply_shift(ep, cond, severities[cond], seed=0)
        assert shifted.frames.shape == ep.frames.shape
        assert float(shifted.frames.min()) >= 0.0
        assert float(shifted.frames.max()) <= 1.0


def test_eval_plots(tmp_path: Path):
    df = pd.DataFrame(
        [
            {"model_name": "cnn_from_scratch", "budget": 10, "ttc_mean_ms": 120.0, "false_alarm_rate": 0.04},
            {"model_name": "cnn_from_scratch", "budget": 100, "ttc_mean_ms": 175.0, "false_alarm_rate": 0.03},
        ]
    )
    p1 = plot_data_efficiency(df, 185.0, (170.0, 200.0), 0.01, path=tmp_path / "de.png")
    assert p1.exists()

    rdf = pd.DataFrame(
        [
            {"model_name": "real_fly", "condition": "pixel_noise", "severity_idx": 1, "ttc_mean_ms": 180.0},
            {"model_name": "real_fly", "condition": "pixel_noise", "severity_idx": 2, "ttc_mean_ms": 160.0},
        ]
    )
    p2 = plot_robustness_heatmap(rdf, path=tmp_path / "rob.png")
    assert p2.exists()


def test_run_sweep_end_to_end_smoke(tmp_path: Path, monkeypatch):
    import eval.run_sweep as rs
    from sim.seeds import EpisodeSpec

    def fake_load(specs, workers: int = 4):
        return [_dummy_ep(sp.kind, sp.seed, subset=sp.subset) for sp in specs]

    monkeypatch.setattr(rs, "_load_specs", fake_load)
    monkeypatch.setattr(
        rs,
        "threshold_specs",
        lambda: [EpisodeSpec("passing", 40000 + i, None) for i in range(4)],
    )
    monkeypatch.setattr(
        rs,
        "test_specs",
        lambda: [
            EpisodeSpec("approaching", 50000, "off_centre"),
            EpisodeSpec("approaching", 50001, "off_centre"),
            EpisodeSpec("passing", 50050, None),
            EpisodeSpec("receding", 50100, None),
            EpisodeSpec("approaching", 50150, "head_on"),
        ],
    )
    monkeypatch.setattr(rs, "SHIFT_CONDITIONS", ("pixel_noise",))

    summary = rs.run_all(
        budgets=(10,),
        n_seeds=1,
        n_shuffles=1,
        include_resnet=False,
        device="cpu",
        workers=1,
        out_dir=tmp_path,
        max_epochs=1,
    )
    assert "fly_main" in summary
    assert summary["n_test_main"] == 4
    assert summary["n_test_head_on"] == 1
    assert (tmp_path / "data_efficiency.csv").exists()
    assert (tmp_path / "robustness.csv").exists()
    assert (tmp_path / "sim_shuffle_results.csv").exists()
    assert (tmp_path / "final_summary.json").exists()
    assert (tmp_path / "data_efficiency.png").exists()
    assert (tmp_path / "robustness_heatmap.png").exists()
