"""Tests for Phase 11-12: thresholding, evaluation metrics, match rule, shifts, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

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
    assert (
        match_rule({10: 120.0, 30: 150.0, 100: 185.0}, (175.0, 200.0)) == "matched_at_100_episodes"
    )
    assert match_rule({10: 100.0, 1000: 150.0}, (175.0, 200.0)) == "didn't match within 1000"
    assert match_rule({10: 100.0, 30: 150.0}, (175.0, 200.0)) == "didn't match within 30"
    assert match_rule({100: 240.0}, (175.0, 200.0)) == "exceeded_at_100_episodes"
    assert match_rule({100: 240.0}, (float("nan"), float("nan"))).startswith("undetermined")


class _FiresAtFrame:
    def __init__(self, frame: int, delay_s: float = 0.0):
        self.at, self.delay = frame, delay_s

    def reset(self):
        self.i = -1

    def step(self, frame):
        self.i += 1
        self.trigger_delay_s = self.delay
        return self.i >= self.at, "left" if self.i >= self.at else None


def test_ttc_counts_the_delay_inside_the_frame_and_misses_late_triggers():
    ep = _dummy_ep("approaching", 50000)
    on_frame = evaluate_controller(_FiresAtFrame(5), [ep])
    delayed = evaluate_controller(_FiresAtFrame(5, 0.020), [ep])
    assert np.isclose(on_frame.ttc_mean_hits_ms - delayed.ttc_mean_hits_ms, 20.0)
    late = evaluate_controller(_FiresAtFrame(5, 100.0), [ep])
    assert late.hit_rate == 0.0 and late.ttc_mean_ms == 0.0 and np.isnan(late.ttc_mean_hits_ms)
    assert np.isnan(late.false_alarm_rate)  # no non-approaching episode to measure it on


def test_missed_looms_count_as_zero_warning():
    eps = [_dummy_ep("approaching", 50000), _dummy_ep("approaching", 50001)]

    class FirstOnly(_FiresAtFrame):
        def step(self, frame):
            self.n = getattr(self, "n", 0) + 1
            return super().step(frame)

        def reset(self):
            super().reset()
            self.at = 5 if self.n_resets == 0 else 10_000
            self.n_resets += 1

        n_resets = 0

    s = evaluate_controller(FirstOnly(5), eps)
    assert s.hit_rate == 0.5
    assert np.isclose(s.ttc_mean_ms, s.ttc_mean_hits_ms / 2)


@pytest.mark.parametrize("scores", ["tiny", "saturated", "spread"])
def test_threshold_uses_the_whole_false_alarm_budget(scores, monkeypatch):
    import eval.threshold as th

    rng = np.random.default_rng(0)
    logits = {
        "tiny": rng.uniform(-12.0, -6.0, 100),  # every probability below 0.003
        "saturated": rng.uniform(18.0, 30.0, 100),  # every float32 probability is 1.0
        "spread": rng.normal(0.0, 3.0, 100),
    }[scores]
    monkeypatch.setattr(th, "max_trigger_logits", lambda *a, **k: logits)
    thr, fa = find_torch_threshold(None, [None] * 100)
    assert fa == 0.05
    assert np.mean(torch.sigmoid(torch.as_tensor(logits)).numpy() >= thr) == 0.05


def test_distractors_work_on_full_length_episodes():
    for seed in range(50000, 50006):
        plan = plan_episode("approaching", seed, subset="off_centre")
        frames = np.full((len(plan.times_s), 128, 128), 0.8, dtype=np.float32)
        for severity in (1, 2, 3):
            out = apply_shift(Episode(plan, frames), "non_approaching_distractors", severity)
            assert out.frames.shape == frames.shape
            assert (out.frames < 0.5).any()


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
            {
                "model_name": "cnn_from_scratch",
                "budget": 10,
                "ttc_mean_ms": 120.0,
                "false_alarm_rate": 0.04,
            },
            {
                "model_name": "cnn_from_scratch",
                "budget": 100,
                "ttc_mean_ms": 175.0,
                "false_alarm_rate": 0.03,
            },
        ]
    )
    p1 = plot_data_efficiency(df, 185.0, (170.0, 200.0), 0.01, path=tmp_path / "de.png")
    assert p1.exists()

    rdf = pd.DataFrame(
        [
            {
                "model_name": "real_fly",
                "condition": "pixel_noise",
                "severity_idx": 1,
                "ttc_mean_ms": 180.0,
            },
            {
                "model_name": "real_fly",
                "condition": "pixel_noise",
                "severity_idx": 2,
                "ttc_mean_ms": 160.0,
            },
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
    monkeypatch.setattr(
        rs,
        "fly_calibration_specs",
        lambda: [EpisodeSpec("approaching", 10000, "off_centre"), EpisodeSpec("passing", 10010)],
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
    assert summary["shuffle_rank"]["side_accuracy"]["p_one_sided"] <= 1.0
    meta = json.loads((tmp_path / "checkpoints" / "cnn_from_scratch_b10_s0.json").read_text())
    assert 0.0 <= meta["threshold"] <= 1.0
    assert (tmp_path / "data_efficiency.csv").exists()
    assert (tmp_path / "robustness.csv").exists()
    assert (tmp_path / "sim_shuffle_results.csv").exists()
    assert (tmp_path / "final_summary.json").exists()
    assert {r["model_name"] for r in summary["closed_loop"]} == {"real_fly", "cnn_from_scratch_b10"}
    assert summary["provenance"]["git_head"]
    assert (tmp_path / "closed_loop_episodes.csv").exists()
    assert (tmp_path / "data_efficiency.png").exists()
    assert (tmp_path / "robustness_heatmap.png").exists()
    assert (tmp_path / "fly_gain.json").exists()

    # --resume (decisions_log 46): reuses gain, shuffles and checkpoints, and gives the same rows
    first = pd.read_csv(tmp_path / "data_efficiency.csv")

    def must_not_run(*a, **k):
        raise AssertionError("should have been reused")

    monkeypatch.setattr(rs, "train_budget", must_not_run)
    monkeypatch.setattr(rs, "fly_evaluation_gain", must_not_run)
    monkeypatch.setattr(rs, "_shuffle_row", must_not_run)
    again = rs.run_all(
        budgets=(10,),
        n_seeds=1,
        n_shuffles=1,
        include_resnet=False,
        device="cpu",
        workers=1,
        out_dir=tmp_path,
        max_epochs=1,
        resume=True,
    )
    pd.testing.assert_frame_equal(first, pd.read_csv(tmp_path / "data_efficiency.csv"))
    assert json.dumps(again["fly_main"]) == json.dumps(summary["fly_main"])  # NaN-safe


def test_simulator_recalibration_uses_the_frozen_rule(monkeypatch):
    """Score = approaching triggers - passing/receding triggers. The fake fly fires on approaching
    episodes for overall gain >= 4 and on passing/receding episodes for gain >= 9, so the best score
    (10 hits, 0 false alarms) holds for gains in [4, 9); the chosen gain must lie in that band."""
    import eval.threshold as th
    from fly.calibrate import settings

    eps = [_dummy_ep("approaching", 10000 + i) for i in range(10)]
    eps += [_dummy_ep("passing", 10010 + i) for i in range(5)]
    kind_of = {id(ep.frames): ep.kind for ep in eps}

    class _Res:
        def __init__(self, fired):
            self.trigger_ms = 100.0 if fired else None

    def fake_run(circuit, frames, gain):
        g = gain["right"]  # ratio_a = 1, so left == right == overall gain
        threshold = 4.0 if kind_of[id(frames)] == "approaching" else 9.0
        return _Res(g >= threshold)

    monkeypatch.setattr(th, "circuit_run", fake_run)
    gain, table = th.sim_recalibrated_gain(object(), eps, ratio_a=1.0)
    assert 4.0 <= gain["right"] < 9.0
    assert gain["left"] == gain["right"]
    assert table.score.max() == 10
    assert set(table.index) == set(settings()["grid"])


def test_closed_loop_summary_scores_each_episode_class():
    import pandas as pd

    from eval.closed_loop_eval import summarise

    rows = pd.DataFrame(
        [
            {
                "model_name": "m",
                "kind": "approaching",
                "subset": "off_centre",
                "triggered": True,
                "crashed": False,
                "dodge_success": True,
            },
            {
                "model_name": "m",
                "kind": "approaching",
                "subset": "off_centre",
                "triggered": False,
                "crashed": True,
                "dodge_success": False,
            },
            {
                "model_name": "m",
                "kind": "approaching",
                "subset": "head_on",
                "triggered": True,
                "crashed": True,
                "dodge_success": False,
            },
            {
                "model_name": "m",
                "kind": "passing",
                "subset": None,
                "triggered": True,
                "crashed": False,
                "dodge_success": False,
            },
        ]
    )
    out = summarise(rows).iloc[0]
    assert out.dodge_success_off_centre == 0.5
    assert out.crash_rate_off_centre == 0.5
    assert out.dodge_success_head_on == 0.0
    assert out.false_trigger_rate == 1.0
    assert out.crash_rate_passing_receding == 0.0
    assert out.crash_rate_all == 0.5


def test_closed_loop_never_trigger_is_hit_on_looms():
    from eval.closed_loop_eval import run_closed_loop
    from sim.seeds import smoke_test_specs

    specs = [sp for sp in smoke_test_specs() if sp.kind == "approaching"][:2]
    rows = run_closed_loop([{"name": "never", "kind": "never"}], specs, workers=1)
    assert rows.crashed.all() and not rows.triggered.any()
