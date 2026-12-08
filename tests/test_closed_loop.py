"""Tests for Phase 9: closed-loop drone wrapper, sidestep primitive, controllers, and scorer."""

from __future__ import annotations

import numpy as np

from fly.circuit import load_circuit
from fly.circuit import run as circuit_run
from sim.closed_loop import (
    SIDESTEP_M,
    ClosedLoopEnv,
    StreamingFlyController,
    make_real_fly_controller,
    make_shuffled_fly_controller,
    score_episode,
    sidestep_target,
)
from sim.episodes import DRONE_POS, Renderer, plan_episode
from sim.seeds import smoke_test_specs


def test_sidestep_target():
    left_end = sidestep_target(1.0, "left")
    right_end = sidestep_target(1.0, "right")
    assert np.isclose(left_end[1] - DRONE_POS[1], SIDESTEP_M)
    assert np.isclose(right_end[1] - DRONE_POS[1], -SIDESTEP_M)
    assert np.allclose(sidestep_target(0.0, "left"), DRONE_POS)


def test_streaming_fly_controller_matches_batch_run():
    c = load_circuit()
    gain = {"left": 5.477793606312598, "right": 5.772903996463426}
    r = Renderer()
    try:
        ep = r.render(plan_episode("approaching", 70002, subset="off_centre"))
    finally:
        r.close()

    batch = circuit_run(c, ep.frames, gain)
    assert batch.trigger_ms is not None

    ctrl = StreamingFlyController(c, gain)
    trig_frame, trig_side = None, None
    for idx, frame in enumerate(ep.frames):
        t, s = ctrl.step(frame)
        if t and trig_frame is None:
            trig_frame, trig_side = idx, s

    assert trig_frame == int(batch.trigger_ms // (1000.0 / 30.0))
    assert trig_side == batch.threat_side


def test_score_episode_scripted_cases():
    plan = plan_episode("approaching", 60000, subset="off_centre")
    expected_dodge = "right" if plan.params["path_side"] == "left" else "left"
    wrong_threat = expected_dodge  # dodge_side becomes path_side -> wrong

    ok = score_episode(plan, True, 1.0, plan.params["path_side"], False, 0.25)
    assert ok.dodge_success is True
    assert ok.dodge_side == expected_dodge

    bad_side = score_episode(plan, True, 1.0, wrong_threat, False, 0.25)
    assert bad_side.dodge_success is False

    crashed = score_episode(plan, True, 1.0, plan.params["path_side"], True, -0.02)
    assert crashed.dodge_success is False

    pass_plan = plan_episode("passing", 60010)
    fa = score_episode(pass_plan, True, 1.0, "left", False, 0.5)
    assert fa.dodge_success is False
    clean_pass = score_episode(pass_plan, False, None, None, False, 0.5)
    assert clean_pass.dodge_success is True


def test_closed_loop_smoke_real_and_shuffled_consecutive_episodes():
    specs = smoke_test_specs()[:2]
    # Also verify two consecutive episodes with identical radius_m don't crash or fail body reset
    p0 = plan_episode(specs[0].kind, specs[0].seed, subset=specs[0].subset)
    p1 = plan_episode(specs[1].kind, specs[1].seed, subset=specs[1].subset)
    real_ctrl = make_real_fly_controller()
    shuf_ctrl = make_shuffled_fly_controller(wiring_seed=0)
    env = ClosedLoopEnv()
    try:
        for p in (p0, p0, p1):
            r1 = env.run_episode(p, real_ctrl)
            r2 = env.run_episode(p, shuf_ctrl)
            assert np.isfinite(r1.min_clearance_m)
            assert np.isfinite(r2.min_clearance_m)
    finally:
        env.close()


class _Scripted:
    """Triggers at a chosen frame (never, if None)."""

    def __init__(self, at: int | None, threat: str = "left"):
        self.at, self.threat = at, threat

    def reset(self) -> None:
        self.i = -1

    def step(self, frame):
        self.i += 1
        on = self.at is not None and self.i >= self.at
        return on, self.threat if on else None


def test_drone_that_never_dodges_is_hit_on_every_approaching_smoke_episode():
    env = ClosedLoopEnv()
    try:
        for sp in smoke_test_specs()[:10]:
            plan = plan_episode(sp.kind, sp.seed, subset=sp.subset)
            assert env.run_episode(plan, _Scripted(None)).crashed, sp.seed
    finally:
        env.close()


def test_sidestep_keeps_the_drone_upright_and_ends_one_step_sideways():
    env = ClosedLoopEnv()
    states = []
    step = env.env.step

    def recording_step(action):
        out = step(action)
        states.append(out[0][0].copy())
        return out

    env.env.step = recording_step
    try:
        for threat, sign in (("right", 1.0), ("left", -1.0)):
            states.clear()
            plan = plan_episode("receding", 60015)
            env.run_episode(plan, _Scripted(0, threat))
            s = np.array(states)
            assert np.degrees(np.abs(s[:, 7:9])).max() < 32.0  # roll and pitch (selection rule: <= 30)
            assert np.abs(s[:, 2] - DRONE_POS[2]).max() < 0.02  # keeps its height
            assert np.isclose(s[-1, 1], sign * SIDESTEP_M, atol=0.08)
            assert np.abs(s[:, 1]).max() < SIDESTEP_M + 0.08
    finally:
        env.close()
