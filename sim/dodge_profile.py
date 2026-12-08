"""Decision 34: measure the fixed sidestep (no object, no model) and the warning it needs.

1. Hover, then fly the sidestep (cosine ramp, no velocity feed-forward) to targets 0.6-1.2 m:
   peak roll / pitch and height change per target (the basis for SIDESTEP_M).
2. The chosen sidestep (SIDESTEP_M, SIDESTEP_DURATION_S): sideways position after the trigger.
3. Geometry with that measured response, on 1000 off-centre approach plans (seeds 0-999, the
   Phase 8.2 side-check plans, not a pre-registered set): share that clear the object if the dodge,
   away from the hit side, starts this long before contact.

Run from the project root:   .venv/bin/python -m sim.dodge_profile
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.closed_loop import (
    DRONE_POS,
    PHYSICS_HZ,
    SIDESTEP_DURATION_S,
    SIDESTEP_M,
    ClosedLoopEnv,
    sidestep_target,
)
from sim.episodes import EYE, FPS, plan_episode, ranges

OUT = Path("logs/dodge_profile.json")
TARGETS_M = (0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
WARNINGS_S = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)


def fly(env: ClosedLoopEnv, distance_m: float, seconds: float = 2.5) -> np.ndarray:
    """Sidestep left from hover at t = 0; returns state vectors after each physics step."""
    env.env.reset(seed=0)
    env.ctrl.reset()
    states = []
    for k in range(int(seconds * PHYSICS_HZ)):
        state = env.env._getDroneStateVector(0)
        target = sidestep_target(k / PHYSICS_HZ, "left", distance_m=distance_m)
        rpm, _, _ = env.ctrl.computeControlFromState(
            control_timestep=1.0 / PHYSICS_HZ, state=state, target_pos=target
        )
        obs, *_ = env.env.step(rpm[None, :])
        states.append(obs[0].copy())
    return np.array(states)


def cleared_share(sideways, warning_s: float, plans) -> float:
    """Share of plans the drone clears if it starts the measured sidestep warning_s before contact."""
    ok = []
    for p in plans:
        p0, v = p.pos[0], (p.pos[1] - p.pos[0]) * FPS
        reach = p.params["radius_m"] + p.params["drone_radius_m"]
        t_contact = float(p.ttc_s[0])
        sign = (
            1.0 if p.params["path_side"] == "right" else -1.0
        )  # away from the hit side; +y = left
        ts = np.arange(0.0, t_contact + 1.0, 1.0 / PHYSICS_HZ)
        eye = np.tile(EYE, (len(ts), 1))
        eye[:, 1] += sign * sideways(ts - (t_contact - warning_s))
        ok.append(bool((np.linalg.norm(p0 + np.outer(ts, v) - eye, axis=1) - reach).min() > 0))
    return float(np.mean(ok))


def main() -> dict:
    env = ClosedLoopEnv()
    try:
        grid = {}
        for d in TARGETS_M:
            s = fly(env, d)
            grid[f"{d}_m"] = {
                "max_roll_pitch_deg": round(float(np.degrees(np.abs(s[:, 7:9])).max()), 1),
                "max_height_change_m": round(float(np.abs(s[:, 2] - DRONE_POS[2]).max()), 3),
                "overshoot_m": round(float(s[:, 1].max() - d), 3),
            }
        chosen = fly(env, SIDESTEP_M, seconds=3.0)
    finally:
        env.close()
    t = np.arange(1, len(chosen) + 1) / PHYSICS_HZ
    y = chosen[:, 1] - DRONE_POS[1]

    def sideways(s):
        return np.interp(s, t, y, left=0.0)

    cfg = ranges()
    plans = [plan_episode("approaching", s, cfg, subset="off_centre") for s in range(1000)]
    out = {
        "sidestep": {
            "target_m": SIDESTEP_M,
            "ramp_s": SIDESTEP_DURATION_S,
            "velocity_feed_forward": False,
        },
        "selection_rule": "largest target with peak roll/pitch <= 30 deg and height within 2 cm "
        "(chosen by Claude after a first hover grid, 0.3-0.6 m; for Pavan's review)",
        "targets": grid,
        "sideways_m_after_trigger": {
            f"{s}s": round(float(sideways(s)), 3) for s in (0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0)
        },
        "off_centre_plans_cleared_if_dodge_starts_this_long_before_contact": {
            "plans": "plan_episode('approaching', seed, subset='off_centre'), seeds 0-999",
            **{
                f"{int(w * 1000)}_ms": round(cleared_share(sideways, w, plans), 3)
                for w in WARNINGS_S
            },
        },
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
