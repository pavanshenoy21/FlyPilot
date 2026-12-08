"""Closed-loop secondary metrics (prereg evaluation.secondary_metrics: dodge_success, crash_rate).

Each model flies every episode in ClosedLoopEnv with the fixed sidestep (decisions_log 34). The
camera frames come from the live simulation, so a dodge changes what the model sees next.

Scored per episode by sim.closed_loop.score_episode:
- approaching: success = no collision and, if the episode has a correct side, the dodge went
  that way (head-on episodes: either side). A drone that never triggers is hit.
- passing / receding: success = no trigger and no collision.

Models are described by plain specs so that worker processes can rebuild them:
    {"name": ..., "kind": "fly", "gain": {"left": .., "right": ..}}
    {"name": ..., "kind": "cnn", "checkpoint": path, "threshold": t}
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from sim.episodes import plan_episode, subset_of


def build_controller(spec: dict):
    if spec["kind"] == "fly":
        from fly.circuit import load_circuit
        from sim.closed_loop import StreamingFlyController

        return StreamingFlyController(load_circuit(), spec["gain"])
    if spec["kind"] == "cnn":
        import torch

        from models.cnn import SmallCNN, TorchWindowController

        model = SmallCNN()
        model.load_state_dict(torch.load(spec["checkpoint"], map_location="cpu", weights_only=True))
        return TorchWindowController(model, threshold=spec["threshold"], device="cpu")
    if spec["kind"] == "never":  # baseline: never triggers (used in tests)
        from types import SimpleNamespace

        return SimpleNamespace(reset=lambda: None, step=lambda frame: (False, None))
    raise ValueError(f"unknown controller kind {spec['kind']!r}")


def _job(args) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    model_spec, episode_specs = args
    from sim.closed_loop import ClosedLoopEnv

    ctrl = build_controller(model_spec)
    env = ClosedLoopEnv()
    rows = []
    try:
        for kind, seed, subset in episode_specs:
            plan = plan_episode(kind, seed, subset=subset)
            r = env.run_episode(plan, ctrl)
            rows.append(
                {
                    "model_name": model_spec["name"],
                    "subset": subset_of(plan) if kind == "approaching" else None,
                    **r.__dict__,
                }
            )
    finally:
        env.close()
    return rows


def run_closed_loop(
    model_specs: list[dict], episode_specs, workers: int = 4, chunk: int = 10
) -> pd.DataFrame:
    """Fly every model through every episode, in parallel worker processes."""
    eps = [(sp.kind, sp.seed, sp.subset) for sp in episode_specs]
    jobs = [(m, eps[i : i + chunk]) for m in model_specs for i in range(0, len(eps), chunk)]
    if workers <= 1:
        rows = [r for j in jobs for r in _job(j)]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [r for out in pool.map(_job, jobs) for r in out]
    return pd.DataFrame(rows)


def _rate(x) -> float:
    return float(np.mean(x)) if len(x) else float("nan")


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Per model: dodge success and crash rate on off-centre and head-on looms; false-trigger and
    crash rate on passing / receding; crash rate over all episodes."""
    out = []
    for name, g in rows.groupby("model_name", sort=False):
        off = g[(g.kind == "approaching") & (g.subset == "off_centre")]
        head = g[(g.kind == "approaching") & (g.subset == "head_on")]
        other = g[g.kind != "approaching"]
        out.append(
            {
                "model_name": name,
                "n_off_centre": len(off),
                "dodge_success_off_centre": _rate(off.dodge_success),
                "crash_rate_off_centre": _rate(off.crashed),
                "triggered_off_centre": _rate(off.triggered),
                "n_head_on": len(head),
                "dodge_success_head_on": _rate(head.dodge_success),
                "crash_rate_head_on": _rate(head.crashed),
                "n_passing_receding": len(other),
                "false_trigger_rate": _rate(other.triggered),
                "crash_rate_passing_receding": _rate(other.crashed),
                "crash_rate_all": _rate(g.crashed),
            }
        )
    return pd.DataFrame(out)
