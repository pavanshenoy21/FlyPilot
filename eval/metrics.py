"""Phase 11.2-11.4: Evaluation metrics, bootstrap 95% intervals, and pre-registered match rule."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.closed_loop import Controller
from sim.episodes import Episode, correct_dodges


@dataclass(frozen=True)
class EvalSummary:
    n_episodes: int
    hit_rate: float
    false_alarm_rate: float
    side_accuracy: float
    ttc_mean_ms: float
    ttc_median_ms: float
    ttc_ci95_ms: tuple[float, float]


def bootstrap_ci95(values: np.ndarray, seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    if len(values) == 1:
        v = float(values[0])
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def evaluate_controller(controller: Controller, episodes: list[Episode]) -> EvalSummary:
    """Run a streaming Controller open-loop over cached Episodes and compute pre-registered metrics."""
    hits = 0
    n_app = 0
    fas = 0
    n_non = 0
    side_ok = 0
    side_n = 0
    ttcs_ms: list[float] = []

    for ep in episodes:
        controller.reset()
        trig_frame: int | None = None
        threat_side: str | None = None
        for idx, frame in enumerate(ep.frames):
            trig, side = controller.step(frame)
            if trig:
                trig_frame = idx
                threat_side = side
                break

        if ep.kind == "approaching":
            n_app += 1
            if trig_frame is not None and threat_side is not None:
                hits += 1
                ttcs_ms.append(float(ep.ttc_s[trig_frame] * 1000.0))
                valid = correct_dodges(ep)
                if valid:
                    side_n += 1
                    dodge_side = "right" if threat_side == "left" else "left"
                    if dodge_side in valid:
                        side_ok += 1
        else:
            n_non += 1
            if trig_frame is not None:
                fas += 1

    ttc_arr = np.asarray(ttcs_ms, dtype=np.float64)
    return EvalSummary(
        n_episodes=len(episodes),
        hit_rate=hits / max(1, n_app),
        false_alarm_rate=fas / max(1, n_non),
        side_accuracy=side_ok / max(1, side_n),
        ttc_mean_ms=float(ttc_arr.mean()) if len(ttc_arr) else float("nan"),
        ttc_median_ms=float(np.median(ttc_arr)) if len(ttc_arr) else float("nan"),
        ttc_ci95_ms=bootstrap_ci95(ttc_arr),
    )


def match_rule(
    cnn_means_by_budget: dict[int, float],
    fly_ci95_ms: tuple[float, float],
) -> str:
    """Pre-registered match rule (configs/prereg.yaml -> evaluation.match_rule):
    CNN matches the fly if its mean TTC@trigger lies within the fly's 95% interval.
    """
    lo, _hi = fly_ci95_ms
    for budget in sorted(cnn_means_by_budget):
        if np.isfinite(cnn_means_by_budget[budget]) and cnn_means_by_budget[budget] >= lo:
            return f"matched_at_{budget}_episodes"
    return "didn't match within 1000"
