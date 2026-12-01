"""Phase 11.1: Trigger threshold calibration on the shared no-dodge set (<= 5% FA)."""

from __future__ import annotations

import warnings

import numpy as np
import torch

from fly.circuit import Circuit
from fly.circuit import run as circuit_run
from models.window import extract_windows
from sim.closed_loop import Controller, StreamingFlyController
from sim.episodes import Episode

LOGIT_MARGIN = 1e-4  # covers float noise between batched and one-window-at-a-time inference


def max_trigger_logits(
    model: torch.nn.Module,
    episodes: list[Episode],
    device: str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """For each episode, the largest trigger logit over all windows (-inf if it has no window)."""
    model = model.to(device).eval()
    best = np.full(len(episodes), -np.inf)
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            w, _ = extract_windows(ep.frames)
            for start in range(0, len(w), batch_size):
                x = torch.from_numpy(w[start : start + batch_size]).to(device, dtype=torch.float32)
                trig_logit, _ = model(x)
                best[i] = max(best[i], float(trig_logit.max()))
    return best


def find_torch_threshold(
    model: torch.nn.Module,
    no_dodge_episodes: list[Episode],
    max_fa_rate: float = 0.05,
    device: str = "cpu",
) -> tuple[float, float]:
    """Return (threshold, achieved_fa_rate) on the shared no-dodge set.

    The most sensitive threshold with a false-alarm rate <= max_fa_rate: just above the highest
    score among the episodes that must stay silent. A controller triggers if prob >= threshold.
    """
    logits = max_trigger_logits(model, no_dodge_episodes, device=device)
    probs = torch.sigmoid(torch.as_tensor(logits, dtype=torch.float64)).numpy()
    ranked = np.sort(logits)[::-1]
    allowed = int(np.floor(max_fa_rate * len(ranked) + 1e-9))
    if allowed >= len(ranked) or ranked[allowed] == -np.inf:
        threshold = 0.0
    else:
        edge = torch.tensor([ranked[allowed], ranked[allowed] + LOGIT_MARGIN], dtype=torch.float64)
        at_edge, above = torch.sigmoid(edge).tolist()
        # near probability 1 the margin is below float resolution, so step at least one float up
        threshold = float(max(above, np.nextafter(at_edge, 2.0)))
    return threshold, float(np.mean(probs >= threshold))


def measure_controller_fa(controller: Controller, no_dodge_episodes: list[Episode]) -> float:
    """Measure false-alarm rate of any streaming Controller on no-dodge episodes."""
    fas = 0
    for ep in no_dodge_episodes:
        controller.reset()
        triggered = False
        for frame in ep.frames:
            trig, _ = controller.step(frame)
            if trig:
                triggered = True
                break
        if triggered:
            fas += 1
    return fas / max(1, len(no_dodge_episodes))


def find_fly_threshold_gain(
    circuit: Circuit,
    no_dodge_episodes: list[Episode],
    ratio_a: float = 1.0,
    max_fa_rate: float = 0.05,
    base_gain: float = 5.623413251903491,
) -> tuple[dict[str, float], float]:
    """Tune the fly circuit's overall gain on shared_no_dodge_threshold_set to <= max_fa_rate.

    Preserves the pre-registered left/right symmetry factor `ratio_a` (left = g / a, right = g * a).
    Uses binary search on an ascending 45-gain grid (all 293 connections are excitatory ACh,
    so firing is monotonic in gain). Returns (gain_dict, achieved_fa_rate).
    """
    # steps of about 10%; wide, so that the answer is set by the false-alarm cap, not the grid end
    candidates = np.geomspace(base_gain * 0.25, base_gain * 16.0, 45)
    lo, hi = 0, len(candidates) - 1
    best_gain: dict[str, float] | None = None
    best_fa = 1.0

    def eval_fa(g: float) -> tuple[dict[str, float], float]:
        gain_dict = {"left": float(g / ratio_a), "right": float(g * ratio_a)}
        fas = 0
        for ep in no_dodge_episodes:
            res = circuit_run(circuit, ep.frames, gain_dict)
            if res.trigger_ms is not None:
                fas += 1
        return gain_dict, fas / max(1, len(no_dodge_episodes))

    while lo <= hi:
        mid = (lo + hi) // 2
        gain_dict, fa = eval_fa(float(candidates[mid]))
        if fa <= max_fa_rate + 1e-12:
            best_gain, best_fa = gain_dict, fa
            lo = mid + 1
        else:
            hi = mid - 1

    if best_gain is None:
        raise RuntimeError(f"no gain on the grid meets a false-alarm rate <= {max_fa_rate}")
    if np.isclose(best_gain["left"] * ratio_a, candidates[-1]):
        warnings.warn("fly gain is at the top of the search grid", stacklevel=2)
    return best_gain, best_fa


def make_thresholded_fly_controller(
    circuit: Circuit,
    no_dodge_episodes: list[Episode],
    ratio_a: float = 1.026583631304232,
    max_fa_rate: float = 0.05,
) -> tuple[StreamingFlyController, dict[str, float], float]:
    gain, fa = find_fly_threshold_gain(
        circuit, no_dodge_episodes, ratio_a=ratio_a, max_fa_rate=max_fa_rate
    )
    return StreamingFlyController(circuit, gain), gain, fa
