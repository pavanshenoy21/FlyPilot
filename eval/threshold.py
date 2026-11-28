"""Phase 11.1: Trigger threshold calibration on the shared no-dodge set (<= 5% FA)."""

from __future__ import annotations

import numpy as np
import torch

from fly.circuit import Circuit
from fly.circuit import run as circuit_run
from models.window import extract_windows
from sim.closed_loop import Controller, StreamingFlyController
from sim.episodes import Episode


def max_trigger_probs(
    model: torch.nn.Module,
    episodes: list[Episode],
    device: str = "cpu",
    batch_size: int = 64,
) -> np.ndarray:
    """For each episode, return the maximum predicted trigger probability across all windows."""
    model = model.to(device).eval()
    max_probs = np.zeros(len(episodes), dtype=np.float64)
    with torch.no_grad():
        for i, ep in enumerate(episodes):
            w, _ = extract_windows(ep.frames)
            if len(w) == 0:
                continue
            ep_max = 0.0
            for start in range(0, len(w), batch_size):
                x = torch.from_numpy(w[start : start + batch_size]).to(device, dtype=torch.float32)
                trig_logit, _ = model(x)
                probs = torch.sigmoid(trig_logit).cpu().numpy()
                ep_max = max(ep_max, float(probs.max()))
            max_probs[i] = ep_max
    return max_probs


def find_torch_threshold(
    model: torch.nn.Module,
    no_dodge_episodes: list[Episode],
    max_fa_rate: float = 0.05,
    device: str = "cpu",
) -> tuple[float, float]:
    """Return (threshold, achieved_fa_rate) on the shared no-dodge set.

    Picks the smallest threshold in [0.05, 0.999] with false-alarm rate <= max_fa_rate.
    """
    max_probs = max_trigger_probs(model, no_dodge_episodes, device=device)
    candidates = np.unique(np.concatenate([np.linspace(0.05, 0.99, 95), [0.995, 0.999, 1.01]]))
    for thr in candidates:
        fa = float(np.mean(max_probs >= thr))
        if fa <= max_fa_rate + 1e-12:
            return float(thr), fa
    return 1.0, float(np.mean(max_probs >= 1.0))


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
    Uses binary search on the ascending 25-gain grid (all 293 connections are excitatory ACh,
    so firing is monotonic in gain). Returns (gain_dict, achieved_fa_rate).
    """
    candidates = np.geomspace(base_gain * 0.25, base_gain * 2.5, 25)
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

    if best_gain is not None:
        return best_gain, best_fa
    return eval_fa(float(candidates[0]))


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
