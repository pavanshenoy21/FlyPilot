"""Phase 12: Robustness shifts (5 conditions x 3 severities from configs/prereg.yaml)."""

from __future__ import annotations

import dataclasses

import numpy as np

from sim.episodes import Episode
from sim.stimuli import make_passing, make_receding

SHIFT_CONDITIONS = (
    "lower_contrast",
    "pixel_noise",
    "motion_blur",
    "new_background_texture",
    "non_approaching_distractors",
)


def apply_shift(ep: Episode, condition: str, severity: float, seed: int = 0) -> Episode:
    """Return a copy of Episode with the requested visual shift applied to frames."""
    frames = ep.frames.astype(np.float32, copy=True)
    rng = np.random.default_rng(seed + ep.plan.seed)

    if condition == "lower_contrast":
        factor = float(severity)
        frames = np.clip(0.5 + factor * (frames - 0.5), 0.0, 1.0)
    elif condition == "pixel_noise":
        sigma = float(severity)
        noise = rng.normal(0.0, sigma, size=frames.shape).astype(np.float32)
        frames = np.clip(frames + noise, 0.0, 1.0)
    elif condition == "motion_blur":
        k = int(severity)
        if k > 1:
            pad_l = k // 2
            pad_r = k - 1 - pad_l
            padded = np.pad(frames, ((0, 0), (0, 0), (pad_l, pad_r)), mode="edge")
            out = np.zeros_like(frames)
            for offset in range(k):
                out += padded[:, :, offset : offset + frames.shape[2]]
            frames = out / k
    elif condition == "new_background_texture":
        amp = float(severity)
        _, h, w = frames.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        phase = float(rng.uniform(0, 2 * np.pi))
        tex = amp * 0.5 * (np.sin(0.35 * xx + phase) * np.cos(0.35 * yy - phase))
        # Modulate background while leaving dark foreground sphere mostly intact
        bg_mask = (frames > 0.22).astype(np.float32)
        frames = np.clip(frames + bg_mask * tex[None, :, :], 0.0, 1.0)
    elif condition == "non_approaching_distractors":
        n_dist = int(severity)
        t_len = len(frames)
        for d in range(n_dist):
            d_seed = seed + ep.plan.seed * 10 + d
            drng = np.random.default_rng(d_seed)
            r_m = float(drng.uniform(0.10, 0.25))
            dist_m = float(drng.uniform(2.0, 4.5))
            dur_s = max(t_len / 30.0 + 0.1, 1.5)
            y_m = float(drng.uniform(-0.4, 0.4))
            if d % 2 == 0:
                stim = make_passing(r_m, dist_m, dur_s, y_m=y_m, direction=1 if d == 0 else -1)
            else:
                speed = float(drng.uniform(1.5, 3.0))
                stim = make_receding(r_m, speed, dur_s, start_m=dist_m, x_m=y_m)
            # Composite dark distractor sphere onto episode frames
            d_frames = stim.frames[:t_len]
            # Normalize background of synthetic stimulus (~0.85) so only dark disc is overlaid
            dark = d_frames < 0.70
            frames[dark] = np.minimum(frames[dark], d_frames[dark])
    else:
        raise ValueError(f"unknown shift condition {condition!r}")

    return dataclasses.replace(ep, frames=frames)
