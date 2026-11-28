"""Phase 10: Sliding 6-frame window extraction and labeling (configs/prereg.yaml -> cnn.window).

Window spec:
    camera_fps = 30
    frames_in_window = 6
    frame_stride_within_window = 3   (~0.5 s of history: t-15, t-12, t-9, t-6, t-3, t)
    window_slides_every_frame = true
"""

from __future__ import annotations

import numpy as np

from sim.episodes import Episode

FRAMES_IN_WINDOW = 6
FRAME_STRIDE = 3
HISTORY_SPAN = (FRAMES_IN_WINDOW - 1) * FRAME_STRIDE  # 15 frames
TRIGGER_TTC_S = 0.8  # approaching windows with end TTC <= 0.8 s are labeled positive


def extract_windows(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (windows [N, 6, H, W], end_indices [N]) for all valid sliding windows."""
    t_len = len(frames)
    if t_len <= HISTORY_SPAN:
        return np.empty((0, FRAMES_IN_WINDOW, *frames.shape[1:]), dtype=np.float32), np.empty(
            0, dtype=np.int64
        )
    offsets = np.arange(0, HISTORY_SPAN + 1, FRAME_STRIDE)  # [0, 3, 6, 9, 12, 15]
    ends = np.arange(HISTORY_SPAN, t_len)
    idx = ends[:, None] - HISTORY_SPAN + offsets[None, :]
    return frames[idx].astype(np.float32), ends


def episode_windows(ep: Episode) -> dict[str, np.ndarray]:
    """Extract labeled windows from one Episode.

    Returns dict with:
        x: [N, 6, 128, 128] float32
        y_trigger: [N] float32 (1.0 if approaching and end TTC <= TRIGGER_TTC_S, else 0.0)
        y_side: [N] float32 (0.0 for left threat, 1.0 for right threat)
        side_mask: [N] float32 (1.0 for approaching off_centre/any approaching, 0.0 otherwise)
        end_ttc_s: [N] float32
    """
    x, ends = extract_windows(ep.frames)
    n = len(ends)
    if ep.kind == "approaching":
        end_ttc = ep.ttc_s[ends].astype(np.float32)
        y_trig = (end_ttc <= TRIGGER_TTC_S).astype(np.float32)
        side_val = 1.0 if ep.params.get("path_side") == "right" else 0.0
        y_side = np.full(n, side_val, dtype=np.float32)
        side_mask = y_trig.copy()
    else:
        end_ttc = np.full(n, np.nan, dtype=np.float32)
        y_trig = np.zeros(n, dtype=np.float32)
        y_side = np.zeros(n, dtype=np.float32)
        side_mask = np.zeros(n, dtype=np.float32)
    return {
        "x": x,
        "y_trigger": y_trig,
        "y_side": y_side,
        "side_mask": side_mask,
        "end_ttc_s": end_ttc,
    }
