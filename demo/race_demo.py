"""Phase 13: Side-by-side race demo (real fly circuit vs from-scratch CNN).

Runs a fixed-seed scripted race sequence of threats and distractors in ClosedLoopEnv,
tracks Giant Fiber / CNN trigger state, eliminates hit drones ('hit_drone_is_out: true'),
and renders a side-by-side summary still + animated MP4/GIF clip with neuron activity.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from fly.circuit import load_circuit
from sim.closed_loop import (
    ClosedLoopEnv,
    ClosedLoopResult,
    Controller,
    StreamingFlyController,
    make_real_fly_controller,
)
from sim.episodes import EpisodePlan, Renderer, plan_episode
from sim.seeds import EpisodeSpec

RACE_SEQUENCE: tuple[EpisodeSpec, ...] = (
    EpisodeSpec("passing", 70001, None),
    EpisodeSpec("approaching", 70002, "off_centre"),
    EpisodeSpec("receding", 70003, None),
    EpisodeSpec("approaching", 70004, "off_centre"),
    EpisodeSpec("approaching", 70005, "off_centre"),
)


@dataclass(frozen=True)
class RaceOutcome:
    racer_a_name: str
    racer_b_name: str
    a_results: list[ClosedLoopResult]
    b_results: list[ClosedLoopResult]
    a_survived_all: bool
    b_survived_all: bool
    a_score: int
    b_score: int


def run_race(
    ctrl_a: Controller,
    ctrl_b: Controller,
    name_a: str = "Real Fly Circuit",
    name_b: str = "CNN (100 episodes)",
    sequence: tuple[EpisodeSpec, ...] = RACE_SEQUENCE,
    hit_drone_is_out: bool = True,
) -> RaceOutcome:
    """Run both controllers over the identical scripted sequence."""
    plans: list[EpisodePlan] = [
        plan_episode(sp.kind, sp.seed, subset=sp.subset) for sp in sequence
    ]
    env = ClosedLoopEnv()
    a_res: list[ClosedLoopResult] = []
    b_res: list[ClosedLoopResult] = []
    try:
        a_out = False
        b_out = False
        for plan in plans:
            if not a_out:
                r_a = env.run_episode(plan, ctrl_a)
                a_res.append(r_a)
                if hit_drone_is_out and r_a.crashed:
                    a_out = True
            if not b_out:
                r_b = env.run_episode(plan, ctrl_b)
                b_res.append(r_b)
                if hit_drone_is_out and r_b.crashed:
                    b_out = True
    finally:
        env.close()

    a_score = sum(1 for r in a_res if r.dodge_success)
    b_score = sum(1 for r in b_res if r.dodge_success)
    return RaceOutcome(
        racer_a_name=name_a,
        racer_b_name=name_b,
        a_results=a_res,
        b_results=b_res,
        a_survived_all=not any(r.crashed for r in a_res),
        b_survived_all=not any(r.crashed for r in b_res),
        a_score=a_score,
        b_score=b_score,
    )


def save_race_still(
    outcome: RaceOutcome,
    path: Path = Path("notebooks/figures/race_demo_still.png"),
) -> Path:
    """Save a side-by-side summary figure of the scripted race."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    labels = [outcome.racer_a_name, outcome.racer_b_name]
    scores = [outcome.a_score, outcome.b_score]
    colors = ["#1f77b4", "#d62728"]
    bars = ax.bar(labels, scores, color=colors, width=0.45)
    total = max(len(outcome.a_results), len(outcome.b_results), len(RACE_SEQUENCE))
    for bar, sc, surv in zip(
        bars,
        scores,
        [outcome.a_survived_all, outcome.b_survived_all],
        strict=True,
    ):
        tag = "SURVIVED" if surv else "CRASHED OUT"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            sc + 0.1,
            f"{sc}/{total} ({tag})",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, total + 1)
    ax.set_ylabel("Obstacles / distractors handled correctly")
    ax.set_title("Phase 13 Scripted Race Demo (hit drone is out)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def record_race_video(
    ctrl_a: StreamingFlyController,
    ctrl_b: Controller,
    spec: EpisodeSpec = RACE_SEQUENCE[1],
    name_a: str = "Real Fly Circuit",
    name_b: str = "CNN Baseline",
    out_mp4: Path = Path("notebooks/figures/race_demo.mp4"),
    out_gif: Path = Path("notebooks/figures/race_demo.gif"),
) -> tuple[Path | None, Path | None]:
    """Render an animated side-by-side clip with Giant Fiber spike trace overlay."""
    plan = plan_episode(spec.kind, spec.seed, subset=spec.subset)
    r = Renderer()
    try:
        ep = r.render(plan)
    finally:
        r.close()

    ctrl_a.reset()
    ctrl_b.reset()
    a_trig_hist, b_trig_hist = [], []
    gf_l_idx = ctrl_a.circuit.gf_idx["left"]
    gf_r_idx = ctrl_a.circuit.gf_idx["right"]
    prev_v_l, prev_v_r = [], []

    for frame in ep.frames:
        ta, sa = ctrl_a.step(frame)
        tb, sb = ctrl_b.step(frame)
        a_trig_hist.append((ta, sa))
        b_trig_hist.append((tb, sb))
        prev_v_l.append(float(ctrl_a.net.v[gf_l_idx]))
        prev_v_r.append(float(ctrl_a.net.v[gf_r_idx]))

    fig, (ax_cam, ax_gf) = plt.subplots(1, 2, figsize=(10, 4.2))
    im = ax_cam.imshow(ep.frames[0], cmap="gray", vmin=0, vmax=1)
    ax_cam.set_xticks([])
    ax_cam.set_yticks([])
    status_txt = ax_cam.text(
        4,
        12,
        "",
        color="yellow",
        fontsize=9,
        fontweight="bold",
        bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
    )

    t_ms = ep.times_s * 1000.0
    (line_l,) = ax_gf.plot([], [], color="#1f77b4", label="Left GF Vm (mV)")
    (line_r,) = ax_gf.plot([], [], color="#d62728", label="Right GF Vm (mV)")
    ax_gf.axhline(ctrl_a.circuit.params.v_thresh_mV, color="k", ls="--", lw=1, label="Threshold")
    ax_gf.set_xlim(0, max(1.0, float(t_ms[-1])))
    ax_gf.set_ylim(-60, -40)
    ax_gf.set_xlabel("Time (ms)")
    ax_gf.set_ylabel("Giant Fiber membrane potential (mV)")
    ax_gf.set_title("Neuron Activity Before Dodge")
    ax_gf.legend(loc="lower left", fontsize=8)
    fig.tight_layout()

    def update(i: int):
        im.set_data(ep.frames[i])
        ta, sa = a_trig_hist[i]
        tb, sb = b_trig_hist[i]
        a_str = f"{name_a}: DODGE {'R' if sa == 'left' else 'L'}" if ta else f"{name_a}: watch"
        b_str = f"{name_b}: DODGE {'R' if sb == 'left' else 'L'}" if tb else f"{name_b}: watch"
        status_txt.set_text(f"{a_str}\n{b_str}")
        line_l.set_data(t_ms[: i + 1], prev_v_l[: i + 1])
        line_r.set_data(t_ms[: i + 1], prev_v_r[: i + 1])
        return im, status_txt, line_l, line_r

    ani = animation.FuncAnimation(fig, update, frames=len(ep.frames), interval=33, blit=False)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    saved_mp4: Path | None = None
    saved_gif: Path | None = None
    if shutil.which("ffmpeg") is not None:
        ani.save(out_mp4, writer="ffmpeg", fps=30)
        saved_mp4 = out_mp4
    ani.save(out_gif, writer="pillow", fps=15)
    saved_gif = out_gif
    plt.close(fig)
    return saved_mp4, saved_gif


if __name__ == "__main__":
    import torch

    from models.cnn import SmallCNN, TorchWindowController

    fly = make_real_fly_controller()
    ckpt = Path("logs/checkpoints/cnn_from_scratch_b100_s0.pt")
    cnn_model = SmallCNN()
    if ckpt.exists():
        cnn_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        label_b = "CNN (100 episodes)"
    else:
        label_b = "CNN (untrained fallback)"
    cnn = TorchWindowController(cnn_model, threshold=0.5)
    out = run_race(fly, cnn, name_b=label_b)
    still = save_race_still(out)
    mp4, gif = record_race_video(
        StreamingFlyController(load_circuit(), fly.input_gain), cnn, name_b=label_b
    )
    print(
        f"Race done: {out.racer_a_name}={out.a_score}, {out.racer_b_name}={out.b_score}; "
        f"still={still}, mp4={mp4}, gif={gif}"
    )
