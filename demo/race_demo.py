"""Phase 13: Side-by-side race demo (real fly circuit vs from-scratch CNN).

Runs a fixed-seed scripted race sequence of threats and distractors in ClosedLoopEnv,
tracks Giant Fiber / CNN trigger state, eliminates hit drones ('hit_drone_is_out: true'),
and renders a side-by-side summary still + animated MP4/GIF clip with neuron activity.
"""

from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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
        for idx, plan in enumerate(plans, start=1):
            print(
                f"[race] episode {idx}/{len(plans)} ({plan.kind}, seed={plan.seed}, "
                f"{len(plan.times_s)} frames)...",
                flush=True,
            )
            if not a_out:
                r_a = env.run_episode(plan, ctrl_a)
                a_res.append(r_a)
                print(
                    f"  {name_a}: triggered={r_a.triggered}, dodge={r_a.dodge_side}, "
                    f"crashed={r_a.crashed}, ok={r_a.dodge_success}",
                    flush=True,
                )
                if hit_drone_is_out and r_a.crashed:
                    a_out = True
            if not b_out:
                r_b = env.run_episode(plan, ctrl_b)
                b_res.append(r_b)
                print(
                    f"  {name_b}: triggered={r_b.triggered}, dodge={r_b.dodge_side}, "
                    f"crashed={r_b.crashed}, ok={r_b.dodge_success}",
                    flush=True,
                )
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
    print(f"[race] rendering demo clip ({spec.kind}, seed={spec.seed})...", flush=True)
    plan = plan_episode(spec.kind, spec.seed, subset=spec.subset)
    r = Renderer()
    try:
        ep = r.render(plan)
    finally:
        r.close()

    ctrl_a.reset()
    ctrl_b.reset()
    a_trig_hist, b_trig_hist = [], []

    for frame in ep.frames:
        ta, sa = ctrl_a.step(frame)
        tb, sb = ctrl_b.step(frame)
        a_trig_hist.append((ta, sa))
        b_trig_hist.append((tb, sb))
    # every LIF step, not one sample per frame: the spike and reset fall between frames
    gf_v = np.array(ctrl_a.gf_v)
    v_t_ms = np.arange(len(gf_v)) * ctrl_a.p.dt_ms
    spikes = {s: np.array(k) * ctrl_a.p.dt_ms for s, k in ctrl_a.gf_spike_steps.items()}
    thresh = ctrl_a.p.v_thresh_mV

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

    (line_l,) = ax_gf.plot([], [], color="#1f77b4", label="Left GF Vm (mV)")
    (line_r,) = ax_gf.plot([], [], color="#d62728", label="Right GF Vm (mV)")
    marks = {
        s: ax_gf.plot([], [], "|", color=c, ms=14, mew=2, label=f"{s.title()} GF spike")[0]
        for s, c in (("left", "#1f77b4"), ("right", "#d62728"))
    }
    ax_gf.axhline(thresh, color="k", ls="--", lw=1, label="Threshold")
    ax_gf.set_xlim(0, max(1.0, float(v_t_ms[-1])))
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
        n = (i + 1) * ctrl_a.steps_per_frame
        line_l.set_data(v_t_ms[:n], gf_v[:n, 0])
        line_r.set_data(v_t_ms[:n], gf_v[:n, 1])
        for s, mark in marks.items():
            seen = spikes[s][spikes[s] < n * ctrl_a.p.dt_ms]
            y = thresh + (2.0 if s == "left" else 3.0)
            mark.set_data(seen, np.full(len(seen), y))
        return im, status_txt, line_l, line_r, *marks.values()

    ani = animation.FuncAnimation(fig, update, frames=len(ep.frames), interval=33, blit=False)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    saved_mp4: Path | None = None
    saved_gif: Path | None = None
    if shutil.which("ffmpeg") is not None:
        print(f"[race] encoding {out_mp4}...", flush=True)
        ani.save(out_mp4, writer="ffmpeg", fps=30)
        saved_mp4 = out_mp4
    print(f"[race] encoding {out_gif}...", flush=True)
    ani.save(out_gif, writer="pillow", fps=15)
    saved_gif = out_gif
    plt.close(fig)
    return saved_mp4, saved_gif


def load_fly_controller(summary_path: Path) -> StreamingFlyController | None:
    """The fly with its evaluation gain (decisions_log 36), from eval.run_sweep or demo.prepare_race."""
    if not summary_path.exists():
        return None
    gain = json.loads(summary_path.read_text())["fly_gain"]
    return StreamingFlyController(load_circuit(), gain)


def load_cnn_controller(checkpoint: Path) -> Controller | None:
    """A trained CNN with the threshold eval.run_sweep set for it; None if either is missing."""
    import torch

    from models.cnn import SmallCNN, TorchWindowController

    meta = checkpoint.with_suffix(".json")
    if not (checkpoint.exists() and meta.exists()):
        return None
    threshold = json.loads(meta.read_text()).get("threshold")
    if threshold is None:
        return None
    model = SmallCNN()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return TorchWindowController(model, threshold=threshold)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run with the synthetic-set fly gain and an untrained CNN; writes *_smoke files",
    )
    args = parser.parse_args()
    figures = Path("notebooks/figures")
    if args.smoke:
        from models.cnn import SmallCNN, TorchWindowController

        fly = make_real_fly_controller()
        cnn = TorchWindowController(SmallCNN(), threshold=0.5)
        label_b, suffix = "CNN (UNTRAINED, smoke test)", "_smoke"
    else:
        # The sweep's models if it has run; otherwise the ones demo.prepare_race made by the same
        # procedures without the test set.
        sources = (
            (Path("logs/final_summary.json"), Path("logs/checkpoints")),
            (Path("logs/demo/race_inputs.json"), Path("logs/demo/checkpoints")),
        )
        fly = cnn = None
        for summary, ckpt_dir in sources:
            fly = load_fly_controller(summary)
            cnn = load_cnn_controller(ckpt_dir / "cnn_from_scratch_b100_s0.pt")
            if fly is not None and cnn is not None:
                print(f"racers from {summary} and {ckpt_dir}")
                break
        if fly is None or cnn is None:
            raise SystemExit(
                "No trained racers found. Run `python -m demo.prepare_race` (or eval.run_sweep "
                "with budget 100) first, or pass --smoke to test the demo code only."
            )
        label_b, suffix = "CNN (100 episodes)", ""
    out = run_race(fly, cnn, name_b=label_b)
    still = save_race_still(out, path=figures / f"race_demo_still{suffix}.png")
    mp4, gif = record_race_video(
        fly,
        cnn,
        name_b=label_b,
        out_mp4=figures / f"race_demo{suffix}.mp4",
        out_gif=figures / f"race_demo{suffix}.gif",
    )
    print(
        f"Race done: {out.racer_a_name}={out.a_score}, {out.racer_b_name}={out.b_score}; "
        f"still={still}, mp4={mp4}, gif={gif}"
    )


if __name__ == "__main__":
    main()
