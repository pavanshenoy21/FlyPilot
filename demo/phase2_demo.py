"""Phase 7.4: the Phase II demo clip. One looming object, the real circuit beside one shuffled circuit.

What it shows: the camera view, every LPLC2 / LC4 spike as it happens, the two giant fibers, and
the moment one giant fiber fires (the trigger) with the dodge direction it implies. There is no
drone yet; the clip says "dodge would go ...", nothing more.

Selection rule: the first of each, in seed order. (Honest note: the logged outcomes for this pair
were already printed when the rule was written, so it is a simple rule, not a blind one.)
  stimulus = the first off-centre held-out loom (looming seed 2000; |x| >= 0.02 m)
  shuffle  = the first wiring seed (0), at its own tuned gains from logs/shuffle_per_seed.csv
  real     = the frozen per-side gains from configs/prereg.yaml
Shuffle 0 is the best-scoring shuffle overall (35/46 sides correct), but it gets this loom wrong.
The clip states the totals on screen so the single example is not over-read.

Both runs are checked against the saved logs before anything is drawn.

Run from the project root:   .venv/bin/python -m demo.phase2_demo
Writes notebooks/figures/phase2_demo.gif, phase2_demo.mp4 and phase2_demo_final.png
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from fly import circuit as fc
from fly import heldout as ho
from fly import shuffle as sh
from sim import stimuli as st

OUT = Path("notebooks/figures")
STIM_SEED, WIRING_SEED = 2000, 0
SLOWDOWN = 3  # the clip plays 3x slower than real time
WINDOW_MS = 800  # raster time axis: the last 800 ms before impact
INK, MUTED, GREY = "#0b0b0b", "#52514e", "#a3a29c"
LPLC2_C, LC4_C, GF_C = "#2a78d6", "#eb6834", "#0b0b0b"


def runs() -> dict:
    """Run both circuits on the demo stimulus and check them against the saved logs."""
    psg = yaml.safe_load(Path("configs/prereg.yaml").read_text())["fly"]["synthetic_calibration"][
        "per_side_gain"
    ]
    per_seed = pd.read_csv("logs/shuffle_per_seed.csv").set_index("wiring_seed")
    real_c = fc.load_circuit()
    shuf_c = sh.shuffled_circuit(WIRING_SEED, real_c)
    stim = st.make_stimulus("looming", STIM_SEED)
    gains = {
        "real": {"left": psg["left_gain"], "right": psg["right_gain"]},
        "shuffled": {
            "left": float(per_seed.loc[WIRING_SEED, "left_gain"]),
            "right": float(per_seed.loc[WIRING_SEED, "right_gain"]),
        },
    }
    out = {"stim": stim}
    for name, c in (("real", real_c), ("shuffled", shuf_c)):
        out[name] = {"circuit": c, "response": fc.run(c, stim.frames, gains[name])}

    # the clip must reproduce the logged results exactly
    real_log = pd.read_csv("logs/side_gain_heldout_runs.csv")
    real_log = real_log[(real_log.kind == "looming") & (real_log.seed == STIM_SEED)].iloc[0]
    sh_log = pd.read_csv("logs/shuffle_heldout_runs.csv")
    sh_log = sh_log[
        (sh_log.wiring_seed == WIRING_SEED)
        & (sh_log.gain == "tuned")
        & (sh_log.kind == "looming")
        & (sh_log.seed == STIM_SEED)
    ].iloc[0]
    for name, row in (("real", real_log), ("shuffled", sh_log)):
        r = out[name]["response"]
        ttc = stim.ttc_s[0] - r.trigger_ms / 1000
        assert r.threat_side == row.side, f"{name}: side {r.threat_side} != logged {row.side}"
        assert abs(ttc - row.ttc_at_trigger_s) < 1e-6, (
            f"{name}: TTC {ttc} != {row.ttc_at_trigger_s}"
        )
    return out


def totals() -> dict:
    """Side-accuracy totals for the on-screen footer, read from the saved logs."""
    cfg = yaml.safe_load(Path("configs/prereg.yaml").read_text())["fly"]["synthetic_calibration"]
    min_x = cfg["held_out_scoring"]["side_scored_only_if_abs_x_m_at_least"]
    real = json.loads(Path("logs/side_gain_result.json").read_text())["recheck_heldout"]
    runs_ = pd.read_csv("logs/shuffle_heldout_runs.csv")
    runs_ = runs_[(runs_.gain == "tuned") & (runs_.kind != "symmetric")]
    k = {w: ho.score(d, min_x)["side_accuracy"]["k"] for w, d in runs_.groupby("wiring_seed")}
    mean = json.loads(Path("logs/shuffle_result.json").read_text())["tuned"]["side_accuracy"]
    best = " (the best of the 20)" if k[WIRING_SEED] == max(k.values()) else ""
    return {
        "n": real["side_accuracy"]["n"],
        "real_k": real["side_accuracy"]["k"],
        "shuf_k": k[WIRING_SEED],
        "best": best,
        "mean": mean["shuffled_mean"],
    }


def _raster_data(c: fc.Circuit, r: fc.Response) -> dict:
    """Spike times and rows: left-eye sources at the bottom, right-eye above, giant fibers on top."""
    order = sorted(c.source_idx, key=lambda i: (c.side[i] != "left", c.cell_type[i]))
    row = {n: k for k, n in enumerate(order)}
    n_src = len(order)
    row[c.gf_idx["left"]] = n_src + 12
    row[c.gf_idx["right"]] = n_src + 24
    neurons = np.asarray(r.record.neurons)
    keep = np.isin(neurons, list(row))
    neurons, times = neurons[keep], np.asarray(r.record.times_ms)[keep]
    kind = np.array(
        ["GF" if n in (c.gf_idx["left"], c.gf_idx["right"]) else c.cell_type[n] for n in neurons]
    )
    n_left = sum(c.side[i] == "left" for i in order)
    return {
        "t": times,
        "row": np.array([row[n] for n in neurons]),
        "kind": kind,
        "n_src": n_src,
        "n_left": n_left,
    }


def render(out_dir: Path = OUT, max_frames: int | None = None, video: bool = True) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

    data = runs()
    t = totals()
    stim = data["stim"]
    impact_ms = stim.ttc_s[0] * 1000
    frame_ms = fc.FRAME_MS
    n_frames = len(stim.frames) if max_frames is None else min(max_frames, len(stim.frames))
    hold = 0 if max_frames is not None else 24  # hold the last frame for a moment
    expected = "left" if stim.params["x_m"] < 0 else "right"
    opposite = {"left": "right", "right": "left"}

    fig = plt.figure(figsize=(13, 6.6), facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1.3, 1.3], height_ratios=[1, 0.13])
    cam = fig.add_subplot(gs[0, 0])
    axes = {"real": fig.add_subplot(gs[0, 1]), "shuffled": fig.add_subplot(gs[0, 2])}
    foot = fig.add_subplot(gs[1, :])
    foot.axis("off")
    foot.text(
        0.0,
        0.5,
        "Example = the first off-centre held-out loom and the first shuffle (seed order).\n"
        f"All {t['n']} off-centre held-out looms: real wiring correct side {t['real_k']}/{t['n']}; "
        f"this shuffle {t['shuf_k']}/{t['n']}{t['best']}; 20 shuffles on average {t['mean']:.0%} (chance).\n"
        f"Synthetic stimulus; no drone yet. Shown {SLOWDOWN}x slower than real time.",
        color=MUTED,
        fontsize=9.5,
        va="center",
    )
    img = cam.imshow(stim.frames[0], cmap="gray", vmin=0, vmax=1)
    cam.axvline(stim.frames.shape[2] / 2 - 0.5, color=GREY, lw=0.8, ls=":")
    cam.set_xticks([])
    cam.set_yticks([])
    cam.set_title(f"Camera view (object is on the {expected})", color=INK, fontsize=11)
    clock = cam.text(0.5, -0.08, "", transform=cam.transAxes, ha="center", color=INK, fontsize=12)

    artists = {}
    for name, ax in axes.items():
        c, r = data[name]["circuit"], data[name]["response"]
        d = _raster_data(c, r)
        d["trigger"], d["side"] = r.trigger_ms, r.threat_side
        artists[name] = d
        ax.set_xlim(-WINDOW_MS, 0)  # all spikes fall in the last ~300 ms
        ax.set_ylim(-3, d["n_src"] + 32)
        ax.axhline(d["n_left"] - 0.5, color=GREY, lw=0.6)
        ax.set_yticks(
            [
                d["n_left"] / 2,
                d["n_left"] + (d["n_src"] - d["n_left"]) / 2,
                d["n_src"] + 12,
                d["n_src"] + 24,
            ]
        )
        ax.set_yticklabels(
            ["left eye\nLPLC2 + LC4", "right eye\nLPLC2 + LC4", "left GF", "right GF"],
            fontsize=8.5,
            color=INK,
        )
        ax.set_xlabel("time to impact (ms)", color=INK)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
        title = "Real FlyWire wiring" if name == "real" else f"Shuffled wiring (seed {WIRING_SEED})"
        ax.set_title(title, color=INK, fontsize=11, fontweight="bold")
        d["scat"] = {
            k: ax.scatter([], [], s=s_, marker=m, color=col, lw=lw, label=lab)
            for k, s_, m, col, lw, lab in (
                ("LPLC2", 2, "o", LPLC2_C, 0, "LPLC2"),
                ("LC4", 2, "o", LC4_C, 0, "LC4"),
                ("GF", 60, "|", GF_C, 1.5, "giant fiber"),
            )
        }
        d["line"] = ax.axvline(np.nan, color=INK, ls="--", lw=1)
        d["msg"] = ax.text(
            0.02,
            0.97,
            "",
            transform=ax.transAxes,
            va="top",
            fontsize=9.5,
            color=INK,
            bbox={"facecolor": "white", "edgecolor": GREY, "boxstyle": "round"},
        )
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], ls="", marker="o", ms=5, color=LPLC2_C, label="LPLC2"),
        Line2D([], [], ls="", marker="o", ms=5, color=LC4_C, label="LC4"),
        Line2D([], [], ls="", marker="|", ms=10, mew=1.5, color=GF_C, label="giant fiber"),
    ]
    axes["real"].legend(handles=handles, loc="lower left", fontsize=8.5, frameon=False)

    def update(k):
        f = min(k, n_frames - 1)
        now = (f + 1) * frame_ms
        img.set_data(stim.frames[f])
        clock.set_text(f"{impact_ms - now:.0f} ms to impact")
        for d in artists.values():
            for kind, sc in d["scat"].items():
                m = (d["t"] <= now) & (d["kind"] == kind)
                sc.set_offsets(
                    np.c_[d["t"][m] - impact_ms, d["row"][m]] if m.any() else np.empty((0, 2))
                )
            if d["trigger"] is not None and d["trigger"] <= now:
                d["line"].set_xdata([d["trigger"] - impact_ms] * 2)
                ok = d["side"] == expected
                d["msg"].set_text(
                    f"{d['side']} giant fiber fires first\n"
                    f"{impact_ms - d['trigger']:.0f} ms before impact\n"
                    f"dodge would go {opposite[d['side']]} "
                    + ("(away from object)" if ok else "(INTO the object)")
                )
        return []

    fig.tight_layout()
    paths = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    anim = FuncAnimation(fig, update, frames=n_frames + hold, blit=False)
    fps = round(1000 / frame_ms / SLOWDOWN)
    paths["gif"] = out_dir / "phase2_demo.gif"
    anim.save(paths["gif"], writer=PillowWriter(fps=fps), dpi=72)
    if video:
        paths["mp4"] = out_dir / "phase2_demo.mp4"
        anim.save(paths["mp4"], writer=FFMpegWriter(fps=fps, bitrate=1800), dpi=110)
    update(n_frames + hold - 1)
    paths["png"] = out_dir / "phase2_demo_final.png"
    fig.savefig(paths["png"], dpi=130, facecolor="white")
    plt.close(fig)
    for p in paths.values():
        print("wrote", p, f"({p.stat().st_size / 1e6:.1f} MB)")
    return paths


if __name__ == "__main__":
    render()
