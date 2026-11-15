"""Phase 7.3: histogram of the 20 shuffled circuits with the real circuit marked (for the slides).

Reads only saved results (no circuit is run):
  logs/shuffle_per_seed.csv   per-shuffle scores (main analysis = the tuned_* columns)
  logs/shuffle_result.json    real-circuit values and the ranking
Writes notebooks/figures/shuffle_histogram.png

Run from the project root:   .venv/bin/python -m fly.shuffle_figure
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LOGS = Path("logs")
FIG = Path("notebooks/figures/shuffle_histogram.png")
GREY, ACCENT, INK, MUTED = "#a3a29c", "#2a78d6", "#0b0b0b", "#52514e"


def _beats_text(c: dict, n: int) -> str:
    wins = c["real_beats_share"] * n
    return f"beats {wins:g} of {n} shuffles (p = {c['p_one_sided']:.3f})"


def make_figure(logs: Path = LOGS, path: Path = FIG) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    per_seed = pd.read_csv(logs / "shuffle_per_seed.csv")
    result = json.loads((logs / "shuffle_result.json").read_text())
    n = result["n_shuffles"]
    side_c = result["tuned"]["side_accuracy"]
    ttc_c = result["tuned"]["median_ttc_at_trigger_ms"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax in (a, b):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED)

    # dodge side: values are k/46, so 5%-wide bins never split identical values
    side = per_seed.tuned_side_accuracy.to_numpy() * 100
    a.hist(side, bins=np.arange(0, 105, 5), color=GREY, edgecolor="white", linewidth=2)
    a.axvline(50, color=MUTED, ls=":", lw=1.5)
    a.text(51, n * 0.42, "chance", color=MUTED, fontsize=9)
    real_side = side_c["real"] * 100
    a.axvline(real_side, color=ACCENT, lw=2.5)
    a.text(
        real_side - 1.5,
        n * 0.42,
        f"real wiring\n{real_side:.0f}%",
        color=INK,
        ha="right",
        fontsize=10,
        fontweight="bold",
    )
    a.set_xlim(0, 102)
    a.set_ylim(0, n * 0.5)
    a.set_xlabel("correct dodge side, off-centre looms (%)", color=INK)
    a.set_ylabel("shuffled circuits", color=INK)
    a.set_title(f"Dodge direction: real wiring {_beats_text(side_c, n)}", color=INK, fontsize=11)

    # warning time: 2 ms bins; the real value sits on a bin edge so the near-tie stays visible
    ttc = per_seed.tuned_median_ttc_at_trigger_ms.to_numpy()
    real_ttc = ttc_c["real"]
    edges = real_ttc + 2.0 * np.arange(-14, 3)
    b.hist(ttc, bins=edges, color=GREY, edgecolor="white", linewidth=2)
    b.axvline(real_ttc, color=ACCENT, lw=2.5)
    b.text(
        real_ttc - 0.6,
        n * 0.42,
        f"real wiring\n{real_ttc:.0f} ms",
        color=INK,
        ha="right",
        fontsize=10,
        fontweight="bold",
    )
    b.set_xlim(edges[0], edges[-1])
    b.set_ylim(0, n * 0.5)
    b.set_xlabel("median warning before impact (ms)", color=INK)
    b.set_title(f"Warning time: real wiring {_beats_text(ttc_c, n)}", color=INK, fontsize=11)
    for ax in (a, b):
        ax.yaxis.get_major_locator().set_params(integer=True)

    fig.suptitle(
        "Real FlyWire wiring vs 20 degree-preserving shuffles, each tuned by the same procedure "
        "(synthetic held-out looms)",
        color=INK,
        fontsize=12,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print("wrote", path)
    return path


if __name__ == "__main__":
    make_figure()
