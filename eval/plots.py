"""Phase 11.5 & 12.3: Publication figures for data efficiency and robustness."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_data_efficiency(
    df: pd.DataFrame,
    fly_ttc_ms: float,
    fly_ci95_ms: tuple[float, float],
    fly_fa: float,
    path: Path = Path("notebooks/figures/data_efficiency.png"),
) -> Path:
    """Plot TTC@trigger and FA rate vs training episodes, with fly as a flat line + marker at 30."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    for model_name, grp in df.groupby("model_name"):
        agg = grp.groupby("budget").agg(
            ttc_mean=("ttc_mean_ms", "mean"),
            ttc_std=("ttc_mean_ms", "std"),
            fa_mean=("false_alarm_rate", "mean"),
        ).reset_index()
        valid_ttc = agg[np.isfinite(agg["ttc_mean"])]
        if not valid_ttc.empty:
            ax1.errorbar(
                valid_ttc["budget"],
                valid_ttc["ttc_mean"],
                yerr=valid_ttc["ttc_std"].fillna(0.0),
                marker="o",
                capsize=4,
                label=model_name,
            )
        valid_fa = agg[np.isfinite(agg["fa_mean"])]
        if not valid_fa.empty:
            ax2.plot(valid_fa["budget"], valid_fa["fa_mean"] * 100.0, marker="o", label=model_name)

    if np.isfinite(fly_ttc_ms):
        ax1.axhline(fly_ttc_ms, color="#1f77b4", ls="--", lw=2, label="Real fly circuit")
        if np.isfinite(fly_ci95_ms[0]) and np.isfinite(fly_ci95_ms[1]):
            ax1.axhspan(fly_ci95_ms[0], fly_ci95_ms[1], color="#1f77b4", alpha=0.15)
        ax1.scatter([30], [fly_ttc_ms], color="#1f77b4", s=80, zorder=5)
    ax1.set_xscale("log")
    ax1.set_xlim(5, 2000)
    ax1.set_xlabel("Training episodes")
    ax1.set_ylabel("TTC at trigger (ms, higher = earlier)")
    ax1.set_title("Data efficiency: early warning")
    if ax1.has_data():
        ax1.legend()

    if np.isfinite(fly_fa):
        ax2.axhline(fly_fa * 100.0, color="#1f77b4", ls="--", lw=2, label="Real fly circuit")
    ax2.axhline(5.0, color="grey", ls=":", lw=1.5, label="5% FA cap")
    ax2.set_xscale("log")
    ax2.set_xlim(5, 2000)
    ax2.set_xlabel("Training episodes")
    ax2.set_ylabel("False-alarm rate (%)")
    ax2.set_title("False-alarm rate on test set")
    ax2.legend()

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_robustness_heatmap(
    df: pd.DataFrame,
    metric: str = "ttc_mean_ms",
    path: Path = Path("notebooks/figures/robustness_heatmap.png"),
) -> Path:
    """Heatmap of model performance across (condition x severity). One colour scale for all models;
    severity index 0, if present, is the unshifted test set."""
    finite = df[metric].to_numpy(dtype=float)
    finite = finite[np.isfinite(finite)]
    vmin, vmax = (finite.min(), finite.max()) if len(finite) else (0.0, 1.0)
    models = list(df["model_name"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 4.5), squeeze=False)
    for ax, m in zip(axes[0], models, strict=True):
        sub = df[df["model_name"] == m]
        piv = sub.pivot(index="condition", columns="severity_idx", values=metric)
        arr = piv.to_numpy(dtype=float)
        im = ax.imshow(arr, aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_yticks(np.arange(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_xticks(np.arange(len(piv.columns)))
        ax.set_xticklabels(["clean" if c == 0 else f"sev {c}" for c in piv.columns])
        ax.set_title(f"{m}: {metric}")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.to_numpy()[i, j]
                fmt = ".0%" if metric.endswith("rate") else ".0f"
                txt = format(val, fmt) if np.isfinite(val) else "nan"
                ax.text(j, i, txt, ha="center", va="center", color="w", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
