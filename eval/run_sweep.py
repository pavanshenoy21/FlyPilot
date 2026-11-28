"""Phase 11-14: End-to-end evaluation sweep runner (local or Colab A100).

Usage:
    .venv/bin/python -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from eval.metrics import evaluate_controller, match_rule
from eval.plots import plot_data_efficiency, plot_robustness_heatmap
from eval.shifts import SHIFT_CONDITIONS, apply_shift
from eval.threshold import find_fly_threshold_gain, find_torch_threshold
from fly.circuit import load_circuit
from fly.shuffle import shuffled_circuit
from models.cnn import TorchWindowController
from models.train import train_budget
from sim.cache import load_or_render, warm_cache
from sim.closed_loop import StreamingFlyController
from sim.episodes import subset_of
from sim.seeds import (
    cnn_training_pool_specs,
    test_specs,
    threshold_specs,
)


def _load_specs(specs, workers: int = 4):
    warm_cache(specs, workers=workers)
    return [load_or_render(sp.kind, sp.seed, subset=sp.subset) for sp in specs]


def run_all(
    budgets: tuple[int, ...] = (10, 30, 100, 300, 1000),
    n_seeds: int = 5,
    n_shuffles: int = 20,
    include_resnet: bool = False,
    device: str = "cpu",
    workers: int = 4,
    out_dir: Path = Path("logs"),
    max_epochs: int = 30,
) -> dict:
    if include_resnet:
        try:
            import torchvision  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "--include-resnet requires torchvision (available on Colab, or install torchvision)"
            ) from exc

    prereg = yaml.safe_load(Path("configs/prereg.yaml").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[sweep] loading/rendering no-dodge threshold and test episodes...", flush=True)
    no_dodge_eps = _load_specs(threshold_specs(), workers=workers)
    test_eps = _load_specs(test_specs(), workers=workers)
    main_test = [
        ep
        for ep in test_eps
        if ep.kind != "approaching" or subset_of(ep.plan) == "off_centre"
    ]
    head_on_test = [
        ep
        for ep in test_eps
        if ep.kind == "approaching" and subset_of(ep.plan) == "head_on"
    ]

    # 1. Real fly circuit (thresholded on shared_no_dodge_threshold_set <= 5% FA)
    print("[sweep] calibrating & evaluating real fly circuit...", flush=True)
    fly_cfg = prereg["fly"]["synthetic_calibration"]["per_side_gain"]
    ratio_a = float(fly_cfg["chosen_a"])
    real_circuit = load_circuit()
    fly_gain, fly_no_dodge_fa = find_fly_threshold_gain(
        real_circuit, no_dodge_eps, ratio_a=ratio_a, max_fa_rate=0.05
    )
    real_fly = StreamingFlyController(real_circuit, fly_gain)
    fly_main = evaluate_controller(real_fly, main_test)
    fly_head_on = evaluate_controller(real_fly, head_on_test)

    # 2. Shuffled fly circuits (same <= 5% FA threshold rule)
    print(f"[sweep] evaluating {n_shuffles} shuffled fly circuits...", flush=True)
    shuf_rows = []
    for ws in range(n_shuffles):
        sc_circ = shuffled_circuit(ws, base=real_circuit)
        sc_gain, sc_fa = find_fly_threshold_gain(
            sc_circ, no_dodge_eps, ratio_a=1.0, max_fa_rate=0.05
        )
        sc = StreamingFlyController(sc_circ, sc_gain)
        res = evaluate_controller(sc, main_test)
        shuf_rows.append({"wiring_seed": ws, "no_dodge_fa": sc_fa, **res.__dict__})
    pd.DataFrame(shuf_rows).to_csv(out_dir / "sim_shuffle_results.csv", index=False)

    # 3. CNN baselines across budgets & seeds
    models_to_run = ["cnn_from_scratch"]
    if include_resnet:
        models_to_run.append("resnet18_temporal")

    print(f"[sweep] loading/rendering CNN training pool (max budget={max(budgets)})...", flush=True)
    pool_max = _load_specs(cnn_training_pool_specs(max(budgets)), workers=workers)
    de_rows = []
    best_controllers: dict[str, object] = {"real_fly": real_fly}
    rob_budget = 100 if 100 in budgets else max(budgets)

    for model_name in models_to_run:
        means_by_budget: dict[int, float] = {}
        for b in budgets:
            sub_specs = cnn_training_pool_specs(b)
            sub_set = {(s.kind, s.seed, s.subset) for s in sub_specs}
            b_eps = [
                ep
                for ep, sp in zip(pool_max, cnn_training_pool_specs(max(budgets)), strict=True)
                if (sp.kind, sp.seed, sp.subset) in sub_set
            ]
            b_ttcs = []
            for s in range(n_seeds):
                print(f"[sweep] training {model_name} budget={b} seed={s} ...", flush=True)
                model, _tres = train_budget(
                    b_eps,
                    model_name=model_name,
                    seed=s,
                    max_epochs=max_epochs,
                    device=device,
                    save_dir=out_dir / "checkpoints",
                )
                thr, fa_cal = find_torch_threshold(model, no_dodge_eps, max_fa_rate=0.05, device=device)
                ctrl = TorchWindowController(model, threshold=thr, device=device)
                ev = evaluate_controller(ctrl, main_test)
                de_rows.append(
                    {
                        "model_name": model_name,
                        "budget": b,
                        "seed": s,
                        "threshold": thr,
                        "no_dodge_fa": fa_cal,
                        **ev.__dict__,
                    }
                )
                b_ttcs.append(ev.ttc_mean_ms)
                if b == rob_budget and s == 0:
                    best_controllers[f"{model_name}_b{b}"] = ctrl
            means_by_budget[b] = float(pd.Series(b_ttcs).mean())

        verdict = match_rule(means_by_budget, fly_main.ttc_ci95_ms)
        (out_dir / f"{model_name}_match.txt").write_text(verdict + "\n")

    de_df = pd.DataFrame(de_rows)
    de_df.to_csv(out_dir / "data_efficiency.csv", index=False)
    plot_data_efficiency(
        de_df,
        fly_main.ttc_mean_ms,
        fly_main.ttc_ci95_ms,
        fly_main.false_alarm_rate,
        path=Path("notebooks/figures/data_efficiency.png") if out_dir == Path("logs") else out_dir / "data_efficiency.png",
    )

    # 4. Robustness sweep (shift each (condition, severity) once, evaluate all frozen controllers)
    rob_rows = []
    sevs = prereg["evaluation"]["robustness"]["severity_values"]
    for cond in SHIFT_CONDITIONS:
        for sev_idx, sev in enumerate(sevs[cond], start=1):
            print(f"[sweep] robustness {cond} sev={sev_idx} ({sev})...", flush=True)
            shifted = [apply_shift(ep, cond, sev, seed=0) for ep in main_test]
            for m_name, ctrl in best_controllers.items():
                ev = evaluate_controller(ctrl, shifted)
                rob_rows.append(
                    {
                        "model_name": m_name,
                        "condition": cond,
                        "severity_idx": sev_idx,
                        "severity": sev,
                        **ev.__dict__,
                    }
                )
    rob_df = pd.DataFrame(rob_rows)
    rob_df.to_csv(out_dir / "robustness.csv", index=False)
    plot_robustness_heatmap(rob_df, path=out_dir.parent / "notebooks/figures/robustness_heatmap.png" if out_dir == Path("logs") else out_dir / "robustness_heatmap.png")

    summary = {
        "fly_gain": fly_gain,
        "fly_no_dodge_fa": fly_no_dodge_fa,
        "fly_main": fly_main.__dict__,
        "fly_head_on": fly_head_on.__dict__,
        "n_test_main": len(main_test),
        "n_test_head_on": len(head_on_test),
    }
    (out_dir / "final_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", type=int, nargs="+", default=[10, 30, 100, 300, 1000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-shuffles", type=int, default=20)
    parser.add_argument("--max-epochs", type=int, default=30)
    parser.add_argument("--include-resnet", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    res = run_all(
        budgets=tuple(args.budgets),
        n_seeds=args.seeds,
        n_shuffles=args.n_shuffles,
        include_resnet=args.include_resnet,
        device=args.device,
        workers=args.workers,
        max_epochs=args.max_epochs,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
