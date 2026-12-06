"""Phase 11-14: End-to-end evaluation sweep runner (local or Colab A100).

Usage:
    .venv/bin/python -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --device cuda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from eval.metrics import evaluate_controller, match_rule
from eval.plots import plot_data_efficiency, plot_robustness_heatmap
from eval.shifts import SHIFT_CONDITIONS, apply_shift
from eval.threshold import (
    false_alarm_rate,
    find_fly_threshold_gain,
    find_torch_threshold,
    sim_recalibrated_gain,
)
from fly.circuit import load_circuit
from fly.shuffle import shuffled_circuit
from fly.shuffle_eval import compare
from models.cnn import TorchWindowController
from models.train import train_budget
from sim.cache import load_or_render, warm_cache
from sim.closed_loop import StreamingFlyController
from sim.episodes import subset_of
from sim.seeds import (
    cnn_training_pool_specs,
    fly_calibration_specs,
    smoke_test_specs,
    test_specs,
    threshold_specs,
)

SHUFFLE_TUNING = Path("logs/shuffle_per_seed.csv")
SHUFFLE_METRICS = {  # name -> higher is better
    "ttc_mean_ms": True,
    "side_accuracy": True,
    "hit_rate": True,
    "false_alarm_rate": False,
}


def _load_specs(specs, workers: int = 4):
    warm_cache(specs, workers=workers)
    return [load_or_render(sp.kind, sp.seed, subset=sp.subset) for sp in specs]


def shuffle_ratios(n_shuffles: int, path: Path = SHUFFLE_TUNING) -> dict[int, float]:
    """Each shuffle's own left/right factor from its Phase 7 tuning (decisions_log 29)."""
    table = pd.read_csv(path).set_index("wiring_seed")["a"]
    missing = [s for s in range(n_shuffles) if s not in table.index]
    if missing:
        raise ValueError(f"no tuned left/right factor for wiring seeds {missing} in {path}")
    return {s: float(table[s]) for s in range(n_shuffles)}


def _prefixed(prefix: str, summary) -> dict:
    return {f"{prefix}{k}": v for k, v in summary.__dict__.items()}


def run_all(
    budgets: tuple[int, ...] = (10, 30, 100, 300, 1000),
    n_seeds: int = 5,
    n_shuffles: int = 20,
    include_resnet: bool = False,
    device: str = "cpu",
    workers: int = 4,
    out_dir: Path = Path("logs"),
    max_epochs: int = 30,
    smoke: bool = False,
) -> dict:
    """smoke=True checks the pipeline on the smoke-test episodes instead of the test set."""
    if include_resnet:
        try:
            import torchvision  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "--include-resnet requires torchvision (available on Colab, or install torchvision)"
            ) from exc
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but this PyTorch install has no CUDA")

    prereg = yaml.safe_load(Path("configs/prereg.yaml").read_text())
    ratios = shuffle_ratios(n_shuffles)
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = Path("notebooks/figures") if out_dir == Path("logs") else out_dir

    print("[sweep] loading/rendering no-dodge threshold and test episodes...", flush=True)
    no_dodge_eps = _load_specs(threshold_specs(), workers=workers)
    test_eps = _load_specs(smoke_test_specs() if smoke else test_specs(), workers=workers)
    main_test = [
        ep for ep in test_eps if ep.kind != "approaching" or subset_of(ep.plan) == "off_centre"
    ]
    head_on_test = [
        ep for ep in test_eps if ep.kind == "approaching" and subset_of(ep.plan) == "head_on"
    ]

    # 1. Real fly circuit. Gain: pre-registered simulator recalibration on the 30 fly_calibration
    #    episodes (decision 26). Lowered to the 5% false-alarm cap on the no-dodge set only if the
    #    recalibrated gain exceeds it (decision 36).
    print("[sweep] calibrating & evaluating real fly circuit...", flush=True)
    fly_cfg = prereg["fly"]["synthetic_calibration"]["per_side_gain"]
    ratio_a = float(fly_cfg["chosen_a"])
    real_circuit = load_circuit()
    calib_eps = _load_specs(fly_calibration_specs(), workers=workers)
    sim_gain, sim_table = sim_recalibrated_gain(real_circuit, calib_eps, ratio_a=ratio_a)
    sim_table.to_csv(out_dir / "fly_recalibration.csv")
    sim_fa = false_alarm_rate(real_circuit, no_dodge_eps, sim_gain)
    if sim_fa <= 0.05 + 1e-12:
        fly_gain, fly_no_dodge_fa = sim_gain, sim_fa
        fly_gain_source = "simulator recalibration (30 fly_calibration episodes)"
    else:
        fly_gain, fly_no_dodge_fa = find_fly_threshold_gain(
            real_circuit, no_dodge_eps, ratio_a=ratio_a, max_fa_rate=0.05
        )
        fly_gain_source = "simulator recalibration exceeded 5% FA on no-dodge set; lowered to cap"
    print(f"[sweep] fly gain {fly_gain['left']:.3f}/{fly_gain['right']:.3f}: {fly_gain_source}")
    real_fly = StreamingFlyController(real_circuit, fly_gain)
    fly_main = evaluate_controller(real_fly, main_test)
    fly_head_on = evaluate_controller(real_fly, head_on_test)

    # 2. Shuffled fly circuits (same <= 5% FA threshold rule)
    shuf_rows = []
    for ws in range(n_shuffles):
        print(f"[sweep] shuffled fly circuit {ws + 1}/{n_shuffles}...", flush=True)
        sc_circ = shuffled_circuit(ws, base=real_circuit)
        sc_gain, sc_fa = find_fly_threshold_gain(
            sc_circ, no_dodge_eps, ratio_a=ratios[ws], max_fa_rate=0.05
        )
        sc = StreamingFlyController(sc_circ, sc_gain)
        res = evaluate_controller(sc, main_test)
        shuf_rows.append(
            {
                "wiring_seed": ws,
                "no_dodge_fa": sc_fa,
                **res.__dict__,
                **_prefixed("head_on_", evaluate_controller(sc, head_on_test)),
            }
        )
        pd.DataFrame(shuf_rows).to_csv(out_dir / "sim_shuffle_results.csv", index=False)

    shuffle_rank = {}
    if shuf_rows:
        shuf_df = pd.DataFrame(shuf_rows)
        for name, higher_better in SHUFFLE_METRICS.items():
            real = getattr(fly_main, name)
            values = shuf_df[name]
            shuffle_rank[name] = compare(float(real), values.tolist(), higher_better)

    # 3. CNN baselines across budgets & seeds
    models_to_run = ["cnn_from_scratch"]
    if include_resnet:
        models_to_run.append("resnet18_temporal")

    print(f"[sweep] loading/rendering CNN training pool (max budget={max(budgets)})...", flush=True)
    pool_specs = cnn_training_pool_specs(max(budgets))
    pool_max = _load_specs(pool_specs, workers=workers)
    de_rows = []
    best_controllers: dict[str, object] = {"real_fly": real_fly}
    rob_budget = 100 if 100 in budgets else max(budgets)

    for model_name in models_to_run:
        means_by_budget: dict[int, float] = {}
        for b in budgets:
            sub_specs = set(cnn_training_pool_specs(b))
            b_eps = [ep for ep, sp in zip(pool_max, pool_specs, strict=True) if sp in sub_specs]
            b_ttcs = []
            for s in range(n_seeds):
                print(f"[sweep] training {model_name} budget={b} seed={s} ...", flush=True)
                ckpt_dir = out_dir / "checkpoints"
                model, tres = train_budget(
                    b_eps,
                    model_name=model_name,
                    seed=s,
                    max_epochs=max_epochs,
                    device=device,
                    save_dir=ckpt_dir,
                )
                thr, fa_cal = find_torch_threshold(
                    model, no_dodge_eps, max_fa_rate=0.05, device=device
                )
                meta = ckpt_dir / f"{model_name}_b{b}_s{s}.json"
                meta.write_text(json.dumps({**tres.__dict__, "threshold": thr}, indent=2) + "\n")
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
                        **_prefixed("head_on_", evaluate_controller(ctrl, head_on_test)),
                    }
                )
                pd.DataFrame(de_rows).to_csv(out_dir / "data_efficiency.csv", index=False)
                b_ttcs.append(ev.ttc_mean_ms)
                if b == rob_budget and s == 0:
                    best_controllers[f"{model_name}_b{b}"] = ctrl
            means_by_budget[b] = float(np.mean(b_ttcs))

        verdict = match_rule(means_by_budget, fly_main.ttc_ci95_ms)
        (out_dir / f"{model_name}_match.txt").write_text(verdict + "\n")

    de_df = pd.DataFrame(de_rows)
    plot_data_efficiency(
        de_df,
        fly_main.ttc_mean_ms,
        fly_main.ttc_ci95_ms,
        fly_main.false_alarm_rate,
        path=figure_dir / "data_efficiency.png",
    )

    # 4. Robustness sweep (shift each (condition, severity) once, evaluate all frozen controllers)
    rob_rows = []
    sevs = prereg["evaluation"]["robustness"]["severity_values"]
    clean = {name: evaluate_controller(c, main_test) for name, c in best_controllers.items()}
    for cond in SHIFT_CONDITIONS:
        for m_name, ev in clean.items():  # severity index 0: the unshifted baseline
            rob_rows.append(
                {"model_name": m_name, "condition": cond, "severity_idx": 0, "severity": None,
                 **ev.__dict__}
            )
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
            pd.DataFrame(rob_rows).to_csv(out_dir / "robustness.csv", index=False)
    rob_df = pd.DataFrame(rob_rows)
    plot_robustness_heatmap(rob_df, path=figure_dir / "robustness_heatmap.png")
    plot_robustness_heatmap(
        rob_df, metric="false_alarm_rate", path=figure_dir / "robustness_fa_heatmap.png"
    )

    summary = {
        "smoke": smoke,
        "fly_gain": fly_gain,
        "fly_gain_source": fly_gain_source,
        "fly_sim_recalibrated_gain": sim_gain,
        "fly_no_dodge_fa": fly_no_dodge_fa,
        "fly_main": fly_main.__dict__,
        "fly_head_on": fly_head_on.__dict__,
        "shuffle_rank": shuffle_rank,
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
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="pipeline check on the smoke-test episodes (never the test set), into logs/smoke/",
    )
    args = parser.parse_args()
    res = run_all(
        budgets=tuple(args.budgets),
        n_seeds=args.seeds,
        n_shuffles=args.n_shuffles,
        include_resnet=args.include_resnet,
        device=args.device,
        workers=args.workers,
        max_epochs=args.max_epochs,
        smoke=args.smoke,
        out_dir=Path("logs/smoke") if args.smoke else Path("logs"),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
