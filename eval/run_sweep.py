"""Phase 11-14: End-to-end evaluation sweep runner (local or Colab A100).

Usage:
    .venv/bin/python -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --device cuda
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from eval.closed_loop_eval import run_closed_loop
from eval.closed_loop_eval import summarise as summarise_closed_loop
from eval.metrics import evaluate_controller, match_rule
from eval.plots import plot_data_efficiency, plot_robustness_heatmap
from eval.shifts import SHIFT_CONDITIONS, apply_shift
from eval.threshold import find_torch_threshold, fly_evaluation_gain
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


def provenance(device: str) -> dict:
    """What produced this run: git commit, a hash of uncommitted changes, torch and device."""

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return ""

    diff = git("diff", "HEAD")
    untracked = git("ls-files", "--others", "--exclude-standard").split()
    return {
        "git_head": git("rev-parse", "HEAD").strip(),
        "uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "untracked_files": untracked,
        "torch": torch.__version__,
        "device": device,
    }


def _split(eps):
    main = [ep for ep in eps if ep.kind != "approaching" or subset_of(ep.plan) == "off_centre"]
    head = [ep for ep in eps if ep.kind == "approaching" and subset_of(ep.plan) == "head_on"]
    return main, head


def _shuffle_row(ws, ratio, real_circuit, calib_eps, no_dodge_eps, main_test, head_on_test):
    """One shuffled circuit through the real circuit's tuning procedure (decisions_log 29, 36)."""
    sc_circ = shuffled_circuit(ws, base=real_circuit)
    fg = fly_evaluation_gain(sc_circ, calib_eps, no_dodge_eps, ratio_a=ratio)
    sc = StreamingFlyController(sc_circ, fg["gain"])
    return {
        "wiring_seed": ws,
        "a": ratio,
        "gain_left": fg["gain"]["left"],
        "gain_right": fg["gain"]["right"],
        "gain_source": fg["source"],
        "no_dodge_fa": fg["no_dodge_fa"],
        **evaluate_controller(sc, main_test).__dict__,
        **_prefixed("head_on_", evaluate_controller(sc, head_on_test)),
    }


def _shuffle_job(args) -> dict:
    """Worker process: episodes come from the disk cache (already rendered by the parent)."""
    torch.set_num_threads(1)
    ws, ratio, calib_specs, nd_specs, test_spec_list = args

    def load(specs):
        return [load_or_render(sp.kind, sp.seed, subset=sp.subset) for sp in specs]

    print(f"[sweep] shuffled fly circuit {ws} (worker)...", flush=True)
    main_test, head_on_test = _split(load(test_spec_list))
    return _shuffle_row(
        ws, ratio, load_circuit(), load(calib_specs), load(nd_specs), main_test, head_on_test
    )


def _load_model(model_name: str, path: Path):
    from models.cnn import SmallCNN

    if model_name != "cnn_from_scratch":
        raise ValueError(f"reuse not implemented for {model_name}")
    model = SmallCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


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
    resume: bool = False,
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
    prov = provenance(device)
    print(f"[sweep] provenance {json.dumps(prov)}", flush=True)
    nd_specs = threshold_specs()
    eval_specs = smoke_test_specs() if smoke else test_specs()
    no_dodge_eps = _load_specs(nd_specs, workers=workers)
    test_eps = _load_specs(eval_specs, workers=workers)
    main_test, head_on_test = _split(test_eps)

    # 1. Real fly circuit. Gain: pre-registered simulator recalibration on the 30 fly_calibration
    #    episodes (decision 26). Lowered to the 5% false-alarm cap on the no-dodge set only if the
    #    recalibrated gain exceeds it (decision 36).
    print("[sweep] calibrating & evaluating real fly circuit...", flush=True)
    fly_cfg = prereg["fly"]["synthetic_calibration"]["per_side_gain"]
    ratio_a = float(fly_cfg["chosen_a"])
    real_circuit = load_circuit()
    calib_specs = fly_calibration_specs()
    calib_eps = _load_specs(calib_specs, workers=workers)
    gain_file = out_dir / "fly_gain.json"
    if resume and gain_file.exists():  # deterministic; reused when resuming (decisions_log 46)
        fg = json.loads(gain_file.read_text())
        print(f"[sweep] fly gain reused from {gain_file}", flush=True)
    else:
        fg = fly_evaluation_gain(real_circuit, calib_eps, no_dodge_eps, ratio_a=ratio_a)
        fg["table"].to_csv(out_dir / "fly_recalibration.csv")
        fg = {k: v for k, v in fg.items() if k != "table"}
        gain_file.write_text(json.dumps(fg, indent=2) + "\n")
    fly_gain, fly_no_dodge_fa, fly_gain_source = fg["gain"], fg["no_dodge_fa"], fg["source"]
    sim_gain = fg["sim_gain"]
    print(f"[sweep] fly gain {fly_gain['left']:.3f}/{fly_gain['right']:.3f}: {fly_gain_source}")
    real_fly = StreamingFlyController(real_circuit, fly_gain)
    fly_main = evaluate_controller(real_fly, main_test)
    fly_head_on = evaluate_controller(real_fly, head_on_test)

    # 2. Shuffled fly circuits (same <= 5% FA threshold rule)
    shuf_csv = out_dir / "sim_shuffle_results.csv"
    reuse_shuffles = resume and shuf_csv.exists() and len(pd.read_csv(shuf_csv)) == n_shuffles
    if reuse_shuffles:
        print(f"[sweep] shuffles reused from {shuf_csv}", flush=True)
        shuf_rows = pd.read_csv(shuf_csv).to_dict(orient="records")
    elif workers <= 1:
        shuf_rows = []
        for ws in range(n_shuffles):
            print(f"[sweep] shuffled fly circuit {ws + 1}/{n_shuffles}...", flush=True)
            shuf_rows.append(
                _shuffle_row(
                    ws, ratios[ws], real_circuit, calib_eps, no_dodge_eps, main_test, head_on_test
                )
            )
    else:
        jobs = [(ws, ratios[ws], calib_specs, nd_specs, eval_specs) for ws in range(n_shuffles)]
        with ProcessPoolExecutor(workers) as pool:
            shuf_rows = list(pool.map(_shuffle_job, jobs))
    if shuf_rows and not reuse_shuffles:
        pd.DataFrame(shuf_rows).to_csv(shuf_csv, index=False)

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
    ckpt_dir = out_dir / "checkpoints"

    def have_ckpt(m, b, s):
        return resume and (ckpt_dir / f"{m}_b{b}_s{s}.pt").exists()

    need_training = not all(
        have_ckpt(m, b, s) for m in models_to_run for b in budgets for s in range(n_seeds)
    )
    pool_max = _load_specs(pool_specs, workers=workers) if need_training else None
    de_rows = []
    best_controllers: dict[str, object] = {"real_fly": real_fly}
    rob_budget = 100 if 100 in budgets else max(budgets)

    for model_name in models_to_run:
        means_by_budget: dict[int, float] = {}
        for b in budgets:
            sub_specs = set(cnn_training_pool_specs(b))
            b_eps = (
                [ep for ep, sp in zip(pool_max, pool_specs, strict=True) if sp in sub_specs]
                if pool_max is not None
                else None
            )
            b_ttcs = []
            for s in range(n_seeds):
                meta = ckpt_dir / f"{model_name}_b{b}_s{s}.json"
                if have_ckpt(model_name, b, s):
                    print(f"[sweep] reusing {model_name} budget={b} seed={s} ...", flush=True)
                    model = _load_model(model_name, meta.with_suffix(".pt"))
                    info = json.loads(meta.read_text()) if meta.exists() else {}
                else:
                    print(f"[sweep] training {model_name} budget={b} seed={s} ...", flush=True)
                    model, tres = train_budget(
                        b_eps,
                        model_name=model_name,
                        seed=s,
                        max_epochs=max_epochs,
                        device=device,
                        save_dir=ckpt_dir,
                    )
                    info = tres.__dict__
                thr, fa_cal = find_torch_threshold(
                    model, no_dodge_eps, max_fa_rate=0.05, device=device
                )
                old_thr = info.get("threshold")
                if old_thr is not None and not np.isclose(old_thr, thr, rtol=0, atol=1e-9):
                    print(f"[sweep] WARNING threshold changed {old_thr} -> {thr}", flush=True)
                meta.write_text(json.dumps({**info, "threshold": thr}, indent=2) + "\n")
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

    # 4. Closed-loop secondary metrics (prereg secondary_metrics: dodge_success, crash_rate).
    #    Models fixed before any result: the fly, and the CNN at budgets 100 (the race model) and
    #    1000, seed 0 (decisions_log 39).
    # a mid budget and the largest one run (decisions 39, 47)
    cl_budgets = sorted({b for b in (100, max(budgets)) if b in budgets})
    cl_models = [{"name": "real_fly", "kind": "fly", "gain": fly_gain}]
    for b in cl_budgets:
        stem = out_dir / "checkpoints" / f"cnn_from_scratch_b{b}_s0"
        meta = json.loads(stem.with_suffix(".json").read_text())
        cl_models.append(
            {
                "name": f"cnn_from_scratch_b{b}",
                "kind": "cnn",
                "checkpoint": str(stem.with_suffix(".pt")),
                "threshold": meta["threshold"],
            }
        )
    print(f"[sweep] closed loop: {[m['name'] for m in cl_models]}...", flush=True)
    cl_rows = run_closed_loop(cl_models, eval_specs, workers=workers)
    cl_rows.to_csv(out_dir / "closed_loop_episodes.csv", index=False)
    cl_summary = summarise_closed_loop(cl_rows)
    cl_summary.to_csv(out_dir / "closed_loop_summary.csv", index=False)

    # 5. Robustness sweep (shift each (condition, severity) once, evaluate all frozen controllers)
    rob_rows = []
    sevs = prereg["evaluation"]["robustness"]["severity_values"]
    clean = {name: evaluate_controller(c, main_test) for name, c in best_controllers.items()}
    for cond in SHIFT_CONDITIONS:
        for m_name, ev in clean.items():  # severity index 0: the unshifted baseline
            rob_rows.append(
                {
                    "model_name": m_name,
                    "condition": cond,
                    "severity_idx": 0,
                    "severity": None,
                    **ev.__dict__,
                }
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
        "provenance": prov,
        "fly_gain": fly_gain,
        "fly_gain_source": fly_gain_source,
        "fly_sim_recalibrated_gain": sim_gain,
        "fly_no_dodge_fa": fly_no_dodge_fa,
        "fly_main": fly_main.__dict__,
        "fly_head_on": fly_head_on.__dict__,
        "shuffle_rank": shuffle_rank,
        "closed_loop": cl_summary.to_dict(orient="records"),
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse the fly gain, a complete shuffle table and existing checkpoints (decision 46)",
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
        resume=args.resume,
        out_dir=Path("logs/smoke") if args.smoke else Path("logs"),
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
