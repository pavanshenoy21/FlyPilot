"""Phase 13 (demo first, before the full sweep): the race demo's two racers, without the test set.

- Fly: evaluation gain by decisions_log 36 (eval.threshold.fly_evaluation_gain): simulator
  recalibration on the 30 fly_calibration episodes, lowered to <= 5% false alarms on the shared
  no-dodge set if needed. Same procedure as eval.run_sweep.
- CNN: SmallCNN on training-pool budget 100, seed 0 (the model the sweep would show in the demo),
  trained by models.train.train_budget; threshold = most sensitive with <= 5% false alarms on the
  no-dodge set (eval.threshold.find_torch_threshold). Same procedure as eval.run_sweep.

Uses only the fly_calibration, training-pool and no-dodge seeds; never the test set.
Writes logs/demo/race_inputs.json and logs/demo/checkpoints/cnn_from_scratch_b100_s0.{pt,json}.

Run from the project root:   .venv/bin/python -m demo.prepare_race
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from eval.threshold import find_torch_threshold, fly_evaluation_gain
from fly.circuit import load_circuit
from models.train import train_budget
from sim.cache import load_or_render, warm_cache
from sim.seeds import cnn_training_pool_specs, fly_calibration_specs, threshold_specs

OUT = Path("logs/demo")
BUDGET, SEED = 100, 0


def _load(specs, workers: int):
    warm_cache(specs, workers=workers)
    return [load_or_render(sp.kind, sp.seed, subset=sp.subset) for sp in specs]


def main() -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-epochs", type=int, default=30)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    prereg = yaml.safe_load(Path("configs/prereg.yaml").read_text())
    ratio_a = float(prereg["fly"]["synthetic_calibration"]["per_side_gain"]["chosen_a"])
    no_dodge = _load(threshold_specs(), args.workers)

    gain_file = OUT / "fly_gain.json"
    if gain_file.exists():  # the fly stage is deterministic; reuse it if it has run
        fg = json.loads(gain_file.read_text())
        print(f"[prepare] fly gain from {gain_file}: {fg['gain']}", flush=True)
    else:
        print("[prepare] fly gain (decisions_log 36) ...", flush=True)
        calib = _load(fly_calibration_specs(), args.workers)
        fg = fly_evaluation_gain(load_circuit(), calib, no_dodge, ratio_a=ratio_a)
        fg["table"].to_csv(OUT / "fly_recalibration.csv")
        fg = {k: v for k, v in fg.items() if k != "table"}
        gain_file.write_text(json.dumps(fg, indent=2) + "\n")
    print(f"[prepare] fly gain {fg['gain']} ({fg['source']}), no-dodge FA {fg['no_dodge_fa']}")

    print(f"[prepare] CNN budget {BUDGET} seed {SEED} ...", flush=True)
    pool = _load(cnn_training_pool_specs(BUDGET), args.workers)
    ckpt_dir = OUT / "checkpoints"
    model, tres = train_budget(
        pool, seed=SEED, max_epochs=args.max_epochs, device=args.device, save_dir=ckpt_dir
    )
    thr, fa = find_torch_threshold(model, no_dodge, max_fa_rate=0.05, device=args.device)
    ckpt = ckpt_dir / f"cnn_from_scratch_b{BUDGET}_s{SEED}.pt"
    ckpt.with_suffix(".json").write_text(
        json.dumps({**tres.__dict__, "threshold": thr, "no_dodge_fa": fa}, indent=2) + "\n"
    )
    print(f"[prepare] CNN threshold {thr:.6f}, no-dodge FA {fa}")

    out = {
        "fly_gain": fg["gain"],
        "fly_gain_source": fg["source"],
        "fly_no_dodge_fa": fg["no_dodge_fa"],
        "fly_sim_recalibrated_gain": fg["sim_gain"],
        "cnn_checkpoint": str(ckpt),
        "cnn_threshold": thr,
        "cnn_no_dodge_fa": fa,
        "note": "prepared without the test set, before the full sweep (demo first, 2026-12-06)",
    }
    (OUT / "race_inputs.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", OUT / "race_inputs.json")
    return out


if __name__ == "__main__":
    main()
