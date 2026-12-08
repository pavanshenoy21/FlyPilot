"""Train the budget-1000 CNNs (5 seeds) on a Colab GPU (decisions_log 46).

Training only: the bundle holds the 1,000 training-pool episodes and nothing else, so no
test, no-dodge or validation episode is ever on Colab. Thresholds and every evaluation are
done afterwards on the laptop by `eval.run_sweep --resume`.

Same recipe as the sweep: models.train.train_budget(pool, seed=s, max_epochs=30).
Each finished seed is written straight to OUT (put it on Drive) and skipped on a rerun, so a
disconnect loses at most the seed in progress.

    python colab/train_b1000.py --out /content/drive/MyDrive/flypilot_b1000 [--seeds 0 1 2 3 4]
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import torch

from models.train import train_budget
from sim.cache import cache_key, episode_path, load_episode
from sim.seeds import cnn_training_pool_specs

BUDGET = 1000
MODEL = "cnn_from_scratch"


def load_pool() -> list:
    key = cache_key()
    specs = cnn_training_pool_specs(BUDGET)
    paths = [episode_path(sp.kind, sp.seed, subset=sp.subset, key=key) for sp in specs]
    missing = [p for p in paths if not p.exists()]
    if missing:  # never render here: the episodes must be the laptop's exact files
        raise SystemExit(f"{len(missing)} training episodes missing, e.g. {missing[0]}")
    for sp in specs:
        if not 20000 <= sp.seed <= 20999:
            raise SystemExit(f"non-training seed {sp.seed} in the pool")
    return [load_episode(p) for p in paths]


def gpu_name() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    print(f"torch {torch.__version__}, GPU {gpu_name()}, python {platform.python_version()}")
    pool = load_pool()
    print(f"loaded {len(pool)} training episodes (cache key {cache_key()})", flush=True)
    for s in a.seeds:
        stem = a.out / f"{MODEL}_b{BUDGET}_s{s}"
        if stem.with_suffix(".pt").exists() and stem.with_suffix(".json").exists():
            print(f"seed {s}: already done, skipped")
            continue
        t0 = time.time()
        print(f"seed {s}: training ...", flush=True)
        _, res = train_budget(pool, model_name=MODEL, seed=s, max_epochs=30,
                              device=a.device, save_dir=a.out)
        info = {**res.__dict__, "trained_on": "colab", "gpu": gpu_name(),
                "torch": torch.__version__, "train_seconds": round(time.time() - t0)}
        stem.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"seed {s}: done in {info['train_seconds']} s, epochs {res.epochs_ran}", flush=True)


if __name__ == "__main__":
    main()
