# FlyPilot — Connectome-Wired Escape Vision for Drones

**Course:** Bio-Inspired Engineering (EL), RVCE Semester 3  
**Team:** Pavan Shenoy P (`1RV25CS123`) · Pranav Aggarwal (`1RV25CS127`) · Pratham G Bhat (`1RV25CS131`)

FlyPilot rebuilds the fruit fly's looming-escape neural circuit (**LPLC2 + LC4 → Giant Fiber DNp01**) directly from real synapse counts in the **FlyWire connectome** (snapshot 783) as a frozen leaky integrate-and-fire (LIF) spiking network, and evaluates it as a collision-avoidance vision system in the **`gym-pybullet-drones`** simulator against:

1. **Real fly circuit** (frozen connectome weights, calibrated via a single pre-registered gain)
2. **Shuffled fly circuit** (20 degree-preserving configuration-model rewirings)
3. **From-scratch CNN** (`SmallCNN`, primary deep-learning baseline trained across 10–300 episodes; the planned 1,000 was not run, decisions_log 47)
4. **Frozen ResNet-18 + GRU temporal head** (`ResNet18Temporal`, secondary reference baseline)

---

## Core Idea & Pipeline

```text
Camera Frame (128x128 greyscale, 30 fps)
   │
   ├─► Fly Front End (fly/frontend.py, fly/receptive_fields.py)
   │      12x12 coarse ommatidia grid (5 deg/cell) → ON/OFF Reichardt motion detectors
   │      → LPLC2 & LC4 receptive-field kernels placed from FlyWire lobula synapse centroids
   │      → LIF Network (fly/lif.py, Shiu et al. 2024 constants, 0.1 ms steps)
   │      → Left & Right Giant Fibers (first spike = trigger; side = threat side → dodge opposite)
   │
   ├─► Baselines (models/window.py, models/cnn.py, models/resnet_temporal.py)
   │      6-frame sliding stack (stride 3, ~0.5 s history) → SmallCNN or ResNet18+GRU
   │
   ▼
Closed-Loop Drone (sim/closed_loop.py — CtrlAviary + DSLPIDControl at 240 Hz)
   Fixed-size lateral sidestep (0.7 m position setpoint over 0.2 s, no velocity feed-forward, identical for all models; decisions_log 34). It is slow: 6.3 cm sideways 0.3 s after the trigger, 29 cm at 0.5 s, so a dodge clears a loom only if it starts about 300-400 ms before contact (`logs/dodge_profile.json`)
   ▼
Pre-Registered Evaluation (eval/)
   Shared <=5% false-alarm threshold calibration, TTC@trigger, dodge success, data efficiency, 5 robustness shifts
```

---

## Key Verified Results & Gate Status

| Gate / Phase | Question | Status | Verified Result |
|---|---|---|---|
| **G1** (Connectome) | Is the LPLC2/LC4 → GF subgraph usable? | **PASS** | **293** connections (**189** LPLC2 + **104** LC4 → 2 Giant Fibers), **1,885** synapses, **100% same-side**, all ACh excitatory |
| **G2** (Synthetic) | Selective for looming on held-out stimuli? | **PASS** | **50/50** looms caught, **0/100** false alarms, median warning **189 ms**, off-centre dodge side **45/46 (98%)** |
| **G3** (Shuffle) | Does real wiring beat degree-preserving rewires? | **PASS** | Real beats **20/20** shuffles on dodge side (**98% vs 47%**, *p* = 0.048); beats **19/20** on tuned warning time (**189 vs 174 ms**, *p* = 0.095, not significant) |
| **G4** (Prereg) | Pre-registered values frozen before sim sweeps? | **PASS** | Locked Decision 32 Option 1 (`path_side`), disjoint seed sets (`10000–60019`), CNN grid & 5×3 robustness shifts frozen in `configs/prereg.yaml` |

*(Note: the table above covers the synthetic phases 1–7. **Simulator results (pre-registered sweep, 2026-12-07/08):** the CNN exceeded the fly's early warning at 10 training episodes (421 vs 134 ms); real wiring was not better than shuffled wiring on any measure (p ≥ 0.143); in closed loop the fly dodged 4% of off-centre looms, the CNN 90–94%. Full tables: `logs/results_tables.md`; write-up: `docs/13_final_report.md`.)*

---

## Repository Structure

```text
Bio-Insp EL/
├── configs/                 # Frozen configuration YAMLs
│   ├── data_version.yaml    # Pinned FlyWire v783 metadata
│   ├── lif_params.yaml      # Shiu et al. 2024 LIF & synapse constants (0.275 mV/synapse)
│   └── prereg.yaml          # Pre-registered evaluation rules, seed ranges, and shifts (frozen)
├── connectome/              # FlyWire raw processing & subgraph analysis
│   ├── build_subgraph.py    # Extracts LPLC2/LC4 -> GF nodes.csv, edges.csv, summary.json
│   ├── analyze_subgraph.py  # Synapse weight distributions & threshold sensitivity
│   ├── asymmetry_check.py   # Left vs right synapse asymmetry check
│   ├── probe_receptive_fields.py # Samples lobula synapse centroids for RFs
│   └── data/subgraph_v783/  # Processed connectome outputs (tracked in Git)
├── sim/                     # Stimuli, simulator episodes, cache, and closed-loop drone
│   ├── env_check.py         # PyBullet + gym-pybullet-drones smoke test
│   ├── stimuli.py           # Analytic synthetic looming/passing/receding discs
│   ├── episodes.py          # PyBullet episode planner (plan_episode) & Renderer
│   ├── seeds.py             # Disjoint seed splits (calibration/train/val/threshold/test/smoke)
│   ├── cache.py             # Compressed .npz episode disk cache (gitignored under sim/cache/)
│   └── closed_loop.py       # 240 Hz CtrlAviary + DSLPIDControl loop & StreamingFlyController
├── fly/                     # Spiking neural circuit & shuffle controls
│   ├── lif.py               # Generic LIFNetwork & SpikeRecord (0.1 ms timestep)
│   ├── frontend.py          # 12x12 coarse grid & ON/OFF Reichardt motion detectors
│   ├── receptive_fields.py  # Maps FlyWire synapse centroids to 12x12 visual kernels
│   ├── circuit.py           # End-to-end Circuit assembly & batch runner
│   ├── calibrate.py         # Pre-registered input gain calibration
│   ├── side_gain.py         # Pre-registered left/right symmetry split
│   ├── heldout.py           # Gate G2 held-out evaluation
│   └── shuffle*.py          # Degree-preserving configuration-model rewire & Gate G3 evaluation
├── models/                  # Deep learning baselines
│   ├── window.py            # 6-frame sliding window extractor (stride 3) & labels
│   ├── cnn.py               # SmallCNN + TorchWindowController
│   ├── resnet_temporal.py   # Frozen ResNet-18 + 1-layer GRU (with offline fallback for tests)
│   └── train.py             # Lazy uint8 EpisodeWindowDataset, 5-fold CV (10/30), LR x WD grid
├── eval/                    # Thresholding, metrics, shifts, and sweeps
│   ├── threshold.py         # <=5% FA threshold search (Torch + binary-search Fly)
│   ├── metrics.py           # Hit rate, FA rate, side accuracy, bootstrap 95% CI, match_rule()
│   ├── shifts.py            # 5 robustness shifts x 3 severities
│   ├── plots.py             # Data-efficiency curves & robustness heatmaps
│   └── run_sweep.py         # Full Phase 11-14 evaluation sweep orchestrator
├── demo/                    # Visualizations & race demos
│   ├── pitch_figures.py     # Phase I figures
│   ├── phase2_demo.py       # Phase II real vs shuffled spike-raster demo clip
│   └── race_demo.py         # Phase 13 scripted race demo + Giant Fiber Vm MP4/GIF overlay
├── tests/                   # 19 pytest files (197 automated tests)
├── docs/                    # Project guide, presentation script, G1/G3/Phase II reports
├── logs/                    # Logged CSV/JSON outputs from calibration, shuffles, seed manifest
├── notebooks/figures/       # Generated PNGs, MP4s, and GIFs
├── decisions_log.md         # Dated log of design decisions (Decisions 1–33)
├── progress_log.md          # Dated build log
└── pyproject.toml           # Python 3.12 dependencies (managed with uv)
```

---

## Setup & Environment

Requires **Python 3.12** (`>=3.12,<3.13`) and [`uv`](https://docs.astral.sh/uv/). The local `.venv` uses CPU-only PyTorch (`pyproject.toml`), while large CNN/ResNet sweeps can run on CUDA (e.g., Colab A100).

```bash
# Sync environment (if setting up fresh)
uv sync --dev
```

All commands below assume execution from the repository root (`Bio-Insp EL/`) using `.venv/bin/python` (or `python` in an activated environment / Colab).

---

## How to Run Everything

### 1. Verify Code Quality & Run All Tests
```bash
# Linter check across all source & test folders
.venv/bin/ruff check sim fly connectome models eval demo tests

# Full automated test suite (201 tests; about 20 min, mostly PyBullet and circuit runs)
.venv/bin/pytest -q
```

### 2. Inspect Connectome & Reproduce Phase 1–7 Results
*(Requires raw FlyWire files in `connectome/data/raw/` only if rebuilding `subgraph_v783/` from scratch; prebuilt `nodes.csv`, `edges.csv`, and `receptive_fields.csv` are already tracked in `connectome/data/subgraph_v783/`.)*

```bash
# Subgraph weight analysis & figure
.venv/bin/python connectome/analyze_subgraph.py

# Left/right synapse asymmetry check
.venv/bin/python connectome/asymmetry_check.py

# Synthetic stimuli contact sheet & front-end response plots
.venv/bin/python -m sim.stimuli
.venv/bin/python -m fly.frontend_report

# Held-out Gate G2 evaluation & plots
.venv/bin/python -m fly.heldout

# Shuffle control summary, histogram, and Phase II demo clip
.venv/bin/python -m fly.shuffle
.venv/bin/python -m fly.shuffle_figure
.venv/bin/python -m demo.phase2_demo
```

### 3. Generate Episode Manifest & Test Simulator Physics
```bash
# Verify PyBullet + gym-pybullet-drones environment
.venv/bin/python sim/env_check.py

# Generate simulator episode geometry report & contact sheet
.venv/bin/python -m sim.episodes

# Regenerate disjoint seed manifest (logs/seed_sets.json)
.venv/bin/python -c "from sim.seeds import save_seed_manifest; save_seed_manifest()"
```

### 4. Run Data-Efficiency & Robustness Evaluation Sweeps (`eval.run_sweep`)

> **The full sweep was run once, on 2026-12-07** (decisions_log 44; log `logs/jobs/sweep_run.log`).
> It reads the pre-registered test set; do not re-run it to "improve" a number. Use `--smoke` for
> pipeline checks.
`eval.run_sweep` caches rendered PyBullet episodes in `sim/cache/`, calibrates `<= 5%` FA thresholds on `shared_no_dodge_threshold_set`, evaluates the real fly circuit and shuffled fly circuits (each tuned by the decision-36 procedure), trains `SmallCNN` across budgets & seeds, flies the fly and the CNN (budgets 100 and 1000, seed 0) in closed loop (`logs/closed_loop_summary.csv`), runs all 5×3 robustness shifts, and saves CSVs + plots (`logs/data_efficiency.csv`, `logs/robustness.csv`, `logs/sim_shuffle_results.csv`, `logs/final_summary.json`, `notebooks/figures/data_efficiency.png`, `notebooks/figures/robustness_heatmap.png`).

- **Quick local smoke sweep** (pipeline check on the smoke-test episodes, never the test set; writes to `logs/smoke/`):
  ```bash
  .venv/bin/python -m eval.run_sweep --smoke --budgets 10 --seeds 1 --n-shuffles 2 --max-epochs 3
  ```
- **Full local sweep on the RTX 3050 (as run; SmallCNN across 10–300 episodes × 5 seeds + 20 shuffles):**
  needs a CUDA PyTorch. `.venv` has a CPU-only build (about 100 h for the CNN grid), so the run used a
  separate `.venv-gpu` (decisions_log 41):
  ```bash
  uv venv .venv-gpu --python 3.12
  uv pip install --python .venv-gpu/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
  uv pip freeze --python .venv/bin/python | grep -v "^torch" > /tmp/reqs.txt
  uv pip install --python .venv-gpu/bin/python -r /tmp/reqs.txt
  .venv-gpu/bin/python -u -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --n-shuffles 20 --device cuda --workers 4
  # stopped at budget 1000 (about 5 h per seed on the 3050), then resumed without it (decisions_log 46-47):
  .venv-gpu/bin/python -u -m eval.run_sweep --budgets 10 30 100 300 --seeds 5 --n-shuffles 20 --device cuda --workers 4 --resume
  .venv/bin/python -m eval.report_figures   # Phase 14 tables (logs/results_tables.md) and figures
  ```
  *(Note: First run renders ~1,280 PyBullet episodes into `sim/cache/`, which takes ~20–25 min on 4 CPU workers; subsequent runs reuse the cache.)*
- **Budget 1000 (not run):** train it on Colab with `colab/train_b1000.ipynb` (training only), copy the 10 files into `logs/checkpoints/`, then rerun the resume command with `--budgets 10 30 100 300 1000`; nothing else is retrained.
- **ResNet-18 baseline (not run; decisions_log 43), on Colab A100 with `torchvision`:**
  ```bash
  python -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --include-resnet --device cuda --workers 8
  ```
  *(Note: `torchvision` is not installed in the local `.venv`; `--include-resnet` requires an environment with `torchvision`.)*

### 5. Run the Phase 13 Side-by-Side Race Demo
Runs the fixed-seed scripted race sequence (`RACE_SEQUENCE`) in closed-loop PyBullet (`CtrlAviary` + `DSLPIDControl`). It needs the two trained racers: from a full sweep, or from `demo.prepare_race`, which makes them by the same procedures without touching the test set (fly gain by decisions_log 36; CNN budget 100 seed 0 with its 5% threshold). `--smoke` runs the demo code with an untrained CNN and writes `*_smoke` files:

```bash
.venv-gpu/bin/python -m demo.prepare_race --device cuda   # or .venv/bin/python (CPU, slower)
.venv/bin/python -m demo.race_demo
.venv/bin/python -m demo.race_demo --smoke  # code check only, not a result
```

**Two-drone race view (the demo to show):** both drones side by side on the same 5 objects, a chase camera and the drone's own camera for each, the fly's giant-fiber voltage and spikes under the fly drone and the CNN's trigger score under the CNN drone. It flies the locked race (racers from `logs/demo/`) and stops if the outcome ever differs from the logged one. Takes about 3-4 min, then plays full screen:

```bash
.venv/bin/python -m demo.race_view --play     # run the race and play it (writes notebooks/figures/race_view.mp4)
.venv/bin/python -m demo.race_view --play-only  # just play the saved video
```

---

## Declared Simplifications & Limitations

1. **Partial Giant Fiber pathway:** LPLC2 + LC4 supply ~20% of each Giant Fiber's total FlyWire input synapses; other visual/mechanosensory pathways are excluded.
2. **Transmitter resolution:** Per-neuron experimental labels (`known_nt`) give ACh for all 293 connections; per-connection automated predictions disagree and were not used.
3. **Left/right asymmetry:** Right GF receives 27% more synapses from LPLC2/LC4 (1,053 vs 832); compensated via a pre-registered per-side gain ratio (`a = 1.0266`).
4. **Coarse visual resolution:** The fly front end downsamples frames to a 12×12 (5°/cell) grid, limiting detection of small approaching objects until ~0.2–0.4 s before impact.
5. **Single brain & fixed-hover planning:** Connectome data comes from one FlyWire specimen (v783); open-loop episode generation holds the drone fixed before trigger to prevent hover jitter.

---

## Key References

- Dorkenwald et al. (2024). *Neuronal wiring diagram of an adult brain.* Nature (FlyWire v783).
- Shiu et al. (2024). *A Drosophila computational brain model reveals sensorimotor processing.* Nature (LIF parameters).
- Klapoetke et al. (2017). *Ultra-selective looming detection from radial motion opponency in Drosophila.* Nature (LPLC2).
- von Reyn et al. (2014). *A spike-timing mechanism for action selection.* Nature Neuroscience (Giant Fiber escape timing).
- Lappalainen et al. (2024). *Connectome-constrained networks predict neural activity across the fly visual system.* Nature (`flyvis`).
