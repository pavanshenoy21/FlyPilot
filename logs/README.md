# logs/

Output CSV/JSON files from checks, calibrations, shuffle controls, episode diagnostics, and sweeps:

- `env_check.txt` — PyBullet + `gym-pybullet-drones` environment check
- `calibration_runs.csv`, `calibration_result.json`, `side_gain_*.json/.csv`, `heldout_runs.csv`, `gate_g2_result.json` — Phase 6 calibration, symmetry split, and Gate G2 results
- `shuffle_*.csv`, `shuffle_result.json` — Phase 7 20-seed shuffle control logs
- `episode_subsets.json`, `episode_side_checks.json`, `seed_sets.json` — Phase 8 simulator subset checks and disjoint seed manifest
- `data_efficiency.csv`, `robustness.csv`, `sim_shuffle_results.csv`, `final_summary.json`, `checkpoints/` — Written by `eval.run_sweep`
