# sim/

Visual stimuli, PyBullet drone simulation, episode caching, and closed-loop flight control:

- `env_check.py` — Smoke test confirming PyBullet and `gym-pybullet-drones` (`CtrlAviary`, `DSLPIDControl`) run headless.
- `stimuli.py` — Analytic synthetic looming, passing, and receding spheres (`128x128`, 30 fps) with exact TTC.
- `episodes.py` — Scripted simulator episode planner (`plan_episode`) and headless PyBullet `Renderer`; handles `off_centre`, `head_on`, `between` subsets and `path_side` labels. Run `.venv/bin/python -m sim.episodes`.
- `seeds.py` — Disjoint seed splits (`fly_calibration`, nested `cnn_training_pool` 10–1000, `validation`, `shared_no_dodge_threshold_set`, `test`, `smoke_test`) saved to `logs/seed_sets.json`.
- `cache.py` — Compressed `.npz` episode disk cache under `sim/cache/` (gitignored), keyed by `GENERATOR_VERSION` + SHA-256 of the `episodes` block in `configs/prereg.yaml`.
- `closed_loop.py` — 240 Hz PyBullet `ClosedLoopEnv` (`CtrlAviary` + `DSLPIDControl`), fixed sidestep setpoint (`sidestep_target`), stateful `StreamingFlyController`, and `score_episode()`.
- `dodge_profile.py` — measures the fixed sidestep with no object and no model (roll / height per target, sideways response, warning needed to clear); writes `logs/dodge_profile.json` (decisions_log 34).
