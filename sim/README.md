# sim/

- `stimuli.py` (Phase 5): synthetic looming / passing / receding discs with exact TTC, used to build and calibrate the fly circuit.
- `episodes.py` (Phase 8.1): the scripted simulator episode generator (gym-pybullet-drones camera). `plan_episode(kind, seed)` gives the exact path and TTC; `Renderer().render(plan)` gives the frames. Run `.venv/bin/python -m sim.episodes` for a geometry summary and `notebooks/figures/sim_episodes.png`.
- `env_check.py` (Phase 1C): simulator smoke test.

Planned: episode cache (8.4), `drone_env.py` (closed loop, Phase 9), `dodge.py` (the fixed sidestep, Phase 9).
