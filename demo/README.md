# demo/

Visualizations and demo clips:

- `pitch_figures.py` — Phase I pitch figures (`circuit_subgraph.png`, `looming_frames.png`).
- `phase2_demo.py` — Phase II clip comparing the real fly circuit vs shuffled seed 0 on held-out synthetic stimulus `2000`. Run `.venv/bin/python -m demo.phase2_demo` → `notebooks/figures/phase2_demo.mp4`, `.gif`, `_final.png`.
- `race_demo.py` — Phase 13 scripted race sequence (`RACE_SEQUENCE`) in closed-loop PyBullet (`hit_drone_is_out=True`) comparing `Real Fly Circuit` vs `SmallCNN`, with Giant Fiber `Vm` trace overlay. Needs trained racers: from a finished full sweep, or from `prepare_race.py` (below); `--smoke` tests the code with an untrained CNN and writes `*_smoke` files.
- `prepare_race.py` — makes the race's two racers without the test set, by the sweep's own procedures: fly gain by decisions_log 36, SmallCNN on training budget 100 (seed 0) with its <= 5% false-alarm threshold on the no-dodge set. Run `.venv/bin/python -m demo.prepare_race`, then `.venv/bin/python -m demo.race_demo`. Writes `logs/demo/`.
- `race_view.py` — the two-drone race shown side by side (Phase 13.2-13.5): chase camera + drone camera per drone, fly giant-fiber trace and CNN trigger score, hit drone is out, final score. Flies the locked race (`logs/demo/` racers) through `ClosedLoopEnv.run_episode`'s read-only `on_frame` hook and checks the outcome matches the logged race. `--play` plays it full screen with ffplay; `--play-only` plays the saved `notebooks/figures/race_view.mp4`.
