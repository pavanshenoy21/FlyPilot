# demo/

Visualizations and demo clips:

- `pitch_figures.py` — Phase I pitch figures (`circuit_subgraph.png`, `looming_frames.png`).
- `phase2_demo.py` — Phase II clip comparing the real fly circuit vs shuffled seed 0 on held-out synthetic stimulus `2000`. Run `.venv/bin/python -m demo.phase2_demo` → `notebooks/figures/phase2_demo.mp4`, `.gif`, `_final.png`.
- `race_demo.py` — Phase 13 scripted race sequence (`RACE_SEQUENCE`) in closed-loop PyBullet (`hit_drone_is_out=True`) comparing `Real Fly Circuit` vs `SmallCNN`, with Giant Fiber `Vm` trace overlay. Needs a finished full sweep (fly gain, CNN checkpoint and threshold); `--smoke` tests the code with an untrained CNN and writes `*_smoke` files.
