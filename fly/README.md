# fly/

Connectome-wired spiking neural pipeline and degree-preserving shuffle controls:

- `lif.py` — Generic leaky integrate-and-fire `LIFNetwork` and `SpikeRecord` (`0.1 ms` timestep, `Shiu et al. 2024` constants).
- `frontend.py` — Fixed visual front end: `coarse_grid` (12×12 ommatidia at 5°/cell) and `reichardt` ON/OFF motion detectors (`tau_delay = 50 ms`).
- `receptive_fields.py` — Builds per-neuron directional kernels (`LPLC2` outward-minus-inward, `LC4` outward) from FlyWire lobula synapse centroids.
- `frontend_report.py` — Plots front-end drive across synthetic looming, passing, and receding stimuli.
- `circuit.py` — Assembles `Circuit` from `subgraph_v783/` + receptive fields + LIF parameters and runs stimuli end-to-end.
- `calibrate.py` / `side_gain.py` / `heldout.py` — Calibrated input gain (`5.6234`), applied the pre-registered per-side symmetry gain (`left: 5.4778`, `right: 5.7729`), and verified Gate G2 on 150 held-out synthetic stimuli.
- `shuffle.py` / `shuffle_eval.py` / `shuffle_figure.py` — Configuration-model degree-preserving rewire (20 wiring seeds, Gate G3), matched tuning procedure, and comparison histogram.

Nothing here uses learned weights; only the global input gain and per-side symmetry split are tuned.
