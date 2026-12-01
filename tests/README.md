# tests/

Automated pytest suite (19 test files, 197 tests). Run with:

```bash
.venv/bin/pytest -q
```

Covers:
- Connectome extraction, asymmetry, and receptive-field probing (`test_subgraph.py`, `test_analyze_subgraph.py`, `test_asymmetry_check.py`, `test_probe_receptive_fields.py`)
- LIF equations and transmitter sign rules (`test_lif.py`)
- Front-end coarse grid, Reichardt detectors, receptive-field kernels, and circuit assembly (`test_frontend.py`, `test_receptive_fields.py`, `test_frontend_report.py`, `test_circuit.py`)
- Calibration, per-side gain, held-out scoring, and degree-preserving shuffle invariants (`test_calibrate.py`, `test_side_gain.py`, `test_heldout.py`, `test_shuffle*.py`)
- Simulator environment, stimuli, episodes, disjoint seed sets, disk cache, and closed-loop drone physics + streaming parity (`test_environment.py`, `test_stimuli.py`, `test_episodes.py`, `test_seeds_and_cache.py`, `test_closed_loop.py`)
- CNN/ResNet baselines, thresholding, match rule, shifts, plots, sweep smoke test, and race demo (`test_models.py`, `test_eval.py`, `test_phase2_demo.py`, `test_race_demo.py`)
