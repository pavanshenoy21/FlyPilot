# eval/

Pre-registered threshold calibration, scoring, robustness shifts, and sweep orchestration:

- `threshold.py` — Calibrates `<= 5%` false-alarm thresholds on `shared_no_dodge_threshold_set`: `find_torch_threshold()` for neural baselines and binary-search `find_fly_threshold_gain()` for real/shuffled fly circuits.
- `metrics.py` — Evaluates any streaming `Controller` on hit rate, false-alarm rate, off-centre side accuracy, TTC@trigger (mean, median, bootstrap 95% CI), and applies `match_rule()`.
- `shifts.py` — Applies the 5 pre-registered visual shifts (`lower_contrast`, `pixel_noise`, `motion_blur`, `new_background_texture`, `non_approaching_distractors`) at 3 severities each.
- `plots.py` — Generates `notebooks/figures/data_efficiency.png` and `robustness_heatmap.png`.
- `run_sweep.py` — CLI orchestrator (`python -m eval.run_sweep`) running fly, 20 shuffles, CNN/ResNet budgets, and robustness sweeps end-to-end (open loop; closed-loop dodge success and crash rate are not in it yet). `--smoke` uses the smoke-test episodes and writes to `logs/smoke/`.
