# configs/

Fixed parameters and pre-registered evaluation configuration, kept in YAML so every number can be checked and cited:

- `data_version.yaml` — Pinned FlyWire release (`v783`) and checksums.
- `lif_params.yaml` — Published LIF neuron and synapse constants (Shiu et al. 2024: `v_rest = -52 mV`, `v_thresh = -45 mV`, `tau_mem = 20 ms`, `w_syn = 0.275 mV`, `dt = 0.1 ms`).
- `prereg.yaml` — Pre-registered evaluation protocol (**frozen at Gate G4, 2026-11-25**): frozen input gain (`5.6234`, per-side `5.4778 / 5.7729`), Decision 32 (`threat_side: path_side`), disjoint seed ranges (`10000–60019`), CNN hyperparameter grid & 5-fold small-budget CV, and 5×3 robustness shift severities.

No value in `prereg.yaml` may be tuned against test results after freezing; any change must be logged as a deviation in `decisions_log.md`.
