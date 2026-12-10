# Progress log

Dated record of what was done each session. Newest entry last. Every claim here comes from a command that was actually run. Read this and `decisions_log.md` at the start of every session.

---

## 2026-11-03 (pitch day, late evening) — Phase 1, sub-stages 1A–1D

**Done**
- **1A, folders:** created `connectome/` (with `data/raw/`), `fly/`, `sim/`, `models/`, `eval/`, `demo/`, `configs/`, `tests/`, `notebooks/` (with `figures/`), `logs/`. Each has a short README.
- **1B, environment:** `pyproject.toml`, `uv.lock`, `.venv/` created. CPU-only PyTorch, chosen by Pavan.
- **1C, simulator smoke test:** gym-pybullet-drones installed from GitHub, pinned to commit `15c426c`. `sim/env_check.py` ran one headless step and rendered one 128×128 camera frame. Output in `logs/env_check.txt` (PASS).
- **1D, tests and lint:** `tests/test_environment.py` (3 tests, all pass). `ruff check` and `ruff format --check` clean.

**Installed versions** (from the lock file): Python 3.12.16, numpy 2.5.4, pybullet 3.2.7, torch 2.15.0 (CPU), gymnasium 1.4.0, gym-pybullet-drones 2.2.0, pytest 9.2.0, ruff 0.17.3.

**Problems found**
- Python 3.11 was pinned first. gym-pybullet-drones now requires Python 3.12 or newer, so the project moved to 3.12 and the environment was rebuilt (see `decisions_log.md`).

**Not done**
- Nothing committed to Git. No FlyWire access check yet. No science code yet.

## 2026-11-04 — Phase 1, sub-stage 1E

**Done**
- **1E, config and logs:** created `configs/prereg.yaml` (draft), `progress_log.md`, `decisions_log.md`.

## 2026-11-04 — Phase 2, sub-stage 2A (FlyWire access route)

**Checked from this machine** (all returned HTTP 200): codex.flywire.ai, flywire.ai, zenodo.org.

**Route 1 — bulk connectivity, no account needed.** Zenodo record 10676866, snapshot **783**, published 2024-06-02, license CC-BY 4.0. Files: `proofread_connections_783.feather` (852 MB), `proofread_root_ids_783.npy` (1.1 MB), `per_neuron_neuropil_count_pre/post_783.feather` (17 MB / 234 MB), `flywire_synapses_783.feather` (9.5 GB, not needed).

**Route 2 — cell types, side and predicted transmitter, no account needed.** GitHub `flyconnectome/flywire_annotations`, file `supplemental_files/Supplemental_file1_neuron_annotations.tsv` (31.7 MB, downloaded and read to scratch space). 139,248 rows, 31 columns, including `root_id`, `cell_type`, `hemibrain_type`, `side`, `top_nt`, `top_nt_conf`, `known_nt`. The repo's LICENSE file returned 404, so the annotation licence is **unconfirmed**; cite Schlegel et al. 2024 and Matsliah et al. 2024.

**Route 3 — live CAVE / fafbseg.** Needs a FlyWire account and an API token. Not needed for our plan.

**Neuron counts found in the annotation file** (release 783):

| Cell type | Left | Right | Total | Predicted transmitter |
|---|---|---|---|---|
| LPLC2 | 108 | 102 | 210 | acetylcholine (excitatory) |
| LC4 | 54 | 50 | 104 | acetylcholine (excitatory) |
| Giant Fiber | 1 | 1 | 2 | left: acetylcholine; **right: glutamate** |

**Flag:** the right giant fiber's predicted transmitter is glutamate, the left's is acetylcholine. The giant fiber is a cholinergic neuron, so the right-hand label looks like a prediction error. It does not affect our design, because the sign of a connection comes from the neuron that sends it (LPLC2/LC4, both acetylcholine) and we only read the giant fiber's spikes. It would matter only for connections going out of the giant fiber, which we do not use. Record it in the report as a limitation.

**Not yet verified**
- Column names of `proofread_connections_783.feather` (is a transmitter column present?).
- Whether the annotation file's `root_id` values match the 783 root-id list.
- How many connections run from LPLC2/LC4 to each giant fiber.

## 2026-11-05 — Phase 2, sub-stage 2B (download and verify)

**Done**
- `.gitignore` now ignores `connectome/data/raw/` and `__pycache__/` (checked with `git check-ignore`). `pandas` 3.1.0 and `pyarrow` 26.0.1 added to the project.
- Downloaded into `connectome/data/raw/`: `proofread_connections_783.feather` (852,022,274 bytes), `proofread_root_ids_783.npy`, `Supplemental_file1_neuron_annotations.tsv`. Both Zenodo files match their published MD5 checksums. The annotation file's SHA-256 starts `b214970b55d2fbe0` (no published checksum to compare).
- The big download was interrupted once (curl error 56, connection timed out) at 87%. I resumed it with `curl -C -` and re-verified; my first "done" marker had been written even though curl failed, so I checked the file size and checksum and did not trust the marker.

**Answers to the three open points** (release 783, numbers from inline analysis, not yet a saved script):

1. **Transmitter data is in the connection table.** Columns: `pre_pt_root_id`, `post_pt_root_id`, `neuropil`, `syn_count`, and per-connection average transmitter probabilities `gaba_avg`, `ach_avg`, `glut_avg`, `oct_avg`, `ser_avg`, `da_avg`. 16,847,997 rows (one per neuron pair per neuropil); 15,091,983 distinct neuron pairs; 54,492,922 synapses in total.
2. **Root ids line up.** 139,241 of 139,248 annotated neurons (99.99%) are in the 783 proofread list. 14 proofread ids have no annotation row.
3. **Connections into the giant fibers.** The giant fiber is cell type `DNp01` (hemibrain label "Giant Fiber").

| | Right GF | Left GF |
|---|---|---|
| Presynaptic neurons / synapses (all inputs) | 483 / 5,147 | 479 / 4,327 |
| LPLC2 → GF | 95 neurons, 622 synapses | 94 neurons, 458 synapses |
| LC4 → GF | 50 neurons, 431 synapses | 54 neurons, 374 synapses |
| LPLC2 + LC4 share of GF input synapses | 20.5% | 19.2% |
| Side of LPLC2/LC4 inputs | 100% right | 100% left |

**What this means for Gate G1**
- **Same-side input holds completely.** Every LPLC2 and LC4 neuron feeding a giant fiber sits on that fiber's own side. This supports the two-giant-fiber direction rule (decision 5).
- **The circuit is a partial model of the giant fiber.** LPLC2 and LC4 supply only about 20% of each giant fiber's input synapses. The other top inputs are other cell types (CB3707, DNp70, PVLP122b, SAD014, CL038, PVLP010, ...), which our circuit leaves out. Must be declared as a limitation.
- **Low transmitter confidence on the giant fibers:** `top_nt_conf` is 0.27 (right) and 0.32 (left), which is why their predicted transmitters disagree. Irrelevant for our readout, as noted earlier.
- **About 6–8% of LPLC2 neurons** (7 of 102 right, 14 of 108 left) do not connect to a giant fiber directly. Not an error, but the subgraph builder must handle neurons with no path.

## 2026-11-05 — Phase 2, sub-stage 2C (build the subgraph)

**Done**
- `connectome/build_subgraph.py`: small testable functions; selects LPLC2 and LC4 neurons and the two giant fibers (DNp01), collapses per-neuropil rows into one edge per neuron pair, assigns signs, writes `nodes.csv`, `edges.csv`, `summary.json` to `connectome/data/subgraph_v783/` (tracked in Git, about 100 KB).
- `tests/test_subgraph.py`: 14 tests, 13 on small synthetic tables plus one that reruns the real data and checks the 2B numbers. Whole suite: 22 passed. `ruff check` and `ruff format` clean.
- `configs/data_version.yaml`: pins the release, file sizes, MD5 and SHA-256 checksums, and the output hashes.

**The subgraph** (direct LPLC2 / LC4 → giant fiber only, as agreed): 295 nodes (2 giant fibers + 293 source neurons), 293 edges, 1,885 synapses. Right giant fiber: 145 sources, 1,053 synapses. Left giant fiber: 148 sources, 832 synapses. 100% of synapses are same-side. The 21 LPLC2 neurons with no direct edge (14 left, 7 right) are left out of the nodes; every LC4 neuron has an edge. The numbers match the 2B check exactly.

**Finding: the per-connection transmitter data disagrees with the neuron-level label.** The connection table gives, per connection, an average predicted probability for each transmitter. For our 293 edges:
- The most probable transmitter is glutamate for 144 edges (1,028 synapses, 55%), acetylcholine for 108 edges (633 synapses), dopamine for 37, GABA and serotonin for 2 each. It agrees with the neuron-level label on only 33.6% of synapses.
- It is not small-sample noise: agreement does not improve on larger edges (42% on edges of 1–2 synapses, 30% on edges of more than 10).
- The neuron-level label says acetylcholine for all 314 LPLC2 and LC4 neurons, and the annotation file's `known_nt` column backs this with experimental evidence for every one of them (source: Davis et al. 2020, TAPIN-seq).
- Per-connection probabilities are diffuse (synapse-weighted means: ach 0.30, glut 0.34, dopamine 0.20), so the top pick is often a near-tie.

**Resolution (decision 13):** signs use `known_nt` when it exists, otherwise `top_nt`. All 293 edges used `known_nt`, so all 293 are excitatory and no synapses are dropped. The per-connection numbers stay in `edges.csv` for comparison only. To be stated as a limitation: the transmitter evidence is neuron-level, and the per-connection predictions disagree with it.

**Not verified:** whether the experimental evidence (TAPIN-seq) reflects the transmitter used at the giant-fiber synapses specifically. I'm trusting the annotation file's `known_nt` and its stated source; I have not read the Davis et al. paper.

## 2026-11-07 — Phase 3, sub-stage 3A (connection strength)

**Done**
- `connectome/analyze_subgraph.py` with tests (`tests/test_analyze_subgraph.py`). Whole suite: 27 passed, ruff clean. Writes `connectome/data/subgraph_v783/analysis.json` and `notebooks/figures/subgraph_weights.png`.

**Synapses per source neuron** (one connection = one neuron pair):

| Giant fiber | Source | Neurons | Synapses | Mean | Median | Range | Top 10% of neurons hold |
|---|---|---|---|---|---|---|---|
| left | LC4 | 54 | 374 | 6.9 | 7 | 1–14 | 21% |
| left | LPLC2 | 94 | 458 | 4.9 | 4 | 1–15 | 27% |
| right | LC4 | 50 | 431 | 8.6 | 8 | 3–16 | 17% |
| right | LPLC2 | 95 | 622 | 6.6 | 7 | 1–16 | 22% |

The input is spread across many neurons; no small group dominates (the strongest 10% of neurons hold only 17–27% of the synapses). This suits a population circuit.

**Finding 1 — a left/right asymmetry.** The right giant fiber receives 1,053 synapses from our sources, the left only 832 (27% more on the right). Connections are also stronger on the right (mean 6.6 and 8.6 synapses against 4.9 and 6.9). With one global scale, a perfectly symmetric looming stimulus would drive the right giant fiber harder, so it would tend to fire first. Our dodge-direction rule (decision 5: the first giant fiber to fire gives the threat side) would then be biased towards one side. The shuffle control keeps degrees, so it keeps this asymmetry too. **Needs a decision before Phase 6 (open item, see decisions_log 14).**

**Finding 2 — weak connections.** FlyWire's own Codex tables leave out weak connections; ours (the Zenodo table) includes everything. If connections under 5 synapses were dropped, the left giant fiber would keep only 77 of 148 source neurons (52%, and 76% of synapses); the right would keep 111 of 145 (77%, and 92% of synapses). That would also deepen the left/right asymmetry. **Needs a decision (open item, see decisions_log 15).**

**Next**
- 3B: can each neuron's receptive field (where in the visual field it looks) be recovered from the data?
- 3C: Gate G1 write-up and decision.

## 2026-11-07 — housekeeping after the move to `docs/`

**Done**
- Checked the new layout. Pavan moved documents 01-09 into `docs/` and committed Phase 3A; the planning documents 01-07, `CLAUDE.md`, the abstract and the original deck are kept out of Git on purpose.
- Fixed paths and stale text: `.gitignore` (stale root entry and trailing spaces), `CLAUDE.md` (rewritten: new paths, commit-message rule, current state), `docs/03`, `docs/07`, `docs/08`, `configs/prereg.yaml`, both logs.
- Found a compiled `.pyc` file tracked in Git (decisions_log 18); Pavan to remove it from tracking.

**Next**
- 3B: can each neuron's receptive field be recovered from the data? (done below)

## 2026-11-07 — Phase 3, sub-stage 3B (receptive fields)

**Question:** can each LPLC2 / LC4 neuron's receptive-field position (where in the visual field it looks) be recovered from the data? Their dendrites sit in the lobula (LO) and lobula plate (LOP), which are retinotopic layers, so the centre of a neuron's input synapses there is a proxy for where it looks.

**Answer: yes, from synapse positions. Not from the annotation file.**
- **Annotation positions are no use.** In `nodes.csv`, `pos` and `soma` points fall in a tight cluster (about 25 x 13 x 6 micrometres, with the usual 4 x 4 x 40 nm voxel assumption): the cell-body patch, not the dendrites. I first got a misleading "flat sheet" result by running the principal-component test in raw voxel units; redoing it in physical units removed it.
- **The input synapses are in the right place.** From the connection table, each source neuron has a median of 1,003 input synapses (lower bound), about 90% of them in LO/LOP.
- **The synapse table has what is needed** (`flywire_synapses_783.feather`, 9.49 GB, 1,985 batches of 65,536 rows, with a 3D position and a neuropil for every postsynaptic site), but it is **shuffled**: every sampled batch has the same neuropil mix and a wide spread of neuron ids. A single neuron's rows cannot be fetched, but any random subset of batches is an unbiased sample for every neuron.
- **Method** (`connectome/probe_receptive_fields.py`, tested): read a random subset of batches with HTTP range requests, keep rows of our 293 source neurons in LO/LOP, take per-neuron centroids.
- **Probe result** (random 40 of 1,985 batches, about 2%, 192 MB, 98 s): every one of the 293 neurons has lobula sites (median 10, 5th percentile 3). Two independent halves of the sample agree on a neuron's centre to a median of 5.2 um, while neuron centres differ by 20-38 um across the lobula (std in x and y), so the differences are 4-7 times the sampling error even at 2%. The plot (`notebooks/figures/receptive_field_probe.png`) shows each lobula filled by a patch of about 100 x 140 um, with the right lobula a mirror image of the left.

**Mistake caught:** my first run assumed the synapse table is in 4 x 4 x 40 nm voxels, which gave impossible z spreads (570-760 um). Checked against the annotation positions: the table is in nanometres on all axes (about 4x in x, about 40-60x in z). Corrected in the code and tests; the earlier numbers are discarded.

**Still to do (not a blocker for G1):**
1. **Bigger sample.** At 2% only 129 of 293 neurons have at least 5 sites in each half. A 15% sample (about 300 batches, 1.5 GB, roughly 12 minutes at the 2 MB/s seen with 4 parallel readers) should give about 75 sites per neuron. Planned for Phase 5.4.
2. **Angular calibration.** Centroids give each neuron's position in the lobula, not a visual-field angle. Turning one into the other needs the orientation of the retinotopic axes (which direction in the lobula is "up" or "forward"). Fallback if that proves too hard: tile the neurons evenly over the visual field, using published receptive-field sizes (needs citations).

**Tests:** 6 new tests for the pure functions (the network reader is not unit-tested, since it needs the 9.5 GB remote file). Whole suite: 33 passed. `ruff check` and `ruff format --check` clean.

**Next**
- 3C: Gate G1 write-up and decision.

## 2026-11-07 — Phase 3, sub-stage 3C (Gate G1 report)

**Done**
- `connectome/asymmetry_check.py` (run as `.venv/bin/python -m connectome.asymmetry_check`) with 3 tests; writes `connectome/data/subgraph_v783/asymmetry.json`. Whole suite: 36 passed; ruff clean.
- `docs/10_gate_g1_report.md`: the Gate G1 write-up (criteria against evidence, findings, decisions, draft limitations).
- `configs/prereg.yaml`: proposed rule for the left/right asymmetry added (marked proposed).

**New evidence on the left/right asymmetry** (decisions_log 14):
- The right giant fiber gets more input from every kind of neuron: LC4 1.15x, LPLC2 1.36x, all other neurons 1.17x (right over left). So it is partly a property of the giant fiber, not only of LPLC2 / LC4.
- Left source neurons have fewer total input synapses (median LC4 1,207 against 1,382; LPLC2 765 against 996), which could be tracing completeness or biology; the data cannot tell which.
- The LPLC2 to giant-fiber gap (about 26%) is larger than LPLC2's overall output gap (about 8%).

**Gate G1 verdict (recommended): PASS**, pending Pavan's answers to decisions 13, 14, 15 and 19 (and housekeeping item 18). Not yet tested: whether the circuit fires the giant fiber selectively for looming (Gate G2, Phase 6).

**Next**
- Phase 4 (LIF core), after Pavan confirms G1.

## 2026-11-07 — Gate G1 closed; Phase 4, sub-stage 4A (LIF neuron and synapse)

**Gate G1:** Pavan said "proceed", taken as approval of the report's recommendations: verdict PASS, decisions 13, 14, 15 and 19 as recommended (`decisions_log.md` updated). Still for Pavan: `git rm --cached -r tests/__pycache__` (18).

**Done (4.1, 4.2, 4.5)**
- `configs/lif_params.yaml`: fixed constants with sources. Values taken from Shiu et al. 2024 and checked against the authors' code (`philshiu/Drosophila_brain_model`, `model.py`): rest/reset -52 mV, threshold -45 mV, membrane tau 20 ms, synaptic tau 5 ms, refractory 2.2 ms, delay 1.8 ms, 0.275 mV per synapse. The last is a placeholder for our one global scale (tuned in Phase 6). Nothing tuned.
- `fly/lif.py`: `LIFParams`/`load_params`, `transmitter_sign`, `synaptic_matrix` (weight = sign x synapse count x scale), `LIFNetwork.step` (Euler, dt 0.1 ms, refractory period, synaptic delay as a ring buffer). Generic: no fly code in it.
- `tests/test_lif.py` (9 tests): constants match the source; constant drive of 10 mV fires at the analytic rate within 5%; drive below threshold never fires; no inter-spike gap under 2.2 ms; sign follows the transmitter (unknown transmitter raises); weight doubles with count; excitatory input depolarises and inhibitory input hyperpolarises the target; input arrives exactly 18 steps (1.8 ms) after the spike; reset restores the state.
- `configs/prereg.yaml`: `lif_constants` and `receptive_fields` filled in; asymmetry rule marked approved.

**Checks:** whole suite 45 passed; `ruff check` and `ruff format` clean.

**Limits to remember:** `i_ext` (direct input in mV) is our addition for tests and the stimulus drive. The synaptic current is a single exponential decay, as in the source code, not a true alpha function.

**Next:** 4B: spike recording (4.3) and the network runner with an input schedule (4.4), tested on a toy 3-neuron graph.

## 2026-11-07 — Phase 4, sub-stage 4B (spike recording and network runner)

**Done (4.3, 4.4)**
- `fly/lif.py`: `SpikeRecord` (every spike as step and neuron index; times in ms, per-neuron counts, first-spike time, save and load as `.npz`), `run_network(net, n_steps, schedule, watch)` (resets, runs, returns the record and optional voltage traces; the schedule is an array `[steps, neurons]`, a function of the step, or none) and `run_graph(node_ids, edges, scale, n_steps, schedule)` (builds the weight matrix and runs).
- `tests/test_lif.py`: now 14 tests. New: toy 3-neuron graph (driven neuron fires, its target fires after it, the inhibited neuron never fires and drops below rest); no input gives no spikes; schedule as array equals schedule as function; two runs of the same network give identical spikes; spike record round-trips through a file.
- `fly/demo_lif.py` (added after 4A): a runnable look at the 3-neuron chain.

**Checks:** whole suite 50 passed; ruff clean.

**Phase 4 acceptance:** all tests pass; no parameter tuned against looming data. Met. The runner handles the 295-node subgraph only as a dense matrix (295 x 295), which is fine at this size.

**Next:** Phase 5, stimuli and the Reichardt front end. 5.1 first: synthetic looming, passing and receding dots with exact time-to-collision.

## 2026-11-07 — Phase 5, sub-stage 5.1 (synthetic stimuli)

**Done**
- `sim/stimuli.py`: analytic dark-sphere stimuli seen by a pinhole camera with the simulator's settings (60 degree field of view, 128 x 128, 30 fps). `make_looming`, `make_passing`, `make_receding`, and `make_stimulus(kind, seed)` (random draw from the documented `RANGES`, same seed gives the same stimulus). Each `Stimulus` carries frames, times, exact TTC per frame (nan unless looming), disc radius and centre in pixels. Impact is defined as the sphere's nearest surface reaching the camera plane, so TTC = (z - radius) / speed. The outline is drawn as a disc of radius f R / sqrt(z^2 - R^2), anti-aliased (exact on the optical axis, a small approximation off-axis).
- `tests/test_stimuli.py` (12 tests): TTC counts down exactly one frame at a time and ends within one frame of impact; apparent size follows the geometry; the classic estimate radius / (d radius / dt) agrees with the true TTC to 8% early in a loom; rendered area matches the disc to 3%; passing keeps constant size, has no TTC and crosses the view; receding shrinks; seeds are reproducible; ranges respected; unknown kind rejected.
- `notebooks/figures/synthetic_stimuli.png`: contact sheet of the three kinds (checked by eye).

**Checks:** whole suite 62 passed; ruff clean.

**Not yet decided:** how fast the real episodes' objects move relative to these ranges (the ranges are placeholders for the front-end work, not the evaluation set; the evaluation episodes come from the simulator generator in a later phase). Dark object on a bright background only; polarity variants are a robustness question for later.

**Next:** 5.2 coarse grid downsampler, then 5.3 Reichardt motion detector.

## 2026-11-07 — Phase 5, sub-stage 5.2 (coarse grid downsampler)

**Done**
- `fly/frontend.py`: `coarse_grid(frames, n=12)` area-averages [..., 128, 128] frames to [..., 12, 12] with an exact weighted averaging matrix (partial pixels weighted by overlap, so 128 to 12 works although 128 is not divisible by 12). Fixed linear map, no parameters.
- Grid choice: 12 x 12 cells of 5 degrees over the 60 degree field of view, about a fly's inter-ommatidial angle (4.5-5 degrees). **The 5 degree figure is from memory; a citation must be added before the report.** Written into `configs/prereg.yaml` as `fly.coarse_grid`.
- `tests/test_frontend.py` (8 tests): shapes for a frame and a stack; matrix rows sum to 1; mean intensity preserved; constant image stays constant; equals a plain block average when sizes divide (128 to 16); a dark corner lands in the right cell; a growing looming dot darkens more of the grid; linear (no learned parameters).

**Checks:** whole suite 70 passed; ruff clean.

**Declared simplification:** the pinhole image is not equal-angle per pixel (about 25% stretch at 30 degrees from the centre); the 12 x 12 cells are treated as equal.

**Next:** 5.3 Reichardt-style ON/OFF motion detector on the grid, tested on a bar moving in known directions.

## 2026-11-07 — Phase 5, sub-stage 5.3 (Reichardt motion detector)

**Done**
- `fly/frontend.py`: `on_off` (frame-to-frame change split into ON = brightening and OFF = darkening, like T4 / T5), `low_pass` (first-order delay filter), `reichardt(grid)` -> `[T, 2 polarities, 4 directions (right, left, down, up), 12, 12]`. Correlator per neighbouring cell pair: delayed(a) x b - a x delayed(b), separately in ON and OFF; positive and negative halves give the two opposite directions. No learned parameters.
- One chosen constant: delay filter tau = 50 ms (about 1.5 frames at 30 fps). **Chosen, not fitted and not cited**; recorded as such in the code.
- `sim/stimuli.py`: `moving_bar(direction, speed, width, dark)` test pattern.
- `tests/test_frontend.py`: now 22 tests. New: a dark and a bright bar moving in each of the 4 directions gives its largest energy in the correct direction in both ON and OFF (16 cases); static image gives exactly zero; full-field flicker gives zero; ON/OFF split; low-pass step response; a centred looming dot gives outward motion in all four halves; **control:** the same bar with its frames shuffled in time gives no clear direction (right/left ratio 1.11 ON, 0.94 OFF).

**Measured (not just asserted):** bars give energy only in their true direction (opposite direction exactly 0 for a single bar). Looming dot: rightward >> leftward on the right half and the reverse on the left half.

**Checks:** whole suite 84 passed; ruff clean.

**Limits:** ON/OFF uses a plain frame difference (no adaptation); the detector only compares nearest neighbours (5 degrees apart), so very fast motion (more than one cell per frame, about 150 degrees/s) may alias. Feeding LC4 the same motion signal as LPLC2 is a declared simplification (locked decision 11).

**Next:** 5.4 receptive-field mapping per LPLC2 / LC4 neuron (larger synapse sample and the angular calibration), then 5.5 front-end response plots.

## 2026-11-07 — Phase 5, sub-stage 5.4 (receptive-field mapping)

**Done**
- **Larger synapse sample:** `connectome/probe_receptive_fields.py` got a `--tag` option so the new run does not overwrite the pinned G1 probe. Ran `--batches 300 --seed 0 --tag sample15`: 300 of 1,985 batches (about 15%), 1,435 MB in 563 s, 43,740 rows kept. Every one of the 293 source neurons covered; median 75 lobula sites per neuron (5th percentile 33, up from a median of 10); split-half agreement 2.1 um (was 5.2 um). Log in `logs/rf_sample15.txt`; hashes in `configs/data_version.yaml`.
- **`fly/receptive_fields.py`:** per eye, projects lobula centroids onto their sheet (normal = least-spread direction; up = dorsal; back = posterior) and scales each axis (2nd to 98th percentile) to fill that eye's half of the 12 x 12 grid. Writes `connectome/data/subgraph_v783/receptive_fields.csv` (293 neurons: grid row and column, azimuth and elevation in degrees) and `notebooks/figures/receptive_fields.png`.
- **Vertical orientation checked from the data:** the median annotation position of dorsal cell classes (endocrine, central) has small FlyWire y and the neck-end classes (motor, descending, ascending) large y, so y grows ventrally.
- **Horizontal orientation is an assumption** (anterior lobula = frontal visual field, from the two optic chiasms each inverting the front-back axis). Flipped map pre-registered as a sensitivity check (decisions_log 22).
- `tests/test_receptive_fields.py` (6 tests) on a synthetic sheet with known layout: axes orthonormal and correctly oriented; ventral maps down and posterior maps outward; each eye stays in and fills its half; left and right mirror; flip mirrors within the eye; angles consistent with grid positions.

**Measured:**
- The lobula centroids are a thin sheet (spread about 9 um across it against 22-36 um along it), and its long axis is close to the brain's dorsal-ventral axis.
- Stability: between the 2% and 15% samples, a neuron's grid position moves by a median of 0.22 cells (about 1 degree; 90th percentile 0.45, max 0.84). Median distance to the nearest other neuron is 0.41 cells, so the fine order of close neighbours can change, but receptive fields will be several cells wide.
- Tiling: LPLC2 and LC4 spread evenly over each half; means and spreads per cell type match across sides.

**Checks:** whole suite 90 passed; ruff clean.

**Limits:** horizontal orientation assumed (sensitivity check planned); each eye's ~160 degree field squeezed into 30 x 60 degrees; points beyond the 2nd/98th percentile are clipped to the grid edge; receptive-field size not yet chosen (Phase 6).

**Next:** 5.5 front-end responses for the three stimulus types, saved and plotted.

## 2026-11-07 — Phase 5, sub-stage 5.5 (front-end responses); Phase 5 complete

**Done**
- `fly/frontend_report.py`: runs 5 random stimuli of each kind through coarse grid -> Reichardt, saves per-frame `total` motion energy and an `expansion` index (outward minus inward motion relative to the image centre; a preview only, LPLC2's own radial computation is wired in Phase 6) to `logs/frontend_responses.csv`, and draws `notebooks/figures/frontend_responses.png` (grid frames with net-motion arrows at one fixed scale, plus expansion over time).
- `tests/test_frontend_report.py` (2 tests): sign of the expansion index on hand-made motion; every looming stimulus peaks more than 10x higher than any passing or receding one. `tests/test_stimuli.py`: new test that random looming objects are on a collision course.

**Bug found and fixed:** random "looming" stimuli could have a sideways offset bigger than the sphere's radius, so the sphere missed the camera and drifted out of view (seeds 2 and 3 peaked weakly for that reason). Now the offset is drawn inside a disc of 0.8 x radius (`COLLISION_OFFSET_FRACTION`). Recorded in decisions_log 23.

**Measured (5 seeds per kind):**
- Peak expansion: looming 1.8 to 3.8; passing at most 0.055; receding at most 0.000 (its minimum is slightly negative, as expected for inward motion).
- **Expansion only appears late:** it first exceeds 0.05 at TTC 0.28 to 0.43 s, when the object is about 10-15 degrees wide (2-3 grid cells). Before that the object is smaller than a few 5-degree cells and its growth is invisible to the grid.

**Why this matters (risk to the hypothesis, to discuss at Gate G2):** a CNN that sees the full 128 x 128 frames can in principle notice growth earlier than a 12 x 12 grid. The fly's coarse eye is real biology, and the fly's escape is also late (it relies on speed, not early warning), but for our "early warning" metric the grid resolution may cap the fly circuit's TTC at trigger. This is a property of locked decision 8 (coarse fly-like grid), not something to tune away. Report it either way.

**Checks:** whole suite 93 passed; ruff clean.

**Phase 5 acceptance:** motion detector gives the correct direction on known test patterns (5.3); the front end has no learned parameters. Met.

**Next:** Phase 6, circuit assembly and calibration: front end -> LPLC2 / LC4 inputs (receptive-field size to choose from published values) -> left and right giant fibers; tune the one global scale on the calibration set; then Gate G2 (is the giant fiber selective for looming?).

## 2026-11-07 — Phase 6, sub-stage 6.1 (circuit assembly)

**Done**
- `fly/circuit.py`: `load_circuit` (295 nodes from the subgraph, receptive-field kernels, signed synapse-count matrix, optional pre-registered horizontal flip), `source_drive` (motion inside each receptive field -> input in mV), `run(circuit, frames, input_gain)` -> spike record, trigger time (first giant-fiber spike), threat side, spike counts. Synapse weight fixed at 0.275 mV per synapse; the one tuned number is `input_gain` (decisions_log 25, approved by Pavan). Fixed assembly choices in decisions_log 24.
- `notebooks/figures/circuit_raster.png`: spike raster for one looming stimulus (object 0.16 m left of centre): left-eye LPLC2 and LC4 fire first, the left giant fiber triggers 179 ms before impact, so the drone would dodge right. Gain 10 is a placeholder, not calibrated.
- `tests/test_circuit.py` (8 tests): neuron counts; weights (1,885 synapses, all excitatory, 0.275 mV); LPLC2 kernel outward minus inward, LC4 outward only; no motion gives no spikes; a looming object on the left triggers the left giant fiber before impact, on the right the right one; a passing object does not trigger at the same gain; horizontal flip keeps each eye in its half.
- **Bug caught by a test and fixed:** the flip used the column to decide which eye a neuron belongs to, so a left-eye neuron exactly on the centre line went to the far right edge. Now it uses the neuron's side.

**Exploration that led to decisions_log 25** (seeds 100-103, now excluded from calibration and testing): see that entry.

**Checks:** whole suite 101 passed; ruff clean. One stimulus takes about 1 s to simulate.

**Next:** 6.2 calibration set (about 30 stimuli, separate seeds written into prereg) and 6.3 tuning the input gain with a calibration curve.

## 2026-11-07 — Phase 6, sub-stages 6.2 and 6.3 (calibration set and tuning the input gain)

**Done**
- **6.2:** written into `configs/prereg.yaml` (`fly.synthetic_calibration`) **before any calibration run**: calibration seeds 1000-1009 for each kind (30 stimuli), held-out seeds 2000-2049 per kind (6.5 only), excluded seeds (0-4, 100-103: already looked at), gain grid `geomspace(1, 100, 25)`, and the choice rule (middle of the longest run of gains with the best hits minus false alarms).
- **6.3:** `fly/calibrate.py` ran all 25 gains on the 30 stimuli (750 runs, 2 min 18 s on 12 processes). Outputs: `logs/calibration_runs.csv` (sha256 5815d9a5...), `logs/calibration_result.json`, `notebooks/figures/calibration_curve.png`.
- `tests/test_calibrate.py` (4 tests): rule picks the middle of the best plateau, prefers the longest run, settings match prereg and avoid excluded seeds, summary counts hits and false alarms.

**Result:** chosen input gain **5.6234** (grid gains 2.15 to 14.68 all score 10/10 hits, 0/20 false alarms; the rule takes the middle).
- At the chosen gain: 10/10 looms trigger; 0/10 passing, 0/10 receding; TTC at trigger 89-226 ms (median 137 ms).
- Side: 9/10 correct. The one "wrong" side is seed 1000, whose object is 3 mm off-centre (effectively head-on, which the protocol scores as correct for either side).
- Above gain 14.7 false alarms start (passing seeds 1000, 1001, 1002, 1006 and receding seed 1000 at the highest gains). Below 2.15 looms are missed.
- Trade-off visible in the curve: higher gain gives earlier warning (median 200 ms at 14.7) at the cost of being nearer the false-alarm edge. The pre-registered rule is deliberately in the middle; it is applied as written.

**Open (not decided here):** this calibration uses the synthetic stimuli. The project's fly budget is 30 calibration *episodes* from the simulator generator (Phase 8). Whether the gain is re-calibrated on simulator episodes then (same rule, same 30-episode budget) needs Pavan's decision before evaluation.

**Checks:** whole suite 105 passed; ruff clean.

**Next:** 6.4 freeze the gain (Pavan confirms), then 6.5 held-out check and Gate G2.

## 2026-11-07 — Phase 6, sub-stages 6.4 and 6.5; Gate G2

**6.4 Freeze:** input gain frozen at 5.623413251903491 (Pavan confirmed). Hashes of `logs/calibration_result.json` and of the circuit code, front end, LIF code, LIF constants and receptive-field map written into `configs/prereg.yaml` (`fly.input_gain_frozen`). Pavan also approved re-calibrating once on 30 simulator episodes with the same rule in Phase 8 (decisions_log 26).

**Before the held-out run**, written into prereg: head-on scoring (side scored only when |x| >= 0.02 m), Wilson 95% intervals, the G2 pass rule (hit-rate lower bound >= 0.8 and false-alarm upper bound <= 0.2; proposed by Claude), and the symmetry check (40 looms with x = 0 exactly, seeds 3000-3039).

**6.5 Held-out run:** `fly/heldout.py` (150 held-out stimuli, seeds 2000-2049 per kind, checked disjoint from calibration and excluded seeds; 43 s). Outputs `logs/heldout_runs.csv`, `logs/symmetry_runs.csv`, `logs/gate_g2_result.json`, `notebooks/figures/heldout_results.png`. `tests/test_heldout.py` (3 tests).

| Held-out result | Value | 95% interval |
|---|---|---|
| Looming that trigger | 50 / 50 | 0.93-1.00 |
| Passing that trigger | 0 / 50 | 0.00-0.07 |
| Receding that trigger | 0 / 50 | 0.00-0.07 |
| All non-looming | 0 / 100 | 0.00-0.04 |
| TTC at trigger | median 185 ms (10th-90th percentile 129-232, range 91-259) | |
| Correct side (off-centre by >= 2 cm) | 45 / 46 | 0.89-1.00 |

**Gate G2 (by the pre-registered rule): PASS.** Caveat: these are synthetic stimuli (one dark sphere, plain background), much easier than simulator episodes.

**Symmetry check (decisions_log 14): the switch rule fired.** On 40 exactly centred looms, all triggered; the right giant fiber fired first on 15 (37.5%; Wilson 95% interval 24-53%, which includes 50%). The pre-registered rule (switch to per-side gains if outside 40-60%) uses the point estimate, so it fires.
- Direction of the bias is the opposite of the G1 worry: the **left** fires first more often, although the right giant fiber has 27% more input synapses. Reason found: the left eye's neurons get more total drive (5,737 against 4,826 on seed 3000; median source spikes 617 left against 496 right; left eye has 148 sources against 145, and their receptive-field placement differs).
- The gap is small in time: median 5.1 ms between the two giant fibers; 10 of 40 trials within 2 ms.
- Practical effect is small: off-centre objects get the correct side 45/46, and head-on objects count as correct either way.
- **Not yet acted on.** Applying the rule adds a second tuned number; waiting for Pavan.

**Checks:** whole suite 108 passed; ruff clean.

## 2026-11-09 — Phase 6, sub-stage 6.5b (per-side input gain, symmetry rule applied)

**Decision:** Pavan chose to follow the pre-registered symmetry rule (decisions_log 27).

**Done**
- Written into prereg before the run: left = g / a, right = g x a (geometric mean stays at the frozen 5.6234), a on `geomspace(1/1.3, 1.3, 21)`, tuned on 40 fresh centred looms (seeds 4000-4039), rule = right-first share closest to 0.5, ties to a closest to 1.
- `fly/circuit.py`: `input_gain` may now be a per-side dict. `fly/side_gain.py` runs the tuning and the re-checks (3 min 56 s). Outputs `logs/side_gain_result.json`, `logs/side_gain_symmetry_runs.csv`, `logs/side_gain_heldout_runs.csv`. Frozen values and result hash in prereg.
- `tests/test_side_gain.py` (3 tests): geometric mean kept; choice rule incl. ties; each eye scaled separately.

**Result:** a = 1.0266, left gain 5.4778, right gain 5.7729.
- Tuning curve: right-first share 0% at a <= 0.92, 37.5% at a = 1, 60% at a = 1.027, 100% at a >= 1.20. The direction balance is very sensitive: a 2.7% tilt moves it by more than 20 points.
- Independent re-check (symmetry seeds 3000-3039): right first 21/40 = 52.5% (95% interval 37-67%).
- Held-out re-check with the split gains: 50/50 looms, 0/100 false alarms, median TTC 189 ms, side 45/46. Unchanged in substance.

**Checks:** whole suite 111 passed; ruff clean.

**Next:** Phase 7, shuffled-wiring control (degree-preserving rewiring, at least 20 seeds) run through the same frozen setup.

## 2026-11-09 — Phase 7, sub-stage 7.1 (degree-preserving rewire, Gate G3 check)

**Done**
- `fly/shuffle.py`: `rewire(edges, seed)` permutes the edge targets across edges (configuration model; a draw with a duplicate edge or self-connection is redrawn). Every edge keeps its synapse count and its presynaptic neuron's transmitter. `preserved()` lists the ten properties the shuffle must keep. `shuffled_circuit(seed)` is the real circuit with only the weight matrix replaced (same neurons, receptive fields, front end, gains). `main()` writes `logs/shuffle_wiring_summary.csv` for seeds 0-19.
- `tests/test_shuffle.py` (25 tests): all ten properties hold for each of the 20 seeds (out- and in-degree of every neuron, each neuron's output synapses, total synapses, the set of synapse counts, sign counts, transmitter per neuron, no duplicates, no self-edges, edge count); the wiring changes and depends on the seed; the check catches a broken shuffle; a dense toy graph shows the redraw works; the shuffled circuit differs from the real one only in its weights.

**Gate G3 (control fair?): PASS.** The shuffled circuits share every listed property with the real one; only who connects to whom changes.

**Finding: what the shuffle can test on this circuit.** In the real circuit every one of the 293 sources has exactly one connection, to the giant fiber on its own side (148 left, 145 right; 100% same side). A degree-preserving rewire can therefore only change which giant fiber each source drives. Across the 20 shuffles, 43-54% of edges stay on their own side (about half, as expected), and the giant fibers' input synapses become nearly equal (880-1,005 against the real 832 left / 1,053 right). Expected consequence: the shuffle mainly tests the left/right routing (dodge side). Trigger timing may change little, since each giant fiber still collects about half of all looming drive. This is a limit of the locked control on this circuit, recorded before any shuffled run.

**Cost check:** one stimulus through the circuit takes about 1.1 s, so a full re-calibration per shuffle (about 1,350 runs on 12 workers) takes about 2 minutes, and 20 shuffles about 40 minutes.

**Checks:** whole suite 136 passed; ruff clean.

**Next:** 7.2, running the 20 shuffles. One decision first: do the shuffles reuse the real circuit's frozen gains, or each go through the same calibration procedure?

## 2026-11-09 — Phase 7, sub-stage 7.2 (20 shuffled circuits, same tuning procedure)

**Decision:** each shuffle gets the real circuit's tuning procedure (decisions_log 29). Procedure, metrics, ranking and the expected outcome written into `configs/prereg.yaml` (shuffle.synthetic_check) before any shuffled circuit was run.

**Done**
- `fly/shuffle_eval.py`: per shuffle, gain calibration (same seeds, grid, rule), symmetry check, per-side split where the check fires, held-out set; plus every shuffle at the real circuit's frozen gains. `compare()` ranks the real circuit (ties count half) with a one-sided permutation p-value.
- `tests/test_shuffle_eval.py` (4 tests). Smoke test on wiring seed 99 (outside the set).
- Outputs: `logs/shuffle_calibration_runs.csv`, `logs/shuffle_heldout_runs.csv`, `logs/shuffle_per_seed.csv`, `logs/shuffle_result.json` (sha in prereg), `logs/shuffle_eval_stdout.txt`.
- Runtime 1 h 45 min for 33,240 circuit runs (about 2.3 s per run per worker with 12 in parallel, double the single-run time). A first attempt was killed when the session closed and saved nothing; the rerun was started detached.

**Results (held-out synthetic set; real circuit vs 20 shuffles, each shuffle tuned by the same procedure)**

| Metric | Real | Shuffles mean ± SD (min-max) | Real beats | p (one-sided) |
|---|---|---|---|---|
| Correct dodge side (off-centre looms) | 97.8% (45/46) | 47.1% ± 15.8 (15-76%) | 100% | 0.048 |
| Median warning before impact | 189 ms | 174 ± 6 ms (166-189) | 95% | 0.095 |
| Looms caught | 100% | 100% for all | tie | 1.0 |
| False alarms | 0% | 0% for all | tie | 1.0 |

- Secondary (shuffles at the real circuit's frozen gains): side 48% ± 16 (real beats 100%, p = 0.048); warning 171 ± 2 ms (167-175; real beats 100%, p = 0.048).
- 20 shuffles is the smallest p possible = 1/21 = 0.048. More shuffles would allow a smaller p.
- As expected beforehand, the wiring matters most for the dodge side: the shuffles are at chance. Unexpected: the real wiring also warns about 15 ms earlier on average. One shuffle (seed 7) is level with it after tuning (0.15 ms ahead; corrected 15 Nov from "matched"), so the timing result does not reach p < 0.05 in the main analysis.
- Gains chosen: 15 shuffles got the same gain as the real circuit (5.62), 5 got 6.81. The symmetry rule fired for 13 of 20 (the real circuit's also fired).
- Caveat: synthetic stimuli only; detection is at ceiling for every circuit, so only side and timing can separate them here.

**Checks:** shuffle tests 29 passed; ruff clean.

**Next:** 7.3, histogram figure of the shuffled results with the real circuit marked.

## 2026-11-15 — Phase 7, sub-stage 7.3 (shuffle histogram figure, report corrections)

**Done**
- `fly/shuffle_figure.py` draws `notebooks/figures/shuffle_histogram.png` from the saved logs only (no circuit run): two panels (dodge side, warning time), the 20 shuffles as grey bars, the real circuit as a blue line, chance marked at 50%, "beats N of 20 (p)" in each title. `tests/test_shuffle_figure.py` (1 smoke test, writes to a temporary folder).
- `docs/11_shuffle_control_report.md`: figure added, and three corrections from a review of the 7.2 results:
  1. **Warning time in the main analysis mostly follows the chosen gain.** The 5 shuffles tuned to gain 6.81 are exactly those at 180-189 ms; the 15 at 5.62 are at 166-175 ms. The equal-gain comparison (all 20 slower by 14-22 ms) is the cleaner timing test.
  2. **The left/right split is a weak lever on shuffled wiring.** 7 of the 13 split shuffles were still outside 40-60% on the re-check; 4 chose a grid-edge value. Spot check on seed 0 (40 centred looms): trigger times change on 39/40 trials, but right-first moves only from 10% to 17.5% across the whole grid. Not a bug: in a shuffle each giant fiber pools both eyes. The "own best shot" wording was softened; the side result is unaffected (the frozen-gain run agrees).
  3. Seed 7 is "level with" the real circuit (0.15 ms ahead), not "matches".
  Also noted: the single-gain symmetry and split-tuning runs of 7.2 were not saved to disk.

**Checks:** whole suite 141 passed; ruff clean.

**Next:** 7.4, the Phase II "what we've built so far" summary.

## 2026-11-15 — Phase 7, sub-stage 7.4 (Phase II artifact: demo clip, figures, one-page summary)

**Done**
- `demo/phase2_demo.py`: demo clip of one looming object through the real circuit and one shuffled circuit side by side (camera view, every LPLC2/LC4 spike, both giant fibers, trigger and implied dodge), 3x slower than real time. Selection rule: first off-centre held-out loom (seed 2000), first wiring seed (0). Honest note: the logged outcomes for this pair had already been printed when the rule was written, so it is a simple rule, not a blind one; the docstring and the on-screen footer say only what the rule is. Both runs are asserted against the saved logs before drawing (real: left at 169 ms; shuffle 0: right at 144 ms, so its dodge would go into the object). Totals shown on screen, read from the logs: real 45/46, this shuffle 35/46 (the best of the 20), 20 shuffles 47%. Outputs `notebooks/figures/phase2_demo.mp4` (0.2 MB), `phase2_demo.gif` (0.4 MB), `phase2_demo_final.png`. `tests/test_phase2_demo.py` (1 test: log check plus a 3-frame render to a temporary folder).
- `notebooks/figures/heldout_results_split.png`: the held-out figure redrawn from the per-side-gain runs (median 189 ms), so the summary's numbers and figures agree. The older `heldout_results.png` (single gain, 185 ms) is kept as the 6.5 record.
- `docs/12_phase2_summary.md`: summary for the supervisor (about one page of text plus three figures). Covers what is built, the Gate G2 and shuffle results, what the results do and do not show (dodge side follows the real same-side routing; timing only suggestive; detection at ceiling; synthetic only; LPLC2/LC4 are about 20% of the giant fiber's input; the 12 x 12 grid risk against a CNN), and what is not built yet.
- Not reused: `circuit_raster.png` (its title still says "placeholder before calibration"; `fly/circuit.py` is hashed in prereg, so the demo draws its own raster instead).

**Checks:** whole suite 142 passed; ruff clean.

**Phase 7 complete.** Next: Phase 8, simulator episode generator and pre-registration (Gate G4).

## 2026-11-15 — Phase 8, sub-stage 8.1 (scripted simulator episode generator)

**Done**
- `sim/episodes.py` (generator version `episodes-1`): one dark sphere per episode on a straight line at constant speed, filmed by the drone's own camera in gym-pybullet-drones (60 degree view, 128 x 128, 30 fps, greyscale by ITU-R BT.601 luma). Two parts:
  - `plan_episode(kind, seed)`: numpy only. Draws size, speed, timing and the direction the object comes from (azimuth +-25 deg, elevation +-10 deg), builds the path and computes the exact time to contact for every frame.
  - `Renderer.render(plan)`: PyBullet frames plus the object's pixel count and centroid from segmentation.
  An `Episode` has the same fields as a synthetic `Stimulus`, so the fly code can read it unchanged.
- Kinds draw from the same ranges of size, speed, timing and direction, so the path separates them. The redraw rules shift them slightly (mean path elevation +2.0, +1.6 and +2.6 deg for approaching, passing and receding, because downward paths are removed; mean |azimuth| 12.8, 11.3, 13.5 deg; mean radius 0.24-0.25 m and speed 2.7 m/s for all three):
  - **approaching**: the line passes within 0.8 x (object radius + drone radius) of the camera, so it hits; frames stop before contact
  - **passing**: a near miss, same approach but missing the drone by 0.3-1.0 m; frames continue 0.5 s past closest approach
  - **receding**: starts 0.5-6 m away and moves straight off
- **Impact definition** (also the Phase 9 hit rule): the object's surface reaches a 0.10 m sphere around the camera (CF2X arm 0.04 m + propeller about 0.023 m, plus margin).
- **Side labels: an open problem, found by a check.** Each episode stores two side labels:
  - `image_side_start`: where the object first appears
  - `path_side`: which side of the drone the path hits, so a sidestep away from it increases the miss distance

  On 500 approaching plans they **disagree on 251** (about half), and the object's image crosses the centre line before contact on 159. The reason: each path is aimed at a random point on the drone, independent of the direction it comes from. The synthetic set did not have this, because there the object moved parallel to the camera axis. **The rule for which side counts as correct is left open** (prereg `episodes.threat_side`) and must be decided with the off-centre threshold in 8.2, before any model runs. The median lateral offset is 0.10 m; 24% are within 0.05 m of centre.
- Ranges and rules written into `configs/prereg.yaml` (episodes.*), marked PROPOSED until Gate G4. `notebooks/figures/sim_episodes.png`: one episode of each kind.
- `tests/test_episodes.py` (21 tests):
  - contact time against 10 microsecond time stepping
  - TTC counts down exactly one frame at a time; no frame at or after contact
  - constant bearing when aimed at the eye; drift bounded by the aim-offset angle otherwise
  - passing never touches and misses by the specified margin; receding always moves away
  - every start in view (300 draws per kind); no path touches the floor
  - both side labels agree with the image and the path geometry; plans reproducible
  - rendered centroid within 2 px and area within 20% of the geometry
  - rendering deterministic, including a fresh renderer against one that rendered another size first (parallel rendering in 8.4)

**Checks made while building**
- **Shadow:** no shadow is drawn. With and without the sphere, only the sphere's own pixels change (1 stray edge pixel).
- **Render speed:** about 65 ms per frame (segmentation on or off), so about 4.5 s per episode. Caching (8.4) and parallel rendering will be needed for the 1,000-episode pool.
- **Two problems found and fixed before freezing:**
  1. Downward paths sank the sphere into the floor (48/300 approaching, 41 passing, 87 receding draws). Every path is now redrawn unless the sphere stays 5 cm above the floor.
  2. Receding objects all started close (0.8-2.5 m against 2.7-11.9 m for the others), so starting size alone would have given them away. The receding start range was widened to 0.5-6 m; start distances now overlap (0.8-6.4 m against 2.7-11.9 m).
- **Episode lengths (300 plans per kind):** approaching 46-90 frames (median 65), passing 61-105 (81), receding 46-90 (66). Starting angular size: approaching 1.2-12 deg, passing 1.1-13 deg, receding 2.3-45 deg.

**Not done on purpose:** no model, the fly circuit included, has been run on a simulator episode. That waits until the episode values are frozen (Gate G4), as with the synthetic sets.

- **Cache key note for 8.4:** the output changed twice under version `episodes-1` (receding range, floor rule), and the draws depend on the prereg ranges. The cache key must therefore include a hash of prereg's `episodes` block as well as the version string.

**Checks:** whole suite 163 passed; ruff clean.

**Next:** 8.2. First a decision for Pavan: which side counts as the correct dodge (see above), together with the off-centre / head-on split. Then 8.3 (disjoint seed sets).

## 2026-11-15 — Phase 8, sub-stage 8.2 (off-centre main set, head-on subset; side rule PROPOSED)

**Status of the side rule:** Pavan replied "continue" to the 8.1 question (option 1, score by the hit side, versus option 2, make the side an object comes from and the side it hits agree). Claude first took that as accepting the recommendation, then marked it **proposed**: "continue" did not pick an option, and the checks below change the trade-off. Nothing has been run on simulator episodes, so either option is still open.

**Done**
- `sim/episodes.py`:
  - `subset_of(plan)` classifies an approaching episode by where its path hits the drone. The measure is |lateral offset| / (object radius + drone radius): **off-centre** if >= 0.3 (main test set), **head-on** if <= 0.1 (reported separately), **between** otherwise (in neither scored set).
  - `correct_dodges(plan)`: away from the hit side (off-centre); either side (head-on); none (between).
  - `plan_episode(..., subset=...)` redraws until the episode falls in the class.
  - `subset_report()` writes `logs/episode_subsets.json`; `side_checks()` writes `logs/episode_side_checks.json`.
- **Bug fixed:** numpy treats `[0, 10]` and `[0, 10, 0]` as the same seed, so plain approaching seed 10 and off-centre seed 0 shared draws. Every random stream now has the same length `[kind, subset, seed]`. A new test checks that no draws are shared across kinds, subsets and seeds. This changes the draws of 8.1; nothing had been cached or run.
- `configs/prereg.yaml`: `threat_side: path_side` and the `subsets` thresholds, both marked PROPOSED. `angle_thresholds` replaced, because the split is by where the object hits, not the angle it comes from.
- `tests/test_episodes.py`: 26 tests (5 new: subset classes and scoring, own streams, the between class not scored, no stream collisions).

**Counts** (`logs/episode_subsets.json`; numpy only, no model):
- Natural share of approaching episodes: off-centre 53%, between 33%, head-on 14%.
- Off-centre and head-on sets are alike in size, speed and approach angle (mean radius 0.24-0.25 m, speed 2.7 m/s, |azimuth| 12-13 deg, median 67-68 frames). Hit side is left in 264/500 off-centre episodes.

**Side checks** (`logs/episode_side_checks.json`; 1,000 off-centre plans; option 2 = the 478 of them where the object comes from the side it hits):

| | Option 1 (all off-centre) | Option 2 (comes from hit side) |
|---|---|---|
| Sidestep 0.3 m away from the hit side clears | 98.8% | 98.3% |
| Sidestep 0.3 m the wrong way clears | 3.9% | 3.3% |
| Away-from-hit gives the larger miss (0.2, 0.3, 0.5 m sidesteps) | 100% | 100% |
| Object's image position on the hit side, 200 ms before impact | 75% (68% at 300 ms, 86% at 100 ms) | 100% |
| Direction the object drifts in the image gives the hit side (0.5 s window, ending 300/200/100 ms) | 100% | 100% |
| Median drift over that window, at 200 ms | 15 px (10th percentile 10 px) | 16 px |

What this means:
- **The hit-side label is a real crash outcome, not a convention.** With a sidestep around 0.3 m, dodging away from the hit side almost always clears, and dodging the wrong way almost always crashes.
- **The hit side is readable in option 1, but from motion, not position.** The drift is about 1-1.5 cells of the fly's 12 x 12 grid (one cell is about 10.7 px).
- The fly's left/right race probably follows where the expansion is (position), so option 1 may cost the fly on side accuracy, while a CNN can learn the drift. That would be a legitimate result, but it is a different task from the synthetic set and from locked decision 5's image-halves reading. Option 2 keeps the two cues in agreement.

**Checks:** whole suite 168 passed; ruff clean.

**Next:** Pavan chooses option 1 or 2 (decisions_log 32). Then 8.3, disjoint seed sets.


## 2026-11-25 — Phases 8.3–13 implementation complete (Gate G4 frozen; closed-loop, CNN/ResNet, eval & race harness built)

**Done**
- **Phase 8.3–8.5 (Gate G4):**
  - Pavan confirmed Decision 32 (Option 1: score by `path_side`).
  - `sim/seeds.py`: disjoint seed sets (`fly_calibration`, nested `cnn_training_pool`, `validation`, `shared_no_dodge_threshold_set`, `test`, `smoke_test`) saved to `logs/seed_sets.json`.
  - `sim/cache.py`: compressed `.npz` episode disk cache keyed by `GENERATOR_VERSION` + SHA-256 hash of `episodes` config (`sim/cache/` gitignored).
  - `configs/prereg.yaml`: all `tbd` fields filled and `meta.frozen: true` (`2026-11-25`).
- **Phase 9 (Closed-loop drone):**
  - `sim/closed_loop.py`: `ClosedLoopEnv` (`CtrlAviary` + `DSLPIDControl` at 240 Hz, 30 fps camera), `sidestep_target()` (0.35 m cosine ramp over 0.45 s), `StreamingFlyController`, `score_episode()`.
- **Phase 10 (CNN & ResNet-18 baselines):**
  - `models/window.py`: 6-frame sliding window extractor (`stride=3`).
  - `models/cnn.py`: `SmallCNN` + `TorchWindowController`.
  - `models/resnet_temporal.py`: `ResNet18Temporal` (frozen ResNet-18 + 1-layer GRU; offline fallback backbone for unit tests when `torchvision` is absent).
  - `models/train.py`: pre-registered grid search + 5-fold CV for budgets 10/30 + early stopping.
- **Phase 11–13 (Evaluation, robustness & race demo):**
  - `eval/threshold.py`, `eval/metrics.py`, `eval/shifts.py`, `eval/plots.py`, `eval/run_sweep.py`.
  - `demo/race_demo.py`: fixed-seed scripted race runner (`hit_drone_is_out=true`) and summary figure.

**Verification fixes (2026-11-26)**
- `sim/closed_loop.py`: fixed `StreamingFlyController.step()` to maintain stateful Reichardt `low_pass` (`self._delayed`), now matching `fly.circuit.run()` frame-by-frame; fixed `ClosedLoopEnv.run_episode()` to clear `self.body`/`self._radius` after `env.reset()` (eliminating `Remove body failed` warnings) and upgraded sidestep feedforward velocity (`SIDESTEP_M=0.45`, `SIDESTEP_DURATION_S=0.20`, `SIDESTEP_VEL_MPS=8.0`).
- `models/train.py`: replaced eager tensor concatenation with lazy `EpisodeWindowDataset` (`uint8` frame buffer + batched validation `_eval_loss`) to prevent RAM/VRAM OOM on 300–1,000 episode budgets.
- `eval/threshold.py` & `eval/run_sweep.py`: added batched `max_trigger_probs`, binary-search `find_fly_threshold_gain` on `shared_no_dodge_threshold_set` (`<= 5%` FA, applied to real and shuffled fly circuits too), and deduplicated robustness shift generation across models.
- `demo/race_demo.py`: added `record_race_video()` producing `notebooks/figures/race_demo.mp4` and `.gif` with Giant Fiber `Vm` trace overlay.

**Documentation updated (2026-11-28)**
- Added root `README.md` with project overview, architecture, verified Gate G1–G4 status, repo map, setup, and complete run instructions (tests, Phase 1–7 reproduction, `eval.run_sweep` local/Colab, `demo.race_demo`, limitations, and citations).
- Updated folder READMEs (`configs/`, `connectome/`, `sim/`, `fly/`, `models/`, `eval/`, `demo/`, `tests/`, `logs/`, `notebooks/`) and `docs/08_project_guide.md` to reflect all implemented files and current commands.

## 2026-12-01 — Review and bug fixes for Phases 8.3-13

**Fixed** (each checked by reproducing it first, on smoke-test and race seeds or made-up scores; no model was run on the test set during this review)
- Closed loop: the sidestep flipped the drone into the floor (decisions_log 34, interim fix).
- Closed loop: approaching episodes ended before contact, so a drone that did nothing could count as not crashed. Flight now continues 0.5 s past closest approach and stops at the first hit.
- Robustness: the distractor shift crashed at severity 2 and 3 on 11 of 20 real-length episodes (arguments of `make_receding` in the wrong order). A full sweep would have stopped there, after all the training.
- Thresholds: CNN thresholds were limited to a fixed list; a model with low outputs lost sensitivity and a confident one could never trigger.
- Fly TTC was credited from the frame's arrival, not the spike.
- Sweep: head-on set evaluated only for the real fly; no shuffle rank or p-value; seeds with no hit dropped from the CNN mean; results written only at the end.
- Training: small-budget model selection (decisions_log 35).
- Race demo: used an untrained or uncalibrated CNN (threshold 0.5) and the synthetic-set fly gain; the giant-fiber trace was sampled once per frame, hiding spikes.
- Cache files are written atomically; robustness heatmaps share one colour scale and include the clean baseline and false alarms.
- README's "smoke sweep" command ran on the test set; `--smoke` now uses the smoke-test episodes.

**Not fixed, open:** decisions_log 34, 36, 37. Closed-loop dodge success and crash rate are not part of `eval.run_sweep`. The committed `race_demo*` figures come from an untrained CNN and the broken sidestep: they are not results.

**Checks:** whole suite 197 passed (8 new); ruff clean.

## 2026-12-02 — Decision 37 applied (misses count as 0 ms of warning)
- `eval/metrics.py`: `ttc_mean_ms` and `ttc_ci95_ms` now cover every approaching episode (miss = 0); `ttc_mean_hits_ms` is the hits-only mean. `eval/run_sweep.py`: the special-casing of seeds with no hit is gone, since the primary metric already handles it.
- New test: a missed loom halves the mean. **Checks:** `tests/test_eval.py` 12 passed; ruff clean. Not re-run in full (nothing else touched).
- **Next:** decisions_log 36 (how the fly's evaluation gain is set), then 34 (dodge manoeuvre).

## 2026-12-06 — Decision 36 applied (fly gain set by the pre-registered simulator recalibration)
- `eval/threshold.py`: `sim_recalibrated_gain` applies the frozen calibration rule (fly.synthetic_calibration rule via `fly.calibrate.choose`, grid `geomspace(1,100,25)`) to the 30 `fly_calibration` episodes (seeds 10000–10029). `false_alarm_rate` helper extracted.
- `eval/run_sweep.py`: fly gain = recalibrated gain; falls back to the highest gain with ≤5% FA on the no-dodge set only if the recalibrated gain exceeds 5%. Writes `fly_recalibration.csv`, `fly_gain_source`, `fly_sim_recalibrated_gain` into the summary.
- Result (`logs/fly_recalibration.json`): rule chose overall gain 17.78 (per side 17.32 / 18.26), but that gain gives 23% false alarms on the no-dodge set (> 5%), so the cap rule applies and the sweep gain is the lower cap value (about 4.7 / 4.9 on the earlier smoke run; the final value comes from the full run).
- New test: `test_simulator_recalibration_uses_the_frozen_rule`.
- **Checks:** full suite 199 passed (took 19 min); ruff clean on changed files.
- **Not done:** the full sweep (still waiting on decision 34). The recalibration was run alone on its own seeds, not the sweep.

## 2026-12-06 — Decision 34 applied (dodge: slower but stable)
- Measured the CF2X sidestep with no object and no model: target 0.3-1.2 m, ramp 0.2-0.5 s, with and without a velocity feed-forward. Feed-forward: faster but overshoots 0.2-1.8 m, roll up to 180 degrees. Without: always upright; the target distance sets the speed.
- `sim/closed_loop.py`: `SIDESTEP_M` 0.45 -> 0.70 (largest target with peak roll <= 30 degrees and height within 2 cm; Claude chose that threshold after a first hover grid, for Pavan's review), ramp 0.20 s, no feed-forward. Sideways 6.3 cm at 0.3 s, 29 cm at 0.5 s after the trigger (before: 4 cm at 0.3 s).
- New `sim/dodge_profile.py` (`python -m sim.dodge_profile`) writes `logs/dodge_profile.json`: roll / height per target 0.6-1.2 m, response curve and warning needed to clear: 0% at <= 200 ms, 45% at 300 ms, 98% at 400 ms (1000 off-centre plans, seeds 0-999).
- `tests/test_closed_loop.py`: sidestep test now asserts roll < 32 degrees and height within 2 cm. **Checks:** `tests/test_closed_loop.py` 6 passed, `tests/test_race_demo.py` 1 passed; ruff clean. Full suite not re-run.
- README: sidestep description updated; the "do not run the full sweep yet" hold stays, now because closed-loop dodge success / crash rate are missing from it.
- **Expected, not yet measured:** with this dodge, the fly's 20-290 ms warnings (smoke episodes) will rarely clear a loom in closed loop.
- **Open:** closed-loop dodge success / crash rate is still not in `eval.run_sweep`. The committed `race_demo*` figures still come from an untrained CNN and the old sidestep.

## 2026-12-06/07 — Race prep (route B), closed-loop metrics, GPU environment, full sweep launched
Pavan: "go with B" (race demo first), then "take decisions using advisor and complete the project without stopping". Decisions 39-44 logged.
- `eval/threshold.py`: `fly_evaluation_gain` (decision 36 procedure in one place; used by the sweep, the shuffles and the race prep).
- `demo/prepare_race.py`: the race's racers without the test set: fly gain 4.68 / 4.93 (recalibrated gain 17.78 gave 23% no-dodge false alarms, so lowered to the 5% cap; no-dodge FA exactly 5%), CNN budget 100 seed 0 with its 5% threshold. `demo/race_demo.py` takes the sweep's models if present, else these.
- `eval/closed_loop_eval.py` + sweep step 4: dodge success and crash rate (prereg secondary metrics) for the fly and the CNN at budgets 100 and 1000, seed 0, on all 180 test episodes (decision 39).
- `eval/run_sweep.py`: shuffles get the decision-36 procedure with their own left/right factor, in parallel worker processes (decision 40); `provenance` (git HEAD, hash of uncommitted diff, torch, device) in `final_summary.json`.
- `eval/report_figures.py`: Phase 14 tables (`logs/results_tables.md`) and figures (`sim_shuffle_comparison.png`, `closed_loop_results.png`) from the sweep's files only.
- Environment (decision 41): `.venv-gpu` (not in Git) with PyTorch 2.14.1+cu130 for the RTX 3050; CNN epoch 0.056 s per episode vs 0.8 s on the CPU. Main `.venv` unchanged.
- ResNet-18 cut from the main run (decision 43, plan cut order).
- **Checks:** full suite 201 passed (before the full sweep launch); ruff clean on changed files.
- **Full sweep launched 2026-12-07** (decision 44), log `logs/jobs/sweep_run.log`, PID in `logs/jobs/sweep_run.pid`. First full read of the test set.

## 2026-12-07 — Race demo rendered (Phase 13, route B), reported as it came out
- Racers from `demo.prepare_race` (no test set): fly gain 4.68 / 4.93; CNN budget 100 seed 0 (GPU, lr 1e-3, wd 1e-2, 15 epochs), threshold 0.0625; both exactly 5% false alarms on the no-dodge set.
- `python -m demo.race_demo` (seeds 70001-70005, hit drone is out): **CNN 5/5, fly 1/5.** The fly passed the first distractor, then on the first loom (70002) fired 170 ms before contact, dodged the correct way and was hit (clearance -2 mm). The CNN fired 1,007 / 1,055 / 793 ms before contact on the three looms and cleared each by 0.43-0.52 m. Re-flying the three looms for the fly alone (deterministic, for the record only): no trigger before impact on 70004 and 70005.
- As predicted in decisions_log 34: the stable sidestep needs about 300-400 ms of warning; the fly's 12 x 12 grid sees the object grow only in the last few hundred ms. Nothing was retuned after the race (decision 42).
- Outputs: `notebooks/figures/race_demo.mp4`, `.gif`, `race_demo_still.png` (replace the earlier untrained-CNN versions).

### 2026-12-08 02:56 — Sweep 1 stopped at budget 1000 (decision 46)
- Sweep 1 (started 2026-12-07 09:37) finished: fly calibration and evaluation, 20 shuffles (`logs/sim_shuffle_results.csv`, 20 rows), CNN budgets 10/30/100/300 × 5 seeds (`logs/data_efficiency.csv`, 20 rows). Stopped automatically at `budget=1000 seed=0`; outputs backed up to `logs/jobs/sweep1_backup/`.
- Added `eval.run_sweep --resume` (reuses `logs/fly_gain.json`, a complete shuffle table and existing checkpoints; thresholds and evaluation always recomputed locally). Test: the sweep smoke test now reruns with `resume=True` and checks that nothing is retrained and the rows are identical.
- Added `colab/train_b1000.py` and `colab/train_b1000.ipynb` (training only; bundle `logs/jobs/flypilot_colab_b1000.zip` = code + the 1,000 training episodes). Waiting for Pavan's Colab run.
- Results not yet read or written up.

### 2026-12-08 — Sweep resumed and finished; Phase 14-15 done
- Resumed sweep (`--budgets 10 30 100 300 --resume`, RTX 3050, 06:53-09:47): reused fly gain, 20 shuffles and 20 checkpoints; data_efficiency rows identical to sweep 1; no threshold changed. Budget 1000 not run (decision 47).
- Results (`logs/results_tables.md`): fly 134 ms warning (95% CI 108-160), 86% hits, 8% FA; CNN 421/829/932/982 ms at 10/30/100/300 episodes; match rule "exceeded at 10 episodes". Real vs shuffled: no measure at p <= 0.05 (side 65% vs 50%, p = 0.143). Closed loop: fly 4% off-centre dodge success, 43% crash rate; CNN b100/b300 90%/94%, 0% crashes. Robustness: no single winner (decision 48).
- Phase 14: `eval.report_figures` -> tables and figures. Phase 15: `docs/13_final_report.md` filled; `FlyPilot_Final_Report.docx` (report/build_report_docx.js); `FlyPilot_EL_Final.pptx` (report/build_final_deck.py, 22 slides, validated, checked visually).
- Left for Pavan: commits, reference check on Google Scholar (15.3), team roles (15.4), rehearsal (Phase 16).
- Provenance: no file under `eval/ sim/ fly/ models/ configs/ connectome/` changed after the resumed sweep was launched (checked with `find -newer logs/jobs/sweep2_run.pid`); only docs, the report, the deck/Word builders and figures did. The sweep's recorded diff hash refers to the uncommitted tree at launch.
- Final checks: 201 tests pass, ruff clean; deck passes the pptx validator and was checked page by page; Word report rendered and checked.

### 2026-12-09 — Two-drone race view (Phase 13.2-13.5)
- Found that the race clip showed one drone, not the planned two-drone scene; built `demo/race_view.py` (decision 49): both drones side by side, chase + drone camera, fly giant-fiber trace, CNN trigger score, hit-is-out scoring. Output `notebooks/figures/race_view.mp4` (H.264 via OpenH264, 1280×720, 38 s at half speed) and `race_view_still.png`.
- Checked: outcome identical to the logged race (script asserts it); frames inspected; `tests/test_closed_loop.py` passes with the new `on_frame` hook.
- Deck slide 17 and report Section 4 now use the race view; README and demo/README describe `python -m demo.race_view --play`.
