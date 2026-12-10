# Decisions log

Dated record of every decision and every deviation from the plan. Newest entry last. The original design decisions (27 of them) are in `02_locked_decisions.md`; they are not repeated here. This file records decisions made while building, and any change to a locked value.

Format: date · decision · reason · who decided.

---

## 2026-11-03

1. **Git repository exists.** Created by Pavan before Phase 1 began; one commit ("Add implementation"). This settles the Phase 1.2 question.
   *Decided by:* Pavan.

2. **`.gitignore` question: resolved.** Pavan keeps the planning documents out of Git on purpose and updated the list himself after moving them to `docs/` (see entry 16).
   *Status:* resolved 2026-11-07.

3. **Folder layout accepted** as in `03_implementation_plan.md`, plus `logs/`. Each folder got a short README.
   *Decided by:* Pavan (confirmed at the end of 1A).

4. **PyTorch is CPU-only on the local machine.** CNN training runs on Colab's A100.
   *Reason:* small install (about 200 MB, not several GB); the local GPU isn't needed for the plan.
   *Decided by:* Pavan.

5. **Python 3.12, not 3.11 (correction).** I first pinned 3.11 on an assumption. gym-pybullet-drones' current `pyproject.toml` requires `python = "^3.12"`, so the project and its environment moved to 3.12.
   *Deviation from:* my own first 1B setup, not from a locked decision.
   *Decided by:* Claude, reported to Pavan.

6. **gym-pybullet-drones pinned to commit `15c426c85ac8e7a5db66d8b100f48858133357f6`**, installed as a git dependency through `uv`. It isn't on PyPI. It brings in stable-baselines3, which we don't use.
   *Decided by:* Claude, approved by Pavan (asked in 1B).

7. **Three environment sanity tests added in 1D**, although the plan said zero tests. Plain `pytest` exits with an error when it finds no tests. The tests check the Python version, the imports, and one headless simulator step. They contain no science.
   *Deviation from:* `07_phased_implementation_plan.md` task 1.5.
   *Decided by:* Claude, reported to Pavan.

8. **Camera findings from the 1C smoke test** (facts, not yet decisions): the library camera has a fixed 60° field of view and aspect 1.0, so frames must be square. A 128×128 frame renders fine. Default capture rate is 24 fps, but 30 fps is reachable by capturing every 8th step at 240 Hz. Frames arrive as 64-bit integers and must be cast.
   *Open:* the final frame size is `tbd` in `prereg.yaml`. 128×128 is proposed. To be confirmed before G4.

## 2026-11-04

9. **`configs/prereg.yaml` created as a draft.** Values already locked in `02` and `04` are filled in with their decision numbers. Everything not yet decided is `tbd`, never guessed. It is frozen at Gate G4 (Phase 8).
   *Decided by:* Claude, to be reviewed by Pavan.

## 2026-11-05

10. **FlyWire data route: Zenodo snapshot 783 plus the public annotation file.** No FlyWire account or token is needed. Files saved in `connectome/data/raw/`, checksums verified.
    *Decided by:* Claude, approved by Pavan (2B go-ahead).

11. **`.gitignore` extended** with `connectome/data/raw/` and `__pycache__/`. The existing nine-file list was left alone (that question is still open, see below).
    *Decided by:* Claude, approved by Pavan.

12. **`pandas` and `pyarrow` added to the project** (needed to read the Feather files).
    *Decided by:* Claude, reported to Pavan.

13. **Transmitter signs come from the neuron-level label, not the per-connection probabilities.** Rule: use `known_nt` (experimental, Davis et al. 2020 for all LPLC2 and LC4) when the annotation file has it, otherwise `top_nt` (FlyWire's prediction). The locked rule (decision 3 in `02`) is unchanged: ACh excitatory, GABA and glutamate inhibitory. Result: all 293 edges excitatory, none dropped.
    *Reason:* the per-connection probabilities pick glutamate for 55% of our synapses and agree with the neuron-level label on only 33.6% of them, and the disagreement does not shrink on bigger edges. The experimentally known label is the stronger evidence. See `progress_log.md`, 2C.
    *Decided by:* Claude, **pending Pavan's review**. It affects every connection weight sign, so it is worth a second look.
    *To report:* as a limitation.

## 2026-11-07

14. **Open: how to handle the left/right asymmetry.** The right giant fiber gets 27% more synapses from our sources than the left (1,053 against 832). A single global scale would bias the "first giant fiber to fire" direction rule towards the right. Options: (a) accept it and measure the bias in Phase 6, (b) one scale per side, tuned so that a symmetric stimulus gives equal responses (adds one tuned number), (c) normalise each giant fiber's total input weight. Recommended: (a) first, then (b) only if the bias is large. Decide at Gate G1.
    *New evidence (3C):* the right giant fiber gets more input from every kind of neuron (LC4 1.15x, LPLC2 1.36x, others 1.17x), so it is partly a giant-fiber property. Proposed rule written into `configs/prereg.yaml`: accept, measure on symmetric stimuli in Phase 6, and switch to one scale per giant fiber only if the right fires first on more than 60% or fewer than 40% of symmetric trials.
    *Status:* **approved by Pavan ("proceed", 2026-11-07) as recommended** (accept, measure in Phase 6, switch rule in prereg.yaml).

15. **Open: keep weak connections?** Our table includes connections of 1–4 synapses; FlyWire's Codex tables drop connections under 5 synapses. Dropping them would remove 48% of the left giant fiber's source neurons and 23% of the right's. Recommended: keep everything (weights are proportional to synapse count, so weak connections contribute little anyway), and run the 5-synapse version later as a sensitivity check.
    *Status:* **approved as recommended** (keep everything; 5-synapse sensitivity run later).

16. **Planning documents moved to `docs/`.** Done by Pavan, who also updated `.gitignore`. Claude then made path fixes only: removed the stale root entry `02_locked_decisions.md` and trailing spaces from `.gitignore` (same ignore behaviour), and updated `CLAUDE.md`, `docs/03`, `docs/07`, `docs/08` and `configs/prereg.yaml` to the new paths. Documents 01-07 stay out of Git; this closes entry 2.
    *Decided by:* Pavan (layout and ignore list); path fixes by Claude.

17. **Commit workflow.** Pavan makes every commit. After each finished sub-stage Claude gives a ready-to-paste commit message and lists the files it covers. Recorded in `CLAUDE.md` and `docs/07`.
    *Decided by:* Pavan.

18. **Open: a compiled `.pyc` file is tracked in Git** (`tests/__pycache__/test_environment.cpython-312-pytest-9.2.0.pyc`). It was committed before `__pycache__/` was ignored. Fix: `git rm --cached -r tests/__pycache__`, then commit.
    *Status:* still to run by Pavan: `git rm --cached -r tests/__pycache__`.

19. **Receptive-field method (proposed, confirm at Gate G1):** take each neuron's receptive-field position from the centre of its input synapses in the lobula (and lobula plate), estimated from a random sample of batches of the FlyWire synapse table (details in `progress_log.md`, 3B). The annotation file's position columns are not used.
    *Why:* real connectome data, same data source as the wiring, and the probe shows it is stable and spread over the lobula.
    *Open:* the angular calibration (lobula position to visual-field angle) and a larger sample (about 15%) are still to do in Phase 5.4; fallback is even tiling with published receptive-field sizes.
    *Status:* **confirmed** ("proceed", 2026-11-07).

20. **Gate G1 report written** (`docs/10_gate_g1_report.md`). Recommended verdict: PASS, with decisions 13, 14, 15 and 19 to confirm. Gate G1 is not closed until Pavan answers.
    *Status:* **Gate G1 closed: PASS** on Pavan's "proceed" (2026-11-07), taken as approval of 13, 14, 15 and 19 as recommended.

21. **LIF constants come from Shiu et al. 2024 (whole-brain fly LIF model), checked against the authors' code** (`philshiu/Drosophila_brain_model`, `model.py`): rest and reset -52 mV, threshold -45 mV, membrane tau 20 ms, synaptic tau 5 ms, refractory 2.2 ms, delay 1.8 ms, weight 0.275 mV per synapse (their only free parameter). Used as fixed published values, not tuned. The weight per synapse is the placeholder for our one global scale, which Phase 6 tunes.
    *Decided by:* Claude, from published values; Pavan can veto.

22. **Receptive-field map (Phase 5.4).** Each eye's lobula centroids (15% synapse sample) are projected onto their sheet and scaled to fill its half of the 12 x 12 grid (left eye -> left half, right eye -> right half). Vertical: dorsal lobula = up, checked from the data (FlyWire y grows ventrally). Horizontal: anterior lobula = frontal (image centre), posterior = outer edge. **This horizontal orientation is an assumption** (the two optic chiasms each invert the front-back axis; the final direction in FlyWire coordinates is not verified). The flipped map is pre-registered as a sensitivity check, reported alongside, never swapped in after results. Declared simplification: each eye's ~160 degree map is squeezed into a 30 x 60 degree half-image. Receptive-field size is left to Phase 6.
    *Decided by:* Claude (method within decision 19); Pavan can veto.

23. **Synthetic looming stimuli are on a true collision course.** In 5.5 some random looming stimuli had a sideways offset larger than the sphere's radius (near misses, not collisions). Fix: the offset is drawn inside a disc of 0.8 x the radius. Synthetic stimuli are front-end test material only; the evaluation episodes come from the simulator generator.
    *Decided by:* Claude (bug fix).

24. **Circuit assembly choices (Phase 6.1), fixed, not fitted:** receptive field = grid cells within 2 cells (10 degrees) of the neuron's centre, about a third of the grid height (published LPLC2 receptive fields are about 60 degrees of a ~160 degree eye; value from memory, citation to check: Klapoetke et al. 2017). LPLC2 drive = mean over its receptive field of outward minus inward motion relative to its centre, rectified. LC4 drive = mean outward motion only. Frames held for one frame period (33.3 ms) as input to the LIF network.
    *Decided by:* Claude; Pavan can veto.

25. **The one tuned number is the input gain, not the synapse scale (amends locked decision 3).** Evidence (4 stimuli per kind, seeds 100-103): with the input gain fixed by a reference-edge rule and the synapse scale tuned (the locked plan), LPLC2/LC4 fired only ~5 spikes per loom, the giant fiber missed 1 of 4 looms at scales 5 and 20 mV per synapse, and one input spike could trigger it, so the wiring would barely matter. With the synapse weight fixed at the published 0.275 mV (Shiu et al. 2024) and the input gain varied, the giant fiber fired on 4/4 looms and 0/8 passing or receding at gains 3, 10 and 30, driven by hundreds of source spikes, with TTC at trigger 0.09-0.43 s. Still exactly one tuned number. Decided before any calibration or evaluation run. These 12 exploratory stimuli (seeds 100-103) must not be reused for calibration or testing.
    *Decided by:* Pavan ("okay go ahead", 2026-11-07), on Claude's recommendation.

26. **Input gain frozen at 5.6234 (Phase 6.4)** with hashes of the calibration result and the code in `configs/prereg.yaml`. **Re-calibration on simulator episodes:** in Phase 8, the gain is re-tuned once on 30 simulator episodes with the same pre-registered rule; that becomes the evaluation gain. Gate G2 thresholds and head-on scoring written into prereg before the held-out run (pass: hit rate lower 95% bound >= 0.8 and false-alarm rate upper 95% bound <= 0.2; side scored only when |x| >= 0.02 m).
    *Decided by:* Pavan ("yes freeze ... yess", 2026-11-07); G2 thresholds proposed by Claude, written before the run.

27. **Per-side input gain (pre-registered symmetry rule applied).** The symmetry check fired (right giant fiber first on 37.5% of centred looms). Pavan chose to follow the rule (option 1, 2026-11-09) rather than log a deviation. Form, grid, fresh tuning seeds (4000-4039) and rule were written into prereg before the tuning run. Result: a = 1.0266, left gain 5.4778, right gain 5.7729 (geometric mean still the frozen 5.6234). Independent re-check on seeds 3000-3039: right first 21/40 = 52.5% (95% interval 37-67%). Held-out results unchanged (50/50 looms, 0/100 false alarms, median TTC 189 ms, side 45/46). This adds a second tuned number (the split); it is logged and frozen, and the shuffled circuits get the same treatment.
    *Decided by:* Pavan ("1.", 2026-11-09).

28. **Shuffle method as implemented (Phase 7.1).** Locked decision 12, done as a configuration-model rewire: edge targets permuted across edges, each edge keeps its synapse count and transmitter; duplicates and self-edges redrawn. Wiring seeds 0-19 (their own namespace, separate from stimulus seeds). Each source keeps its total output synapses; each giant fiber keeps its number of inputs but not its total input synapses (which follow the sources it receives). Since every real source has exactly one, same-side connection, the shuffle in practice re-assigns which giant fiber each source drives. Noted before any shuffled circuit was run.
    *Decided by:* Claude, implementing locked decision 12; for Pavan's review.

29. **Shuffles get the real circuit's tuning procedure, not its tuned numbers (Phase 7.2).** Each of the 20 shuffled circuits is calibrated exactly as the real one was: input gain by the same rule on the same calibration seeds and grid; symmetry check on seeds 3000-3039; per-side split only if that check fires (same grid, seeds and rule); then the held-out set. Secondary report: every shuffle on the held-out set at the real circuit's frozen gains. Metrics, ranking (ties half) and a one-sided permutation p-value written into `configs/prereg.yaml` (shuffle.synthetic_check) before any shuffled circuit was run, together with the stated expectation (side accuracy should drop, timing may not). Pipeline smoke-tested on wiring seed 99, outside the pre-registered set.
    *Decided by:* Pavan ("Each shuffle gets the same tuning procedure", 2026-11-09), on Claude's recommendation.
    *Note (2026-11-15, after the run):* the per-side split turned out to be a weak lever on shuffled wiring (each giant fiber pools both eyes), so 7 of 13 split shuffles stayed unbalanced, and the main-analysis warning times mostly follow the chosen gain. No change to the procedure; both points are reported in `docs/11_shuffle_control_report.md`, with the equal-gain run as the cleaner timing comparison.

30. **Demo example selection (Phase 7.4).** The Phase II clip shows the first off-centre held-out loom (seed 2000) with the first wiring seed (0). The logged outcome for this pair (real correct, shuffle wrong) was already known when the rule was chosen, so it is stated as a simple rule, not a blind one. To keep the single example from being over-read, the clip shows the totals from the logs on screen (real 45/46; this shuffle 35/46, the best of the 20; 20 shuffles 47% on average).
    *Decided by:* Claude, for Pavan's review.

31. **Simulator episode design (Phase 8.1), proposed until Gate G4.**
    - *Drone pose:* held fixed at (0, 0, 1) m with no physics while frames are recorded, so hover jitter over the checkered floor does not add motion. Declared simplification; the closed loop (Phase 9) uses physics after the trigger.
    - *Impact:* the object's surface reaches a 0.10 m sphere around the camera. Phase 9 must use the same hit rule.
    - *Kinds:* passing is a near miss (approach-like, missing the drone by 0.3-1.0 m), as locked decision 19 says, not the sideways crossing of the synthetic set. All kinds share the size, speed, timing and direction ranges; the receding start range was widened to 0.5-6 m so starting size does not give the kind away.
    - *Validity:* paths that would touch the floor or start outside the view are redrawn.
    - *Rendering:* greyscale by BT.601 luma; frames 128 x 128 (which settles `cnn.frame_size` at Gate G4).
    - *Side label: OPEN.* Both `image_side_start` and `path_side` are stored; they disagree on 251 of 500 approaching plans. The rule is decided in 8.2, before any model runs.
    *Decided by:* Claude, for Pavan's review at Gate G4.

32. **Dodge-side rule and the off-centre / head-on split (Phase 8.2–8.5): LOCKED (Option 1).**
    - *Option 1 (selected):* score the dodge by the side the object hits (`path_side`). Off-centre = |lateral offset| >= 0.3 x (object radius + drone radius); head-on <= 0.1 x (either side correct); in between not scored.
    - *Option 2 (not selected):* generate approaching episodes so the object comes from the side it hits.
    - *Evidence* (`logs/episode_side_checks.json`): with a 0.3 m sidestep, away-from-hit clears about 99% and the wrong way about 4%.
    *Decided by:* Pavan (2026-11-25), confirming Option 1.

33. **Gate G4 — `configs/prereg.yaml` frozen (Phase 8.3–8.5, 2026-11-25).**
    - Disjoint seed sets (`sim/seeds.py`, `logs/seed_sets.json`): fly calibration (10000–10029), CNN training pool (20000–20999, nested 10/30/100/300/1000), validation (30000–30059), shared no-dodge threshold set (40000–40099), test (50000–50179: 150 main + 30 head-on), smoke test (60000–60019).
    - CNN grid (`lr` in `[1e-4, 3e-4, 1e-3]`, `wd` in `[1e-4, 1e-2]`, 5-fold CV for 10/30, `frame_size=[128, 128]`, ResNet-18 `temporal_head=gru`).
    - Robustness severities: `lower_contrast=[0.7, 0.4, 0.2]`, `pixel_noise=[0.03, 0.08, 0.15]`, `motion_blur=[3, 5, 9]`, `new_background_texture=[0.15, 0.35, 0.60]`, `non_approaching_distractors=[1, 2, 3]`.
    *Decided by:* Pavan & Agent (2026-11-25).

## 2026-12-01

34. **The dodge manoeuvre: slower but stable. DECIDED (2026-12-06).** A position-setpoint sidestep for the library's DSLPIDControl, with no velocity feed-forward. With a feed-forward matched to the ramp, the CF2X moved about twice as fast but overshot by 0.2-1.8 m and sometimes flipped; the old 8 m/s feed-forward flipped it. Parameters: 0.2 s cosine ramp to a 0.7 m target, the same for every model (locked decision 20). The target is the largest with peak roll <= 30 degrees and height within 2 cm. Claude chose that threshold after seeing a first hover grid (0.3-0.6 m), not before; 0.7 m sits just under it (roll 29.9 degrees; 0.8 m: 33.9 degrees). Measured with no object and no model (`sim/dodge_profile.py`). Measured response: sideways 1.2 cm at 0.2 s after the trigger, 6.3 cm at 0.3 s, 16 cm at 0.4 s, 29 cm at 0.5 s. Geometry on 1000 off-centre approach plans (seeds 0-999, not a pre-registered set): dodging away from the hit side clears the object 0% of the time if it starts <= 200 ms before contact, 45% at 300 ms, 98% at 400 ms, 100% from 500 ms (logs/dodge_profile.json). Consequence, stated before any closed-loop result: closed-loop dodge success depends mostly on whether a model warns >= 300-400 ms ahead. The fly circuit's warnings on smoke-test episodes were about 20-290 ms, so it is expected to dodge few looms successfully in closed loop. The CNN is trained to trigger at TTC 0.8 s, so it may do better here.
    *Decided by:* Pavan ("Slower but stable sidestep", 2026-12-06); parameter rule and values by Claude, for Pavan's review.

35. **Small-budget CNN training (budgets 10, 30), proposed.** The old code kept the model of the fold with the lowest validation loss; a fold with no approaching episode wins that with a model that never triggers. Now: folds stratified by kind, CV gives the median best epoch, the model is trained on all N episodes for that many epochs. This reads prereg `small_budget_rule`, which does not say how the final model is chosen.
    *Decided by:* Claude, for Pavan's review. No sweep results existed.

36. **How the fly's evaluation gain is set. DECIDED (2026-12-06).** The pre-registered simulator recalibration (decision 26) is run on the 30 `fly_calibration` episodes (seeds 10000–10029) with the frozen rule. The recalibrated gain is used, unless it gives more than 5% false alarms on the shared no-dodge set; then the gain is lowered to the highest value that meets the 5% cap (the old rule). Result: recalibrated gain 17.78 (per side 17.32 / 18.26) has 23% false alarms, so the cap rule applies (logs/fly_recalibration.json). Reason: the pre-registered step had not been run; the cap-only rule was a silent change of protocol.
    *Decided by:* Pavan ("okay", 2026-12-06), on Claude's recommendation (option A).

37. **Misses in TTC at trigger: a missed loom counts as 0 ms. DECIDED (2026-12-02).** Primary `ttc_mean_ms`, its bootstrap 95% interval (the fly's interval in the match rule), the shuffle comparison, the data-efficiency plot and the robustness heatmap all use every approaching episode, a miss counting as 0. The mean over triggered episodes only is kept as `ttc_mean_hits_ms` (secondary), with the hit rate reported beside both. Reason: averaging hits only lets a model that catches few looms early look as good as one that catches all of them. Written before any test-set result existed.
    *Decided by:* Claude, on Pavan's "do whatever you feel is right" (2026-12-02), after Claude recommended it.

38. **Measurement fixes made before any sweep result existed** (details in progress_log):
    - TTC at trigger includes the time from frame arrival to the giant-fiber spike (0-33 ms).
    - Each shuffled circuit uses its own Phase 7 left/right factor (decision 29), not 1.0.
    - The CNN threshold is the most sensitive one with at most 5% false alarms (before: limited to 0.05-0.999 or off).
    - The fly gain search is no longer capped at 2.5x the frozen gain.
    - The match verdict says "exceeded" when a CNN lands above the fly's interval, and names the largest budget actually run.
    *Decided by:* Claude, for Pavan's review.

## 2026-12-07 — Finishing the project (Pavan: "take decisions using advisor and complete the project without stopping")

From here on Pavan delegated the remaining decisions to Claude, with each one reviewed by the advisor model. Every entry below is marked that way; none is "Pavan approved".

39. **Closed-loop secondary metrics (prereg `secondary_metrics: dodge_success, crash_rate`), fixed before any result.** `eval/closed_loop_eval.py`, step 4 of `eval.run_sweep`. Models: the real fly (decision 36 gain), the CNN at budget 100 seed 0 (the race model, prereg `race_demo.cnn_training_size: 100`) and at budget 1000 seed 0. Episodes: all 180 test episodes, flown live in `ClosedLoopEnv` with the decision-34 sidestep. Reported per model: dodge success and crash rate on off-centre and head-on looms, false-trigger and crash rate on passing/receding, crash rate over all. Shuffles and other budgets/seeds are not flown (cost); chosen before any open-loop result.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07), advisor-reviewed.

40. **Shuffles get decision 36's gain procedure.** Decision 29 says every shuffle goes through the real circuit's tuning procedure; since decision 36 changed that procedure, each shuffle now gets the simulator recalibration on the 30 `fly_calibration` episodes (with its own Phase 7 left/right factor) and the 5% no-dodge cap only if needed. Runs in parallel worker processes.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07), advisor-reviewed.

41. **GPU training environment.** The project's `.venv` has a CPU-only PyTorch 2.15.0; the CNN grid (budgets 10-1000 x 5 seeds x 6 learning-rate / weight-decay pairs) projects to about 100 h on the CPU. A separate `.venv-gpu` (not in Git) holds PyTorch 2.14.1+cu130 (no CUDA wheel exists for 2.15.0) for the RTX 3050; the main `.venv`, `pyproject.toml` and `uv.lock` are unchanged. The full sweep records torch version and device in `final_summary.json` (`provenance`), with the git commit and a hash of uncommitted changes.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07), advisor-reviewed.

42. **Race demo first, without the test set (decision taken by Pavan, "go with B", 2026-12-06).** `demo/prepare_race.py` makes the two racers by the sweep's own procedures (fly gain by decision 36; CNN budget 100 seed 0 with its 5% no-dodge threshold) on fly_calibration, training-pool and no-dodge seeds only. The race is rendered once and reported as it comes out: no dodge, gain or threshold is changed after seeing it.
    *Decided by:* Pavan (route B); the no-retuning rule by Claude, advisor-reviewed.

43. **Pretrained ResNet-18 baseline cut from the main run (deviation; plan Section 4 cut order, item 4).** On the RTX 3050 the from-scratch CNN grid alone projects to about 8 h, and the 20 shuffles with decision-36 tuning to about 4 h. A frozen ResNet-18 over 6-frame windows at all five budgets and five seeds would add many hours, and `torchvision` is not installed locally. The from-scratch CNN, the core comparison, is kept. The code path stays (`--include-resnet`); Pavan can run it on Colab with `python -m eval.run_sweep --include-resnet --device cuda` (needs torchvision). Reported as not run. Decided before any test-set result.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07), advisor-reviewed.

44. **Sweep run settings.** `.venv-gpu/bin/python -u -m eval.run_sweep --budgets 10 30 100 300 1000 --seeds 5 --n-shuffles 20 --device cuda --workers 4`, launched detached (`setsid nohup`), log `logs/jobs/sweep_run.log`. CNN training and thresholds on the GPU; fly circuits, closed loop and robustness on the CPU. If the run dies, it is restarted from the beginning with the same settings (the same pre-registered computation), and that is logged.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07).

45. **How the results map to the pre-registered readings, written before any sweep result was read (2026-12-07, sweep still running).**
    - *Wiring (real vs shuffled):* per metric, "real > shuffled" if the one-sided p <= 0.05 (with 20 shuffles: the real circuit at least as good as no more than 0 shuffles, i.e. p = 0.048); otherwise "real ≈ shuffled" for that metric. The headline uses the primary metric (warning time, misses = 0) and side accuracy (the stated expectation from Phase 7); hit and false-alarm rate are reported, not headlined.
    - *CNN vs fly:* the match rule's verdict decides. "matched/exceeded at N episodes" -> the CNN reaches the fly's early warning with N training episodes (reading c for early warning); "didn't match within 1000" -> the fly keeps the early-warning advantage.
    - *Robustness:* described per shift as which model loses more warning time from clean to the highest severity; no single winner is declared unless one model loses less on all 5 shifts.
    - *Closed loop and race:* secondary; reported as measured, with the dodge's 300-400 ms requirement stated beside them.
    - The readings can differ by comparison (for example real > shuffled on side, while the CNN wins on warning time); each is stated separately.
    *Decided by:* Claude, on Pavan's delegation (2026-12-07).

46. **Budget-1000 CNN training moved to Colab; sweep resumed with checkpoint reuse (2026-12-07, 23:00).**
    - *Why:* on the RTX 3050 one budget-1000 seed was extrapolated at ~5.3 h (budget 300 took ~1.6 h per seed), ~26 h for 5 seeds, too late for the report.
    - *What:* the running sweep is stopped automatically when it reaches `budget=1000 seed=0` (`logs/jobs/stop_at_b1000.sh`); its outputs are backed up to `logs/jobs/sweep1_backup/`. The 5 budget-1000 seeds are trained on Colab with `colab/train_b1000.py` (same `train_budget` recipe, max 30 epochs; GPU name and torch version stored in each checkpoint json). Only the 1,000 training-pool episodes go to Colab; no test, no-dodge or validation episode leaves the laptop.
    - *Then:* `eval.run_sweep --resume` on the laptop reuses the fly gain (`logs/fly_gain.json`, the same procedure's values: 4.679/4.931, also printed by sweep 1), the 20-row shuffle table and every existing checkpoint, sets all thresholds on the no-dodge set locally and runs every evaluation locally. The fly and CNN test numbers it writes are a deterministic recompute of sweep 1's computation, not a new look; the budget 10-300 rows are compared with the backup and any difference is logged.
    - *Not done:* budget 1000 and its seeds are not dropped (the 10-300 rows already exist; cutting now would depend on results). If Colab cannot finish, budget 1000 is reported as unfinished.
    - Budgets 10-300 were trained on the RTX 3050 (torch 2.14.1+cu130); budget 1000 on Colab's GPU. The checkpoint jsons record which.
    *Decided by:* Claude, on Pavan's request to move to Colab (2026-12-07), advisor-reviewed.

47. **Budget 1000 not run; the evaluation goes ahead with budgets 10-300 (2026-12-08, before any result was read).**
    - *Why:* Colab could not be got running and the ~26 h local run does not fit the deadline. Pavan's decision ("we'll work with what we have"), taken for compute reasons, not from results. `colab/train_b1000.py` and the notebook stay in the repo, written but not run.
    - *The grid is unchanged:* budget 1000 is reported as missing, not removed. `eval.run_sweep --resume` can add it later without rerunning anything else.
    - *Amends decision 45 (match rule reading):* if any budget <= 300 reaches the fly's 95% interval, the verdict is complete (the smallest matching budget decides, so 1000 could not change it). If none does, the result is "not matched within 300; the pre-registered 1000 was not run, so the question stays open at 1000"; it is **not** read as "the fly keeps the early-warning advantage".
    - *Amends decision 39 (closed loop):* CNN b100 and b300 (seed 0) replace b100 and b1000, i.e. a mid budget and the largest one run. Robustness stays on b100.
    - *Run:* `.venv-gpu/bin/python -m eval.run_sweep --budgets 10 30 100 300 --seeds 5 --n-shuffles 20 --device cuda --workers 4 --resume` (same device as sweep 1, so thresholds should not move; the rows are compared with `logs/jobs/sweep1_backup/data_efficiency.csv`).
    *Decided by:* Pavan (skip budget 1000); Claude (the amendments), advisor-reviewed.

48. **Readings of the results, by the rules of decisions 45 and 47 (2026-12-08, after the run).**
    - *Wiring:* real ≈ shuffled on all four measures (lowest p = 0.143, dodge side). The Phase II synthetic advantage in dodge side (docs/11) was not reproduced in the simulator.
    - *Fly vs CNN:* match rule "exceeded at 10 episodes" -> the CNN wins early warning at the smallest budget; budget 1000 cannot change this (decision 47).
    - *Robustness:* no single winner (the fly loses less warning under texture, distractors and noise; the CNN's warning grows under blur and it fires on everything under lower contrast). Observed: the fly's false-alarm rate stays 6-8% under every shift, the CNN's rises to 24%.
    - *Overall:* the pre-registered hypothesis is not supported in this simulator ("CNN beats fly" reading, docs/01). The "architecture, not wiring" clause of the real ≈ shuffled reading is not used, because there is no advantage over the CNN to explain.
    - *Checks:* the resumed run reproduced sweep 1's 20 CNN rows exactly (`logs/jobs/sweep1_backup/data_efficiency.csv`); no threshold changed. The verdict does not depend on misses = 0 ms (fly on caught looms: 155 ms).
    - *Wording:* plan task 14.3 gives Pavan the final say on wording; the substance follows from the rules above.
    *Decided by:* Claude, by the pre-set rules; advisor-reviewed.

49. **Two-drone race view built (Phase 13.2-13.5 completed, 2026-12-09).**
    - *Gap found:* the Phase 13 clip showed one drone's camera for one object; the planned two-drone scene (task 13.2) had not been built and was missed in the 2026-12-01 review. Pavan asked for it ("yes please").
    - *What:* `demo/race_view.py` flies the locked race (racers from `logs/demo/`, seeds 70001-70005; decision 42) and shows both drones side by side: chase camera, drone camera inset, the fly's giant-fiber voltage and spikes, the CNN's trigger score against its threshold, dodge / hit / out labels and the score. Video `notebooks/figures/race_view.mp4` (1280×720, half speed, 38 s); still `race_view_still.png`. `--play` runs it and plays it full screen.
    - *Same race:* `ClosedLoopEnv.run_episode` gained an optional read-only `on_frame` hook (default off; closed-loop tests pass). The script stops if the outcome differs from the logged race; it reproduced it (fly 1/5, hit on object 2 after firing 170 ms before contact; CNN 5/5). Nothing was retuned.
    - *Not "live" in the real-time sense:* the race is computed on the spot (~3-4 min) and then played; a real-time PyBullet window was not built.
    *Decided by:* Pavan (build it); Claude (design).

## Still open from earlier planning (see `06_open_items.md`)

- How to handle the differences between the abstract and the locked plan (motion front end, dodge direction, sweep sizes).
- Teammate roles on the slides (placeholders for now).
- Exact seed counts and the angle thresholds (set in Phase 8).
