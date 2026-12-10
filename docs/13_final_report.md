# FlyPilot: Giving a Drone the Escape Reflex of a Fruit Fly

**Final report, Bio-Inspired Engineering EL, RVCE, December 2026**

Pavan Shenoy P (1RV25CS123), Pranav Aggarwal (1RV25CS127), Pratham G Bhat (1RV25CS131)

*(Roles: to be confirmed by Pavan, plan task 15.4.)*

> Every number in Sections 4-5 comes from `logs/results_tables.md`, which `eval/report_figures.py`
> generates from the pre-registered sweep: one sweep, stopped at budget 1,000 and resumed without it
> (2026-12-07/08; decisions_log 46-47). The resumed run reproduced the first run's 20 CNN rows exactly.
> `logs/final_summary.json` records the code version. Nothing here is a result unless it comes from that sweep.

## 1. Problem

A small drone has to notice an object on a collision course early enough to get out of the way, on
little compute. The usual answer is a convolutional network trained on many labelled examples. It
needs data, and its accuracy tends to drop when lighting, texture or clutter change.

A fruit fly solves the same problem. When a swatter looms, the fly jumps away within a few hundred
milliseconds, using a small, fixed circuit that was not trained on swatters.

## 2. Biological inspiration

In the fly's optic lobe, T4 and T5 cells detect local motion (brightening and darkening edges). Two
types of visual projection neurons, **LPLC2** and **LC4**, pool that motion over part of the eye and
respond selectively to *looming*: an image that expands outward from a point (Klapoetke et al.,
2017). They converge on the **giant fiber (GF)**, a large descending neuron whose spike triggers
the escape jump (von Reyn et al., 2014). The FlyWire connectome maps this pathway at the level of
single synapses in one female fly brain (Dorkenwald et al., 2024).

## 3. What we built

**Hypothesis (pre-registered).** For looming-dodge, the real connectome wiring beats shuffled
wiring, and matches or beats a from-scratch CNN on early warning, data efficiency and robustness,
especially with little training data. *Scope:* one task, in simulation. A loss counts as a finding.

**Pipeline.** camera frame (128 × 128 greyscale, 30 fps, 60° view) → fly-like front end →
LPLC2/LC4 drive → spiking circuit wired from FlyWire → first giant-fiber spike = trigger; the side
whose giant fiber fires first is the threat side, and the drone sidesteps the other way.

- **Circuit (FlyWire snapshot 783).** 189 LPLC2 and 104 LC4 neurons, a left and a right giant fiber,
  293 connections, 1,885 synapses. Every connection goes to the giant fiber on the same side.
  These inputs are about 20% of each giant fiber's input synapses; the model is the looming pathway
  into the giant fiber, not the whole giant fiber.
- **Neurons.** Leaky integrate-and-fire network with the published constants of Shiu et al. (2024),
  0.1 ms steps. Each weight is the synapse count × 0.275 mV, signed by transmitter. Nothing is
  trained.
- **Front end (fixed).** The frame is averaged to a 12 × 12 grid of 5° cells, roughly the fly's eye
  spacing, and a Hassenstein–Reichardt motion detector with ON and OFF channels runs on it. Each
  LPLC2/LC4 neuron's receptive field (radius 2 cells) is placed from where its synapses sit in
  FlyWire. LPLC2 is driven by outward minus inward motion in its field, LC4 by outward motion.
- **Tuned numbers.** One input gain and a left/right split (factor 1.027 from a pre-registered
  symmetry rule). The gain was set by the pre-registered simulator recalibration on 30 episodes;
  that gain (17.8) gave 23% false alarms on the shared no-dodge set. Decision 36 (6 Dec 2026) applies
  the pre-registered ≤ 5% false-alarm threshold rule to the fly's gain, so it was lowered to the
  highest value meeting the cap: left 4.68, right 4.93.

**Simulator.** gym-pybullet-drones (Crazyflie CF2X, 240 Hz physics, the library's PID controller).
Each episode has one dark sphere (radius 0.10–0.40 m, 1.5–4.0 m/s) that is *approaching* (it would
hit the drone), *passing* (it misses by 0.3–1.0 m) or *receding*. Approaching episodes are split by
where the object would hit: *off-centre* (a correct dodge side exists) and *head-on* (either side
counts). Disjoint, pre-registered seed sets are used for calibration (30), CNN training (up to
1,000), validation (60), threshold setting (100 no-dodge episodes), testing (150 main + 30 head-on)
and the race (5).

**The dodge.** A fixed 0.7 m sideways step (0.2 s position ramp), the same for every model. It was
chosen as the largest step that keeps the drone upright (peak roll ≤ 30°). It is slow: the drone
is 6 cm sideways 0.3 s after the trigger and 29 cm after 0.5 s, so a dodge clears an off-centre
object only if it starts about 300–400 ms before contact (0% at 200 ms, 45% at 300 ms, 98% at
400 ms; decisions_log 34).

**Comparisons.**
1. *Real fly circuit* (above).
2. *Shuffled fly circuits:* 20 rewirings that keep each neuron's number of connections, the synapse
   counts and the transmitter signs, and change only who connects to whom. Each shuffle goes through
   the same tuning procedure as the real circuit.
3. *From-scratch CNN:* 4 convolution blocks on 6 frames spanning 0.5 s, full 128 × 128 input, with a
   trigger output and a side output. Trained on 10, 30, 100 and 300 episodes, 5 seeds each (the pre-registered 1,000-episode budget
   was not run: compute; decisions_log 46-47),
   learning rate and weight decay chosen on held-out training episodes. A window counts as a threat
   when contact is ≤ 0.8 s away (a training choice, declared).
4. *Pretrained ResNet-18 (secondary):* not run in this project (compute; plan cut order;
   decisions_log 43). The code is included.

**Metrics (pre-registered, `configs/prereg.yaml`, frozen 25 Nov 2026 before any test episode was
seen).** Three settings were fixed after 25 Nov but before any test result was read, and are dated
in `decisions_log.md`: the dodge size (34), the fly-gain cap (36) and miss = 0 ms (37). Every model's trigger threshold is set on the same 100 no-dodge episodes to give at most
5% false alarms.
- *Early warning:* time to contact at the trigger, averaged over every approaching test episode,
  a missed loom counting as 0 ms; 95% bootstrap interval. (The miss = 0 ms convention was fixed on
  2 Dec 2026, after the 25 Nov freeze but before the test set was read; decisions_log 37. Section 4
  shows the verdict does not depend on it.)
- *Data efficiency:* the CNN's warning time against training-set size; the *match rule* says the CNN
  matches the fly at the smallest size whose mean falls inside the fly's 95% interval.
- *Robustness:* 5 shifts × 3 severities (lower contrast, pixel noise, motion blur, new background
  texture, extra non-approaching objects), with no retraining or re-thresholding.
- *Secondary:* hit rate, false-alarm rate, correct dodge side; in closed loop, dodge success and
  crash rate (fly and the CNN at 100 and 300 episodes, seed 0; 300 replaces the planned 1,000,
  decisions_log 47).

## 4. Results

*(All on the pre-registered test set: 150 main episodes (50 off-centre looms, 50 passing, 50
receding) and 30 head-on looms; one sweep, resumed once; `logs/results_tables.md`.)*

**Early warning.** The real fly circuit warns **134 ms** before contact on average (95% interval
108-160 ms), catches 86% of off-centre looms (93% of head-on looms), false-alarms on 8% of passing
and receding objects, and picks the correct dodge side on 65% of the off-centre looms it catches. The from-scratch CNN, mean
of 5 seeds at each training budget:

| CNN training episodes | warning (mean, SD over seeds) | hit rate | false alarms | dodge side |
|---|---|---|---|---|
| 10 | 421 ms (48) | 98% | 7.8% | 67% |
| 30 | 829 ms (26) | 100% | 7.8% | 71% |
| 100 | 932 ms (24) | 100% | 6.2% | 89% |
| 300 | 982 ms (89) | 100% | 4.0% | 95% |
| real fly circuit | 134 ms (95% CI 108-160) | 86% | 8.0% | 65% |

Every threshold was set to give at most 5% false alarms on the shared no-dodge threshold set; on
the test set the rates are 4-8%. The verdict does not depend on counting misses as 0 ms: on the
looms it catches, the fly warns 155 ms ahead on average, still far below the CNN at 10 episodes.

**Real vs shuffled wiring.** On none of the four measures is the real wiring better than the 20
shuffled wirings at the pre-registered level (p ≤ 0.05):

| measure | real | shuffles: mean (SD), range | real beats | p (one-sided) |
|---|---|---|---|---|
| warning time | 134 ms | 135 ms (9), 111-148 | 35% | 0.667 |
| dodge side | 65% | 50% (10%), 29-69% | 90% | 0.143 |
| hit rate | 86% | 85% (2%), 80-88% | 72% | 0.381 |
| false alarms | 8.0% | 7.3% (1.4%), 5-10% | 32% | 0.857 |

Dodge side is the measure this shuffle can actually move (it changes left/right routing): the real
wiring scores 65% against a shuffle mean of 50%, beating 90% of the shuffles (ties count half), p = 0.143. On the
synthetic stimuli of Phase II the real wiring picked the correct side 98% of the time and beat all
20 shuffles (`docs/11_shuffle_control_report.md`); **the simulator test did not reproduce that
result at the pre-registered level.**
Figure: `notebooks/figures/sim_shuffle_comparison.png`.

**Data efficiency.** Match rule verdict: **exceeded at 10 episodes**, the smallest budget. The CNN
trained on 10 episodes already warns about 3 times earlier than the fly (421 against 134 ms) and is
above the fly's whole 95% interval. It used 10 training episodes plus the shared threshold set; the
fly used 30 calibration episodes plus the same threshold set. Because the smallest matching budget
decides, the 1,000-episode budget that was not run could not change this verdict (decisions_log 47).
Figure: `notebooks/figures/data_efficiency.png`.

**Robustness** (CNN at 100 episodes vs fly, clean → severity 3, no retraining or re-thresholding;
warning time with the false-alarm rate beside it):

| shift | CNN warning | CNN false alarms | fly warning | fly false alarms |
|---|---|---|---|---|
| lower contrast | 954 → 1701 ms | 7% → **100%** | 134 → **0 ms** | 8% → 0% |
| motion blur | 954 → 1163 ms | 7% → 24% | 134 → 123 ms | 8% → 7% |
| new background texture | 954 → 691 ms | 7% → 4% | 134 → 123 ms | 8% → 7% |
| extra non-approaching objects | 954 → 871 ms | 7% → 16% | 134 → 132 ms | 8% → 8% |
| pixel noise | 954 → 847 ms | 7% → 10% | 134 → 118 ms | 8% → 6% |

Under lower contrast both models fail, in opposite ways: from the first severity the CNN fires on
every episode (its long "warning" is not detection), and the fly stops firing at all. By the
pre-registered rule there is no single winner: the fly loses less warning time under texture,
extra objects and noise; the CNN's warning grows under blur (with more false alarms). The one
consistent difference is that the fly's false-alarm rate stays at 6-8% under every shift, while the
CNN's rises to 24% (blur) and 16% (extra objects). In absolute terms the CNN still warns at least 5 times
earlier than the fly under every shift except lower contrast.
Figure: `notebooks/figures/robustness_heatmap.png` (warning time).

Figure: `notebooks/figures/robustness_fa_heatmap.png` (false alarms).

**Closed loop** (the drone flies and dodges with each model):

A dodge succeeds if the drone is not hit *and* moved away from the object (head-on: either side).

| model | dodge success, off-centre (n = 50) | head-on (n = 30) | false triggers | crash rate, all 180 |
|---|---|---|---|---|
| real fly circuit | 4% | 0% | 8% | 43% |
| CNN, 100 episodes | 90% | 100% | 7% | 0% |
| CNN, 300 episodes | 94% | 100% | 7% | 0% |

The fly triggers on 86% of off-centre looms but about 155 ms before contact, and the stable dodge
needs about 300-400 ms, so it is almost always hit.
Figure: `notebooks/figures/closed_loop_results.png`.

**Race demo** (5 scripted objects, rendered once, nothing retuned afterwards; decisions_log 42).
CNN (100 episodes): 5/5. Fly circuit: out on the first object; its left giant fiber fired 170 ms
before contact and the drone dodged the correct way, 2 mm too late. The CNN fired 0.8-1.1 s ahead.
Both drones are shown side by side, with the fly's giant-fiber activity and the CNN's trigger
score under each: `notebooks/figures/race_view.mp4` (`python -m demo.race_view --play`).

Figure: `notebooks/figures/race_view_still.png`.

## 5. What the results mean

The comparisons were read by rules fixed before the results were opened (decisions_log 45, 47).

- **Wiring: real ≈ shuffled.** Scrambling which giant fiber each LPLC2/LC4 neuron drives does not
  change what the circuit achieves in the simulator on any pre-registered measure. The Phase II
  advantage in dodge side on synthetic stimuli was not reproduced (65% vs 50%, p = 0.143).
- **Fly vs CNN: the CNN wins.** It exceeds the fly's early warning with only 10 training episodes,
  and with 100 or more it dodges 90-94% of looms in closed loop, against 4% for the fly. This is the
  pre-registered reading "CNN beats fly": the evolved circuit, as rebuilt here, stops being
  competitive at the smallest training budget tested.
- **Robustness: no winner.** The fly's false-alarm rate is steadier under image shifts, but its
  warning stays far shorter, and under lower contrast it goes blind.
- **Why the fly warns late (hypothesis, not tested).** The front end averages the image into 5°
  cells; a small, distant sphere fits inside one cell and only starts to "grow" in the last few
  hundred milliseconds. A finer front end might move the fly's trigger earlier. This was not
  measured here.

The hypothesis, that the real wiring beats shuffled wiring and matches or beats a CNN with little
data, is **not supported** in this simulator. As pre-registered, that is the finding.

## 6. Limitations

- The model is only the LPLC2/LC4 → giant fiber pathway (about 20% of the giant fiber's inputs),
  on a coarse 12 × 12 front end that we designed (not taken from flyvis).
- On this circuit a degree-preserving shuffle can in practice only change which giant fiber each
  neuron drives, so it tests left/right routing, not finer wiring.
- With 20 shuffles, a one-sided p cannot go below 0.048.
- Simulation only: one object per episode, a dark sphere on a plain background, a fixed hovering
  drone while frames are recorded.
- The fixed dodge is slow (needs about 300–400 ms of warning). Closed-loop success therefore mostly
  measures *how early* a model warns.
- The CNN is trained to fire 0.8 s before contact, which is earlier than the fly's grid can see a
  small object grow; this favours the CNN on warning time and is declared.
- The pretrained ResNet-18 baseline and the 1,000-episode CNN budget were not run (compute;
  decisions_log 43, 46-47). The match verdict does not depend on 1,000 (the CNN already exceeded
  the fly at 10).
- The test set false-alarm rates (4-8%) differ from the 5% cap because the cap is set on a
  different set of episodes (the no-dodge threshold set).
- The fly's gain is set with the same 100 no-dodge episodes used for every model's threshold, so the
  fly is not "zero data": 30 calibration episodes plus the shared threshold set.

## 7. References

*(Each entry still to be verified on Google Scholar, plan task 15.3.)*
1. S. Dorkenwald et al., "Neuronal wiring diagram of an adult brain," *Nature*, 2024.
2. J. K. Lappalainen et al., "Connectome-constrained networks predict neural activity across the
   fly visual system," *Nature*, 2024.
3. M. Klapoetke et al., "Ultra-selective looming detection from radial motion opponency,"
   *Nature*, 2017.
4. C. R. von Reyn et al., "A spike-timing mechanism for action selection," *Nature Neuroscience*,
   2014.
5. K. He, X. Zhang, S. Ren, J. Sun, "Deep residual learning for image recognition," *CVPR*, 2016.
6. P. K. Shiu et al., "A Drosophila computational brain model reveals sensorimotor processing,"
   *Nature*, 2024.
7. J. Panerai et al., "Learning to fly: a Gym environment with PyBullet physics for reinforcement
   learning of multi-agent quadcopter control," *IROS*, 2021.
8. B. Hassenstein, W. Reichardt, "Systemtheoretische Analyse der Zeit-, Reihenfolgen- und
   Vorzeichenauswertung bei der Bewegungsperzeption des Rüsselkäfers Chlorophanus,"
   *Z. Naturforsch.*, 1956.

Code, data versions, pre-registration and every decision: the project repository
(`README.md`, `configs/prereg.yaml`, `decisions_log.md`, `progress_log.md`).
