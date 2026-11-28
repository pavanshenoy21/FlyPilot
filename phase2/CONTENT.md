# FlyPilot — Phase 2 Presentation Content Guide

**Course:** Bio-Inspired Engineering (EL), RVCE Semester 3  
**Team:** Pavan Shenoy P (1RV25CS123) · Pranav Aggarwal (1RV25CS127) · Pratham G Bhat (1RV25CS131)  
**Date of Presentation:** November 2026

> This document gives you slide-by-slide content, speaker notes, and the exact figures to use from the `figures/` folder next to this file.

---

## SLIDE 1 — Title

**Title:** FlyPilot: Giving a Drone the Escape Reflex of a Fruit Fly

**Subtitle:** Phase 2 Progress Report — Bio-Inspired Engineering EL

**Visual:** A side-by-side: photo of a fruit fly escaping (or a looming swatter image) | a drone. No text clutter.

**Speaker note:**
> "Phase 1 was the idea. Today we show what we've actually built — a spiking neural circuit copied neuron-by-neuron from the fly's brain, running live on a simulated drone."

---

## SLIDE 2 — Recap: The Problem (30 seconds)

**Headline:** Small drones need fast, robust collision avoidance — without large datasets or heavy compute.

**Three bullets:**
- CNNs need thousands of labelled examples and degrade under lighting or texture shifts
- A fruit fly solves this in milliseconds with ~300 neurons and no training
- **Idea:** copy that circuit exactly from the mapped connectome and use it as a drone's eye

**Visual:** None needed — keep it clean text.

---

## SLIDE 3 — The Biology: How the Fly Does It

**Headline:** The fly's escape reflex is a 3-layer circuit, fully mapped.

**Content:**

```
Camera (compound eye)
      ↓
T4 / T5 — motion detectors (ON/OFF channels)
      ↓
LPLC2 & LC4 — looming-selective neurons (they respond to objects growing, not just moving)
      ↓
Giant Fiber (DNp01) — one per side, left and right
      ↓
Escape jump / wingbeat
```

**Key facts to say aloud:**
- LPLC2 and LC4 fire when an object expands in the visual field (looming)
- Two Giant Fibers: LEFT GF fires → dodge left; RIGHT GF fires → dodge right
- This is documented at synapse level in **FlyWire** — the first full fly brain connectome (Dorkenwald et al., Nature 2024)

**Visual:** Draw the circuit chain on the slide (a simple flow diagram — no figure needed here, or use `circuit_subgraph.png` on the next slide).

---

## SLIDE 4 — The Data: FlyWire Connectome

**Headline:** We use real synapse counts from FlyWire snapshot 783.

**What we extracted (Gate G1 — PASS):**

| | Left Giant Fiber | Right Giant Fiber |
|---|---|---|
| LPLC2 neurons | 94 | 95 |
| LC4 neurons | 54 | 50 |
| Total connections | 148 | 145 |
| Total synapses | 832 | 1,053 |

**Key finding:** 100% of connections are **same-side** — every LPLC2/LC4 neuron feeds the giant fiber on its own side. No contralateral wiring.

**🖼 Figure:** `figures/circuit_subgraph.png` — the actual connectome subgraph visualised as a network

**Speaker note:**
> "The 293 connections here are real. We didn't design this circuit — we read it off the fly's brain."

---

## SLIDE 5 — What We Built: The Full Pipeline

**Headline:** Five components, assembled in Phases 2–7.

```
1. FlyWire data → subgraph (connectome/)
         ↓
2. Synthetic stimuli: looming, passing, receding (sim/stimuli.py)
         ↓
3. Fly-like front end: 12×12 grid + Reichardt ON/OFF motion detectors (fly/frontend.py)
         ↓
4. LIF spiking network: weights = synapse count × 0.275 mV, 0.1 ms steps (fly/lif.py)
         ↓
5. Circuit runner: stimulus → spikes → Giant Fiber trigger (fly/circuit.py)
```

**What "frozen" means:** no learning, no gradient — every weight is set by the connectome and stays fixed forever.

**Additional facts:**
- 142 automated tests (pytest), all passing
- Two tuned numbers only: input gain (5.6234) and a 2.7% left/right correction
- Everything else is from biology

**Visual:** Keep as a clean flow diagram on the slide.

---

## SLIDE 6 — Component: Synthetic Visual Stimuli

**Headline:** We test on three stimulus types — the circuit must pass only one.

| Stimulus | What it is | Expected response |
|---|---|---|
| **Looming** | Dark sphere approaching head-on | Giant fiber FIRES (threat detected) |
| **Passing** | Object crossing sideways at constant size | No fire (not a threat) |
| **Receding** | Object moving away | No fire (not a threat) |

**How they're made:** analytic geometry — exact time-to-collision known for every frame, 30 fps, 128×128 pixels, anti-aliased sphere edges.

**🖼 Figure:** `figures/synthetic_stimuli.png` — contact sheet showing all three stimulus kinds

**🖼 Also show:** `figures/looming_frames.png` — frame-by-frame view of a single looming stimulus

---

## SLIDE 7 — Component: Fly-Like Front End

**Headline:** The circuit "sees" through a 12×12 grid of motion detectors — like a fly's facet eye.

**What the front end does:**
1. **Coarse grid** — downsample 128×128 camera frame to 12×12 (5° per cell, matching fly facet spacing)
2. **Reichardt detectors** — ON-channel and OFF-channel, 4 directions each; detect local motion
3. **Receptive-field kernels** — each LPLC2/LC4 neuron's RF is placed at its real synapse position from FlyWire

**🖼 Figure:** `figures/receptive_fields.png` — the RF map: where each neuron "looks" in visual space

**🖼 Also show:** `figures/frontend_responses.png` — how each stimulus kind drives the front end (looming grows, passing is constant, receding shrinks)

**Speaker note:**
> "The receptive fields come from the connectome data, not from a model. We use the lobula synapse positions to find where each neuron's inputs are in space."

---

## SLIDE 8 — Component: LIF Spiking Network

**Headline:** Each neuron is a leaky integrate-and-fire cell with published constants.

**The neuron model (Shiu et al. 2024):**

| Parameter | Value |
|---|---|
| Membrane time constant (τ_mem) | 20 ms |
| Refractory period | 2 ms |
| Synaptic time constant (τ_syn) | 5 ms |
| Synaptic delay | 1 ms |
| Weight per synapse | 0.275 mV |
| Threshold | –50 mV |

**How wiring becomes weight:**  
`W[post, pre] = sign(transmitter) × synapse_count × 0.275 mV`

- Acetylcholine → +1 (excitatory)
- GABA / Glutamate → –1 (inhibitory)

All 293 of our connections are acetylcholine (excitatory). No inhibition in this pathway.

**🖼 Figure:** `figures/circuit_raster.png` — spike raster for one looming stimulus: each row is a neuron, each dot is a spike. Giant Fiber fires last (thick tick), well before impact.

---

## SLIDE 9 — Calibration: Tuning the Input Gain

**Headline:** One number was tuned — the input gain — by a pre-registered rule.

**What "input gain" is:** a scale factor on how strongly motion drives the LPLC2/LC4 neurons. Too low → no spikes even for looming. Too high → fires for everything.

**How it was tuned:**
- 30 stimuli (10 of each kind), seeds 1000–1009 → calibration set
- Sweep 25 candidate gain values
- Choose the smallest gain where ≥9/10 looming stimuli fire the GF

**Result:** gain = **5.6234** (split: left 5.4778, right 5.7729 to correct the natural left/right asymmetry in the connectome)

**🖼 Figure:** `figures/calibration_curve.png` — detection rate vs gain sweep; the chosen operating point marked

**Speaker note:**
> "This is the only real 'design choice' we made after seeing data. Everything else — weights, topology, timing — comes from the biology."

---

## SLIDE 10 — Gate G2: The Circuit Actually Works

**Headline:** Held-out test — 150 stimuli the calibration set never saw.

**Results (Gate G2 — PASS ✅):**

| Measure | Result |
|---|---|
| Looming objects caught | **50 / 50** (100%; 95% CI: 93–100%) |
| False alarms on passing stimuli | **0 / 50** |
| False alarms on receding stimuli | **0 / 50** |
| **Total false alarm rate** | **0 / 100** (upper bound: 3.7%) |
| Median warning time before impact | **189 ms** |
| Middle 80% of warning times | 129 – 233 ms |
| Correct dodge side (off-centre looms) | **45 / 46** (98%) |

**🖼 Figure:** `figures/heldout_results_split.png` — three-panel result: detection bars (looming/passing/receding), warning-time histogram, left/right balance on head-on looms

**Speaker note:**
> "189 ms before impact. At typical drone speeds that's about 15–30 cm of reaction distance — enough to dodge."

---

## SLIDE 11 — The Control: Does the Wiring Actually Matter?

**Headline:** We shuffled the circuit 20 times to ask: is the real connectome routing special?

**What the shuffle does:**
- Keep all 293 neurons, same synapse counts, same transmitters
- Randomly reassign which Giant Fiber each neuron feeds (preserving in-degree and out-degree)
- Each shuffle is tuned with the **same procedure** as the real circuit

**What stays the same:** neuron count, synapse count, receptive fields, motion front end, LIF constants, firing thresholds

**What changes:** only who connects to whom (left vs right GF routing)

**Result — the real wiring wins:**

| Measure | Real circuit | 20 shuffles (mean, range) | Real beats |
|---|---|---|---|
| Correct dodge side | **98%** | 47% (15–76%) | **all 20** (p = 0.048) |
| Warning time (each tuned) | **189 ms** | 174 ms (166–189) | 19 of 20 |
| Warning time (same gain) | **189 ms** | 171 ms (167–175) | **all 20** |
| Looms caught / false alarms | 100% / 0% | 100% / 0% | tie |

**🖼 Figure:** `figures/shuffle_histogram.png` — histogram of 20 shuffled circuits (grey bars) with real circuit marked (blue line)

**Speaker note:**
> "The shuffle gives 47% dodge accuracy — basically coin flip — because it mixes up which eye feeds which GF. The real fly wiring gives 98%, because every neuron feeds the GF on its own side. That's what the connectome does that matters."

---

## SLIDE 12 — What "p = 0.048" Actually Means

**Headline:** The result is pre-registered and statistically significant on dodge direction.

**Plain-language interpretation:**
- **Dodge side (p = 0.048):** if the real wiring were no better than a random rewire, the chance of beating all 20 shuffles is 1 in 21 ≈ 4.8%. This is a one-sided permutation test.
- **Warning time (p = 0.095):** real beats 19 of 20 — suggestive but not established at p < 0.05 with 20 shuffles.

**What the result means biologically:**
> The correct left/right routing in the fly connectome is what gives the escape direction — not just the existence of LPLC2/LC4 neurons, not just the LIF dynamics. The specific wiring matters.

**What we're honest about:**
- 20 shuffles is the maximum for p < 0.05 at this test
- The control only tests left/right routing (because every real neuron has exactly 1 connection)
- Synthetic stimuli are simpler than real drone footage

---

## SLIDE 13 — Live Demo

**Headline:** Side-by-side: real fly circuit vs best shuffled circuit (seed 0, the best shuffle at 76%)

**🖼 Video:** `figures/phase2_demo.mp4` — play this in full screen

**What the video shows:**
- Same looming stimulus on both sides simultaneously
- Spike activity rising in real time (each dot = one neuron spike)
- **Real circuit:** LEFT Giant Fiber fires first → drone dodges LEFT (away from the object)
- **Shuffled circuit:** RIGHT Giant Fiber fires first → drone would dodge RIGHT (into the object)
- Scoreboard on screen: Real 45/46 | This shuffle 35/46 | Average shuffle 47%

**🖼 Fallback image (if video doesn't play):** `figures/phase2_demo_final.png` — final frame of the clip

---

## SLIDE 14 — What's Next: Phase 3 (Simulator Integration)

**Headline:** The next step is running the circuit in a physics drone simulator.

**Phase 8 (in progress):**
- Episode generator built: approaching / passing / receding objects in 3D (PyBullet)
- Objects approach from different angles; "off-centre" vs "head-on" split implemented
- **Pending:** decide the dodge-side scoring rule (Decision 32)

**Upcoming:**
| Phase | Work |
|---|---|
| 9 | Closed-loop drone: fly circuit triggers a sidestep in physics simulation |
| 10 | Small CNN baseline — trained from scratch on drone simulator episodes |
| 11 | ResNet-18 baseline — pretrained backbone, fine-tuned on drone data |
| 12–14 | Comparison: early warning, data efficiency, robustness |
| 15–17 | Final report and poster |

**🖼 Figure:** `figures/sim_episodes.png` — the episode generator output: approaching, passing, receding in the drone simulator

---

## SLIDE 15 — Summary: What Phase 2 Delivered

**Headline:** A working, tested, pre-registered biological vision system for a drone.

| ✅ | Deliverable |
|---|---|
| ✅ | Connectome subgraph from FlyWire (293 connections, 1,885 synapses) |
| ✅ | Leaky integrate-and-fire spiking network with published constants |
| ✅ | Fly-like motion front end (12×12 Reichardt detectors, biological RFs) |
| ✅ | Input gain calibrated by a pre-registered rule — frozen forever |
| ✅ | Gate G2 passed: 100% detection, 0% false alarms, 189 ms warning |
| ✅ | Shuffle control: 20 rewired circuits, pre-registered, Gate G3 passed |
| ✅ | Real wiring beats all 20 shuffles on dodge direction (p = 0.048) |
| ✅ | Demo clip showing the difference in real time |
| ✅ | 142 automated tests, all passing |
| 🔄 | Simulator integration (Phase 8, in progress) |

**Key claim:**  
> The specific connectome wiring — not just the neuron type or the spiking dynamics — is what gives the fly's escape reflex its direction accuracy. FlyPilot demonstrates this in a reproducible, pre-registered engineering context.

---

## SLIDE 16 — Why This Is Bio-Inspired Engineering (Course Connection)

**Headline:** The shuffle control is the bio-inspired engineering experiment.

**The core question:**
> Does evolved biological structure give a measurable engineering advantage, or could any random structure with the same components work just as well?

**Answer from Phase 2:**
> The real connectome wiring gives 98% dodge accuracy. Random rewiring of the same neurons gives 47% — coin flip. The structure matters.

**Why this is relevant:**
- Not copying the neuron type — copying the **specific synaptic routing**
- Uses open connectome data (Dorkenwald et al., Nature 2024; Klapoetke et al., Nature 2017)
- Pre-registered: a loss would have been equally valid as a finding
- Modest compute (runs on a laptop CPU), no large datasets

---

## SLIDE 17 — Q&A Prep / Likely Questions

**Q: Isn't a 12×12 grid too coarse?**  
A: Yes, deliberately. The fly's compound eye has ~5° facets; our grid matches that resolution. A CNN will see the full 128×128 — that's part of the Phase 3 comparison. The fly circuit is at a resolution disadvantage by design, to make the bio-inspired claim conservative.

**Q: Why only 20 shuffles?**  
A: With a one-sided permutation test, 20 shuffles gives a minimum p of 1/21 = 0.048. That's the threshold we aimed for. Each additional shuffle takes ~5 minutes of compute; we can run more for the final report.

**Q: What if the CNN beats the fly?**  
A: That's a valid finding, pre-registered as such. It would show where evolved circuits stop being competitive and how much training data it takes to match them. The whole point of pre-registration is that a negative result is still science.

**Q: Does LPLC2/LC4 account for all of the Giant Fiber's input?**  
A: No — only about 20%. The real GF gets input from many other neurons. We model the looming-detection pathway only. Stated as a limitation in the report.

**Q: Why use LIF neurons instead of a simpler threshold model?**  
A: LIF gives us biologically realistic timing (refractory period, synaptic delay, membrane decay). The constants are from Shiu et al. 2024, who modelled this exact circuit. A simpler model would lose the temporal dynamics that give the 189 ms warning.

---

## APPENDIX: Figures Reference

| Figure file | Used on slide | What it shows |
|---|---|---|
| `circuit_subgraph.png` | Slide 4 | FlyWire subgraph: LPLC2+LC4 → Giant Fiber network |
| `synthetic_stimuli.png` | Slide 6 | Contact sheet of all 3 stimulus kinds |
| `looming_frames.png` | Slide 6 | Frame-by-frame view of a looming stimulus |
| `receptive_fields.png` | Slide 7 | RF map: where each neuron looks in visual space |
| `frontend_responses.png` | Slide 7 | How stimuli drive the motion detectors |
| `circuit_raster.png` | Slide 8 | Spike raster: one looming stimulus through the LIF network |
| `calibration_curve.png` | Slide 9 | Gain sweep → operating point selected |
| `heldout_results_split.png` | Slide 10 | Gate G2: detection / false alarms / warning time |
| `shuffle_histogram.png` | Slide 11 | Real vs 20 shuffled circuits comparison |
| `subgraph_weights.png` | (optional backup) | Synapse weight distribution, Lorenz curve |
| `phase2_demo.mp4` | Slide 13 | Live demo clip (play this!) |
| `phase2_demo.gif` | Slide 13 | Fallback animated GIF |
| `phase2_demo_final.png` | Slide 13 | Static fallback: final frame of demo |
| `sim_episodes.png` | Slide 14 | Simulator episode generator output |

---

## APPENDIX: Key Numbers to Know Cold

| Number | What it is |
|---|---|
| **293** | Total LPLC2+LC4 → Giant Fiber connections (from FlyWire) |
| **1,885** | Total synapses in those 293 connections |
| **189 LC4, 104 LPLC2** | Neuron breakdown (293 total source neurons) |
| **100%** | Share of connections that are same-side (the key biological fact) |
| **5.6234** | Frozen input gain (the only tuned number that matters) |
| **50/50** | Looming objects caught on the held-out set |
| **0/100** | False alarms on held-out set |
| **189 ms** | Median warning time before impact |
| **98%** | Real circuit dodge-side accuracy |
| **47%** | Average shuffled circuit dodge-side accuracy |
| **p = 0.048** | One-sided permutation p-value (beats all 20 shuffles) |
| **20** | Number of shuffle seeds tested |
| **142** | Automated tests, all passing |
| **0.1 ms** | LIF simulation timestep |
| **0.275 mV** | Weight per synapse (from Shiu et al. 2024) |

---

## APPENDIX: References to Cite

1. Dorkenwald et al. (2024). "Neuronal wiring diagram of an adult brain." *Nature* — FlyWire connectome
2. Lappalainen et al. (2024). "Connectome-constrained networks predict neural activity across the fly visual system." *Nature* — flyvis model
3. Klapoetke et al. (2017). "Ultra-sensitive fluorescent proteins for imaging neuronal activity." *Nature* (also LPLC2 characterisation) — LPLC2 looming detection
4. von Reyn et al. (2014). "A spike-timing mechanism for action selection." *Nature Neuroscience* — Giant Fiber escape timing
5. Shiu et al. (2024). — LIF neuron constants used in this model
