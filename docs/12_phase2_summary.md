# 12 — Phase II summary: what we have built so far

FlyPilot, Bio-Inspired Engineering EL, RVCE. 15 Nov 2026. Covers Phases 1–7 of the plan (`docs/07_phased_implementation_plan.md`).

## The idea in one line
A fruit fly escapes a looming swatter using a small, mapped circuit: LPLC2 and LC4 neurons drive the giant fiber. We rebuild that circuit from the FlyWire connectome as a frozen spiking network and test it as a collision-warning "eye". The test is pre-registered, and a loss counts as a valid finding.

## What exists now
| Part | What it is | Status |
|---|---|---|
| **Circuit** | From FlyWire snapshot 783: 189 LPLC2 + 104 LC4 neurons → left and right giant fiber, 293 connections, 1,885 synapses. Every connection is to the giant fiber on the same side. | Gate G1 PASS |
| **Neurons** | Leaky integrate-and-fire network with published constants (Shiu et al. 2024), 0.1 ms steps; weight = synapse count × 0.275 mV, fixed | Built, 14 tests |
| **Fly-like front end** | 12 × 12 grid of 5° cells; fixed Reichardt ON/OFF motion detectors; each neuron's receptive field is placed from its synapse positions in FlyWire | Built, no learning |
| **Tuned numbers** | Only two: an input gain (5.62, calibrated by a pre-registered rule on 30 stimuli) and a 2.7% left/right split (pre-registered symmetry rule) | Frozen |
| **Shuffle control** | 20 rewired circuits: every neuron keeps its connection count and synapses; only who connects to whom changes. Each one is tuned by the same procedure. | Gate G3 PASS |

The whole pipeline is reproducible from the code in `fly/`, `sim/` and `connectome/`, with 142 automated tests.

## Results (synthetic looming, passing and receding objects; held-out set never used for tuning)
**The real circuit (Gate G2 PASS)**
| Measure | Result |
|---|---|
| Looming objects caught | **50/50** (95% interval 93–100%) |
| False alarms on passing or receding objects | **0/100** (upper 95% bound 3.7%) |
| Warning before impact | median **189 ms** (middle 80%: 129–233 ms) |
| Correct dodge side, off-centre objects | **45/46** |

**Real wiring vs 20 shuffled wirings** (figure: `notebooks/figures/shuffle_histogram.png`)
| Measure | Real | Shuffles (mean, range) | Real beats |
|---|---|---|---|
| Correct dodge side | 98% | 47% (15–76%), about chance | **all 20** (p = 0.048) |
| Warning time, each circuit tuned | 189 ms | 174 ms (166–189) | 19 of 20 (p = 0.095) |
| Warning time, all at the same gain | 189 ms | 171 ms (167–175) | all 20 (p = 0.048) |
| Looms caught / false alarms | 100% / 0% | 100% / 0% | tie |

**Demo clip:** `notebooks/figures/phase2_demo.mp4` (and `.gif`). One looming object, the real and one shuffled circuit side by side, every spike shown. The real circuit's left giant fiber fires 169 ms before impact, so the dodge goes away from the object. The shuffled circuit's right giant fiber fires first, so the dodge goes into it. The example was picked by a fixed rule, and the clip shows the totals on screen.

## What this does and does not show
- **Dodge direction comes from the real routing.** A fair question is "isn't that by construction?" Partly, yes. In FlyWire every LPLC2/LC4 neuron feeds the giant fiber on its own side, and the shuffle breaks exactly that. So the result shows that the circuit's actual anatomy gives the escape direction with no training. It does **not** test finer wiring (which neurons connect more strongly), because on this circuit a degree-preserving shuffle can only change left/right routing.
- **Earlier warning is suggestive, not established.** When each shuffle is tuned, its warning time mostly follows the gain it ends up with. The cleaner same-gain comparison favours the real wiring by 14–22 ms.
- **Detection is at ceiling.** Every circuit catches every synthetic loom, so these stimuli cannot separate the circuits on detection.
- **Scope:** synthetic single-object stimuli only. With 20 shuffles, p cannot go below 0.048.
- **Partial input:** LPLC2 and LC4 supply only about 20% of each giant fiber's input synapses in FlyWire. The model is the looming pathway into the giant fiber, not the whole giant fiber (Gate G1 report).
- **Known risk ahead:** the 12 × 12 fly grid only sees an object's growth from about 0.3–0.4 s before impact. A CNN that sees the full-resolution camera image may warn earlier.

## Figures
| | |
|---|---|
| ![Held-out results](../notebooks/figures/heldout_results_split.png) | Real circuit on the held-out set: detection, warning-time spread, left/right balance on head-on looms |
| ![Real vs shuffled](../notebooks/figures/shuffle_histogram.png) | 20 shuffled circuits (grey) against the real circuit (blue) |
| ![Demo final frame](../notebooks/figures/phase2_demo_final.png) | Last frame of the demo clip: real circuit (left) dodges away, shuffle 0 (right) dodges into the object |

## Not built yet (Phases 8–17)
- the drone simulator episodes, with the gain re-calibrated once on 30 of them by the same rule
- the closed-loop drone
- the from-scratch CNN and frozen ResNet-18 baselines
- the main pre-registered comparison: early warning at ≤ 5% false alarms, data efficiency and robustness
- the side-by-side drone race demo

Details are in `docs/10_gate_g1_report.md`, `docs/11_shuffle_control_report.md`, `progress_log.md` and `decisions_log.md`.
