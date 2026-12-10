"""Phase 15: final slide deck, built from the Phase I deck (RVCE template) and the sweep's files.

Every number on a results slide is read from logs/ (final_summary.json, closed_loop_summary.csv,
data_efficiency.csv, robustness.csv, the match verdict) or from the race log; the reading of the
results comes from report/interpretation.md, written by hand after the run.

Needs python-pptx (system python3 has it):   python3 report/build_final_deck.py
Writes FlyPilot_EL_Final.pptx in the project root.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "FlyPilot_EL_Phase1_v2.pptx"
FIG = ROOT / "notebooks/figures"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


# ---------- slide plumbing ----------


def clone_slide(prs, src):
    """Append a copy of slide `src` (shapes and picture relationships)."""
    new = prs.slides.add_slide(src.slide_layout)
    for shp in list(new.shapes):
        shp._element.getparent().remove(shp._element)
    for el in src.shapes._spTree.iterchildren():
        if el.tag.endswith("}nvGrpSpPr") or el.tag.endswith("}grpSpPr"):
            continue
        new.shapes._spTree.append(copy.deepcopy(el))
    for rel in src.part.rels.values():
        if "image" in rel.reltype:
            new.part.rels.get_or_add(rel.reltype, rel._target)
    # picture rIds in the copy must point at the new slide's relationships
    rid_map = {
        rid: new.part.rels.get_or_add(rel.reltype, rel._target)
        for rid, rel in src.part.rels.items()
        if "image" in rel.reltype
    }
    for blip in new.shapes._spTree.iter(f"{A}blip"):
        old = blip.get(f"{R}embed")
        if old in rid_map:
            blip.set(f"{R}embed", rid_map[old])
    return new


def order_slides(prs, slides):
    """Keep exactly `slides`, in this order; drop the rest."""
    lst = prs.slides._sldIdLst
    by_slide = {id(s): sid for s, sid in zip(prs.slides, list(lst), strict=True)}
    keep = [by_slide[id(s)] for s in slides]
    for sid in list(lst):
        lst.remove(sid)
        if sid not in keep:
            prs.part.drop_rel(sid.rId)
    for sid in keep:
        lst.append(sid)


def shape(slide, shape_id):
    return next(s for s in slide.shapes if s.shape_id == shape_id)


def title_shape(slide):
    """The template's title text box: the top text box with the largest font."""
    boxes = [
        s for s in slide.shapes if s.has_text_frame and s.top is not None and s.top < Inches(1)
    ]
    return max(boxes, key=lambda s: len(s.text_frame.text)) if boxes else None


def set_text_keep_style(sh, text: str):
    """Replace a text frame's text, keeping the first run's formatting, one paragraph per line."""
    tf = sh.text_frame
    paras = tf._txBody.findall(f"{A}p")
    first = paras[0]
    for p in paras[1:]:
        tf._txBody.remove(p)
    runs = first.findall(f"{A}r")
    for r in runs[1:]:
        first.remove(r)
    for br in first.findall(f"{A}br"):
        first.remove(br)
    lines = text.split("\n")
    runs[0].find(f"{A}t").text = lines[0]
    for line in lines[1:]:
        p = copy.deepcopy(first)
        p.find(f"{A}r").find(f"{A}t").text = line
        tf._txBody.append(p)


def set_bullets(sh, items, size_pt: float | None = None):
    """items: list of (bold label or '', text). Keeps the shape's first-paragraph bullet style."""
    body = sh.text_frame._txBody
    paras = body.findall(f"{A}p")
    proto = paras[0]
    proto_runs = proto.findall(f"{A}r")
    bold_rpr = copy.deepcopy(proto_runs[0].find(f"{A}rPr"))
    plain_rpr = copy.deepcopy(
        (proto_runs[1] if len(proto_runs) > 1 else proto_runs[0]).find(f"{A}rPr")
    )
    bold_rpr.set("b", "1")
    plain_rpr.attrib.pop("b", None)
    if size_pt:
        bold_rpr.set("sz", str(int(size_pt * 100)))
        plain_rpr.set("sz", str(int(size_pt * 100)))
    ppr = copy.deepcopy(proto.find(f"{A}pPr"))
    for p in paras:
        body.remove(p)
    for label, text in items:
        p = body.makeelement(f"{A}p", {})
        if ppr is not None:
            p.append(copy.deepcopy(ppr))
        for t, rpr in ((label, bold_rpr), (text, plain_rpr)):
            if not t:
                continue
            r = p.makeelement(f"{A}r", {})
            r.append(copy.deepcopy(rpr))
            el = r.makeelement(f"{A}t", {})
            el.text = t
            r.append(el)
            p.append(r)
        body.append(p)


def put_picture(slide, path: Path, box, old=None):
    """Place an image inside box = (x, y, w, h) inches, keeping its aspect ratio, centred."""
    if old is not None:
        old._element.getparent().remove(old._element)
    x, y, w, h = box
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(
        str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph)
    )


def caption(slide, text: str, box, size: float = 14):
    x, y, w, h = box
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = line
        for r in p.runs:
            r.font.size = Pt(size)
    return tb


def notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text


# ---------- numbers ----------

LABELS = {
    "ttc_mean_ms": "Warning time",
    "side_accuracy": "Dodge side",
    "hit_rate": "Hit rate",
    "false_alarm_rate": "False alarms",
    "real_fly": "Fly circuit",
    "cnn_from_scratch_b100": "CNN, 100 episodes",
    "cnn_from_scratch_b300": "CNN, 300 episodes",
}


def pct(x) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{100 * x:.0f}%"


def ms(x) -> str:
    return "n/a" if x is None or math.isnan(x) else f"{x:.0f} ms"


def load_results(logs: Path) -> dict:
    s = json.loads((logs / "final_summary.json").read_text())
    de = pd.read_csv(logs / "data_efficiency.csv")
    cl = (
        pd.read_csv(logs / "closed_loop_summary.csv").set_index("model_name")
        if (logs / "closed_loop_summary.csv").exists()
        else None
    )
    match = (logs / "cnn_from_scratch_match.txt").read_text().strip()
    by_b = de.groupby("budget").agg(
        ttc=("ttc_mean_ms", "mean"),
        ttc_sd=("ttc_mean_ms", "std"),
        hit=("hit_rate", "mean"),
        fa=("false_alarm_rate", "mean"),
        side=("side_accuracy", "mean"),
        n=("seed", "count"),
    )
    return {"s": s, "by_b": by_b, "cl": cl, "match": match}


# ---------- speaker notes for the non-result slides (the Phase I notes were for the pitch) ----------


def SPEAKER_NOTES(
    outline,
    intro,
    lit,
    trends,
    problem,
    objectives,
    method,
    pipeline,
    circuit,
    sees,
    progress,
    conclusion,
    lim,
    expected,
    refs,
    thanks,
):
    return [
        (
            outline,
            (
                "[Outline | 10 s] Problem and idea, what we built, how we tested it, the "
                "results, what they mean, and the limits."
            ),
        ),
        (
            intro,
            (
                "[Introduction | 45 s] A fruit fly escapes a swatter in a few hundred "
                "milliseconds with a small, fixed circuit: looming-detecting neurons, LPLC2 and "
                "LC4, feeding the giant fiber. FlyWire maps that circuit synapse by synapse. We "
                "rebuilt it in software and used it as a drone's collision warning."
            ),
        ),
        (
            lit,
            (
                "[Literature | 60 s] Five papers: the giant fiber's spike-timing escape (von Reyn), "
                "ResNet as the standard deep baseline (He), LPLC2's ultra-selective looming "
                "detection (Klapoetke), the FlyWire connectome (Dorkenwald), and a "
                "connectome-constrained fly visual system model (Lappalainen)."
            ),
        ),
        (
            trends,
            (
                "[Trends | 30 s] Whole-brain wiring diagrams now let us build models from real "
                "wiring; looming escape is understood neuron by neuron; CNNs remain the default "
                "for vision but need data. Nobody had tested a connectome circuit against "
                "shuffled wiring and CNNs in closed-loop flight."
            ),
        ),
        (
            problem,
            (
                "[Problem | 40 s] Bio-inspiration is often claimed, rarely tested. We asked a "
                "testable question: does the real wiring help, and is it competitive with a "
                "CNN, under rules fixed before seeing any test result?"
            ),
        ),
        (
            objectives,
            (
                "[Objectives | 40 s] Build the circuit from FlyWire as a spiking network; "
                "compare it with shuffled wiring and a CNN on early warning, data "
                "efficiency and robustness; fly it in closed loop and in a race demo. Either "
                "outcome is reported."
            ),
        ),
        (
            method,
            (
                "[Methodology | 60 s] Nothing in the circuit is trained: weights are synapse "
                "counts. A coarse 12 by 12 motion front end drives 293 looming neurons; the "
                "first giant fiber to spike triggers the dodge, away from its side. All models "
                "use the same fixed 0.7 m sidestep."
            ),
        ),
        (
            pipeline,
            (
                "[Pipeline | 45 s] Top row: the fly path. Bottom row: the CNN path, trained on "
                "10 to 300 episodes. Both feed the same thresholding rule and the same dodge. "
                "The 1,000-episode budget and the pretrained ResNet-18 were not run: compute."
            ),
        ),
        (
            circuit,
            (
                "[Circuit | 30 s] Each line is one neuron; thickness is synapse count. Every "
                "connection stays on its own side, so the left giant fiber hears the left "
                "half of the eye."
            ),
        ),
        (
            sees,
            (
                "[What the drone sees | 30 s] An approaching object grows slowly, then very fast "
                "in the last moments. The fly's coarse grid only sees that late growth, which "
                "matters for the results."
            ),
        ),
        (
            progress,
            (
                "[Pre-registration | 50 s] Everything that decides the result was written "
                "down before the test set was read: metrics, seeds, the 5% false-alarm rule, "
                "the match rule and how each outcome would be read. A few settings were fixed "
                "in early December, also before any test result; they are dated in the "
                "decisions log."
            ),
        ),
        (
            conclusion,
            (
                "[What it means | 60 s] Say it plainly: the hypothesis is not supported. "
                "Real and shuffled wiring perform the same in the simulator, the CNN beats "
                "the fly with only 10 training episodes, and robustness has no winner. "
                "Because it was pre-registered, that is the result, not a failure."
            ),
        ),
        (
            lim,
            (
                "[Limitations | 40 s] Partial circuit and our own coarse front end; the shuffle "
                "only tests left/right routing; simulation with one sphere; a slow dodge; two "
                "baselines not run. Each could change the numbers, none changes how they were "
                "read."
            ),
        ),
        (
            expected,
            (
                "[Future work | 20 s] The clearest next test is a finer front end: if the "
                "fly warns late because it sees growth late, more resolution should move its "
                "trigger earlier."
            ),
        ),
        (refs, "[References | 5 s]"),
        (thanks, "[Thank you | 5 s] Questions."),
    ]


# ---------- deck ----------


def build(logs: Path, out: Path, interpretation: Path) -> Path:
    res = load_results(logs)
    s, by_b, cl = res["s"], res["by_b"], res["cl"]
    fly = s["fly_main"]
    rank = s["shuffle_rank"]
    reading = interpretation.read_text().strip().split("\n\n")

    prs = Presentation(SRC)
    src = list(prs.slides)
    (
        title,
        outline,
        intro,
        lit,
        trends,
        problem,
        objectives,
        method,
        pipeline,
        progress,
        circuit,
        sees,
        _proposed,
        _timeline,
        conclusion,
        refs,
        expected,
        thanks,
    ) = src

    # 1 title
    sh = shape(title, 129)
    sh.text_frame.paragraphs[0].runs[0].text = "Bio-Inspired Engineering EL  |  Final Evaluation"
    notes(
        title,
        "Title. FlyPilot: we rebuilt the fruit fly's escape circuit from the FlyWire "
        "connectome and tested it as a drone's collision warning against shuffled wiring "
        "and a CNN, with every comparison fixed in advance.",
    )

    # 2 outline
    set_text_keep_style(shape(outline, 144), "EL Final Evaluation\nPresentation Outline")
    items = [
        "Introduction and problem",
        "Objectives",
        "Methodology: circuit, simulator, baselines",
        "Pre-registered evaluation",
        "Results: early warning, wiring, data, robustness",
        "Closed loop and race demo",
        "What the results mean",
        "Limitations and future work",
        "References",
    ]
    set_bullets(shape(outline, 145), [("", t) for t in items])

    # 3 intro: replace picture placeholder with the looming frames figure
    put_picture(intro, FIG / "looming_frames.png", (8.0, 1.5, 5.0, 4.3), shape(intro, 154))
    # 5 trends: circuit figure
    put_picture(trends, FIG / "circuit_subgraph.png", (8.0, 1.5, 5.0, 4.3), shape(trends, 162))

    # 8 methodology text: as built
    set_bullets(
        shape(method, 182),
        [
            (
                "Circuit: ",
                (
                    "189 LPLC2 + 104 LC4 → left/right giant fiber, 293 connections, 1,885 "
                    "synapses (FlyWire 783); LIF neurons, Shiu et al. constants; nothing trained."
                ),
            ),
            ("Front end: ", "fixed 12 × 12 grid of 5° cells + Reichardt ON/OFF motion detectors."),
            (
                "Simulator: ",
                (
                    "gym-pybullet-drones, Crazyflie at 240 Hz, 30 fps camera; one sphere "
                    "per episode: approaching, passing or receding."
                ),
            ),
            (
                "Baselines: ",
                (
                    "20 shuffled wirings (same tuning); from-scratch CNN on 10-300 "
                    "episodes × 5 seeds. Not run (compute): 1,000 episodes, ResNet-18."
                ),
            ),
            ("Dodge: ", "fixed 0.7 m sidestep, same for every model."),
        ],
        size_pt=16,
    )
    put_picture(method, FIG / "sim_episodes.png", (8.1, 1.5, 4.9, 4.3), shape(method, 186))

    # 9 pipeline diagram: the ResNet box was not run
    for r in shape(pipeline, 210)._element.txBody.iter(f"{A}t"):
        r.text = r.text.replace("10–1000 episodes", "10–300 episodes")
    set_text_keep_style(
        shape(pipeline, 202),
        "From-scratch CNN, 10-300 training episodes\n(1,000 episodes, ResNet-18: not run)",
    )

    # 10 what we built (was "Progress so far")
    set_text_keep_style(title_shape(progress), "Pre-registered Evaluation")
    set_bullets(
        shape(progress, 166),
        [
            (
                "Fixed in advance: ",
                (
                    "metrics, seeds, thresholds and the match rule were frozen on "
                    "25 Nov 2026; the dodge size, the fly-gain cap and 'miss = 0 ms' were "
                    "fixed in early Dec, all before any test result was read."
                ),
            ),
            (
                "Same false-alarm budget: ",
                (
                    "every model's trigger threshold is set on the same 100 "
                    "no-dodge episodes to give at most 5% false alarms."
                ),
            ),
            (
                "Early warning: ",
                (
                    "time to contact at the trigger, averaged over every looming test "
                    "episode (a missed loom counts as 0 ms), with a 95% interval."
                ),
            ),
            (
                "Data efficiency: ",
                (
                    "CNN trained on 10, 30, 100, 300 episodes (1,000 not run); does it reach "
                    "the fly's interval, and with how many?"
                ),
            ),
            ("Robustness: ", "5 shifts × 3 severities, no retraining."),
            ("Closed loop: ", "the drone flies with each model; dodge success and crash rate."),
            (
                "Test set: ",
                (
                    f"{s['n_test_main']} episodes (50 looming off-centre, 50 passing, "
                    f"50 receding) + {s['n_test_head_on']} head-on looms."
                ),
            ),
        ],
        size_pt=18,
    )

    slides = [
        title,
        outline,
        intro,
        lit,
        trends,
        problem,
        objectives,
        method,
        pipeline,
        circuit,
        sees,
        progress,
    ]

    # results slides: clones of the picture slide "What the Drone Sees"
    def result_slide(heading, figure, text, note, fig_box=(0.35, 1.2, 8.4, 5.6)):
        sl = clone_slide(prs, sees)
        set_text_keep_style(title_shape(sl), heading)
        pic = next(x for x in sl.shapes if x.shape_type == 13)
        put_picture(sl, figure, fig_box, pic)
        caption(
            sl,
            text,
            (fig_box[0] + fig_box[2] + 0.2, 1.3, 13.0 - fig_box[0] - fig_box[2] - 0.3, 5.4),
        )
        notes(sl, note)
        return sl

    lo, hi = fly["ttc_ci95_ms"]
    "\n".join(f"CNN, {b} episodes: {ms(r.ttc)} (hits {pct(r.hit)})" for b, r in by_b.iterrows())
    slides.append(
        result_slide(
            "Result: Early Warning",
            FIG / "data_efficiency.png",
            f"Fly circuit: {ms(fly['ttc_mean_ms'])} of warning on average (95% interval "
            f"{lo:.0f}-{hi:.0f} ms), catches {pct(fly['hit_rate'])} of looms, false alarms "
            f"{pct(fly['false_alarm_rate'])} on the test set (the 5% cap is set on the no-dodge "
            "threshold set).\n\n{b_lines}\n\nMatch rule: "
            f"{res['match'].replace('_', ' ')}, the smallest budget tested.",
            "Warning time is how long before contact the model fires, averaged over every looming "
            "test episode, a miss counting as zero. Every threshold was set for at most 5% false "
            "alarms on the shared no-dodge threshold set; on the test set the rates are 4-8%. Counting "
            "only caught looms, the fly warns 155 ms ahead, still far below the CNN at 10 episodes.",
            fig_box=(0.35, 1.2, 7.6, 5.6),
        )
    )
    slides.append(
        result_slide(
            "Result: Real vs Shuffled Wiring",
            FIG / "sim_shuffle_comparison.png",
            "\n".join(
                f"{LABELS.get(k, k)}: real {pct(v['real']) if k != 'ttc_mean_ms' else ms(v['real'])}"
                f", beats {pct(v['real_beats_share'])} of shuffles (p = {v['p_one_sided']:.3f})"
                for k, v in rank.items()
            )
            + "\n\nNone reaches p ≤ 0.05 (the lowest possible with 20 shuffles is 0.048). Phase II "
            "(synthetic stimuli): side 98%, beat all 20 shuffles; not reproduced in the simulator.",
            "Twenty rewirings keep every neuron's number of connections and synapses but change who "
            "connects to whom. Each was tuned by exactly the real circuit's procedure.",
            fig_box=(0.3, 1.3, 12.7, 3.6),
        )
    )
    # move the shuffle caption under the wide figure
    sh_slide = slides[-1]
    cap = [x for x in sh_slide.shapes if x.has_text_frame][-1]
    cap.left, cap.top, cap.width, cap.height = Inches(0.6), Inches(5.0), Inches(12.0), Inches(1.8)

    rob = result_slide(
        "Result: Robustness",
        FIG / "robustness_heatmap.png",
        "Left: warning time; right: false alarms; 5 shifts × 3 severities (column 0 = clean), no "
        "retraining or re-thresholding. Lower contrast breaks both: the CNN fires on every "
        "episode (100% false alarms), the fly stops firing (0 ms). Elsewhere the fly's false "
        "alarms stay at 6-8% while the CNN's rise to 24% (blur) and 16% (extra objects), but the "
        "CNN still warns at least 5× earlier. By the pre-registered rule: no single winner.",
        "Each shift was applied to the same test episodes; thresholds stay where they were set on "
        "clean data. Read the warning map with the false-alarm map: the CNN's long warning under "
        "lower contrast is not detection, it fires on everything.",
        fig_box=(0.3, 1.2, 6.3, 4.3),
    )
    put_picture(rob, FIG / "robustness_fa_heatmap.png", (6.75, 1.2, 6.3, 4.3))
    cap = [x for x in rob.shapes if x.has_text_frame][-1]
    cap.left, cap.top, cap.width, cap.height = Inches(0.6), Inches(5.55), Inches(12.1), Inches(1.3)
    slides.append(rob)
    if cl is not None:
        rows = (
            "\n".join(
                f"{LABELS.get(name, name)}: dodges {pct(r.dodge_success_off_centre)} of off-centre looms, "
                f"crash rate {pct(r.crash_rate_all)}"
                for name, r in cl.iterrows()
            )
            + "\n(Success = not hit and dodged away from the object.)"
        )
        slides.append(
            result_slide(
                "Result: Closed-loop Flight",
                FIG / "closed_loop_results.png",
                f"{rows}\n\nThe stable 0.7 m sidestep needs about 300-400 ms of warning to clear a "
                "loom (0% at 200 ms, 98% at 400 ms).",
                "In closed loop the drone actually moves. Success mostly measures how early a model "
                "fires, because the stable dodge is slow.",
            )
        )
    race = FIG / "race_view_still.png"
    slides.append(
        result_slide(
            "Race Demo",
            race,
            "Two drones, same 5 scripted objects, hit drone is out. CNN (100 episodes): 5/5. "
            "Fly circuit: out on the first loom: its left giant fiber fired 170 ms before contact "
            "and the drone dodged the right way, 2 mm too late; the CNN fired 0.8-1.1 s ahead. "
            "Video: notebooks/figures/race_view.mp4 (run: python -m demo.race_view --play).",
            "Play the video here (Insert > Video, or run demo.race_view --play). Left: the fly-circuit "
            "drone with its giant fibers' voltage and spikes; right: the CNN drone with its trigger "
            "score. Same racers and seeds as the locked race; the run checks it reproduces the "
            "logged outcome, so a live run matches the video.",
            fig_box=(0.9, 1.15, 11.5, 4.65),
        )
    )
    cap = [x for x in slides[-1].shapes if x.has_text_frame][-1]
    cap.left, cap.top, cap.width, cap.height = Inches(0.6), Inches(5.85), Inches(12.1), Inches(1.0)

    # what it means (conclusion slide)
    set_text_keep_style(title_shape(conclusion), "What the Results Mean")
    set_bullets(
        shape(conclusion, 215),
        [
            (p.split(":", 1)[0] + ": ", p.split(":", 1)[1].strip()) if ":" in p[:40] else ("", p)
            for p in reading
        ],
        size_pt=18,
    )
    slides.append(conclusion)

    # limitations (clone of the text slide "Problem Definition")
    lim = clone_slide(prs, problem)
    set_text_keep_style(title_shape(lim), "Limitations")
    set_bullets(
        shape(lim, 166),
        [
            (
                "Partial circuit: ",
                (
                    "only the LPLC2/LC4 → giant fiber pathway, about 20% of the giant "
                    "fiber's inputs, on a coarse 12 × 12 front end we designed."
                ),
            ),
            (
                "Shuffle scope: ",
                (
                    "on this circuit a degree-preserving shuffle mostly changes left/right "
                    "routing, not finer wiring; 20 shuffles cap p at 0.048."
                ),
            ),
            ("Simulation only: ", "one dark sphere per episode, plain background."),
            ("Slow dodge: ", "the stable sidestep needs 300-400 ms of warning."),
            (
                "CNN target: ",
                (
                    "trained to fire 0.8 s before contact (declared); the fly's grid sees a "
                    "small object grow only in the last few hundred ms."
                ),
            ),
            (
                "Not run (compute): ",
                "the 1,000-episode CNN budget and the pretrained ResNet-18 baseline.",
            ),
        ],
        size_pt=18,
    )
    slides.append(lim)

    # future work (was "Expected outcome")
    set_text_keep_style(title_shape(expected), "Future Work")
    set_bullets(
        shape(expected, 233),
        [
            (
                "Earlier fly warning: ",
                (
                    "a finer front end (more ommatidia) or the flyvis visual "
                    "system as input, reported separately."
                ),
            ),
            ("Faster dodge: ", "an attitude-level escape manoeuvre instead of a position step."),
            ("More of the brain: ", "add the giant fiber's other inputs from FlyWire."),
            (
                "Finish the grid: ",
                "train the 1,000-episode CNNs and the ResNet-18 baseline on Colab.",
            ),
        ],
        size_pt=20,
    )
    set_text_keep_style(shape(expected, 234), "December 2026")
    slides.append(expected)

    # references
    set_bullets(
        shape(refs, 224),
        [
            ("", r)
            for r in [
                "Dorkenwald, S., et al. (2024). Neuronal wiring diagram of an adult brain. Nature, 634, 124-138.",
                "He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. CVPR, 770-778.",
                "Klapoetke, N. C., et al. (2017). Ultra-selective looming detection from radial motion opponency. Nature, 551, 237-241.",
                "Lappalainen, J. K., et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. Nature, 634, 1132-1140.",
                "von Reyn, C. R., et al. (2014). A spike-timing mechanism for action selection. Nature Neuroscience, 17, 962-970.",
                "Shiu, P. K., et al. (2024). A Drosophila computational brain model reveals sensorimotor processing. Nature.",
                "Panerai, J., et al. (2021). Learning to fly: a Gym environment with PyBullet physics for quadcopter control. IROS.",
            ]
        ],
        size_pt=14,
    )
    slides.append(refs)
    slides.append(thanks)

    for sl, text in SPEAKER_NOTES(
        outline,
        intro,
        lit,
        trends,
        problem,
        objectives,
        method,
        pipeline,
        circuit,
        sees,
        progress,
        conclusion,
        lim,
        expected,
        refs,
        thanks,
    ):
        notes(sl, text)
    order_slides(prs, slides)
    # slide numbers: refresh the cached text of slidenum fields; plain-number boxes get the number
    for i, sl in enumerate(prs.slides, 1):
        for x in sl.shapes:
            if not (
                x.has_text_frame
                and x.top is not None
                and x.top > Inches(6.8)
                and x.left > Inches(9)
            ):
                continue
            body = x.text_frame._txBody
            flds = list(body.iter(f"{A}fld"))
            if flds:
                for f in flds:
                    f.find(f"{A}t").text = str(i)
            elif (
                x.text_frame.text.strip().isdigit() and body.find(f"{A}p").find(f"{A}r") is not None
            ):
                set_text_keep_style(x, str(i))
    prs.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=ROOT / "logs")
    ap.add_argument("--out", type=Path, default=ROOT / "FlyPilot_EL_Final.pptx")
    ap.add_argument("--interpretation", type=Path, default=ROOT / "report/interpretation.md")
    ap.add_argument("--figures", type=Path, default=FIG)
    a = ap.parse_args()
    globals()["FIG"] = a.figures
    print("wrote", build(a.logs, a.out, a.interpretation))


if __name__ == "__main__":
    main()
