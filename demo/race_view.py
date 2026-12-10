"""Phase 13 (tasks 13.2-13.5): the two-drone race, shown side by side.

Left: the drone flown by the fly circuit, with its giant fibers' membrane potential and spikes.
Right: the drone flown by the CNN, with its trigger score against its threshold.
Each half shows a chase camera behind the drone and, inset, what the drone's own camera sees.
Both drones face the same 5 scripted objects (RACE_SEQUENCE); a drone that is hit is out.

The race is the locked one (decisions_log 42): the same racers (logs/demo, made by
demo.prepare_race) and seeds, flown by the same ClosedLoopEnv. The view only reads the flight
(ClosedLoopEnv.run_episode's on_frame hook), so the outcome is the logged one; the script checks
it and stops if it ever differs. Everything is deterministic, so a run on the day replays
identically.

    .venv/bin/python -m demo.race_view            # run the race, write notebooks/figures/race_view.mp4
    .venv/bin/python -m demo.race_view --play     # ... then play it full screen (ffplay)
    .venv/bin/python -m demo.race_view --play-only  # play the saved video
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from demo.race_demo import RACE_SEQUENCE, load_cnn_controller, load_fly_controller
from sim.closed_loop import ClosedLoopEnv, ClosedLoopResult
from sim.episodes import DRONE_POS, plan_episode

OUT = Path("notebooks/figures/race_view.mp4")
STILL = Path("notebooks/figures/race_view_still.png")
RACERS = (Path("logs/demo/race_inputs.json"), Path("logs/demo/checkpoints"))
# The race as logged on 2026-12-07 (logs/jobs/race_demo.log): (crashed, dodge side) per object.
EXPECTED = {
    "fly": [(False, None), (True, "right")],
    "cnn": [(False, None), (False, "right"), (False, None), (False, "right"), (False, "left")],
}
CHASE_W, CHASE_H = 480, 300
FPS = 30
HOLD_FRAMES = 24  # result shown after each object, before the next
BLUE, RED, GREEN, YELLOW = "#4C9BE8", "#E8524C", "#5BC46A", "#F5C542"


@dataclass
class Track:
    """What one drone did on one object, frame by frame."""

    t: list[float] = field(default_factory=list)
    chase: list[np.ndarray] = field(default_factory=list)
    cam: list[np.ndarray] = field(default_factory=list)
    drone_px: list[tuple[float, float] | None] = field(default_factory=list)
    triggered: list[bool] = field(default_factory=list)
    dodge: list[str | None] = field(default_factory=list)
    score: list[float] = field(
        default_factory=list
    )  # CNN trigger score (nan before it has 6 frames)
    gf_v: np.ndarray | None = None  # fly: (n_steps, 2) mV
    gf_spikes: dict | None = None
    steps_per_frame: int = 1
    dt_ms: float = 0.1
    result: ClosedLoopResult | None = None


class ChaseCamera:
    """Fixed camera behind and above the drone's start, looking down the approach path (+x)."""

    def __init__(self, env: ClosedLoopEnv):
        p = env.p
        eye = DRONE_POS + np.array([-1.5, 0.0, 0.55])
        target = DRONE_POS + np.array([2.5, 0.0, -0.25])
        self.view = p.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1])
        self.proj = p.computeProjectionMatrixFOV(
            fov=55.0, aspect=CHASE_W / CHASE_H, nearVal=0.05, farVal=40.0
        )
        self._m = np.array(self.proj).reshape(4, 4).T @ np.array(self.view).reshape(4, 4).T

    def image(self, env: ClosedLoopEnv) -> np.ndarray:
        p = env.p
        _w, _h, rgb, _d, _s = p.getCameraImage(
            CHASE_W,
            CHASE_H,
            self.view,
            self.proj,
            renderer=p.ER_TINY_RENDERER,
            physicsClientId=env.env.CLIENT,
        )
        return np.asarray(rgb, np.uint8).reshape(CHASE_H, CHASE_W, 4)[..., :3].copy()

    def pixel(self, xyz: np.ndarray) -> tuple[float, float] | None:
        c = self._m @ np.append(xyz, 1.0)
        if c[3] <= 0:
            return None
        x, y = c[0] / c[3], c[1] / c[3]
        return (x + 1) / 2 * CHASE_W, (1 - y) / 2 * CHASE_H


def fly_one(env: ClosedLoopEnv, cam: ChaseCamera, plan, ctrl, is_fly: bool) -> Track:
    tr = Track()
    last = {"p": float("nan")}  # the CNN's score on this frame; nan if it did not score one
    if not is_fly:  # record the CNN's score without changing how it decides
        orig = ctrl.predict_window

        def predict(window):
            out = orig(window)
            last["p"] = out[0]
            return out

        ctrl.predict_window = predict

    def on_frame(env, t, state, obj_pos, frame, triggered, dodge_side):
        tr.t.append(t)
        tr.chase.append(cam.image(env))
        tr.cam.append((np.clip(frame, 0, 1) * 255).astype(np.uint8))
        tr.drone_px.append(cam.pixel(np.asarray(state[:3])))
        tr.triggered.append(triggered)
        tr.dodge.append(dodge_side)
        tr.score.append(last["p"])
        last["p"] = float("nan")  # after the trigger the CNN stops scoring; so does the plot

    tr.result = env.run_episode(plan, ctrl, on_frame=on_frame)
    if is_fly:
        tr.gf_v = np.array(ctrl.gf_v)
        tr.gf_spikes = {s: np.array(k) for s, k in ctrl.gf_spike_steps.items()}
        tr.steps_per_frame = ctrl.steps_per_frame
        tr.dt_ms = ctrl.p.dt_ms
    else:
        ctrl.predict_window = orig
    return tr


def run(fly, cnn) -> list[dict]:
    """The race, object by object; a hit drone is out. Returns per-object tracks."""
    env = ClosedLoopEnv()
    cam = ChaseCamera(env)
    out = {"fly": False, "cnn": False}
    rows = []
    try:
        for k, sp in enumerate(RACE_SEQUENCE, 1):
            plan = plan_episode(sp.kind, sp.seed, subset=sp.subset)
            row = {"k": k, "plan": plan}
            for name, ctrl in (("fly", fly), ("cnn", cnn)):
                if out[name]:
                    row[name] = None
                    continue
                tr = fly_one(env, cam, plan, ctrl, is_fly=name == "fly")
                r = tr.result
                print(
                    f"[race] object {k} {sp.kind}: {name} triggered={r.triggered} "
                    f"dodge={r.dodge_side} crashed={r.crashed} ok={r.dodge_success}",
                    flush=True,
                )
                row[name] = tr
                out[name] = r.crashed
            rows.append(row)
    finally:
        env.close()
    got = {
        n: [(row[n].result.crashed, row[n].result.dodge_side) for row in rows if row[n]]
        for n in ("fly", "cnn")
    }
    if got != EXPECTED:
        raise SystemExit(f"race outcome differs from the logged race: {got} != {EXPECTED}")
    return rows


# ---------- drawing ----------


class View:
    def __init__(self, cnn_threshold: float, speed: float):
        self.fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#111418")
        f = self.fig
        self.banner = f.text(
            0.5, 0.955, "", ha="center", va="center", color="white", fontsize=19, fontweight="bold"
        )
        self.score = f.text(0.5, 0.905, "", ha="center", va="center", color="#C8CDD4", fontsize=13)
        speed_txt = "" if speed == 1 else f"{speed:g}× speed"
        f.text(0.985, 0.012, speed_txt, ha="right", color="#8A9099", fontsize=10)
        f.text(
            0.015,
            0.012,
            "FlyPilot: same 5 objects, same simulator, same 0.7 m sidestep. "
            "A drone that is hit is out.",
            color="#8A9099",
            fontsize=10,
        )
        self.cnn_threshold = cnn_threshold
        self.side = {}
        for name, x0, title, colour in (
            ("fly", 0.015, "Fly circuit: FlyWire wiring, nothing trained", BLUE),
            ("cnn", 0.51, "CNN: trained on 100 episodes", RED),
        ):
            f.text(
                x0 + 0.2375, 0.858, title, ha="center", color=colour, fontsize=14, fontweight="bold"
            )
            ax = f.add_axes([x0, 0.345, 0.475, 0.5])
            ax.set_axis_off()
            im = ax.imshow(np.zeros((CHASE_H, CHASE_W, 3), np.uint8))
            ring = ax.plot([], [], "o", ms=22, mfc="none", mec=colour, mew=2.5)[0]
            tag = ax.text(0, 0, "", color=colour, fontsize=10, fontweight="bold", ha="center")
            status = ax.text(
                0.02,
                0.05,
                "",
                transform=ax.transAxes,
                fontsize=16,
                fontweight="bold",
                color="white",
                bbox={"facecolor": "black", "alpha": 0.7, "pad": 5},
            )
            out_txt = ax.text(
                0.5,
                0.5,
                "",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=26,
                fontweight="bold",
                color=RED,
            )
            inset = f.add_axes([x0 + 0.475 - 0.104, 0.845 - 0.185, 0.1, 0.178])
            inset.set_xticks([])
            inset.set_yticks([])
            for s in inset.spines.values():
                s.set_color(colour)
                s.set_linewidth(2)
            cam_im = inset.imshow(np.zeros((128, 128), np.uint8), cmap="gray", vmin=0, vmax=255)
            inset.text(
                0.5,
                0.04,
                "drone camera",
                transform=inset.transAxes,
                ha="center",
                va="bottom",
                color="white",
                fontsize=8,
                bbox={"facecolor": "black", "alpha": 0.6, "pad": 1.5},
            )
            tax = f.add_axes([x0 + 0.055, 0.115, 0.41, 0.19], facecolor="#1B2026")
            tax.tick_params(colors="#C8CDD4", labelsize=9)
            for s in tax.spines.values():
                s.set_color("#4A5059")
            tax.set_xlabel("time in this object (ms)", color="#C8CDD4", fontsize=9)
            d = {
                "im": im,
                "ring": ring,
                "tag": tag,
                "status": status,
                "out": out_txt,
                "cam": cam_im,
                "tax": tax,
            }
            if name == "fly":
                tax.set_ylabel("giant fiber (mV)", color="#C8CDD4", fontsize=9)
                tax.set_ylim(-56, -41)
                d["thr"] = tax.axhline(-45, color="#C8CDD4", ls="--", lw=1)
                d["l"] = tax.plot([], [], color=YELLOW, lw=1.3, label="left GF")[0]
                d["r"] = tax.plot([], [], color="#B07CF0", lw=1.3, label="right GF")[0]
                d["ls"] = tax.plot([], [], "|", color=YELLOW, ms=12, mew=2)[0]
                d["rs"] = tax.plot([], [], "|", color="#B07CF0", ms=12, mew=2)[0]
                tax.legend(
                    loc="upper left",
                    fontsize=8,
                    facecolor="#1B2026",
                    labelcolor="#C8CDD4",
                    edgecolor="#4A5059",
                )
            else:
                tax.set_ylabel("trigger score", color="#C8CDD4", fontsize=9)
                tax.set_yscale("log")
                tax.set_ylim(1e-4, 1.5)
                tax.axhline(cnn_threshold, color="#C8CDD4", ls="--", lw=1)
                tax.text(
                    0.99,
                    cnn_threshold * 1.4,
                    "threshold",
                    transform=tax.get_yaxis_transform(),
                    ha="right",
                    color="#C8CDD4",
                    fontsize=8,
                )
                d["p"] = tax.plot([], [], color=RED, lw=1.5)[0]
            self.side[name] = d

    def draw(self, row, i, n, scores, hold: bool) -> np.ndarray:
        plan = row["plan"]
        kind = {
            "approaching": "on a collision course",
            "passing": "passing by (no dodge needed)",
            "receding": "moving away (no dodge needed)",
        }[plan.kind]
        self.banner.set_text(f"Object {row['k']} of {len(RACE_SEQUENCE)}: {kind}")
        self.score.set_text(
            f"handled so far:  fly circuit {scores['fly']}   |   CNN {scores['cnn']}"
        )
        for name, d in self.side.items():
            tr = row[name]
            if tr is None:
                d["out"].set_text("OUT\n(hit earlier)")
                d["im"].set_data(np.full((CHASE_H, CHASE_W, 3), 30, np.uint8))
                d["cam"].set_data(np.zeros((128, 128), np.uint8))
                for key in ("ring",):
                    d[key].set_data([], [])
                d["tag"].set_text("")
                d["status"].set_text("")
                self._trace(name, d, None, 0)
                continue
            d["out"].set_text("")
            j = min(i, len(tr.t) - 1)
            d["im"].set_data(tr.chase[j])
            d["cam"].set_data(tr.cam[j])
            px = tr.drone_px[j]
            if px is not None:
                d["ring"].set_data([px[0]], [px[1]])
                d["tag"].set_position((px[0], px[1] + 34))
                d["tag"].set_text("drone")
            r = tr.result
            ended = i >= len(tr.t) - 1
            if hold or (ended and r.crashed):
                if r.crashed:
                    d["status"].set_text("HIT: OUT")
                    d["status"].set_color(RED)
                elif r.dodge_success:
                    msg = "DODGED" if r.triggered else "HELD STILL"
                    d["status"].set_text(f"{msg}: OK")
                    d["status"].set_color(GREEN)
                else:
                    d["status"].set_text("WRONG MOVE")
                    d["status"].set_color(YELLOW)
            elif tr.triggered[j]:
                arrow = "LEFT" if tr.dodge[j] == "left" else "RIGHT"
                d["status"].set_text(f"DODGE {arrow}")
                d["status"].set_color(YELLOW)
            else:
                d["status"].set_text("watching")
                d["status"].set_color("white")
            self._trace(name, d, tr, j)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()

    def _trace(self, name, d, tr, j):
        tax = d["tax"]
        if tr is None:
            for key in ("l", "r", "ls", "rs", "p"):
                if key in d:
                    d[key].set_data([], [])
            return
        t_end_ms = max(1.0, tr.t[-1] * 1000 + 1000 / FPS)
        tax.set_xlim(0, t_end_ms)
        if name == "fly":
            n = (j + 1) * tr.steps_per_frame
            v = tr.gf_v[:n]
            tms = np.arange(len(v)) * tr.dt_ms
            d["l"].set_data(tms, v[:, 0])
            d["r"].set_data(tms, v[:, 1])
            for side, key, y in (("left", "ls", -42.5), ("right", "rs", -41.7)):
                sp = tr.gf_spikes[side]
                sp = sp[sp < n] * tr.dt_ms
                d[key].set_data(sp, np.full(len(sp), y))
        else:
            s = np.array(tr.score[: j + 1])
            tms = np.array(tr.t[: j + 1]) * 1000
            ok = np.isfinite(s)
            d["p"].set_data(tms[ok], np.clip(s[ok], 1e-4, 1))


def _encoder() -> list[str]:
    """H.264 (plays in PowerPoint and any player): x264 if present, else Fedora's OpenH264."""
    have = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"], check=False, capture_output=True, text=True
    ).stdout
    if "libx264" in have:
        return ["-vcodec", "libx264", "-crf", "20"]
    if "libopenh264" in have:
        return ["-vcodec", "libopenh264", "-b:v", "6M"]
    return ["-vcodec", "mpeg4", "-q:v", "3"]


def render(rows, threshold: float, speed: float, out: Path, still: Path) -> Path:
    view = View(threshold, speed)
    fps_out = FPS * speed
    ff = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-r",
            f"{fps_out:g}",
            "-i",
            "-",
            "-pix_fmt",
            "yuv420p",
            *_encoder(),
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    scores = {"fly": 0, "cnn": 0}
    still_done = False
    try:
        for row in rows:
            n = max(len(row[x].t) for x in ("fly", "cnn") if row[x] is not None)
            for i in range(n):
                img = view.draw(row, i, n, scores, hold=False)
                ff.stdin.write(img.tobytes())
                fly = row["fly"]
                if (
                    not still_done
                    and fly is not None
                    and fly.result.triggered
                    and i < len(fly.t)
                    and fly.triggered[i]
                ):
                    plt.imsave(still, img)
                    still_done = True
            for x in ("fly", "cnn"):
                if row[x] is not None and row[x].result.dodge_success:
                    scores[x] += 1
            for _ in range(HOLD_FRAMES):
                ff.stdin.write(view.draw(row, n, n, scores, hold=True).tobytes())
        # final card
        view.banner.set_text(f"Final: fly circuit {scores['fly']}/5, CNN {scores['cnn']}/5")
        hit = [r["fly"].result for r in rows if r["fly"] is not None and r["fly"].result.crashed]
        if hit and hit[0].ttc_at_trigger_s is not None:
            view.score.set_text(
                f"the fly circuit fired {1000 * hit[0].ttc_at_trigger_s:.0f} ms before contact; "
                "the stable dodge needs about 300-400 ms"
            )
        elif hit:
            view.score.set_text("the fly circuit did not fire before contact")
        view.fig.canvas.draw()
        img = np.asarray(view.fig.canvas.buffer_rgba())[..., :3].copy()
        for _ in range(int(FPS * 2.5)):
            ff.stdin.write(img.tobytes())
    finally:
        ff.stdin.close()
        ff.wait()
        plt.close(view.fig)
    return out


def play(path: Path) -> None:
    subprocess.run(["ffplay", "-autoexit", "-fs", "-loglevel", "error", str(path)], check=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=0.5, help="playback speed (0.5 = half speed)")
    ap.add_argument("--play", action="store_true", help="play the video full screen when done")
    ap.add_argument("--play-only", action="store_true", help="just play the saved video")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    if a.play_only:
        play(a.out)
        return
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed to write the video")
    fly = load_fly_controller(RACERS[0])
    cnn = load_cnn_controller(RACERS[1] / "cnn_from_scratch_b100_s0.pt")
    if fly is None or cnn is None:
        raise SystemExit("racers missing: run `.venv/bin/python -m demo.prepare_race` first")
    print("[race] flying the race (both drones, 5 objects)...", flush=True)
    rows = run(fly, cnn)
    print("[race] outcome matches the logged race; drawing the video...", flush=True)
    path = render(rows, cnn.threshold, a.speed, a.out, STILL)
    print(f"[race] wrote {path} and {STILL}", flush=True)
    if a.play:
        play(path)


if __name__ == "__main__":
    main()
