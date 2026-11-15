"""Phase 8.1: the scripted episode generator in the drone simulator (locked decision 19).

One object per episode, on a straight line at constant speed. The drone hovers at a fixed pose
and its forward camera (gym-pybullet-drones, 60 degree view, 128 x 128, 30 fps) records frames.

Two parts, so the geometry can be tested without the simulator:
  plan_episode(kind, seed) -> EpisodePlan   numpy only: parameters, path, exact TTC per frame
  render(plan)            -> Episode         PyBullet: frames from the drone's camera

Kinds (all three share the same ranges of size, speed and direction, so the path separates them,
not the starting size):
  approaching  collision course: the line passes within 0.8 x (R + DRONE_RADIUS_M) of the camera,
               so the sphere hits the drone; frames stop at the last frame before contact
  passing      near miss: the same kind of approach, but the line misses the drone's protective
               sphere sideways by MISS_MARGIN_M; frames run PASS_AFTER_S past closest approach
  receding     starts near on a bearing inside the view and moves straight away

Collision ("impact") = the object's surface reaches the drone's protective sphere: a sphere of
radius DRONE_RADIUS_M around the camera. TTC(t) = the exact first time this happens, minus t
(quadratic in t; NaN if it never happens). Phase 9 must use the same definition for a "hit".

Coordinates: world frame of the simulator. The drone sits at DRONE_POS facing +x; +y is the
LEFT of the image, +z is up.

Side labels (scoring rule PROPOSED in 8.2, awaiting Pavan, decisions_log 32: correct dodge = away
from path_side):
  image_side_start  where the object first appears (sign of the first frame's azimuth)
  path_side         the side of the drone the path's line passes (its lateral offset at closest
                    approach): for approaching, the side of the drone it hits; a sidestep away from
                    it is the one that increases the miss distance
On 500 approaching plans the two disagree about half the time (8.1 check), because each path is
aimed at a random point on the drone, independent of the direction it comes from.

Declared simplifications (decisions_log 31): the drone is held fixed (no physics) while frames
are recorded, so hover jitter over the checkered floor does not add motion; the object is
kinematic (no physics); no shadow is visible (checked: only the object's own pixels change).

Every path keeps the sphere at least floor_clearance_m above the floor (redrawn otherwise; found in
8.1 when downward paths sank into the floor).

Ranges are read from configs/prereg.yaml (episodes.ranges, proposed until Gate G4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

GENERATOR_VERSION = "episodes-1"  # cache key (8.4) = this + a hash of prereg's episodes block
KINDS = ("approaching", "passing", "receding")
FPS = 30.0
SIZE = 128
FOV_DEG = 60.0  # the library camera
DRONE_POS = np.array([0.0, 0.0, 1.0])
CAMERA_UP_M = 0.0397  # the library puts the camera L = arm length above the drone's centre
EYE = DRONE_POS + np.array([0.0, 0.0, CAMERA_UP_M])
OBJECT_GREY = 0.10  # dark object, as in the synthetic stimuli
PREREG = Path("configs/prereg.yaml")


def ranges(path: Path = PREREG) -> dict:
    cfg = yaml.safe_load(path.read_text())["episodes"]
    return {
        "ranges": {k: tuple(v) for k, v in cfg["ranges"].items()},
        "drone_radius_m": float(cfg["collision"]["drone_radius_m"]),
        "collision_offset_fraction": float(cfg["collision"]["collision_offset_fraction"]),
        "miss_margin_m": tuple(cfg["passing"]["miss_margin_m"]),
        "pass_after_s": float(cfg["passing"]["frames_after_closest_approach_s"]),
        "max_start_bearing_deg": float(cfg["field_of_view"]["max_start_bearing_deg"]),
        "off_centre_min_fraction": float(cfg["subsets"]["off_centre_min_fraction"]),
        "head_on_max_fraction": float(cfg["subsets"]["head_on_max_fraction"]),
        "floor_clearance_m": float(cfg["floor_clearance_m"]),
    }


@dataclass(frozen=True)
class EpisodePlan:
    kind: str
    seed: int
    params: dict
    times_s: np.ndarray  # [T]
    pos: np.ndarray  # [T, 3] object centre, world frame
    ttc_s: np.ndarray  # [T] exact time to contact; nan if the object never hits
    azimuth_deg: np.ndarray  # [T] + = left of image centre
    elevation_deg: np.ndarray  # [T] + = above
    angular_radius_deg: np.ndarray  # [T]
    version: str = GENERATOR_VERSION


@dataclass(frozen=True)
class Episode:
    plan: EpisodePlan
    frames: np.ndarray  # [T, SIZE, SIZE] float32 in [0, 1], greyscale
    object_px: np.ndarray = field(default=None)  # [T] pixels covered by the object (segmentation)
    centroid_px: np.ndarray = field(default=None)  # [T, 2] (column, row) of those pixels

    # the same fields as sim.stimuli.Stimulus, so the fly code runs on an Episode unchanged
    @property
    def kind(self) -> str:
        return self.plan.kind

    @property
    def times_s(self) -> np.ndarray:
        return self.plan.times_s

    @property
    def ttc_s(self) -> np.ndarray:
        return self.plan.ttc_s

    @property
    def params(self) -> dict:
        return self.plan.params


def unit(az_deg: float, el_deg: float) -> np.ndarray:
    """Direction from the eye at azimuth (+ = left) and elevation (+ = up), x forward."""
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def bearing(pos: np.ndarray, eye: np.ndarray = EYE) -> tuple[np.ndarray, np.ndarray]:
    """Azimuth (+ = left) and elevation (+ = up) of points [T, 3] in degrees, seen from the eye."""
    d = np.atleast_2d(pos) - eye
    az = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    el = np.degrees(np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])))
    return az, el


def contact_time(p0: np.ndarray, vel: np.ndarray, reach: float, eye: np.ndarray = EYE) -> float:
    """First t >= 0 with |p0 + vel t - eye| = reach (object surface touches the drone sphere)."""
    d = p0 - eye
    a, b, c = vel @ vel, 2 * d @ vel, d @ d - reach**2
    if c <= 0:
        return 0.0
    disc = b * b - 4 * a * c
    if disc < 0 or a == 0:
        return np.nan
    t = (-b - np.sqrt(disc)) / (2 * a)
    return float(t) if t >= 0 else np.nan


def closest_approach(p0: np.ndarray, vel: np.ndarray, eye: np.ndarray = EYE) -> tuple[float, float]:
    """(time, distance of the object's centre from the eye) at closest approach, t >= 0."""
    t = max(0.0, float(-(p0 - eye) @ vel / (vel @ vel)))
    return t, float(np.linalg.norm(p0 + vel * t - eye))


def _perp(u: np.ndarray, angle: float) -> np.ndarray:
    """A unit vector perpendicular to u, rotated by angle around u (0 = horizontal, to the left)."""
    left = np.cross(np.array([0.0, 0.0, 1.0]), u)
    left /= np.linalg.norm(left)
    up = np.cross(u, left)
    return np.cos(angle) * left + np.sin(angle) * up


SUBSETS = ("off_centre", "head_on")


def _subset(lateral_fraction: float, cfg: dict) -> str:
    f = abs(lateral_fraction)
    if f >= cfg["off_centre_min_fraction"]:
        return "off_centre"
    if f <= cfg["head_on_max_fraction"]:
        return "head_on"
    return "between"


def subset_of(plan: EpisodePlan, cfg: dict | None = None) -> str | None:
    """Scoring class of an approaching episode, from where it hits the drone (decisions_log 32):
    off_centre (a correct side exists), head_on (either side is correct) or between (in neither
    test set). None for passing and receding."""
    if plan.kind != "approaching":
        return None
    cfg = cfg or ranges()
    reach = plan.params["radius_m"] + plan.params["drone_radius_m"]
    return _subset(plan.params["lateral_offset_m"] / reach, cfg)


def correct_dodges(plan: EpisodePlan, cfg: dict | None = None) -> set[str]:
    """Dodge directions scored as correct: away from the side the object hits (off-centre);
    either side (head-on); none for 'between' episodes, which are not scored."""
    sub = subset_of(plan, cfg)
    if sub == "off_centre":
        return {"right" if plan.params["path_side"] == "left" else "left"}
    if sub == "head_on":
        return {"left", "right"}
    return set()


def plan_episode(
    kind: str, seed: int, cfg: dict | None = None, subset: str | None = None
) -> EpisodePlan:
    """Draw one episode's parameters and its exact path. Redraws until the start is in view.
    subset ("off_centre" / "head_on", approaching only) redraws until the hit falls in that class;
    it also selects its own random stream, so subsets never share draws."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if subset is not None and (kind != "approaching" or subset not in SUBSETS):
        raise ValueError(f"subset {subset!r} needs kind 'approaching' and one of {SUBSETS}")
    cfg = cfg or ranges()
    r = cfg["ranges"]
    rd = cfg["drone_radius_m"]
    # every stream has the same length (numpy treats [0, 10] and [0, 10, 0] as the same seed)
    sub_code = 0 if subset is None else 1 + SUBSETS.index(subset)
    rng = np.random.default_rng([KINDS.index(kind), sub_code, seed])
    for _ in range(1000):
        u = {k: float(rng.uniform(*v)) for k, v in r.items()}
        R, v, T = u["radius_m"], u["speed_mps"], u["duration_s"]
        reach = R + rd
        direction = unit(u["azimuth_deg"], u["elevation_deg"])  # from eye to where it comes from
        if kind == "approaching":
            b = cfg["collision_offset_fraction"] * reach * np.sqrt(rng.uniform())
            n = _perp(direction, rng.uniform(0, 2 * np.pi))
            s0 = v * T + np.sqrt(reach**2 - b**2)  # contact exactly at t = T
            p0 = EYE + b * n + direction * s0
            vel = -direction * v
            t_end = T
            extra = {"aim_offset_m": float(b)}
        elif kind == "passing":
            b = reach + rng.uniform(*cfg["miss_margin_m"])
            side = rng.choice([-1.0, 1.0])  # passes to the drone's left (+) or right (-)
            n = _perp(direction, 0.0) * side
            s0 = v * T  # closest approach at t = T
            p0 = EYE + b * n + direction * s0
            vel = -direction * v
            t_end = T + cfg["pass_after_s"]
            extra = {"miss_distance_m": float(b), "passes_on": "left" if side > 0 else "right"}
        else:  # receding
            s0 = u["receding_start_m"] + reach
            p0 = EYE + direction * s0
            vel = direction * v
            t_end = T
            extra = {}
        az0, el0 = bearing(p0)
        ends = np.array([p0, p0 + vel * t_end])  # straight line: lowest point is at an end
        above_floor = ends[:, 2].min() - R >= cfg["floor_clearance_m"]
        in_subset = subset is None or _subset(b * n[1] / reach, cfg) == subset
        if (
            max(abs(az0[0]), abs(el0[0])) <= cfg["max_start_bearing_deg"]
            and above_floor
            and in_subset
        ):
            break
    else:
        raise RuntimeError(f"no valid start in 1000 draws ({kind}, seed {seed})")

    times = np.arange(0.0, t_end - 1e-9, 1.0 / FPS)
    pos = p0 + times[:, None] * vel
    t_hit = contact_time(p0, vel, reach)
    ttc = t_hit - times if np.isfinite(t_hit) else np.full(len(times), np.nan)
    keep = ~(ttc <= 0)  # no frame at or after contact
    times, pos, ttc = times[keep], pos[keep], ttc[keep]
    az, el = bearing(pos)
    dist = np.linalg.norm(pos - EYE, axis=1)
    ang = np.degrees(np.arcsin(np.clip(R / dist, 0, 1)))
    t_ca, d_ca = closest_approach(p0, vel)
    params = {
        "kind": kind,
        "seed": seed,
        "radius_m": R,
        "speed_mps": v,
        "duration_s": T,
        "start_azimuth_deg": float(az[0]),
        "start_elevation_deg": float(el[0]),
        "path_azimuth_deg": u["azimuth_deg"],
        "path_elevation_deg": u["elevation_deg"],
        "start_distance_m": float(dist[0]),
        "contact_s": float(t_hit),
        "closest_approach_s": t_ca,
        "closest_distance_m": d_ca,
        "drone_radius_m": rd,
        **extra,
    }
    if kind != "receding":
        line_t = -(p0 - EYE) @ vel / (vel @ vel)  # closest point of the infinite line
        offset = p0 + vel * line_t - EYE
        params["lateral_offset_m"] = float(offset[1])  # + = passes / hits on the drone's left
        params["vertical_offset_m"] = float(offset[2])
        params["path_side"] = "left" if offset[1] > 0 else "right"
        params["image_side_start"] = "left" if az[0] > 0 else "right"
    return EpisodePlan(kind, seed, params, times, pos, ttc, az, el, ang)


# ---------------------------------------------------------------- rendering (PyBullet)


class Renderer:
    """One headless simulator with the drone at DRONE_POS and one reusable sphere."""

    def __init__(self):
        import pybullet as p
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        self.p = p
        self.env = CtrlAviary(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            physics=Physics.PYB,
            initial_xyzs=DRONE_POS[None, :],
            gui=False,
            record=False,
            user_debug_gui=False,
        )
        self.env.reset(seed=0)
        self.env.IMG_RES = np.array([SIZE, SIZE])
        assert abs(self.env.L - CAMERA_UP_M) < 1e-9, "camera height changed in the library"
        self._radius = None
        self.body = None

    def _sphere(self, radius: float):
        p, c = self.p, self.env.CLIENT
        if self.body is not None:
            p.removeBody(self.body, physicsClientId=c)
        g = OBJECT_GREY
        vs = p.createVisualShape(
            p.GEOM_SPHERE, radius=radius, rgbaColor=[g, g, g, 1], physicsClientId=c
        )
        self.body = p.createMultiBody(
            baseMass=0, baseVisualShapeIndex=vs, basePosition=[100, 0, 1], physicsClientId=c
        )
        self._radius = radius

    def render(self, plan: EpisodePlan) -> Episode:
        p, c = self.p, self.env.CLIENT
        if self._radius != plan.params["radius_m"]:
            self._sphere(plan.params["radius_m"])
        frames = np.empty((len(plan.times_s), SIZE, SIZE), np.float32)
        npx = np.empty(len(plan.times_s), int)
        cen = np.full((len(plan.times_s), 2), np.nan)
        for k, xyz in enumerate(plan.pos):
            p.resetBasePositionAndOrientation(
                self.body, xyz.tolist(), [0, 0, 0, 1], physicsClientId=c
            )
            rgb, _dep, seg = self.env._getDroneImages(0, segmentation=True)
            rgb = np.asarray(rgb, np.float32)[..., :3] / 255.0
            frames[k] = rgb @ np.array([0.299, 0.587, 0.114], np.float32)  # ITU-R BT.601 luma
            m = np.asarray(seg) == self.body
            npx[k] = int(m.sum())
            if npx[k]:
                rows, cols = np.nonzero(m)
                cen[k] = (cols.mean() + 0.5, rows.mean() + 0.5)
        return Episode(plan, frames, npx, cen)

    def close(self):
        self.env.close()


def make_episode(kind: str, seed: int, renderer: Renderer | None = None) -> Episode:
    own = renderer is None
    renderer = renderer or Renderer()
    try:
        return renderer.render(plan_episode(kind, seed))
    finally:
        if own:
            renderer.close()


def focal_px(size: int = SIZE) -> float:
    return (size / 2) / np.tan(np.radians(FOV_DEG) / 2)


def project(pos: np.ndarray) -> np.ndarray:
    """Pinhole projection of world points [T, 3] to (column, row) pixels of the drone camera."""
    d = np.atleast_2d(pos) - EYE
    f = focal_px()
    return np.stack([SIZE / 2 - f * d[:, 1] / d[:, 0], SIZE / 2 - f * d[:, 2] / d[:, 0]], axis=1)


def make_figure(seed: int = 0, path: Path = Path("notebooks/figures/sim_episodes.png")) -> Path:
    """Contact sheet: one episode of each kind (wiring-free; no model is run)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = Renderer()
    try:
        eps = [r.render(plan_episode(k, seed)) for k in KINDS]
    finally:
        r.close()
    fig, axes = plt.subplots(3, 5, figsize=(12, 7.6))
    for row, e in zip(axes, eps, strict=True):
        idx = np.linspace(0, len(e.frames) - 1, 5).astype(int)
        for ax, k in zip(row, idx, strict=True):
            ax.imshow(e.frames[k], cmap="gray", vmin=0, vmax=1)
            ax.set_xlim(-0.5, SIZE - 0.5)
            ax.set_ylim(SIZE - 0.5, -0.5)
            ax.set_xticks([])
            ax.set_yticks([])
            ttc = e.ttc_s[k]
            label = f"TTC {ttc * 1000:.0f} ms" if np.isfinite(ttc) else f"t = {e.times_s[k]:.2f} s"
            ax.set_title(label, fontsize=9)
        row[0].set_ylabel(e.kind, fontsize=11)
    fig.suptitle(
        f"Simulator episodes (gym-pybullet-drones camera, 128 x 128, 30 fps), seed {seed}: "
        "approaching hits the drone, passing misses it, receding moves away",
        fontsize=10.5,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print("wrote", path)
    return path


def summary(n: int = 300) -> dict:
    """Geometry of n planned episodes per kind (numpy only; no rendering, no model)."""
    cfg = ranges()
    out = {}
    for kind in KINDS:
        plans = [plan_episode(kind, s, cfg) for s in range(n)]
        frames = np.array([len(p.times_s) for p in plans])
        start_size = np.array([2 * p.angular_radius_deg[0] for p in plans])

        def mean(key, plans=plans):
            return round(float(np.mean([abs(p.params[key]) for p in plans])), 3)

        out[kind] = {
            "mean_abs_path_azimuth_deg": mean("path_azimuth_deg"),
            "mean_path_elevation_deg": round(
                float(np.mean([p.params["path_elevation_deg"] for p in plans])), 2
            ),
            "mean_radius_m": mean("radius_m"),
            "mean_speed_mps": mean("speed_mps"),
            "frames_median": int(np.median(frames)),
            "frames_range": [int(frames.min()), int(frames.max())],
            "start_size_deg_range": [
                round(float(start_size.min()), 1),
                round(float(start_size.max()), 1),
            ],
            "start_distance_m_range": [
                round(min(p.params["start_distance_m"] for p in plans), 2),
                round(max(p.params["start_distance_m"] for p in plans), 2),
            ],
        }
    return out


def subset_report(n: int = 500, path: Path = Path("logs/episode_subsets.json")) -> dict:
    """Phase 8.2: counts and properties of the scoring classes (numpy only; no model is run)."""
    import json

    cfg = ranges()
    natural = [subset_of(plan_episode("approaching", s, cfg), cfg) for s in range(2 * n)]
    out = {
        "generator_version": GENERATOR_VERSION,
        "natural_share_of_approaching": {
            k: natural.count(k) / len(natural) for k in ("off_centre", "between", "head_on")
        },
    }
    for sub in SUBSETS:
        plans = [plan_episode("approaching", s, cfg, subset=sub) for s in range(n)]
        image_agrees = {}
        for ttc in (1.0, 0.5, 0.3, 0.2, 0.1):
            hits = []
            for p in plans:
                k = int(np.argmin(np.abs(p.ttc_s - ttc)))
                hits.append(("left" if p.azimuth_deg[k] > 0 else "right") == p.params["path_side"])
            image_agrees[f"{int(ttc * 1000)}_ms"] = round(float(np.mean(hits)), 3)
        out[sub] = {
            "n": n,
            "path_side_left": sum(p.params["path_side"] == "left" for p in plans),
            "image_side_start_differs_from_path_side": sum(
                p.params["image_side_start"] != p.params["path_side"] for p in plans
            ),
            "share_where_object_centre_is_on_the_hit_side_at_ttc": image_agrees,
            "mean_radius_m": round(float(np.mean([p.params["radius_m"] for p in plans])), 3),
            "mean_speed_mps": round(float(np.mean([p.params["speed_mps"] for p in plans])), 3),
            "mean_abs_path_azimuth_deg": round(
                float(np.mean([abs(p.params["path_azimuth_deg"]) for p in plans])), 2
            ),
            "median_frames": int(np.median([len(p.times_s) for p in plans])),
        }
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)
    return out


def _miss_after_sidestep(p: EpisodePlan, dy: float) -> float:
    """Gap between object surface and drone sphere at closest approach, drone moved dy (+ = left)."""
    p0, v = p.pos[0], p.pos[1] - p.pos[0]
    eye = EYE + np.array([0.0, dy, 0.0])
    t = -(p0 - eye) @ v / (v @ v)
    return float(
        np.linalg.norm(p0 + v * t - eye) - p.params["radius_m"] - p.params["drone_radius_m"]
    )


def side_checks(n: int = 1000, path: Path = Path("logs/episode_side_checks.json")) -> dict:
    """Phase 8.2 geometry checks behind the side rule (numpy only; no model is run).
    option 1 = all off-centre episodes, scored by the hit side; option 2 = the subset where the
    object comes from the side it hits (image side and hit side agree)."""
    import json

    cfg = ranges()
    plans = [plan_episode("approaching", s, cfg, subset="off_centre") for s in range(n)]
    sets = {
        "option_1_all_off_centre": plans,
        "option_2_comes_from_hit_side": [
            p
            for p in plans
            if ("left" if p.params["path_azimuth_deg"] > 0 else "right") == p.params["path_side"]
        ],
    }
    out = {"generator_version": GENERATOR_VERSION, "window_s": 0.5}
    for name, ps in sets.items():
        res = {"n": len(ps), "sidestep": {}, "readability": {}}
        for d in (0.2, 0.3, 0.5):
            away = [d if p.params["path_side"] == "right" else -d for p in ps]
            ma = np.array([_miss_after_sidestep(p, a) for p, a in zip(ps, away, strict=True)])
            mw = np.array([_miss_after_sidestep(p, -a) for p, a in zip(ps, away, strict=True)])
            res["sidestep"][f"{d}_m"] = {
                "away_from_hit_larger_miss": round(float(np.mean(ma > mw)), 3),
                "away_from_hit_clears": round(float(np.mean(ma > 0)), 3),
                "wrong_way_clears": round(float(np.mean(mw > 0)), 3),
                "neither_clears": round(float(np.mean((ma <= 0) & (mw <= 0))), 3),
            }
        for ttc in (0.3, 0.2, 0.1):
            pos_ok, drift_ok, drift = [], [], []
            for p in ps:
                k = int(np.argmin(np.abs(p.ttc_s - ttc)))
                col = project(p.pos[[max(0, k - 15), k]])[:, 0]
                dcol = col[1] - col[0]
                pos_ok.append(
                    ("left" if p.azimuth_deg[k] > 0 else "right") == p.params["path_side"]
                )
                drift_ok.append(("left" if dcol < 0 else "right") == p.params["path_side"])
                drift.append(abs(dcol))
            res["readability"][f"{int(ttc * 1000)}_ms"] = {
                "image_position_gives_hit_side": round(float(np.mean(pos_ok)), 3),
                "drift_direction_gives_hit_side": round(float(np.mean(drift_ok)), 3),
                "median_drift_px": round(float(np.median(drift)), 1),
                "p10_drift_px": round(float(np.percentile(drift, 10)), 1),
            }
        out[name] = res
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path)
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(summary(), indent=1))
    print(json.dumps(subset_report(), indent=1))
    print(json.dumps(side_checks(), indent=1))
    make_figure()
