"""Phase 9: Closed-loop drone environment wrapper, fixed sidestep, and controllers.

Runs a 240 Hz PyBullet drone (gym-pybullet-drones CtrlAviary + DSLPIDControl)
with a 30 fps forward camera (every 8th physics step). A controller inspects each
incoming greyscale frame and may trigger a fixed-size sidestep maneuver (left or right).

Collision rule matches sim/episodes.py exactly:
    ||eye_pos(t) - obj_pos(t)|| <= radius_m + drone_radius_m
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from fly.circuit import FRAME_MS, Circuit, load_circuit
from fly.frontend import FPS as FRONTEND_FPS
from fly.frontend import TAU_DELAY_MS, coarse_grid
from fly.lif import LIFNetwork
from fly.shuffle import shuffled_circuit
from sim.episodes import (
    CAMERA_UP_M,
    DRONE_POS,
    FPS,
    OBJECT_GREY,
    SIZE,
    EpisodePlan,
    correct_dodges,
)

PHYSICS_HZ = 240
STEPS_PER_FRAME = PHYSICS_HZ // int(FPS)  # 8
# Dodge manoeuvre (decisions_log 34, Pavan chose "slower but stable", 2026-12-06): a position
# setpoint ramp for the library's DSLPIDControl, no velocity feed-forward (with one the CF2X
# overshoots by 0.2-1.8 m and can flip). The target distance sets the speed; 0.7 m is the largest
# with peak roll <= 30 degrees (29.9) and height within 2 cm. That threshold was chosen by Claude
# after a first hover grid, for Pavan's review. Measured with no object and no model by
# sim/dodge_profile.py (logs/dodge_profile.json): 1.2 cm sideways 0.2 s after the trigger, 6.3 cm
# at 0.3 s, 29 cm at 0.5 s. Same manoeuvre for every model (locked decision 20).
SIDESTEP_M = 0.70
SIDESTEP_DURATION_S = 0.20
AFTER_CLOSEST_APPROACH_S = 0.5  # approaching episodes are flown on until the object has gone past


class Controller(Protocol):
    """Frame-by-frame collision-avoidance controller."""

    def reset(self) -> None: ...

    def step(self, frame: np.ndarray) -> tuple[bool, str | None]:
        """Process one 128x128 greyscale frame in [0, 1].
        Returns (triggered, threat_side) where threat_side is 'left' or 'right'.
        """
        ...


def trigger_delay_s(controller: Controller) -> float:
    """Time from the arrival of the triggering frame to the trigger itself. The fly circuit reports
    its first giant-fiber spike inside the frame period; a controller without the attribute (the
    CNNs) decides the moment the frame arrives (compute time ignored)."""
    return float(getattr(controller, "trigger_delay_s", 0.0))


class StreamingFlyController:
    """Frame-by-frame wrapper around the connectome LIF circuit (Phase 9.3 / 9.4)."""

    def __init__(self, circuit: Circuit, input_gain: dict | float):
        self.circuit = circuit
        self.input_gain = input_gain
        self.p = circuit.params
        self.steps_per_frame = round(FRAME_MS / self.p.dt_ms)
        self.net = LIFNetwork(circuit.counts * self.p.w_syn_mV, self.p)
        if isinstance(input_gain, dict):
            side = circuit.side[circuit.source_idx]
            self._gain = np.where(side == "left", input_gain["left"], input_gain["right"])
        else:
            self._gain = float(input_gain)
        self._prev_grid: np.ndarray | None = None
        self._delayed: np.ndarray | None = None
        self._alpha = float(np.exp(-1000.0 / (FRONTEND_FPS * TAU_DELAY_MS)))
        self.reset()

    def reset(self) -> None:
        self.net.reset()
        self._prev_grid = None
        self._delayed = None
        self._triggered = False
        self._threat_side: str | None = None
        self.trigger_delay_s = 0.0
        self.gf_v: list[tuple[float, float]] = []  # (left, right) mV after every LIF step
        self.gf_spike_steps: dict[str, list[int]] = {"left": [], "right": []}

    def step(self, frame: np.ndarray) -> tuple[bool, str | None]:
        grid = coarse_grid(frame[None, ...])[0].astype(np.float64)
        n = grid.shape[-1]
        if self._prev_grid is None:
            self._prev_grid = grid
            self._delayed = np.zeros((2, n, n), dtype=np.float64)
            motion = np.zeros((4, n, n), dtype=np.float32)
        else:
            diff = grid - self._prev_grid
            self._prev_grid = grid
            c = np.stack([np.maximum(diff, 0.0), np.maximum(-diff, 0.0)], axis=0)
            d = self._alpha * self._delayed + (1.0 - self._alpha) * c
            self._delayed = d
            h = d[:, :, :-1] * c[:, :, 1:] - c[:, :, :-1] * d[:, :, 1:]
            v = d[:, :-1, :] * c[:, 1:, :] - c[:, :-1, :] * d[:, 1:, :]
            out = np.zeros((2, 4, n, n), dtype=np.float64)
            out[:, 0, :, :-1] = np.maximum(h, 0.0)
            out[:, 1, :, :-1] = np.maximum(-h, 0.0)
            out[:, 2, :-1, :] = np.maximum(v, 0.0)
            out[:, 3, :-1, :] = np.maximum(-v, 0.0)
            motion = out.astype(np.float32).sum(axis=0)

        drive = np.einsum("dij,sdij->s", motion, self.circuit.kernels)
        drive = np.maximum(drive, 0.0) * self.circuit.unit_gain_mV * self._gain

        i_ext = np.zeros(self.net.n)
        i_ext[self.circuit.source_idx] = drive

        gf_left = self.circuit.gf_idx["left"]
        gf_right = self.circuit.gf_idx["right"]

        for k in range(self.steps_per_frame):
            spikes = self.net.step(i_ext)
            self.gf_v.append((float(self.net.v[gf_left]), float(self.net.v[gf_right])))
            for side, idx in (("left", gf_left), ("right", gf_right)):
                if spikes[idx]:
                    self.gf_spike_steps[side].append(len(self.gf_v) - 1)
            if not self._triggered:
                if spikes[gf_left] or spikes[gf_right]:
                    self.trigger_delay_s = k * self.p.dt_ms / 1000.0
                if spikes[gf_left] and spikes[gf_right]:
                    self._triggered = True
                    self._threat_side = "left"  # deterministic tie-break (matches min(fired))
                elif spikes[gf_left]:
                    self._triggered = True
                    self._threat_side = "left"
                elif spikes[gf_right]:
                    self._triggered = True
                    self._threat_side = "right"
        return self._triggered, self._threat_side


def make_real_fly_controller(
    prereg_path: Path = Path("configs/prereg.yaml"),
) -> StreamingFlyController:
    import yaml

    cfg = yaml.safe_load(prereg_path.read_text())["fly"]["synthetic_calibration"]["per_side_gain"]
    gain = {"left": float(cfg["left_gain"]), "right": float(cfg["right_gain"])}
    return StreamingFlyController(load_circuit(), gain)


def make_shuffled_fly_controller(
    wiring_seed: int = 0, prereg_path: Path = Path("configs/prereg.yaml")
) -> StreamingFlyController:
    import yaml

    cfg = yaml.safe_load(prereg_path.read_text())["fly"]["synthetic_calibration"]["per_side_gain"]
    gain = {"left": float(cfg["left_gain"]), "right": float(cfg["right_gain"])}
    return StreamingFlyController(shuffled_circuit(wiring_seed), gain)


def sidestep_target(
    t_since_trigger: float,
    dodge_side: str,
    start_pos: np.ndarray = DRONE_POS,
    distance_m: float = SIDESTEP_M,
    duration_s: float = SIDESTEP_DURATION_S,
) -> np.ndarray:
    """Fixed-size sidestep position target (identical for all models).

    +y is left in world frame, -y is right.
    """
    sign = 1.0 if dodge_side == "left" else -1.0
    frac = 0.5 * (1.0 - np.cos(np.pi * np.clip(t_since_trigger / duration_s, 0.0, 1.0)))
    target = start_pos.copy()
    target[1] += sign * distance_m * frac
    return target


@dataclass(frozen=True)
class ClosedLoopResult:
    kind: str
    seed: int
    triggered: bool
    trigger_s: float | None
    ttc_at_trigger_s: float | None
    threat_side: str | None
    dodge_side: str | None
    crashed: bool
    dodge_success: bool
    min_clearance_m: float


def score_episode(
    plan: EpisodePlan,
    triggered: bool,
    trigger_s: float | None,
    threat_side: str | None,
    crashed: bool,
    min_clearance_m: float,
) -> ClosedLoopResult:
    dodge_side = None
    if threat_side is not None:
        dodge_side = "right" if threat_side == "left" else "left"

    if np.isfinite(plan.ttc_s[0]) and trigger_s is not None:
        ttc_trig = float(plan.ttc_s[0] - trigger_s)
    else:
        ttc_trig = None

    if plan.kind == "approaching":
        valid = correct_dodges(plan)
        if valid:
            success = (not crashed) and (dodge_side in valid)
        else:
            success = not crashed
    else:
        success = (not crashed) and (not triggered)

    return ClosedLoopResult(
        kind=plan.kind,
        seed=plan.seed,
        triggered=triggered,
        trigger_s=trigger_s,
        ttc_at_trigger_s=ttc_trig,
        threat_side=threat_side,
        dodge_side=dodge_side,
        crashed=crashed,
        dodge_success=success,
        min_clearance_m=float(min_clearance_m),
    )


class ClosedLoopEnv:
    """PyBullet closed-loop drone simulator using CtrlAviary + DSLPIDControl."""

    def __init__(self):
        import pybullet as p
        from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
        from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
        from gym_pybullet_drones.utils.enums import DroneModel, Physics

        self.p = p
        self.env = CtrlAviary(
            drone_model=DroneModel.CF2X,
            num_drones=1,
            physics=Physics.PYB,
            pyb_freq=PHYSICS_HZ,
            ctrl_freq=PHYSICS_HZ,
            initial_xyzs=DRONE_POS[None, :],
            gui=False,
            record=False,
            user_debug_gui=False,
        )
        self.env.IMG_RES = np.array([SIZE, SIZE])
        self.ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
        self._radius: float | None = None
        self.body: int | None = None

    def _sphere(self, radius: float) -> None:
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

    def run_episode(
        self,
        plan: EpisodePlan,
        controller: Controller,
        on_frame: Callable[..., None] | None = None,
    ) -> ClosedLoopResult:
        """Fly one episode. `on_frame` (used only by the race view, demo/race_view.py) is called at
        every camera frame with the env, the time, the drone state, the object position, the
        frame and the trigger state; it only reads, so the flight is the same with or without it."""
        self.env.reset(seed=0)
        self.body = None
        self._radius = None
        self.ctrl.reset()
        controller.reset()
        p, c = self.p, self.env.CLIENT
        self._sphere(plan.params["radius_m"])

        p0 = plan.pos[0]
        vel = (plan.pos[1] - plan.pos[0]) * FPS if len(plan.pos) > 1 else np.zeros(3)
        reach = plan.params["radius_m"] + plan.params["drone_radius_m"]
        n_frames = len(plan.times_s)
        if plan.kind == "approaching":
            # The recorded frames stop just before the nominal contact. The flight must not: a drone
            # that has only delayed the contact, or has not moved at all, still has to be hit.
            end_s = plan.params["closest_approach_s"] + AFTER_CLOSEST_APPROACH_S
            n_frames = max(n_frames, int(np.ceil(end_s * FPS)))
        total_steps = n_frames * STEPS_PER_FRAME

        triggered = False
        trigger_s: float | None = None
        threat_side: str | None = None
        dodge_side: str | None = None
        crashed = False
        min_clearance = float("inf")

        for step_idx in range(total_steps):
            t = step_idx / PHYSICS_HZ
            obj_pos = p0 + vel * t
            p.resetBasePositionAndOrientation(
                self.body, obj_pos.tolist(), [0, 0, 0, 1], physicsClientId=c
            )

            if step_idx % STEPS_PER_FRAME == 0:
                rgb, _dep, _seg = self.env._getDroneImages(0, segmentation=False)
                rgb = np.asarray(rgb, np.float32)[..., :3] / 255.0
                frame = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
                trig, side = controller.step(frame)
                if trig and not triggered:
                    triggered = True
                    trigger_s = t + trigger_delay_s(controller)
                    threat_side = side
                    dodge_side = "right" if side == "left" else "left"

            if dodge_side is not None and t >= trigger_s:
                target_pos = sidestep_target(t - trigger_s, dodge_side)
            else:
                target_pos = DRONE_POS

            state = self.env._getDroneStateVector(0)
            if on_frame is not None and step_idx % STEPS_PER_FRAME == 0:
                on_frame(
                    env=self,
                    t=t,
                    state=state,
                    obj_pos=obj_pos,
                    frame=frame,
                    triggered=triggered,
                    dodge_side=dodge_side,
                )
            rpm, _, _ = self.ctrl.computeControlFromState(
                control_timestep=1.0 / PHYSICS_HZ,
                state=state,
                target_pos=target_pos,
            )
            obs, *_ = self.env.step(rpm[None, :])
            state = obs[0]

            eye_pos = state[:3] + np.array([0.0, 0.0, CAMERA_UP_M])
            t_now = (step_idx + 1) / PHYSICS_HZ  # the drone state is after this step
            clearance = float(np.linalg.norm(eye_pos - (p0 + vel * t_now)) - reach)
            min_clearance = min(min_clearance, clearance)
            if clearance <= 0.0:
                crashed = True
                if trigger_s is not None and trigger_s > t_now:  # hit before the spike happened
                    triggered, trigger_s, threat_side = False, None, None
                break

        return score_episode(plan, triggered, trigger_s, threat_side, crashed, min_clearance)

    def close(self) -> None:
        self.env.close()
