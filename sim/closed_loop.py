"""Phase 9: Closed-loop drone environment wrapper, fixed sidestep, and controllers.

Runs a 240 Hz PyBullet drone (gym-pybullet-drones CtrlAviary + DSLPIDControl)
with a 30 fps forward camera (every 8th physics step). A controller inspects each
incoming greyscale frame and may trigger a fixed-size sidestep maneuver (left or right).

Collision rule matches sim/episodes.py exactly:
    ||eye_pos(t) - obj_pos(t)|| <= radius_m + drone_radius_m
"""

from __future__ import annotations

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
SIDESTEP_M = 0.45
SIDESTEP_DURATION_S = 0.20
SIDESTEP_VEL_MPS = 8.0


class Controller(Protocol):
    """Frame-by-frame collision-avoidance controller."""

    def reset(self) -> None: ...

    def step(self, frame: np.ndarray) -> tuple[bool, str | None]:
        """Process one 128x128 greyscale frame in [0, 1].
        Returns (triggered, threat_side) where threat_side is 'left' or 'right'.
        """
        ...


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
        self._triggered = False
        self._threat_side: str | None = None

    def reset(self) -> None:
        self.net.reset()
        self._prev_grid = None
        self._delayed = None
        self._triggered = False
        self._threat_side = None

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

        for _ in range(self.steps_per_frame):
            spikes = self.net.step(i_ext)
            if not self._triggered:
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


def make_real_fly_controller(prereg_path: Path = Path("configs/prereg.yaml")) -> StreamingFlyController:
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


def sidestep_velocity(
    t_since_trigger: float,
    dodge_side: str,
    duration_s: float = SIDESTEP_DURATION_S,
    vel_mps: float = SIDESTEP_VEL_MPS,
) -> np.ndarray:
    """Feedforward lateral velocity impulse during the initial sidestep window."""
    if t_since_trigger >= duration_s:
        return np.zeros(3)
    sign = 1.0 if dodge_side == "left" else -1.0
    return np.array([0.0, sign * vel_mps, 0.0])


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

    def run_episode(self, plan: EpisodePlan, controller: Controller) -> ClosedLoopResult:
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
                    trigger_s = t
                    threat_side = side
                    dodge_side = "right" if side == "left" else "left"

            if triggered and dodge_side is not None:
                dt_trig = t - trigger_s
                target_pos = sidestep_target(dt_trig, dodge_side)
                target_vel = sidestep_velocity(dt_trig, dodge_side)
            else:
                target_pos = DRONE_POS
                target_vel = np.zeros(3)

            state = self.env._getDroneStateVector(0)
            rpm, _, _ = self.ctrl.computeControlFromState(
                control_timestep=1.0 / PHYSICS_HZ,
                state=state,
                target_pos=target_pos,
                target_vel=target_vel,
            )
            obs, *_ = self.env.step(rpm[None, :])
            state = obs[0]

            eye_pos = state[:3] + np.array([0.0, 0.0, CAMERA_UP_M])
            clearance = float(np.linalg.norm(eye_pos - obj_pos) - reach)
            min_clearance = min(min_clearance, clearance)
            if clearance <= 0.0:
                crashed = True

        return score_episode(plan, triggered, trigger_s, threat_side, crashed, min_clearance)

    def close(self) -> None:
        self.env.close()
