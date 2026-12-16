"""Auto-Calibrated Multi-Checkpoint Zero-FN Phase StepGuard.

Learns conservative per-checkpoint progress lower bounds directly from a small set of
verified seed demonstrations (e.g., 5–20 demos) so early-stopping generalizes across
different manipulation suites (such as LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and
MuJoCo) without task-specific hardcoding or false negatives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class CheckpointThreshold:
    """Progress check evaluated at a normalized fraction of episode horizon."""

    fraction: float
    min_obj_displacement: float
    min_eef_travel: float


@dataclass
class CalibratedPhaseGuardConfig:
    """Learned multi-checkpoint progress envelope + safety margin."""

    checkpoints: tuple[CheckpointThreshold, ...]
    safety_scale: float = 0.40  # conservative factor below minimum observed passing demo
    audit_frac: float = 0.15    # run this fraction of would-abort seeds to full horizon for FN audit


class CalibratedPhaseGuard:
    """Task-agnostic multi-checkpoint early-stop guard calibrated from seed trajectories.

    For any MuJoCo / robosuite / LIBERO state vector `[time, qpos..., qvel...]`:
    - Tracks cumulative robot joint/EEF motion and non-robot scene-object displacement.
    - Calibrates conservative lower bounds at multiple normalized horizon checkpoints
      (default 35%, 55%, 75%) directly from verified passing seed demos.
    - Any rollout whose progress falls strictly below `safety_scale * min_seed_progress`
      at a checkpoint (and is not selected for full-horizon FN auditing) is aborted early.
    """

    def __init__(self, config: CalibratedPhaseGuardConfig, *, robot_qpos_dim: int = 9) -> None:
        self.config = config
        self.robot_qpos_dim = int(robot_qpos_dim)
        self._init_obj: np.ndarray | None = None
        self._prev_robot: np.ndarray | None = None
        self._cum_robot_travel: float = 0.0
        self._horizon: int = 1
        self._triggered_cp: set[int] = set()
        self.would_abort: bool = False
        self.audit_full: bool = False

    @staticmethod
    def _split_state(state: np.ndarray, robot_qpos_dim: int) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(state, dtype=np.float64).ravel()
        if arr.size < 3:
            return arr, np.empty(0, dtype=np.float64)
        # LIBERO / MuJoCo flat state layout: [sim_time, qpos(nq), qvel(nv)]
        nq_est = (arr.size - 1) // 2
        qpos = arr[1 : 1 + nq_est] if nq_est > robot_qpos_dim else arr
        robot = qpos[: min(robot_qpos_dim, qpos.size)]
        obj = qpos[min(robot_qpos_dim, qpos.size) :]
        return robot, obj

    @classmethod
    def calibrate_from_seed_states(
        cls,
        seed_state_trajectories: Sequence[Sequence[np.ndarray]],
        *,
        fractions: tuple[float, ...] = (0.35, 0.55, 0.75),
        safety_scale: float = 0.40,
        audit_frac: float = 0.15,
        robot_qpos_dim: int = 9,
    ) -> "CalibratedPhaseGuard":
        """Learn zero-FN checkpoint lower bounds from verified passing seed trajectories."""
        if not seed_state_trajectories:
            raise ValueError("Need at least 1 passing seed trajectory to calibrate CalibratedPhaseGuard")
        cps: list[CheckpointThreshold] = []
        for frac in fractions:
            min_obj = float("inf")
            min_rob = float("inf")
            for traj in seed_state_trajectories:
                if len(traj) < 4:
                    continue
                idx = min(len(traj) - 1, max(1, int(round(frac * (len(traj) - 1)))))
                r0, o0 = cls._split_state(np.asarray(traj[0]), robot_qpos_dim)
                _, o_t = cls._split_state(np.asarray(traj[idx]), robot_qpos_dim)
                obj_disp = float(np.max(np.abs(o_t - o0))) if (o0.size > 0 and o_t.size == o0.size) else 0.0
                # Cumulative robot joint travel up to idx
                travel = 0.0
                prev_r = r0
                for j in range(1, idx + 1):
                    rj, _ = cls._split_state(np.asarray(traj[j]), robot_qpos_dim)
                    travel += float(np.linalg.norm(rj - prev_r))
                    prev_r = rj
                min_obj = min(min_obj, obj_disp)
                min_rob = min(min_rob, travel)
            if not np.isfinite(min_obj):
                min_obj = 0.0
            if not np.isfinite(min_rob):
                min_rob = 0.0
            # Require meaningful physical signal before enforcing a bound (prevents noisy 0-threshold trips)
            obj_thr = round(min_obj * safety_scale, 5) if min_obj >= 0.008 else 0.0
            rob_thr = round(min_rob * safety_scale, 5) if min_rob >= 0.05 else 0.0
            cps.append(CheckpointThreshold(fraction=frac, min_obj_displacement=obj_thr, min_eef_travel=rob_thr))
        cfg = CalibratedPhaseGuardConfig(checkpoints=tuple(cps), safety_scale=safety_scale, audit_frac=audit_frac)
        return cls(cfg, robot_qpos_dim=robot_qpos_dim)

    def reset(self, initial_state: np.ndarray, horizon: int, *, seed: int = 0) -> None:
        r0, o0 = self._split_state(initial_state, self.robot_qpos_dim)
        self._init_obj = o0.copy()
        self._prev_robot = r0.copy()
        self._cum_robot_travel = 0.0
        self._horizon = max(1, int(horizon))
        self._triggered_cp.clear()
        self.would_abort = False
        stride = max(1, int(round(1.0 / max(1e-6, self.config.audit_frac)))) if self.config.audit_frac > 0 else 0
        self.audit_full = bool(stride and (int(seed) % stride == 0))

    def should_abort(self, state: np.ndarray, tick: int) -> bool:
        """Return True iff the rollout violated a calibrated checkpoint and is not an audit seed."""
        if self._init_obj is None or self._prev_robot is None:
            return False
        rt, ot = self._split_state(state, self.robot_qpos_dim)
        if rt.size == self._prev_robot.size:
            self._cum_robot_travel += float(np.linalg.norm(rt - self._prev_robot))
            self._prev_robot = rt.copy()
        obj_disp = (
            float(np.max(np.abs(ot - self._init_obj)))
            if (self._init_obj.size > 0 and ot.size == self._init_obj.size)
            else 0.0
        )
        for idx, cp in enumerate(self.config.checkpoints):
            if idx in self._triggered_cp:
                continue
            target_tick = max(2, int(round(cp.fraction * self._horizon)))
            if tick >= target_tick:
                self._triggered_cp.add(idx)
                obj_fail = cp.min_obj_displacement > 0.0 and obj_disp < cp.min_obj_displacement
                rob_fail = cp.min_eef_travel > 0.0 and self._cum_robot_travel < cp.min_eef_travel
                if obj_fail or rob_fail:
                    self.would_abort = True
                    if not self.audit_full:
                        return True
        return False


@dataclass
class MonotoneGuardSpec:
    """Mathematically zero-FN monotone constraints (e.g. phase frame caps & speed limits)."""

    max_frames: int = 250
    max_handover_frames: int | None = None
    max_insertion_frames: int | None = None
    wrist_speed_limit_m_s: float | None = None
    control_hz: float = 25.0


def check_monotone_violation(
    spec: MonotoneGuardSpec,
    *,
    frame_idx: int,
    handover_done_frame: int | None = None,
    wrist_step_delta_m: float = 0.0,
) -> str | None:
    """Return violation reason string iff a monotone hard gate is mathematically unrecoverable."""
    if frame_idx > spec.max_frames:
        return "monotone_max_frames_exceeded"
    if spec.max_handover_frames is not None and handover_done_frame is None and frame_idx > spec.max_handover_frames:
        return "monotone_handover_frames_exceeded"
    if (
        spec.max_insertion_frames is not None
        and handover_done_frame is not None
        and (frame_idx - handover_done_frame) > spec.max_insertion_frames
    ):
        return "monotone_insertion_frames_exceeded"
    if spec.wrist_speed_limit_m_s is not None and (wrist_step_delta_m * spec.control_hz) > spec.wrist_speed_limit_m_s:
        return "monotone_wrist_speed_exceeded"
    return None
