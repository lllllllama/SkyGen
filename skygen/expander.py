"""Layer 3: Generic SE(3) object-centric trajectory expander (single-arm & bimanual).

Inspired by MimicGen / DexMimicGen (arXiv:2410.24185), implemented cleanly as a
task- and simulator-agnostic SkyGen `Actor` with zero VLM/VLA inference cost:
- Supports single-arm and bimanual/dexterous subtask taxonomy:
  - `parallel`: independent per-arm queues advancing asynchronously.
  - `coordination`: synchronized alignment + handoff `replay` with strict barrier.
  - `sequential`: ordered causal dependency across subtask segments.
- Transforms source end-effector 4x4 SE(3) poses into novel target object frames
  via `T_ee_new = T_obj_new @ inv(T_obj_src) @ T_ee_src`, with smooth quintic
  minimum-jerk interpolation bridging transitions between segments.
- Every expanded candidate MUST still pass the simulator's native `TaskJudge`
  (e.g. `env.check_success()`) and readback audit before entering any dataset.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .async_bus import ActionReply, ActionRequest
from .backend import StepObs

SUBTASK_KINDS = ("parallel", "coordination", "sequential")


def pose7_to_se3(pose7: Sequence[float]) -> np.ndarray:
    """Convert `[x, y, z, qw, qx, qy, qz]` pose into a 4x4 homogeneous SE(3) matrix."""
    p = np.asarray(pose7, dtype=np.float64).reshape(7)
    t = np.eye(4, dtype=np.float64)
    t[:3, 3] = p[:3]
    qw, qx, qy, qz = p[3:7]
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm < 1e-12:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    else:
        qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    t[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    t[0, 1] = 2.0 * (qx * qy - qz * qw)
    t[0, 2] = 2.0 * (qx * qz + qy * qw)
    t[1, 0] = 2.0 * (qx * qy + qz * qw)
    t[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    t[1, 2] = 2.0 * (qy * qz - qx * qw)
    t[2, 0] = 2.0 * (qx * qz - qy * qw)
    t[2, 1] = 2.0 * (qy * qz + qx * qw)
    t[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    return t


def se3_to_pose7(mat: np.ndarray) -> np.ndarray:
    """Convert a 4x4 SE(3) matrix back into `[x, y, z, qw, qx, qy, qz]`."""
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    r = m[:3, :3]
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        qw = (r[2, 1] - r[1, 2]) / s
        qx = 0.25 * s
        qy = (r[0, 1] + r[1, 0]) / s
        qz = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        qw = (r[0, 2] - r[2, 0]) / s
        qx = (r[0, 1] + r[1, 0]) / s
        qy = 0.25 * s
        qz = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        qw = (r[1, 0] - r[0, 1]) / s
        qx = (r[0, 2] + r[2, 0]) / s
        qy = (r[1, 2] + r[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    if q[0] < 0.0:
        q = -q
    q /= max(1e-12, float(np.linalg.norm(q)))
    return np.concatenate([m[:3, 3], q])


def se3_inverse(mat: np.ndarray) -> np.ndarray:
    """Exact rigid SE(3) inverse."""
    m = np.asarray(mat, dtype=np.float64).reshape(4, 4)
    inv = np.eye(4, dtype=np.float64)
    rt = m[:3, :3].T
    inv[:3, :3] = rt
    inv[:3, 3] = -(rt @ m[:3, 3])
    return inv


def transform_pose_sequence(
    ee_poses_src: np.ndarray,
    obj_pose_src: Sequence[float],
    obj_pose_tgt: Sequence[float],
) -> np.ndarray:
    """Transform a `(T, 7)` EE pose trajectory from `obj_pose_src` frame into `obj_pose_tgt` frame."""
    src_arr = np.asarray(ee_poses_src, dtype=np.float64)
    if src_arr.ndim != 2 or src_arr.shape[1] != 7:
        raise ValueError(f"Expected (T, 7) EE poses, got {src_arr.shape}")
    delta_se3 = pose7_to_se3(obj_pose_tgt) @ se3_inverse(pose7_to_se3(obj_pose_src))
    out = np.empty_like(src_arr)
    for i in range(len(src_arr)):
        out[i] = se3_to_pose7(delta_se3 @ pose7_to_se3(src_arr[i]))
    return out


def quintic_blend_pose7(start_pose7: Sequence[float], end_pose7: Sequence[float], steps: int) -> np.ndarray:
    """Generate a smooth minimum-jerk `(steps, 7)` transition between two SE(3) poses."""
    if steps <= 0:
        return np.zeros((0, 7), dtype=np.float64)
    p0 = np.asarray(start_pose7, dtype=np.float64).reshape(7)
    p1 = np.asarray(end_pose7, dtype=np.float64).reshape(7)
    q0 = p0[3:7] / max(1e-12, float(np.linalg.norm(p0[3:7])))
    q1 = p1[3:7] / max(1e-12, float(np.linalg.norm(p1[3:7])))
    if float(np.dot(q0, q1)) < 0.0:
        q1 = -q1
    out = np.empty((steps, 7), dtype=np.float64)
    for k in range(steps):
        u = float(k + 1) / float(steps)
        s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
        pos = (1.0 - s) * p0[:3] + s * p1[:3]
        q = (1.0 - s) * q0 + s * q1
        q /= max(1e-12, float(np.linalg.norm(q)))
        out[k, :3] = pos
        out[k, 3:7] = q
    return out


@dataclass(frozen=True)
class SubtaskSegment:
    """One object-centric source demonstration segment for a single arm or synchronized pair."""

    name: str
    kind: str  # "parallel" | "coordination" | "sequential"
    arm: str  # "arm0" | "left" | "right" | "both"
    object_key: str
    obj_pose_src: tuple[float, ...]
    ee_poses_src: np.ndarray  # (T, 7) for single arm, or (T, 14) for arm=="both"
    gripper_src: np.ndarray  # (T, 1) for single arm, or (T, 2) for arm=="both"
    interp_steps: int = 8
    replay_exact: bool = False  # True for DexMimicGen coordination/handoff replay segments

    def __post_init__(self):
        if self.kind not in SUBTASK_KINDS:
            raise ValueError(f"Unsupported subtask kind {self.kind!r}; expected one of {SUBTASK_KINDS}")
        if self.arm not in ("arm0", "left", "right", "both"):
            raise ValueError(f"Unsupported arm tag {self.arm!r}")


@dataclass(frozen=True)
class SeedDemoLibrary:
    """Collection of verified seed demonstrations decomposed into object-centric segments."""

    arm_names: tuple[str, ...]
    demos: tuple[tuple[SubtaskSegment, ...], ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.arm_names or not self.demos:
            raise ValueError("SeedDemoLibrary requires non-empty arm_names and demos")


def synthesize_expanded_trajectory(
    segments: Sequence[SubtaskSegment],
    target_object_poses: Mapping[str, Sequence[float]],
    initial_arm_poses: Mapping[str, Sequence[float]],
    arm_names: Sequence[str],
    *,
    action_noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compose a full single-arm or bimanual command sequence `(T, 8 * len(arm_names))`.

    Scheduling semantics:
    - `parallel` segments assigned to distinct arms execute concurrently in
      per-arm queues (padded with hold poses until the next barrier).
    - `coordination` and `sequential` segments introduce an explicit barrier
      across all arms so synchronized alignment/handoff (`replay_exact=True`)
      or ordered dependencies execute in exact lockstep.
    """
    arms = tuple(arm_names)
    cur_pose = {a: np.asarray(initial_arm_poses[a], dtype=np.float64).reshape(7) for a in arms}
    cur_grip = {a: 1.0 for a in arms}
    arm_queues: dict[str, list[np.ndarray]] = {a: [] for a in arms}

    def _sync_barrier():
        max_len = max((len(q) for q in arm_queues.values()), default=0)
        for a in arms:
            while len(arm_queues[a]) < max_len:
                arm_queues[a].append(np.concatenate([cur_pose[a], [cur_grip[a]]]))

    def _append_arm_segment(arm: str, poses_src: np.ndarray, grip_src: np.ndarray, seg: SubtaskSegment):
        if seg.replay_exact or seg.object_key not in target_object_poses:
            tgt_poses = np.asarray(poses_src, dtype=np.float64).copy()
        else:
            tgt_poses = transform_pose_sequence(poses_src, seg.obj_pose_src, target_object_poses[seg.object_key])
        if action_noise_std > 0.0 and rng is not None and not seg.replay_exact:
            tgt_poses[:, :3] += rng.normal(0.0, action_noise_std, size=(len(tgt_poses), 3))
        grip_vec = np.asarray(grip_src, dtype=np.float64).reshape(-1)
        if seg.interp_steps > 0 and len(tgt_poses) > 0:
            bridge = quintic_blend_pose7(cur_pose[arm], tgt_poses[0], seg.interp_steps)
            for row in bridge:
                arm_queues[arm].append(np.concatenate([row, [cur_grip[arm]]]))
        for idx in range(len(tgt_poses)):
            arm_queues[arm].append(np.concatenate([tgt_poses[idx], [float(grip_vec[idx])]]))
        if len(tgt_poses) > 0:
            cur_pose[arm] = tgt_poses[-1].copy()
            cur_grip[arm] = float(grip_vec[-1])

    for seg in segments:
        if seg.kind in ("coordination", "sequential"):
            _sync_barrier()
        if seg.arm == "both":
            if len(arms) != 2:
                raise ValueError(f"Segment {seg.name!r} has arm='both' but arm_names={arms}")
            _append_arm_segment(arms[0], seg.ee_poses_src[:, :7], seg.gripper_src[:, 0], seg)
            _append_arm_segment(arms[1], seg.ee_poses_src[:, 7:14], seg.gripper_src[:, 1], seg)
        else:
            if seg.arm not in arm_queues:
                raise ValueError(f"Segment arm {seg.arm!r} not in arm_names={arms}")
            _append_arm_segment(seg.arm, seg.ee_poses_src, seg.gripper_src, seg)
        if seg.kind in ("coordination", "sequential"):
            _sync_barrier()

    _sync_barrier()
    total_t = len(arm_queues[arms[0]])
    if total_t == 0:
        return np.zeros((0, 8 * len(arms)), dtype=np.float64)
    stacked = [np.stack(arm_queues[a], axis=0) for a in arms]
    return np.concatenate(stacked, axis=1)


class ObjectCentricExpander:
    """Zero-VLM-latency SkyGen `Actor` generating object-centric expanded trajectories.

    Converts a small library of natively verified seed demos into arbitrarily many
    novel-layout trajectories by reading target object poses from `StepObs.info`
    at reset (`tick == 0`), transforming SE(3) segments, and serving chunked
    commands through SkyGen's standard `ActionRequest` / `ActionReply` bus.
    """

    def __init__(
        self,
        library: SeedDemoLibrary,
        *,
        chunk_len: int = 16,
        action_noise_std: float = 0.0,
        pose_adapter_fn: Callable[[StepObs, np.ndarray], np.ndarray] | None = None,
    ):
        self._lib = library
        self._chunk_len = int(chunk_len)
        self._noise_std = float(action_noise_std)
        self._pose_adapter_fn = pose_adapter_fn
        self._plans: dict[str, np.ndarray] = {}
        self.episodes_synthesized = 0

    def _plan_for(self, req: ActionRequest) -> np.ndarray:
        if req.episode_id not in self._plans:
            obs: StepObs = req.obs_payload
            info = obs.info if isinstance(obs.info, Mapping) else {}
            seed = int(info.get("seed", 0))
            demo_idx = int(info.get("demo_idx", seed)) % len(self._lib.demos)
            tgt_objs = info.get("target_object_poses") or {}
            init_arms = info.get("initial_arm_poses") or {
                a: [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] for a in self._lib.arm_names
            }
            rng = np.random.default_rng(seed * 2654435761 % (2**32 - 1))
            traj = synthesize_expanded_trajectory(
                self._lib.demos[demo_idx],
                tgt_objs,
                init_arms,
                self._lib.arm_names,
                action_noise_std=self._noise_std,
                rng=rng,
            )
            if self._pose_adapter_fn is not None:
                traj = self._pose_adapter_fn(obs, traj)
            self._plans[req.episode_id] = traj
            self.episodes_synthesized += 1
        return self._plans[req.episode_id]

    def request_batch(self, requests: Sequence[ActionRequest]) -> list[ActionReply]:
        replies: list[ActionReply] = []
        for req in requests:
            plan = self._plan_for(req)
            t0 = req.observed_tick
            if len(plan) == 0:
                raise RuntimeError(f"Empty expanded trajectory for {req.episode_id}")
            if t0 >= len(plan):
                sl = np.repeat(plan[-1:], self._chunk_len, axis=0)
            else:
                sl = plan[t0 : min(len(plan), t0 + self._chunk_len)]
            actions = tuple(tuple(float(v) for v in row) for row in sl)
            replies.append(
                ActionReply(
                    slot=req.slot,
                    episode_id=req.episode_id,
                    rev=req.rev,
                    request_id=req.request_id,
                    observed_tick=t0,
                    expires_tick=req.expires_tick,
                    prefix_hash=req.prefix_hash,
                    start_tick=t0,
                    actions=actions,
                )
            )
        return replies

    def invalidate(self, slot: int, episode_id: str, rev: int) -> None:
        self._plans.pop(episode_id, None)

    def close(self) -> None:
        self._plans.clear()
