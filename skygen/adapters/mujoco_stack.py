"""Thin MuJoCo adapter (~130 lines) binding skygen.stack to SkyGen's 6 contracts.

Demonstrates zero task code inside skygen.pool / skygen.async_bus /
skygen.media_pipeline: all task physics, skill trajectory, slip guard, and
terminal judge stay strictly inside this adapter.
"""
from typing import Mapping, Sequence

import mujoco as mj
import numpy as np

from ..async_bus import ActionReply, ActionRequest
from ..backend import (
    Capabilities,
    EpisodeRecord,
    EpisodeSpec,
    GuardDecision,
    JudgeVerdict,
    StepObs,
)
from ..stack import ENDS, HZ, OPEN, SCENE, STEPS, SUBSTEPS, commands, judge, layout


class MuJoCoStackBackend:
    """Resident multi-slot MuJoCo backend with true per-slot partial_reset."""

    def __init__(self, *, max_slots: int = 8, render_hw: tuple[int, int] = (64, 64), with_camera: bool = False):
        self._model = mj.MjModel.from_xml_path(str(SCENE))
        self._data = {i: mj.MjData(self._model) for i in range(max_slots)}
        self._specs: dict[int, EpisodeSpec] = {}
        self._ticks: dict[int, int] = {}
        self._renderer = mj.Renderer(self._model, height=render_hw[0], width=render_hw[1]) if with_camera else None
        self._caps = Capabilities(
            max_slots=max_slots,
            supports_partial_reset=True,
            supports_no_cam=True,
            supports_tiled_camera=False,
            deterministic_replay=True,
            control_hz=float(HZ),
            camera_names=("cam_main",) if with_camera else (),
        )

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def _obs_for(self, slot: int, *, render: bool) -> StepObs:
        d = self._data[slot]
        spec = self._specs[slot]
        tick = self._ticks[slot]
        state = tuple(float(v) for v in np.concatenate([d.qpos, d.qvel]))
        cams = None
        if render and self._renderer is not None:
            self._renderer.update_scene(d)
            cams = {"cam_main": self._renderer.render().tobytes()}
        return StepObs(
            episode_id=spec.episode_id,
            slot=slot,
            tick=tick,
            sim_time=float(d.time),
            state=state,
            cameras=cams,
            camera_tick=tick if cams is not None else None,
            done=tick >= STEPS,
            info={"seed": spec.seed},
        )

    def _reset_slot(self, slot: int, spec: EpisodeSpec, *, render: bool) -> StepObs:
        d = self._data[slot]
        mj.mj_resetData(self._model, d)
        xy = layout(spec.seed)
        pert = spec.metadata.get("perturbation_xy")
        if pert is not None:
            xy = xy.copy()
            xy[0] = xy[0] + np.asarray(pert, dtype=np.float64)
        d.qpos[:5] = [0.0, 0.0, 0.17, OPEN, OPEN]
        d.qpos[5:7], d.qpos[12:14] = xy[0], xy[1]
        mj.mj_forward(self._model, d)
        self._specs[slot] = spec
        self._ticks[slot] = 0
        return self._obs_for(slot, render=render)

    def reset_all(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]:
        return {s: self._reset_slot(s, sp, render=render) for s, sp in specs_by_slot.items()}

    def reset_slots(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]:
        return {s: self._reset_slot(s, sp, render=render) for s, sp in specs_by_slot.items()}

    def step(
        self,
        actions_by_slot: Mapping[int, Sequence[float]],
        *,
        render_mask: set[int] | None = None,
    ) -> dict[int, StepObs]:
        mask = set(actions_by_slot) if render_mask is None else set(render_mask)
        out = {}
        for slot, act in actions_by_slot.items():
            d = self._data[slot]
            d.ctrl[:] = act
            for _ in range(SUBSTEPS):
                mj.mj_step(self._model, d)
            self._ticks[slot] += 1
            out[slot] = self._obs_for(slot, render=(slot in mask))
        return out

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()


class StackSkillActor:
    """Chunked skill actor generating smooth pick-lift-stack commands per slot."""

    def __init__(self, *, approach_mm: float = 110.0, chunk_len: int = 16):
        self._height = 0.025 + float(approach_mm) / 1000.0
        self._chunk_len = int(chunk_len)
        self._plans: dict[str, np.ndarray] = {}

    def _plan_for(self, ep_id: str, seed: int) -> np.ndarray:
        if ep_id not in self._plans:
            xy = layout(seed)[None, :, :]
            chunks = [u[0] for _, u in commands(xy, self._height)]
            self._plans[ep_id] = np.concatenate(chunks, axis=0)
        return self._plans[ep_id]

    def request_batch(self, requests: Sequence[ActionRequest]) -> list[ActionReply]:
        replies = []
        for req in requests:
            plan = self._plan_for(req.episode_id, int(req.obs_payload.info["seed"]))
            t0 = req.observed_tick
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


class StackSlipGuard:
    """Mid-clock StepGuard aborting slipped grasps during lift/carry phases."""

    def on_reset(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> None:
        return None

    def check(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> GuardDecision:
        if ENDS["grasp"] < obs.tick <= ENDS["carry"]:
            q = obs.state
            if any(abs(q[5 + k] - q[k]) > 0.006 for k in range(3)):
                return GuardDecision(action="abort", reason="guard_slip")
        return GuardDecision(action="continue")


class StackTaskJudge:
    """Independent terminal state-only judge wrapping skygen.stack.judge."""

    def __init__(self):
        m = mj.MjModel.from_xml_path(str(SCENE))
        self._nq = m.nq

    def judge(self, record: EpisodeRecord) -> JudgeVerdict:
        arr = np.asarray(record.states, dtype=np.float64)
        q, v = arr[:, : self._nq], arr[:, self._nq :]
        verdict = judge(q, v)
        return JudgeVerdict(passed=(verdict == "ok"), reason=None if verdict == "ok" else verdict)
