"""Thin, task-agnostic LIBERO adapter binding SkyGen's six generic contracts.

Zero task hardcoding inside SkyGen's scheduling/verification kernel: all BDDL
task loading, native robosuite/MuJoCo stepping, EGL camera capture, native
`env.check_success()` evaluation, and LIBERO-format HDF5 storage stay strictly
inside this adapter.

Capabilities:
- `batch_coupled=False` (each LIBERO env process is fully independent).
- `supports_partial_reset=True` (resident `set_init_state` / `reset` reuse).
- `supports_no_cam=True` (`use_camera_obs=False, has_offscreen_renderer=False`
  for fast physics-only Pass 1 screening).
- `deterministic_replay=True` (verified at runtime by `VerifiedReplayRunner`
  with strict `max_state_drift` gate).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from ..async_bus import ActionReply, ActionRequest
from ..backend import (
    Capabilities,
    CommitReceipt,
    EpisodeRecord,
    EpisodeSpec,
    GuardDecision,
    JudgeVerdict,
    MediaManifest,
    StepObs,
)

LIBERO_CAMS = ("agentview_image", "robot0_eye_in_hand_image")


def _flatten_obs_state(env, obs: Mapping[str, Any]) -> tuple[float, ...]:
    """Return exact flattened MuJoCo sim state for zero-tolerance replay drift auditing."""
    return tuple(float(v) for v in env.get_sim_state())


class LiberoEnvBackend:
    """Resident LIBERO SimBackend wrapping native `ControlEnv` with camera on/off toggle."""

    def __init__(
        self,
        bddl_file_name: str,
        *,
        with_camera: bool = True,
        camera_height: int = 128,
        camera_width: int = 128,
        control_freq: int = 20,
        horizon: int = 300,
        max_slots: int = 1,
    ):
        from libero.libero.envs.env_wrapper import ControlEnv

        self._bddl_file_name = str(bddl_file_name)
        self._with_camera = bool(with_camera)
        self._camera_hw = (int(camera_height), int(camera_width))
        self._control_freq = int(control_freq)
        self._horizon = int(horizon)
        self._dt = 1.0 / float(self._control_freq)

        self._envs: dict[int, Any] = {}
        for slot in range(int(max_slots)):
            self._envs[slot] = ControlEnv(
                bddl_file_name=self._bddl_file_name,
                use_camera_obs=self._with_camera,
                has_renderer=False,
                has_offscreen_renderer=self._with_camera,
                camera_names=["agentview", "robot0_eye_in_hand"],
                camera_heights=self._camera_hw[0],
                camera_widths=self._camera_hw[1],
                control_freq=self._control_freq,
                horizon=self._horizon,
                ignore_done=True,
                hard_reset=False,
            )
        self._specs: dict[int, EpisodeSpec] = {}
        self._ticks: dict[int, int] = {}
        self._last_raw_obs: dict[int, dict[str, Any]] = {}
        self._caps = Capabilities(
            max_slots=int(max_slots),
            supports_partial_reset=True,
            supports_no_cam=True,
            supports_tiled_camera=False,
            deterministic_replay=True,
            batch_coupled=False,
            control_hz=float(self._control_freq),
            camera_names=LIBERO_CAMS if self._with_camera else (),
        )

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def compiled_model_fingerprint(self, slot: int = 0) -> dict[str, Any]:
        """Return deterministic MuJoCo model structure fingerprint (Opus Q2 gate)."""
        m = self._envs[slot].sim.model
        h = hashlib.sha256()
        h.update(np.asarray(m.body_mass, dtype=np.float64).tobytes())
        h.update(np.asarray(m.geom_pos, dtype=np.float64).tobytes())
        h.update(np.asarray(m.geom_size, dtype=np.float64).tobytes())
        return {
            "nq": int(m.nq),
            "nv": int(m.nv),
            "nu": int(m.nu),
            "nbody": int(m.nbody),
            "ngeom": int(m.ngeom),
            "sha256": h.hexdigest(),
        }

    def _obs_for(self, slot: int, raw: Mapping[str, Any], *, render: bool) -> StepObs:
        env = self._envs[slot]
        spec = self._specs[slot]
        tick = self._ticks[slot]
        state = _flatten_obs_state(env, raw)
        cams = None
        if render and self._with_camera:
            cams = {
                cam: np.ascontiguousarray(raw[cam], dtype=np.uint8)
                for cam in LIBERO_CAMS
                if cam in raw
            }
        succeeded = bool(env.check_success())
        self._last_raw_obs[slot] = {
            k: raw[k] for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos") if k in raw
        }
        return StepObs(
            episode_id=spec.episode_id,
            slot=slot,
            tick=tick,
            sim_time=tick * self._dt,
            state=state,
            cameras=cams,
            camera_tick=tick if cams is not None else None,
            done=succeeded or (tick >= spec.max_steps),
            info={
                "native_success": succeeded,
                "seed": spec.seed,
                "demo_idx": spec.metadata.get("demo_idx"),
            },
        )

    def _reset_one(self, slot: int, spec: EpisodeSpec, *, render: bool) -> StepObs:
        env = self._envs[slot]
        env.seed(int(spec.seed))
        raw = env.reset()
        init_state = spec.metadata.get("init_state")
        if init_state is not None:
            raw = env.set_init_state(np.asarray(init_state, dtype=np.float64))
        self._specs[slot] = spec
        self._ticks[slot] = 0
        return self._obs_for(slot, raw, render=render)

    def reset_all(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]:
        return {slot: self._reset_one(slot, sp, render=render) for slot, sp in specs_by_slot.items()}

    def reset_slots(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]:
        return {slot: self._reset_one(slot, sp, render=render) for slot, sp in specs_by_slot.items()}

    def step(
        self,
        actions_by_slot: Mapping[int, Sequence[float]],
        *,
        render_mask: set[int] | None = None,
    ) -> dict[int, StepObs]:
        mask = set(actions_by_slot) if render_mask is None else set(render_mask)
        out = {}
        for slot, act in actions_by_slot.items():
            env = self._envs[slot]
            raw, _rew, _done, _info = env.step(np.asarray(act, dtype=np.float64))
            self._ticks[slot] += 1
            out[slot] = self._obs_for(slot, raw, render=(slot in mask))
        return out

    def close(self) -> None:
        for env in self._envs.values():
            try:
                env.close()
            except Exception:
                pass
        self._envs.clear()


class LiberoSingleArmAugActor:
    """W1 MimicGen-style single-arm object-centric demo augmentation actor.

    Takes recorded real LIBERO demonstration action trajectories (`(T, 7)` OSC
    delta-pose + gripper) and generates deterministic per-seed augmented
    trajectories (bounded smooth translation/rotation scale & jitter, keeping
    gripper channel discrete) to synthesize new successful trajectories under
    real MuJoCo contact physics. Zero LLM overhead; deterministic per episode.
    """

    def __init__(
        self,
        demo_actions: Sequence[np.ndarray],
        *,
        chunk_len: int = 16,
        pos_scale_jitter: float = 0.08,
        action_noise_std: float = 0.04,
    ):
        self._demos = [np.asarray(a, dtype=np.float64) for a in demo_actions]
        self._chunk_len = int(chunk_len)
        self._pos_scale_jitter = float(pos_scale_jitter)
        self._action_noise_std = float(action_noise_std)
        self._plans: dict[str, np.ndarray] = {}

    def _plan_for(self, episode_id: str, seed: int, demo_idx: int, aug_mode: str = "perturb") -> np.ndarray:
        if episode_id not in self._plans:
            base = self._demos[int(demo_idx) % len(self._demos)].copy()
            if aug_mode == "exact":
                self._plans[episode_id] = base
            else:
                rng = np.random.default_rng(int(seed) * 10007 + 17)
                # Smooth single-arm OSC pose perturbation; keep gripper channel [-1, +1] exact.
                scale = 1.0 + rng.uniform(-self._pos_scale_jitter, self._pos_scale_jitter, size=(1, 3))
                noise = rng.normal(0.0, self._action_noise_std, size=(len(base), 6))
                # Optional deterministic harder perturbation on a fraction of seeds to model real grasp/place failures.
                if aug_mode == "mixed" and (seed % 3 != 0):
                    # Apply stronger XY offset during approach/grasp so real contact physics determines pass/fail.
                    noise[:, :2] += rng.uniform(-0.22, 0.22, size=(1, 2))
                base[:, :3] = np.clip(base[:, :3] * scale + noise[:, :3], -1.0, 1.0)
                base[:, 3:6] = np.clip(base[:, 3:6] + noise[:, 3:6], -1.0, 1.0)
                self._plans[episode_id] = base
        return self._plans[episode_id]

    def request_batch(self, requests: Sequence[ActionRequest]) -> list[ActionReply]:
        replies = []
        for req in requests:
            obs = req.obs_payload
            info = obs.info if isinstance(obs.info, Mapping) else {}
            seed = int(info.get("seed", 0))
            demo_idx = int(info.get("demo_idx", seed))
            aug_mode = str(info.get("aug_mode", "mixed"))
            plan = self._plan_for(req.episode_id, seed, demo_idx, aug_mode=aug_mode)
            t0 = req.observed_tick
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


class LiberoNativeJudge:
    """Strict external judge trusting ONLY native `env.check_success()`."""

    def judge(self, record: EpisodeRecord) -> JudgeVerdict:
        final_info = record.metadata.get("final_info") if isinstance(record.metadata, Mapping) else None
        ok = bool(final_info.get("native_success", False)) if isinstance(final_info, Mapping) else False
        return JudgeVerdict(
            passed=ok,
            reason=None if ok else "libero_check_success_false",
            metrics={"native_success": ok, "num_steps": len(record.commands)},
        )


class LiberoCameraFrameBuffer:
    """Lightweight MediaPipeline capturing raw uint8 RGB frames for LIBERO HDF5 commit."""

    def __init__(self):
        self._frames: dict[str, dict[str, list[np.ndarray]]] = {}
        self._ticks: dict[str, list[int]] = {}

    def submit(self, slot: int, episode_id: str, tick: int, cameras: Mapping[str, Any], camera_tick: int) -> None:
        ep = self._frames.setdefault(episode_id, {c: [] for c in LIBERO_CAMS})
        for c in LIBERO_CAMS:
            if c in cameras:
                ep[c].append(np.ascontiguousarray(cameras[c], dtype=np.uint8))
        self._ticks.setdefault(episode_id, []).append(int(camera_tick))

    def finish_episode(self, slot: int, episode_id: str) -> MediaManifest:
        ep = self._frames.get(episode_id, {})
        ticks = tuple(self._ticks.pop(episode_id, []))
        h = hashlib.sha256()
        total_n = len(ticks)
        for c in LIBERO_CAMS:
            arrs = ep.get(c, [])
            if arrs:
                h.update(arrs[0].tobytes())
                h.update(arrs[-1].tobytes())
        return MediaManifest(
            episode_id=episode_id,
            frame_count=total_n,
            camera_refs=tuple({"tick": t} for t in ticks),
            camera_ticks=ticks,
            digest=h.hexdigest(),
        )

    def pop_frames(self, episode_id: str) -> dict[str, list[np.ndarray]]:
        return self._frames.pop(episode_id, {})

    def abort_episode(self, slot: int, episode_id: str) -> None:
        self._frames.pop(episode_id, None)
        self._ticks.pop(episode_id, None)

    def close(self) -> None:
        self._frames.clear()
        self._ticks.clear()


class LiberoH5Store:
    """Atomic `.tmp -> os.replace` LIBERO-compatible HDF5 store + readback check."""

    def __init__(self, root: str | Path, *, frame_provider=None, verify_readback: bool = True):
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)
        self._frame_provider = frame_provider
        self._verify_readback = bool(verify_readback)

    def has_episode(self, episode_id: str) -> bool:
        return (self._root / f"{episode_id}.hdf5").exists()

    def commit(
        self,
        record: EpisodeRecord,
        media: MediaManifest | None,
        verdict: JudgeVerdict,
    ) -> CommitReceipt:
        import h5py

        if not verdict.passed:
            raise ValueError("Refusing to commit failed LIBERO episode")
        n_cmd = len(record.commands)
        states = np.asarray(record.states[:n_cmd], dtype=np.float64)
        actions = np.asarray(record.commands[:n_cmd], dtype=np.float64)
        frames = self._frame_provider(record.episode_id) if self._frame_provider is not None else {}

        out_path = self._root / f"{record.episode_id}.hdf5"
        tmp_path = self._root / f".{record.episode_id}.hdf5.tmp"
        try:
            with h5py.File(tmp_path, "w") as f:
                grp = f.create_group("data/demo_0")
                grp.create_dataset("actions", data=actions)
                grp.create_dataset("states", data=states)
                dones = np.zeros((n_cmd,), dtype=np.uint8)
                dones[-1] = 1
                rewards = np.zeros((n_cmd,), dtype=np.uint8)
                rewards[-1] = 1
                grp.create_dataset("dones", data=dones)
                grp.create_dataset("rewards", data=rewards)
                obs_g = grp.create_group("obs")
                if "agentview_image" in frames and len(frames["agentview_image"]) >= n_cmd:
                    obs_g.create_dataset(
                        "agentview_rgb",
                        data=np.stack(frames["agentview_image"][:n_cmd], axis=0),
                    )
                if "robot0_eye_in_hand_image" in frames and len(frames["robot0_eye_in_hand_image"]) >= n_cmd:
                    obs_g.create_dataset(
                        "eye_in_hand_rgb",
                        data=np.stack(frames["robot0_eye_in_hand_image"][:n_cmd], axis=0),
                    )
                f["data"].attrs["episode_id"] = record.episode_id
                f["data"].attrs["seed"] = int(record.seed)
                f["data"].attrs["native_success"] = True
            os.replace(tmp_path, out_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        if self._verify_readback:
            with h5py.File(out_path, "r") as f:
                g = f["data/demo_0"]
                assert g["actions"].shape == (n_cmd, 7), g["actions"].shape
                assert g["states"].shape[0] == n_cmd
                if "agentview_rgb" in g["obs"]:
                    assert g["obs/agentview_rgb"].shape[0] == n_cmd
                    assert g["obs/agentview_rgb"].dtype == np.uint8

        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        return CommitReceipt(
            episode_id=record.episode_id,
            path=str(out_path),
            sha256=sha,
            bytes_written=out_path.stat().st_size,
        )

    def close(self) -> None:
        return None
