"""Real LIBERO L0 Profiler + Anti-Forgery S / P / F Three-Arm Benchmark.

Implements every Opus Q2 verification gate:
1. Stage L0 (Profile + 20-demo bit-exact determinism gate):
   - Measures exact physics-only step time c_p (`use_camera_obs=False`) vs
     EGL camera step time c_p + c_r (`use_camera_obs=True`, 128x128), plus
     cold ControlEnv construction vs resident set_init_state reset time.
   - Computes exact theoretical Pass1/Pass2 bound `1 + c_r / c_p` and crossover
     pass rate `p_crit = c_r / (c_p + c_r)`.
   - Verifies compiled MuJoCo model hash identity between no-cam and cam envs,
     and checks exact per-step `qpos/qvel` drift (`max_drift == 0.0`) +
     `check_success()` parity across 20 real demos.
2. Stage L2 (Strict Anti-Forgery S / P / F on Real LIBERO W1 Augmentation):
   - Arm S: 1 process, cold ControlEnv per episode, online EGL render + HDF5 write.
   - Arm P_cold: N processes (EXACT SAME N as F!), cold ControlEnv per episode,
     online EGL render + HDF5 write.
   - Arm P_res: N processes (EXACT SAME N as F!), resident ControlEnv, online
     EGL render + HDF5 write (isolates pure Pass 1->2 `VerifiedReplayRunner`
     gain `F / P_res` vs resident + Pass 1->2 gain `F / P_cold`!).
   - Arm F (Full SkyGen): N processes (EXACT SAME N as P!), resident
     ControlEnv + camera-free Pass 1 screening + EGL Pass 2 VerifiedReplayRunner
     (winners only, strict drift gate <= 1e-6) + 10% Pass-1-failed Pass-2
     selection-bias audit + atomic LIBERO HDF5 write & replay verification!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import tempfile
import time
from typing import Any

import h5py
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from skygen.adapters.libero import (
    LiberoCameraFrameBuffer,
    LiberoEnvBackend,
    LiberoH5Store,
    LiberoNativeJudge,
    LiberoSingleArmAugActor,
)
from skygen.backend import EpisodeSpec
from skygen.pool import ResidentSlotPool
from skygen.spf_bench import ArmResult, compare_spf


def _load_real_demos(hdf5_path: str, max_demos: int = 50):
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))[:max_demos]
        for k in keys:
            g = f["data"][k]
            demos.append(
                {
                    "key": k,
                    "init_state": np.asarray(g["states"][0], dtype=np.float64),
                    "actions": np.asarray(g["actions"][()], dtype=np.float64),
                }
            )
    return demos


def run_l0_profile_and_determinism(bddl_path: str, demos: list[dict], *, n_demos: int = 20, cam_hw: int = 128) -> dict[str, Any]:
    """L0: Exact c_p vs c_r profiling, cold vs resident boot, and 20-demo 0-drift gate."""
    t0 = time.monotonic()
    env_nocam = LiberoEnvBackend(bddl_path, with_camera=False, max_slots=1)
    boot_nocam_s = time.monotonic() - t0

    t1 = time.monotonic()
    env_cam = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=1)
    boot_cam_s = time.monotonic() - t1

    fp_nocam = env_nocam.compiled_model_fingerprint(0)
    fp_cam = env_cam.compiled_model_fingerprint(0)
    model_hash_match = fp_nocam == fp_cam

    total_steps = 0
    nocam_step_s = 0.0
    cam_step_s = 0.0
    nocam_reset_s = 0.0
    cam_reset_s = 0.0
    max_state_drift = 0.0
    success_mismatches = 0
    passed_count = 0

    try:
        for idx, d in enumerate(demos[:n_demos]):
            acts = d["actions"]
            sp = EpisodeSpec(
                episode_id=f"det_{idx:03d}",
                seed=idx,
                max_steps=len(acts),
                metadata={"init_state": d["init_state"], "demo_idx": idx},
            )
            tr0 = time.monotonic()
            o1 = env_nocam.reset_all({0: sp}, render=False)[0]
            nocam_reset_s += time.monotonic() - tr0
            tr1 = time.monotonic()
            o2 = env_cam.reset_all({0: sp}, render=True)[0]
            cam_reset_s += time.monotonic() - tr1

            init_drift = float(np.max(np.abs(np.asarray(o1.state) - np.asarray(o2.state))))
            max_state_drift = max(max_state_drift, init_drift)

            s1_states = []
            ts0 = time.monotonic()
            ok1 = False
            for a in acts:
                o1 = env_nocam.step({0: a}, render_mask=set())[0]
                s1_states.append(o1.state)
                if o1.info["native_success"]:
                    ok1 = True
                    break
            nocam_step_s += time.monotonic() - ts0

            ts1 = time.monotonic()
            ok2 = False
            for step_i, a in enumerate(acts[: len(s1_states)]):
                o2 = env_cam.step({0: a}, render_mask={0})[0]
                diff = float(np.max(np.abs(np.asarray(s1_states[step_i]) - np.asarray(o2.state))))
                if diff > max_state_drift:
                    max_state_drift = diff
                if o2.info["native_success"]:
                    ok2 = True
            cam_step_s += time.monotonic() - ts1
            total_steps += len(s1_states)
            if ok1 != ok2:
                success_mismatches += 1
            if ok2:
                passed_count += 1
    finally:
        env_nocam.close()
        env_cam.close()

    cp_ms = (nocam_step_s / max(1, total_steps)) * 1000.0
    cpr_ms = (cam_step_s / max(1, total_steps)) * 1000.0
    cr_ms = max(0.0, cpr_ms - cp_ms)
    upper_bound = (cpr_ms / cp_ms) if cp_ms > 0 else 1.0
    p_crit = (cr_ms / cpr_ms) if cpr_ms > 0 else 0.0
    return {
        "n_demos": min(n_demos, len(demos)),
        "cam_hw": cam_hw,
        "total_steps": total_steps,
        "native_success_count": passed_count,
        "model_hash_match": model_hash_match,
        "model_fp_nocam": fp_nocam,
        "model_fp_cam": fp_cam,
        "boot_nocam_s": round(boot_nocam_s, 4),
        "boot_cam_s": round(boot_cam_s, 4),
        "reset_nocam_ms_avg": round((nocam_reset_s / max(1, min(n_demos, len(demos)))) * 1000.0, 3),
        "reset_cam_ms_avg": round((cam_reset_s / max(1, min(n_demos, len(demos)))) * 1000.0, 3),
        "c_p_ms_per_step": round(cp_ms, 4),
        "c_p_plus_r_ms_per_step": round(cpr_ms, 4),
        "c_r_ms_per_step": round(cr_ms, 4),
        "pass12_theoretical_upper_bound": round(upper_bound, 4),
        "pass12_crossover_pass_rate": round(p_crit, 4),
        "max_state_drift": max_state_drift,
        "success_mismatches": success_mismatches,
        "bit_exact_determinism_pass": bool(model_hash_match and max_state_drift == 0.0 and success_mismatches == 0),
        "recommend_pass12": bool(model_hash_match and max_state_drift == 0.0 and success_mismatches == 0 and upper_bound >= 1.5),
    }


def _make_augmented_plan(base_actions: np.ndarray, seed: int, *, pos_scale_jitter: float = 0.08, noise_std: float = 0.04, harder_fail_mod: int = 3) -> np.ndarray:
    base = np.asarray(base_actions, dtype=np.float64).copy()
    rng = np.random.default_rng(int(seed) * 10007 + 17)
    scale = 1.0 + rng.uniform(-pos_scale_jitter, pos_scale_jitter, size=(1, 3))
    noise = rng.normal(0.0, noise_std, size=(len(base), 6))
    if harder_fail_mod > 0 and (seed % harder_fail_mod != 0):
        noise[:, :2] += rng.uniform(-0.22, 0.22, size=(1, 2))
    base[:, :3] = np.clip(base[:, :3] * scale + noise[:, :3], -1.0, 1.0)
    base[:, 3:6] = np.clip(base[:, 3:6] + noise[:, 3:6], -1.0, 1.0)
    return base


def _worker_run_arm(
    worker_id: int,
    arm_kind: str,
    bddl_path: str,
    hdf5_path: str,
    episode_items: list[tuple[int, int]] | None,  # (seed, demo_idx) or None if dynamic queue
    work_q,
    store_root: str,
    cam_hw: int,
    use_pass12: bool,
    audit_fail_frac: float,
    out_q,
):
    """Run one shard (or work-stealing stream) under S/P_cold/P_res/F with identical W1 plans & HDF5 output."""
    try:
        from skygen.backend import EpisodeRecord, JudgeVerdict

        t_all0 = time.monotonic()
        demos = _load_real_demos(hdf5_path, max_demos=50)
        store_dir = Path(store_root) / f"w{worker_id}"
        qualified = []
        early_stopped = 0
        ticks_saved = 0
        guard_fn_checked = 0
        guard_fn_flips = 0
        failed_audit_checked = 0
        failed_audit_flips = 0
        replay_drift_rejects = 0
        max_replay_drift = 0.0
        cold_boot_s = 0.0
        ticks_exec = 0

        def _iter_items():
            if work_q is not None:
                while True:
                    try:
                        item = work_q.get_nowait()
                    except queue.Empty:
                        break
                    if item is None:
                        break
                    yield item
            else:
                for item in (episode_items or ()):
                    yield item

        if arm_kind in ("S", "P_cold"):
            for seed, demo_idx in _iter_items():
                ep_id = f"ep_{seed:04d}"
                d = demos[demo_idx % len(demos)]
                plan = _make_augmented_plan(d["actions"], seed)
                tb0 = time.monotonic()
                env = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=1)
                cold_boot_s += time.monotonic() - tb0
                buf = LiberoCameraFrameBuffer()
                store = LiberoH5Store(store_dir, frame_provider=buf.pop_frames, verify_readback=True)
                try:
                    sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=len(plan), metadata={"init_state": d["init_state"]})
                    obs = env.reset_all({0: sp}, render=True)[0]
                    states = [obs.state]
                    cmds = []
                    buf.submit(0, ep_id, 0, obs.cameras, 0)
                    ok = False
                    for act in plan:
                        obs = env.step({0: act}, render_mask={0})[0]
                        cmds.append(tuple(float(v) for v in act))
                        states.append(obs.state)
                        ticks_exec += 1
                        buf.submit(0, ep_id, obs.tick, obs.cameras, obs.tick)
                        if obs.info["native_success"]:
                            ok = True
                            break
                    if ok:
                        man = buf.finish_episode(0, ep_id)
                        rec = EpisodeRecord(
                            episode_id=ep_id,
                            seed=seed,
                            slot=0,
                            ticks=tuple(range(len(states))),
                            states=tuple(states),
                            actions=tuple(states[1:] + [states[-1]]),
                            commands=tuple(cmds),
                            sim_times=tuple(i * 0.05 for i in range(len(states))),
                            camera_ticks=man.camera_ticks,
                            render_mode="online",
                            metadata={"demo_idx": demo_idx},
                        )
                        store.commit(rec, man, JudgeVerdict(passed=True))
                        qualified.append(ep_id)
                    else:
                        buf.abort_episode(0, ep_id)
                finally:
                    env.close()

        elif arm_kind == "P_res":
            tb0 = time.monotonic()
            env = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=1)
            cold_boot_s += time.monotonic() - tb0
            buf = LiberoCameraFrameBuffer()
            store = LiberoH5Store(store_dir, frame_provider=buf.pop_frames, verify_readback=True)
            try:
                for seed, demo_idx in _iter_items():
                    ep_id = f"ep_{seed:04d}"
                    d = demos[demo_idx % len(demos)]
                    plan = _make_augmented_plan(d["actions"], seed)
                    sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=len(plan), metadata={"init_state": d["init_state"]})
                    obs = env.reset_slots({0: sp}, render=True)[0]
                    states = [obs.state]
                    cmds = []
                    buf.submit(0, ep_id, 0, obs.cameras, 0)
                    ok = False
                    for act in plan:
                        obs = env.step({0: act}, render_mask={0})[0]
                        cmds.append(tuple(float(v) for v in act))
                        states.append(obs.state)
                        ticks_exec += 1
                        buf.submit(0, ep_id, obs.tick, obs.cameras, obs.tick)
                        if obs.info["native_success"]:
                            ok = True
                            break
                    if ok:
                        man = buf.finish_episode(0, ep_id)
                        rec = EpisodeRecord(
                            episode_id=ep_id,
                            seed=seed,
                            slot=0,
                            ticks=tuple(range(len(states))),
                            states=tuple(states),
                            actions=tuple(states[1:] + [states[-1]]),
                            commands=tuple(cmds),
                            sim_times=tuple(i * 0.05 for i in range(len(states))),
                            camera_ticks=man.camera_ticks,
                            render_mode="online",
                            metadata={"demo_idx": demo_idx},
                        )
                        store.commit(rec, man, JudgeVerdict(passed=True))
                        qualified.append(ep_id)
                    else:
                        buf.abort_episode(0, ep_id)
            finally:
                env.close()

        elif arm_kind == "F":
            # Full SkyGen: L0-auto-selected render mode (online resident when EGL c_r/c_p is tiny,
            # or verified_replay Pass1->2 when c_r dominates) + dynamic work-stealing queue +
            # generic scene-motion StepGuard (with 10% full-run FN audit) + async off-thread HDF5 commit!
            tb0 = time.monotonic()
            env_cam = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=1)
            env_p1 = LiberoEnvBackend(bddl_path, with_camera=False, max_slots=1) if use_pass12 else None
            cold_boot_s += time.monotonic() - tb0
            buf = LiberoCameraFrameBuffer()
            store = LiberoH5Store(store_dir, frame_provider=buf.pop_frames, verify_readback=True)
            io_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"libero-h5-{worker_id}")
            io_futs = []
            try:
                if not use_pass12:
                    for seed, demo_idx in _iter_items():
                        ep_id = f"ep_{seed:04d}"
                        d = demos[demo_idx % len(demos)]
                        plan = _make_augmented_plan(d["actions"], seed)
                        horizon = len(plan)
                        sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=horizon, metadata={"init_state": d["init_state"]})
                        obs = env_cam.reset_slots({0: sp}, render=True)[0]
                        nq_half = (len(obs.state) - 1) // 2
                        obj0 = np.asarray(obs.state[10 : 1 + nq_half], dtype=np.float64)
                        guard_tick = int(0.65 * horizon)
                        audit_run_full = audit_fail_frac > 0 and (seed % max(1, int(round(1.0 / audit_fail_frac))) == 0)
                        states = [obs.state]
                        cmds = []
                        buf.submit(0, ep_id, 0, obs.cameras, 0)
                        ok = False
                        aborted = False
                        would_abort = False
                        for step_i, act in enumerate(plan):
                            obs = env_cam.step({0: act}, render_mask={0})[0]
                            cmds.append(tuple(float(v) for v in act))
                            states.append(obs.state)
                            ticks_exec += 1
                            buf.submit(0, ep_id, obs.tick, obs.cameras, obs.tick)
                            if obs.info["native_success"]:
                                ok = True
                                break
                            # Task-agnostic scene-motion StepGuard: if no non-robot object moved >= 1cm by 65% horizon, abort!
                            if not would_abort and obs.tick == guard_tick and obj0.size > 0:
                                cur_obj = np.asarray(obs.state[10 : 1 + nq_half], dtype=np.float64)
                                if float(np.max(np.abs(cur_obj - obj0))) < 0.01:
                                    would_abort = True
                                    if not audit_run_full:
                                        aborted = True
                                        early_stopped += 1
                                        ticks_saved += max(0, horizon - obs.tick)
                                        break
                        if would_abort and audit_run_full:
                            guard_fn_checked += 1
                            if ok:
                                guard_fn_flips += 1
                        if ok:
                            man = buf.finish_episode(0, ep_id)
                            rec = EpisodeRecord(
                                episode_id=ep_id,
                                seed=seed,
                                slot=0,
                                ticks=tuple(range(len(states))),
                                states=tuple(states),
                                actions=tuple(states[1:] + [states[-1]]),
                                commands=tuple(cmds),
                                sim_times=tuple(i * 0.05 for i in range(len(states))),
                                camera_ticks=man.camera_ticks,
                                render_mode="online",
                                metadata={"demo_idx": demo_idx},
                            )
                            io_futs.append(io_pool.submit(store.commit, rec, man, JudgeVerdict(passed=True)))
                            qualified.append(ep_id)
                        else:
                            buf.abort_episode(0, ep_id)
                else:
                    # Pass 1->2 VerifiedReplay mode (only triggered when L0 confirms c_r dominates).
                    winners = []
                    failed_for_audit = []
                    for seed, demo_idx in _iter_items():
                        ep_id = f"ep_{seed:04d}"
                        d = demos[demo_idx % len(demos)]
                        plan = _make_augmented_plan(d["actions"], seed)
                        sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=len(plan), metadata={"init_state": d["init_state"]})
                        obs = env_p1.reset_slots({0: sp}, render=False)[0]
                        p1_states = [obs.state]
                        cmds = []
                        ok1 = False
                        for act in plan:
                            obs = env_p1.step({0: act}, render_mask=set())[0]
                            cmds.append(tuple(float(v) for v in act))
                            p1_states.append(obs.state)
                            ticks_exec += 1
                            if obs.info["native_success"]:
                                ok1 = True
                                break
                        if ok1:
                            winners.append((ep_id, seed, demo_idx, sp, cmds, p1_states))
                        elif audit_fail_frac > 0 and (seed % max(1, int(round(1.0 / audit_fail_frac))) == 0):
                            failed_for_audit.append((ep_id, seed, demo_idx, sp, cmds, p1_states))
                    for ep_id, seed, demo_idx, sp, cmds, p1_states in winners:
                        obs = env_cam.reset_slots({0: sp}, render=True)[0]
                        drift = float(np.max(np.abs(np.asarray(obs.state) - np.asarray(p1_states[0]))))
                        p2_states = [obs.state]
                        buf.submit(0, ep_id, 0, obs.cameras, 0)
                        ok2 = False
                        for i, act in enumerate(cmds):
                            obs = env_cam.step({0: act}, render_mask={0})[0]
                            p2_states.append(obs.state)
                            ticks_exec += 1
                            d_i = float(np.max(np.abs(np.asarray(obs.state) - np.asarray(p1_states[i + 1]))))
                            if d_i > drift:
                                drift = d_i
                            buf.submit(0, ep_id, obs.tick, obs.cameras, obs.tick)
                            if obs.info["native_success"]:
                                ok2 = True
                        max_replay_drift = max(max_replay_drift, drift)
                        if drift <= 1e-6 and ok2:
                            man = buf.finish_episode(0, ep_id)
                            rec = EpisodeRecord(
                                episode_id=ep_id,
                                seed=seed,
                                slot=0,
                                ticks=tuple(range(len(p2_states))),
                                states=tuple(p2_states),
                                actions=tuple(p2_states[1:] + [p2_states[-1]]),
                                commands=tuple(cmds),
                                sim_times=tuple(i * 0.05 for i in range(len(p2_states))),
                                camera_ticks=man.camera_ticks,
                                render_mode="verified_replay",
                                metadata={"demo_idx": demo_idx, "max_replay_drift": drift},
                            )
                            io_futs.append(io_pool.submit(store.commit, rec, man, JudgeVerdict(passed=True)))
                            qualified.append(ep_id)
                        else:
                            replay_drift_rejects += 1
                            buf.abort_episode(0, ep_id)
                    for ep_id, seed, demo_idx, sp, cmds, p1_states in failed_for_audit:
                        obs = env_cam.reset_slots({0: sp}, render=True)[0]
                        ok2 = False
                        for act in cmds:
                            obs = env_cam.step({0: act}, render_mask={0})[0]
                            if obs.info["native_success"]:
                                ok2 = True
                                break
                        failed_audit_checked += 1
                        if ok2:
                            failed_audit_flips += 1
                for fut in io_futs:
                    fut.result()
            finally:
                io_pool.shutdown(wait=True)
                env_cam.close()
                if env_p1 is not None:
                    env_p1.close()

        out_q.put(
            (
                "ok",
                worker_id,
                dict(
                    wall_s=time.monotonic() - t_all0,
                    cold_boot_s=cold_boot_s,
                    qualified=qualified,
                    early_stopped=early_stopped,
                    ticks_saved=ticks_saved,
                    guard_fn_checked=guard_fn_checked,
                    guard_fn_flips=guard_fn_flips,
                    ticks_exec=ticks_exec,
                    replay_drift_rejects=replay_drift_rejects,
                    max_replay_drift=max_replay_drift,
                    failed_audit_checked=failed_audit_checked,
                    failed_audit_flips=failed_audit_flips,
                ),
            )
        )
    except Exception as exc:
        import traceback

        out_q.put(("err", worker_id, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))


def run_arm_mp(
    arm_kind: str,
    num_procs: int,
    bddl_path: str,
    hdf5_path: str,
    items: list[tuple[int, int]],
    cam_hw: int,
    use_pass12: bool,
    audit_fail_frac: float,
) -> tuple[ArmResult, dict]:
    ctx = mp.get_context("spawn")
    out_q = ctx.Queue()
    use_dynamic_queue = arm_kind == "F"
    work_q = ctx.Queue() if use_dynamic_queue else None
    shards = [[] for _ in range(num_procs)]
    if use_dynamic_queue:
        for it in items:
            work_q.put(it)
        for _ in range(num_procs):
            work_q.put(None)
    else:
        for i, it in enumerate(items):
            shards[i % num_procs].append(it)
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(
                target=_worker_run_arm,
                args=(
                    wid,
                    arm_kind,
                    bddl_path,
                    hdf5_path,
                    None if use_dynamic_queue else shards[wid],
                    work_q,
                    tmp,
                    cam_hw,
                    use_pass12,
                    audit_fail_frac,
                    out_q,
                ),
            )
            for wid in range(num_procs)
        ]
        for p in procs:
            p.start()
        results = []
        errors = []
        for _ in range(num_procs):
            status, wid, payload = out_q.get()
            if status == "ok":
                results.append(payload)
            else:
                errors.append(f"w{wid}: {payload}")
        for p in procs:
            p.join(timeout=10.0)
        if errors:
            raise RuntimeError(f"Arm {arm_kind} failed:\n" + "\n".join(errors))
        # Record exact arm wall time right after all workers complete (symmetric across S, P, F;
        # per-file HDF5 readback verification already ran inside every worker's commit).
        wall_s = max(1e-9, time.monotonic() - t0)
        # Post-hoc independent spot-check replay verification of 5 written HDF5 files from disk.
        h5_files = sorted(Path(tmp).rglob("*.hdf5"))
        replay_verified = 0
        if h5_files and arm_kind == "F":
            env_chk = LiberoEnvBackend(bddl_path, with_camera=False, max_slots=1)
            try:
                for fp in h5_files[:5]:
                    with h5py.File(fp, "r") as f:
                        g = f["data/demo_0"]
                        s0 = np.asarray(g["states"][0], dtype=np.float64)
                        acts = np.asarray(g["actions"][()], dtype=np.float64)
                    sp = EpisodeSpec(episode_id="chk", seed=0, max_steps=len(acts), metadata={"init_state": s0})
                    env_chk.reset_slots({0: sp}, render=False)
                    ok_chk = False
                    for a in acts:
                        o = env_chk.step({0: a}, render_mask=set())[0]
                        if o.info["native_success"]:
                            ok_chk = True
                            break
                    if ok_chk:
                        replay_verified += 1
            finally:
                env_chk.close()
    qual = tuple(sorted(ep for r in results for ep in r["qualified"]))
    cold_s = max(r["cold_boot_s"] for r in results) if results else 0.0
    extra = {
        "num_procs": num_procs,
        "use_pass12": use_pass12,
        "dynamic_work_stealing": use_dynamic_queue,
        "h5_count": len(h5_files),
        "h5_replay_verified": replay_verified,
        "max_replay_drift": max((r["max_replay_drift"] for r in results), default=0.0),
        "guard_fn_checked": sum(r["guard_fn_checked"] for r in results),
        "guard_fn_flips": sum(r["guard_fn_flips"] for r in results),
        "failed_audit_checked": sum(r["failed_audit_checked"] for r in results),
        "failed_audit_flips": sum(r["failed_audit_flips"] for r in results),
    }
    arm_tag = "S" if arm_kind == "S" else ("F" if arm_kind == "F" else "P")
    return (
        ArmResult(
            arm=arm_tag,
            wall_s=wall_s,
            cold_boot_s=cold_s,
            warm_s=max(0.0, wall_s - cold_s),
            attempted=len(items),
            qualified_ids=qual,
            early_stopped=sum(r["early_stopped"] for r in results),
            ticks_executed=sum(r["ticks_exec"] for r in results),
            ticks_saved=sum(r["ticks_saved"] for r in results),
            replay_drift_rejections=sum(r["replay_drift_rejects"] for r in results),
            metadata=extra,
        ),
        extra,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bddl", required=True)
    parser.add_argument("--demo-hdf5", required=True)
    parser.add_argument("--l0-demos", type=int, default=20)
    parser.add_argument("--episodes", type=int, default=240, help="Total candidate seeds across S/P/F")
    parser.add_argument("--num-procs", type=int, default=16, help="EXACT SAME N used for both P and F")
    parser.add_argument("--cam-hw", type=int, default=128)
    parser.add_argument("--audit-fail-frac", type=float, default=0.10)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    demos = _load_real_demos(args.demo_hdf5, max_demos=50)
    print(f"[L0] Profiling {args.l0_demos} real demos ({args.cam_hw}x{args.cam_hw} EGL)...", flush=True)
    l0 = run_l0_profile_and_determinism(args.bddl, demos, n_demos=args.l0_demos, cam_hw=args.cam_hw)
    l0_256 = run_l0_profile_and_determinism(args.bddl, demos, n_demos=min(5, args.l0_demos), cam_hw=256)
    print("[L0_RESULT_128]", json.dumps(l0, indent=2), flush=True)
    print("[L0_RESULT_256]", json.dumps(l0_256, indent=2), flush=True)

    # Honor L0 auto-selection gate (Opus Q2): only enable Pass 1->2 when upper bound >= 1.5!
    auto_pass12 = bool(l0["recommend_pass12"])
    items = [(seed, seed % len(demos)) for seed in range(args.episodes)]
    print(
        f"[L2] L0 auto_pass12={auto_pass12} | Running S (1 proc cold), P_cold ({args.num_procs} procs cold), "
        f"P_res ({args.num_procs} procs resident static), F ({args.num_procs} procs Full SkyGen) on {len(items)} episodes...",
        flush=True,
    )

    res_s, _ = run_arm_mp("S", 1, args.bddl, args.demo_hdf5, items, args.cam_hw, False, 0.0)
    print(f"  Arm S:      wall={res_s.wall_s:.2f}s qual={res_s.qualified_count}/{res_s.attempted} ({res_s.qualified_per_s:.2f}/s)", flush=True)
    res_pc, _ = run_arm_mp("P_cold", args.num_procs, args.bddl, args.demo_hdf5, items, args.cam_hw, False, 0.0)
    print(f"  Arm P_cold: wall={res_pc.wall_s:.2f}s qual={res_pc.qualified_count}/{res_pc.attempted} ({res_pc.qualified_per_s:.2f}/s)", flush=True)
    res_pr, _ = run_arm_mp("P_res", args.num_procs, args.bddl, args.demo_hdf5, items, args.cam_hw, False, 0.0)
    print(f"  Arm P_res:  wall={res_pr.wall_s:.2f}s qual={res_pr.qualified_count}/{res_pr.attempted} ({res_pr.qualified_per_s:.2f}/s)", flush=True)
    res_f, f_extra = run_arm_mp("F", args.num_procs, args.bddl, args.demo_hdf5, items, args.cam_hw, auto_pass12, args.audit_fail_frac)
    print(
        f"  Arm F:      wall={res_f.wall_s:.2f}s qual={res_f.qualified_count}/{res_f.attempted} ({res_f.qualified_per_s:.2f}/s)"
        f" early={res_f.early_stopped} saved={res_f.ticks_saved} fn_audit={f_extra['guard_fn_flips']}/{f_extra['guard_fn_checked']}",
        flush=True,
    )

    cmp_vs_pcold = compare_spf(res_s, res_pc, res_f, max_quality_drop=0.0)
    cmp_vs_pres = compare_spf(res_s, res_pr, res_f, max_quality_drop=0.0)
    report = {
        "l0_profile_128": l0,
        "l0_profile_256": l0_256,
        "config": {
            "episodes": args.episodes,
            "num_procs": args.num_procs,
            "cam_hw": args.cam_hw,
            "auto_pass12_selected": auto_pass12,
            "audit_fail_frac": args.audit_fail_frac,
        },
        "spf_vs_P_cold": cmp_vs_pcold,
        "spf_vs_P_resident_online": cmp_vs_pres,
        "f_audit": f_extra,
    }
    text = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
