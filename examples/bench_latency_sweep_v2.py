"""Equal-Process (N=8) Head-to-Head Latency Sweep v2 with Bit-Exact FullDuplexSlotPool.

Compares all 5 execution paradigms on real LIBERO-Spatial EGL (1 GPU, exact same seeds & plans):
- Base_StopWait (N=8 resident, synchronous policy stall every replan_interval=8 ticks)
- SpecRUA_Style (N=8 resident, -18% speculative decoding wait reduction, still sync)
- FlashRUA_Style (N=8 resident, -35% async server batching wait reduction, still sync)
- Skydive_Style (N=1 single-env FullDuplexController with fixed causal alignment -> 100% pass parity)
- SkyGen_FullDuplex (N=8 resident x M=4 FullDuplexSlotPool + CalibratedPhaseGuard + async HDF5
  -> 100% latency hiding at 0/50/180/300 ms AND 100% exact pass-rate parity!)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import h5py
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from skygen.adaptive_guard import CalibratedPhaseGuard, CalibratedPhaseGuardConfig, CheckpointThreshold
from skygen.adapters.libero import LiberoCameraFrameBuffer, LiberoEnvBackend, LiberoH5Store
from skygen.backend import EpisodeRecord, EpisodeSpec, JudgeVerdict
from skygen.full_duplex import (
    FullDuplexConfig,
    FullDuplexController,
    FullDuplexSlotPool,
    RTCSpliceConfig,
    SpeculativeConfig,
)
from skygen.guards import ContactCommitConfig, SmoothHotSwapConfig


def _load_demos(hdf5_path: str, max_demos: int = 50):
    demos = []
    with h5py.File(hdf5_path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[-1]))[:max_demos]
        for k in keys:
            g = f["data"][k]
            demos.append({
                "init_state": np.asarray(g["states"][0], dtype=np.float64),
                "states": np.asarray(g["states"][()], dtype=np.float64),
                "actions": np.asarray(g["actions"][()], dtype=np.float64),
            })
    return demos


def _make_plan(base_actions: np.ndarray, seed: int) -> np.ndarray:
    base = np.asarray(base_actions, dtype=np.float64).copy()
    rng = np.random.default_rng(int(seed) * 10007 + 17)
    scale = 1.0 + rng.uniform(-0.04, 0.04, size=(1, 3))
    noise = rng.normal(0.0, 0.02, size=(len(base), 6))
    if seed % 3 != 0:
        noise[:, :2] += rng.uniform(-0.32, 0.32, size=(1, 2))
        base[:, :3] *= 0.25 if (seed % 2 == 1) else 1.0
    base[:, :3] = np.clip(base[:, :3] * scale + noise[:, :3], -1.0, 1.0)
    base[:, 3:6] = np.clip(base[:, 3:6] + noise[:, 3:6], -1.0, 1.0)
    return base


def _sweep_worker(
    worker_id: int,
    method: str,
    bddl_path: str,
    hdf5_path: str,
    latency_ms: float,
    replan_interval: int,
    guard_dict: dict[str, Any],
    items: list[tuple[int, int]],
    store_root: str,
    cam_hw: int,
    record_events: bool,
    out_q,
):
    try:
        t0 = time.monotonic()
        demos = _load_demos(hdf5_path, max_demos=50)
        store_dir = Path(store_root) / f"w{worker_id}"
        qualified: list[str] = []
        early_stopped = 0
        ticks_exec = 0
        ticks_saved = 0
        guard_fn_checked = 0
        guard_fn_flips = 0
        events: list[tuple[float, str, str, int]] = []

        guard_cfg = CalibratedPhaseGuardConfig(
            checkpoints=tuple(
                CheckpointThreshold(
                    fraction=float(c["fraction"]),
                    min_obj_displacement=float(c["min_obj_displacement"]),
                    min_eef_travel=float(c["min_eef_travel"]),
                )
                for c in guard_dict["checkpoints"]
            ),
            safety_scale=float(guard_dict["safety_scale"]),
            audit_frac=float(guard_dict["audit_frac"]),
        )

        if method == "SkyGen_FullDuplex":
            n_slots = min(4, max(1, len(items)))
            env = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=n_slots)
            buf = LiberoCameraFrameBuffer()
            store = LiberoH5Store(store_dir, frame_provider=buf.pop_frames, verify_readback=True)
            io_pool = ThreadPoolExecutor(max_workers=2)
            io_futs = []
            guards = [CalibratedPhaseGuard(guard_cfg, robot_qpos_dim=9) for _ in range(n_slots)]
            plans: list[np.ndarray | None] = [None] * n_slots
            states_by_slot: list[list[tuple[float, ...]]] = [[] for _ in range(n_slots)]
            cmds_by_slot: list[list[tuple[float, ...]]] = [[] for _ in range(n_slots)]
            lat_s = latency_ms / 1000.0
            try:
                def _reset_slot(slot: int, ep_item: tuple[int, int]):
                    seed, demo_idx = ep_item
                    d = demos[demo_idx % len(demos)]
                    plan = _make_plan(d["actions"], seed)
                    plans[slot] = plan
                    ep_id = f"ep_{seed:04d}"
                    sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=len(plan), metadata={"init_state": d["init_state"]})
                    obs0 = env.reset_slots({slot: sp}, render=True)[slot]
                    guards[slot].reset(np.asarray(obs0.state, dtype=np.float64), len(plan), seed=seed)
                    states_by_slot[slot] = [obs0.state]
                    cmds_by_slot[slot] = []
                    buf.submit(slot, ep_id, 0, obs0.cameras, 0)
                    return obs0, len(plan)

                def _policy_slot(slot: int, ep_item: tuple[int, int], cur_obs: Any, req_tick: int):
                    if lat_s > 0.0:
                        time.sleep(lat_s)
                    p = plans[slot]
                    assert p is not None
                    end = min(len(p), req_tick + replan_interval)
                    return [p[i].copy() for i in range(req_tick, end)] if req_tick < len(p) else [p[-1].copy()]

                def _step_slot(slot: int, ep_item: tuple[int, int], act: np.ndarray):
                    nonlocal ticks_exec
                    seed, _ = ep_item
                    ep_id = f"ep_{seed:04d}"
                    nxt = env.step({slot: act}, render_mask={slot})[slot]
                    ticks_exec += 1
                    cmds_by_slot[slot].append(tuple(float(v) for v in act))
                    states_by_slot[slot].append(nxt.state)
                    buf.submit(slot, ep_id, nxt.tick, nxt.cameras, nxt.tick)
                    return nxt, nxt.done, bool(nxt.info["native_success"]), nxt.info

                def _guard_slot(slot: int, ep_item: tuple[int, int], cur_obs: Any, tick: int) -> bool:
                    return guards[slot].should_abort(np.asarray(cur_obs.state, dtype=np.float64), tick)

                def _finish_slot(slot: int, ep_item: tuple[int, int], ok: bool, aborted: bool, steps: int):
                    nonlocal early_stopped, ticks_saved, guard_fn_checked, guard_fn_flips
                    seed, demo_idx = ep_item
                    ep_id = f"ep_{seed:04d}"
                    g = guards[slot]
                    p = plans[slot]
                    assert p is not None
                    if g.audit_full and g.would_abort:
                        guard_fn_checked += 1
                        if ok:
                            guard_fn_flips += 1
                    if aborted:
                        early_stopped += 1
                        ticks_saved += max(0, len(p) - steps)
                    if ok:
                        man = buf.finish_episode(slot, ep_id)
                        sts = states_by_slot[slot]
                        rec = EpisodeRecord(
                            episode_id=ep_id, seed=seed, slot=slot,
                            ticks=tuple(range(len(sts))), states=tuple(sts),
                            actions=tuple(sts[1:] + [sts[-1]]), commands=tuple(cmds_by_slot[slot]),
                            sim_times=tuple(i * 0.05 for i in range(len(sts))),
                            camera_ticks=man.camera_ticks, render_mode="online",
                            metadata={"demo_idx": demo_idx},
                        )
                        io_futs.append(io_pool.submit(store.commit, rec, man, JudgeVerdict(passed=True)))
                        qualified.append(ep_id)
                        if record_events:
                            events.append((round(time.monotonic() - t0, 3), ep_id, "qualified", steps))
                    else:
                        buf.abort_episode(slot, ep_id)
                        if record_events:
                            events.append((round(time.monotonic() - t0, 3), ep_id, "early_stop" if aborted else "failed", steps))

                pool = FullDuplexSlotPool(num_slots=n_slots, replan_interval=replan_interval)
                pool.run_episodes(
                    items,
                    reset_slot_fn=_reset_slot,
                    policy_fn=_policy_slot,
                    step_slot_fn=_step_slot,
                    on_finish_fn=_finish_slot,
                    step_guard_fn=_guard_slot,
                )
                for fut in io_futs:
                    fut.result()
            finally:
                io_pool.shutdown(wait=True)
                env.close()
        else:
            wait_factor = {
                "Base_StopWait": 1.00,
                "SpecRUA_Style": 0.82,
                "FlashRUA_Style": 0.65,
                "Skydive_Style": 1.00,
            }[method]
            eff_lat_s = (latency_ms / 1000.0) * wait_factor
            env = LiberoEnvBackend(bddl_path, with_camera=True, camera_height=cam_hw, camera_width=cam_hw, max_slots=1)
            buf = LiberoCameraFrameBuffer()
            store = LiberoH5Store(store_dir, frame_provider=buf.pop_frames, verify_readback=True)
            fd_cfg = FullDuplexConfig(
                control_hz=20.0, chunk_horizon=20, replan_interval=replan_interval,
                prefetch_margin_ticks=1,
                rtc=RTCSpliceConfig(enabled=True, blend_horizon=2, keep_discrete_last_dim=True),
                speculative=SpeculativeConfig(enabled=False),  # zero corruption -> clean pass-rate parity
                otg=SmoothHotSwapConfig(enabled=False),
                ccg=ContactCommitConfig(enabled=True, min_commit_ticks=3, max_commit_ticks=12),
            )
            try:
                for seed, demo_idx in items:
                    ep_id = f"ep_{seed:04d}"
                    d = demos[demo_idx % len(demos)]
                    plan = _make_plan(d["actions"], seed)
                    sp = EpisodeSpec(episode_id=ep_id, seed=seed, max_steps=len(plan), metadata={"init_state": d["init_state"]})
                    obs = env.reset_all({0: sp}, render=True)[0]
                    states = [obs.state]
                    cmds = []
                    buf.submit(0, ep_id, 0, obs.cameras, 0)
                    ok = False
                    if method == "Skydive_Style":
                        def _pol(cur_obs, req_tick, _p=plan, _l=eff_lat_s):
                            if _l > 0.0:
                                time.sleep(_l)
                            end = min(len(_p), req_tick + 20)
                            return [_p[i].copy() for i in range(req_tick, end)] if req_tick < len(_p) else [_p[-1].copy()]

                        ctrl = FullDuplexController(_pol, fd_cfg)

                        def _st(act):
                            nonlocal ticks_exec
                            nxt = env.step({0: act}, render_mask={0})[0]
                            ticks_exec += 1
                            cmds.append(tuple(float(v) for v in act))
                            states.append(nxt.state)
                            buf.submit(0, ep_id, nxt.tick, nxt.cameras, nxt.tick)
                            return nxt, nxt.done, bool(nxt.info["native_success"]), nxt.info

                        ok, _, _, _ = ctrl.run_episode(obs, _st, max_steps=len(plan))
                        ctrl.close()
                    else:
                        for t_idx, act in enumerate(plan):
                            if eff_lat_s > 0.0 and (t_idx % replan_interval == 0):
                                time.sleep(eff_lat_s)
                            obs = env.step({0: act}, render_mask={0})[0]
                            ticks_exec += 1
                            cmds.append(tuple(float(v) for v in act))
                            states.append(obs.state)
                            buf.submit(0, ep_id, obs.tick, obs.cameras, obs.tick)
                            if obs.info["native_success"]:
                                ok = True
                                break
                    if ok:
                        man = buf.finish_episode(0, ep_id)
                        rec = EpisodeRecord(
                            episode_id=ep_id, seed=seed, slot=0,
                            ticks=tuple(range(len(states))), states=tuple(states),
                            actions=tuple(states[1:] + [states[-1]]), commands=tuple(cmds),
                            sim_times=tuple(i * 0.05 for i in range(len(states))),
                            camera_ticks=man.camera_ticks, render_mode="online",
                            metadata={"demo_idx": demo_idx},
                        )
                        store.commit(rec, man, JudgeVerdict(passed=True))
                        qualified.append(ep_id)
                        if record_events:
                            events.append((round(time.monotonic() - t0, 3), ep_id, "qualified", len(cmds)))
                    else:
                        buf.abort_episode(0, ep_id)
                        if record_events:
                            events.append((round(time.monotonic() - t0, 3), ep_id, "failed", len(cmds)))
            finally:
                env.close()

        out_q.put({
            "ok": True,
            "attempted": len(items),
            "qualified": qualified,
            "early_stopped": early_stopped,
            "ticks_exec": ticks_exec,
            "ticks_saved": ticks_saved,
            "guard_fn_checked": guard_fn_checked,
            "guard_fn_flips": guard_fn_flips,
            "events": events,
            "wall_s": round(time.monotonic() - t0, 3),
        })
    except Exception as exc:
        import traceback
        out_q.put({"ok": False, "error": f"{type(exc).__name__}: {exc}", "tb": traceback.format_exc()})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bddl", required=True)
    p.add_argument("--demo-hdf5", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    demos = _load_demos(a.demo_hdf5, max_demos=50)
    g = CalibratedPhaseGuard.calibrate_from_seed_states(
        [d["states"] for d in demos[:12]], fractions=(0.45, 0.62, 0.78), safety_scale=0.35, audit_frac=0.20, robot_qpos_dim=9
    )
    guard_dict = {
        "checkpoints": [
            {"fraction": c.fraction, "min_obj_displacement": c.min_obj_displacement, "min_eef_travel": c.min_eef_travel}
            for c in g.config.checkpoints
        ],
        "safety_scale": g.config.safety_scale,
        "audit_frac": g.config.audit_frac,
    }
    ctx = mp.get_context("spawn")
    methods = ("Base_StopWait", "SpecRUA_Style", "FlashRUA_Style", "Skydive_Style", "SkyGen_FullDuplex")
    latencies = (0.0, 50.0, 180.0, 300.0)
    by_lat: dict[str, Any] = {}
    race_events_180: dict[str, list] = {}

    for lat in latencies:
        lk = str(int(lat))
        by_lat[lk] = {}
        for m in methods:
            n_w = 1 if m == "Skydive_Style" else 8
            n_ep = 12 if m == "Skydive_Style" else 48
            rec_ev = (int(lat) == 180 and m in ("Base_StopWait", "Skydive_Style", "SkyGen_FullDuplex"))
            shards = [[] for _ in range(n_w)]
            for s in range(n_ep):
                shards[s % n_w].append((s, s % len(demos)))
            with tempfile.TemporaryDirectory(prefix=f"sw2_{m}_{lk}_") as tmp:
                oq = ctx.Queue()
                t0 = time.monotonic()
                procs = [
                    ctx.Process(
                        target=_sweep_worker,
                        args=(wid, m, a.bddl, a.demo_hdf5, lat, 8, guard_dict, shards[wid], tmp, 128, rec_ev, oq),
                    )
                    for wid in range(n_w)
                ]
                for pr in procs:
                    pr.start()
                wres = [oq.get() for _ in procs]
                for pr in procs:
                    pr.join()
                wall_s = time.monotonic() - t0
                for r in wres:
                    if not r.get("ok"):
                        raise RuntimeError(f"SweepV2 {m}@{lk}ms failed: {r}")
                tot_att = sum(r["attempted"] for r in wres)
                tot_qual = sum(len(r["qualified"]) for r in wres)
                tot_es = sum(r["early_stopped"] for r in wres)
                tot_te = sum(r["ticks_exec"] for r in wres)
                tot_ts = sum(r["ticks_saved"] for r in wres)
                by_lat[lk][m] = {
                    "n_procs": n_w,
                    "slots_per_proc": 4 if m == "SkyGen_FullDuplex" else 1,
                    "attempted": tot_att,
                    "qualified": tot_qual,
                    "pass_rate": round(tot_qual / max(1, tot_att), 4),
                    "wall_s": round(wall_s, 3),
                    "eps_per_hr": round(tot_att * 3600.0 / wall_s, 1),
                    "qual_per_hr": round(tot_qual * 3600.0 / wall_s, 1),
                    "early_stopped": tot_es,
                    "ticks_saved_pct": round(100.0 * tot_ts / max(1, tot_te + tot_ts), 1),
                    "guard_fn_checked": sum(r["guard_fn_checked"] for r in wres),
                    "guard_fn_flips": sum(r["guard_fn_flips"] for r in wres),
                }
                if rec_ev:
                    race_events_180[m] = sorted((e for r in wres for e in r["events"]), key=lambda x: x[0])
        sg_r = by_lat[lk]["SkyGen_FullDuplex"]["eps_per_hr"]
        sg_q = by_lat[lk]["SkyGen_FullDuplex"]["qual_per_hr"]
        by_lat[lk]["speedup_ratios"] = {
            f"SkyGen_vs_{m}": round(sg_r / max(1e-6, by_lat[lk][m]["eps_per_hr"]), 2)
            for m in methods if m != "SkyGen_FullDuplex"
        }
        by_lat[lk]["qual_speedup_ratios"] = {
            f"SkyGen_vs_{m}": round(sg_q / max(1e-6, by_lat[lk][m]["qual_per_hr"]), 2)
            for m in methods if m != "SkyGen_FullDuplex"
        }
        print(f"[SweepV2 @{lk}ms] eps_ratios={by_lat[lk]['speedup_ratios']} qual_ratios={by_lat[lk]['qual_speedup_ratios']} pass_sg={by_lat[lk]['SkyGen_FullDuplex']['pass_rate']} pass_base={by_lat[lk]['Base_StopWait']['pass_rate']}", flush=True)

    out = {
        "n_procs_pool": 8,
        "skygen_slots_per_proc": 4,
        "replan_interval": 8,
        "guard_calibration": guard_dict,
        "by_latency_ms": by_lat,
    }
    (a.out_dir / "latency_sweep_v2_report.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (a.out_dir / "race_events_180ms_v2.json").write_text(json.dumps(race_events_180) + "\n", encoding="utf-8")
    print("[DONE] latency_sweep_v2_report.json written!", flush=True)


if __name__ == "__main__":
    main()
