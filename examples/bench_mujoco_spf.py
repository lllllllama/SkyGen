"""Reproducible S / P / F three-arm benchmark on real MuJoCo physics.

Evaluates the exact same seed set (mix of passing and intentionally slipped
episodes) under three arms on the same machine:
- S (Serial): cold model/sim init per episode, 1 slot, online camera render.
- P (Naive Parallel): N-slot barrier without partial reset, slip guard, or
  verified replay; renders all slots online until batch completion.
- F (Full SkyGen): resident pool + continuous slot refill + StackSlipGuard
  early-stop + multi-process SharedActorBroker + verified_replay (renders
  pass-1 winners only with strict state-drift gate <= 1e-6).

Reports F/S = (P/S parallel multiplier) * (F/P SkyGen architectural gain) and
strictly checks zero quality loss on common seeds.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import time

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from skygen.adapters.mujoco_stack import (
    MuJoCoStackBackend,
    StackSkillActor,
    StackSlipGuard,
    StackTaskJudge,
)
from skygen.backend import EpisodeSpec
from skygen.cluster import run_multiprocess_pool
from skygen.media_pipeline import AtomicJsonEpisodeStore, BoundedMediaPipeline
from skygen.pool import ResidentSlotPool
from skygen.spf_bench import ArmResult, arm_from_summary, run_spf_benchmark
from skygen.stack import STEPS


def _worker_full(worker_id, specs, actor_proxy, *, store_root, slots_per_proc, render_mode, with_camera):
    sim = MuJoCoStackBackend(max_slots=slots_per_proc, with_camera=with_camera)
    media = BoundedMediaPipeline(workers=2, max_queue=32) if with_camera else None
    store = AtomicJsonEpisodeStore(Path(store_root) / f"w{worker_id}")
    pool = ResidentSlotPool(
        sim,
        actor_proxy,
        StackTaskJudge(),
        store,
        guard=StackSlipGuard(),
        media=media,
        max_actor_batch=max(16, slots_per_proc * 2),
        max_replay_drift=1e-6,
    )
    try:
        return pool.run(specs, render_mode=render_mode)
    finally:
        pool.close()


def _run_serial_cold(specs, *, with_camera: bool, render_mode: str) -> ArmResult:
    """Arm S: cold init + single slot per episode (baseline)."""
    t0 = time.monotonic()
    boot_total = 0.0
    warm_total = 0.0
    qualified = []
    ticks_exec = 0
    with tempfile.TemporaryDirectory() as tmp:
        for sp in specs:
            tb = time.monotonic()
            sim = MuJoCoStackBackend(max_slots=1, with_camera=with_camera)
            sim._caps = replace(sim._caps, supports_partial_reset=False)
            boot_total += time.monotonic() - tb
            media = BoundedMediaPipeline(workers=1, max_queue=8) if with_camera else None
            pool = ResidentSlotPool(
                sim,
                StackSkillActor(chunk_len=16),
                StackTaskJudge(),
                AtomicJsonEpisodeStore(Path(tmp) / sp.episode_id),
                guard=None,
                media=media,
            )
            try:
                summary = pool.run([sp], render_mode=render_mode)
            finally:
                pool.close()
            warm_total += summary.warm_s
            ticks_exec += summary.ticks_executed
            qualified.extend(o.episode_id for o in summary.outcomes if o.passed)
    return ArmResult(
        arm="S",
        wall_s=max(1e-9, time.monotonic() - t0),
        cold_boot_s=boot_total,
        warm_s=warm_total,
        attempted=len(specs),
        qualified_ids=tuple(sorted(qualified)),
        early_stopped=0,
        ticks_executed=ticks_exec,
        ticks_saved=0,
        replay_drift_rejections=0,
        metadata=dict(with_camera=with_camera, render_mode=render_mode),
    )


def _worker_parallel_naive(worker_id, specs, actor_proxy, *, store_root, slots_per_proc, render_mode, with_camera):
    """Arm P worker: SAME num_procs & slots_per_proc as Arm F, but static batch barrier, no guard, online render."""
    sim = MuJoCoStackBackend(max_slots=slots_per_proc, with_camera=with_camera)
    sim._caps = replace(sim._caps, supports_partial_reset=False)
    media = BoundedMediaPipeline(workers=2, max_queue=32) if with_camera else None
    store = AtomicJsonEpisodeStore(Path(store_root) / f"w{worker_id}")
    pool = ResidentSlotPool(
        sim,
        actor_proxy,
        StackTaskJudge(),
        store,
        guard=None,
        media=media,
        max_actor_batch=max(16, slots_per_proc * 2),
    )
    try:
        return pool.run(specs, render_mode=render_mode)
    finally:
        pool.close()


def _run_naive_parallel(
    specs, *, num_procs: int, slots_per_proc: int, with_camera: bool, render_mode: str
) -> ArmResult:
    """Arm P: equal-process & equal-slot static barrier (no partial reset, no guard, online render)."""
    if num_procs <= 1:
        t0 = time.monotonic()
        sim = MuJoCoStackBackend(max_slots=slots_per_proc, with_camera=with_camera)
        sim._caps = replace(sim._caps, supports_partial_reset=False)
        boot_s = time.monotonic() - t0
        media = BoundedMediaPipeline(workers=2, max_queue=16) if with_camera else None
        with tempfile.TemporaryDirectory() as tmp:
            pool = ResidentSlotPool(
                sim,
                StackSkillActor(chunk_len=16),
                StackTaskJudge(),
                AtomicJsonEpisodeStore(tmp),
                guard=None,
                media=media,
            )
            try:
                summary = pool.run(specs, render_mode=render_mode)
            finally:
                pool.close()
        return arm_from_summary(
            "P", summary, cold_boot_s=boot_s, metadata=dict(num_procs=1, slots_per_proc=slots_per_proc, with_camera=with_camera)
        )
    with tempfile.TemporaryDirectory() as tmp:
        mp_sum = run_multiprocess_pool(
            specs,
            num_procs=num_procs,
            actor=StackSkillActor(chunk_len=16),
            worker_fn=_worker_parallel_naive,
            worker_kwargs=dict(
                store_root=tmp,
                slots_per_proc=slots_per_proc,
                render_mode=render_mode,
                with_camera=with_camera,
            ),
            broker_max_batch=max(16, num_procs * slots_per_proc),
            broker_coalesce_s=0.002,
        )
    qual = tuple(sorted(o.episode_id for o in mp_sum.outcomes if o.passed))
    return ArmResult(
        arm="P",
        wall_s=mp_sum.wall_s,
        cold_boot_s=0.0,
        warm_s=mp_sum.wall_s,
        attempted=mp_sum.episodes_attempted,
        qualified_ids=qual,
        early_stopped=0,
        ticks_executed=mp_sum.ticks_executed,
        ticks_saved=0,
        replay_drift_rejections=0,
        metadata=dict(num_procs=num_procs, slots_per_proc=slots_per_proc, render_mode=render_mode, with_camera=with_camera),
    )


def _run_full_skygen(specs, *, num_procs: int, slots_per_proc: int, with_camera: bool, render_mode: str) -> ArmResult:
    """Arm F: resident multi-proc co-residency + SharedActorBroker + continuous refill + guard + verified_replay."""
    with tempfile.TemporaryDirectory() as tmp:
        mp_sum = run_multiprocess_pool(
            specs,
            num_procs=num_procs,
            actor=StackSkillActor(chunk_len=16),
            worker_fn=_worker_full,
            worker_kwargs=dict(
                store_root=tmp,
                slots_per_proc=slots_per_proc,
                render_mode=render_mode,
                with_camera=with_camera,
            ),
            broker_max_batch=max(16, num_procs * slots_per_proc),
            broker_coalesce_s=0.002,
        )
    qual = tuple(sorted(o.episode_id for o in mp_sum.outcomes if o.passed))
    return ArmResult(
        arm="F",
        wall_s=mp_sum.wall_s,
        cold_boot_s=0.0,
        warm_s=mp_sum.wall_s,
        attempted=mp_sum.episodes_attempted,
        qualified_ids=qual,
        early_stopped=mp_sum.episodes_early_stopped,
        ticks_executed=mp_sum.ticks_executed,
        ticks_saved=mp_sum.ticks_saved_by_guard,
        replay_drift_rejections=sum(w.replay_drift_rejections for w in mp_sum.worker_summaries),
        metadata=dict(num_procs=num_procs, slots_per_proc=slots_per_proc, render_mode=render_mode),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--procs", type=int, default=4, help="Equal process count used by BOTH Arm P and Arm F.")
    parser.add_argument("--slots", type=int, default=4, help="Equal slots per process used by BOTH Arm P and Arm F.")
    parser.add_argument("--slip-rate", type=float, default=0.5, help="Fraction of seeds with realistic 35mm block offset causing real MuJoCo grasp slip.")
    parser.add_argument("--camera", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    n_slip = int(round(args.episodes * max(0.0, min(1.0, args.slip_rate))))
    specs = []
    for s in range(args.episodes):
        meta = {"perturbation_xy": (0.035, 0.0)} if s < n_slip else {}
        specs.append(EpisodeSpec(episode_id=f"seed_{s:03d}", seed=s, max_steps=STEPS, metadata=meta))
    s_mode = "online" if args.camera else "none"
    f_mode = "verified_replay" if args.camera else "none"
    report = run_spf_benchmark(
        specs,
        run_serial=lambda sp: _run_serial_cold(sp, with_camera=args.camera, render_mode=s_mode),
        run_parallel=lambda sp: _run_naive_parallel(
            sp,
            num_procs=args.procs,
            slots_per_proc=args.slots,
            with_camera=args.camera,
            render_mode=s_mode,
        ),
        run_full=lambda sp: _run_full_skygen(
            sp,
            num_procs=args.procs,
            slots_per_proc=args.slots,
            with_camera=args.camera,
            render_mode=f_mode,
        ),
    )
    text = json.dumps(report, indent=2)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
