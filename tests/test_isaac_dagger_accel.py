"""Unit tests for SkyGen v0.9 Isaac Sim DAgger & Adaptive VRAM Acceleration primitives."""

from __future__ import annotations

import threading
import unittest

from skygen.dagger_elision import (
    ActiveTargetCohortGate,
    ControlMode,
    DaggerComputeElider,
    ElisionConfig,
    PrefixDriftHealer,
    ReplayStateCache,
    VerificationWindowStopper,
)
from skygen.duplex_broker import CoalescingBatchBroker, PhaseStaggerPlan, ZeroPaddingBucketer
from skygen.vram_autoscale import (
    AdaptiveWorkQueue,
    AutoscaleConfig,
    GpuTelemetry,
    HostResources,
    VramAutoscaler,
    WorkerFootprint,
)


class TestVramAutoscaler(unittest.TestCase):
    def test_adaptive_k_star_across_gpu_skus(self) -> None:
        scaler = VramAutoscaler(
            footprint=WorkerFootprint(
                server_vram_gib=11.5,
                server_batch_peak_gib=3.0,
                sim_worker_vram_gib=16.5,
                server_ram_gib=16.0,
                sim_worker_ram_gib=28.0,
                server_cpus=4,
                sim_worker_cpus=10,
            ),
            config=AutoscaleConfig(guard_min_gib=4.0, guard_frac=0.08, max_workers=4),
        )
        # 24 GiB GPU -> safe K*=1
        p24 = scaler.plan(GpuTelemetry(24.0, 0.0, 24.0, 0.0, "24G"), HostResources(32, 128.0, 120.0))
        self.assertEqual(p24.k_star, 1)

        # 48 GiB GPU -> safe K*=1 (14.5 + 4.0 + 2*16.5 = 51.5 > 48)
        p48 = scaler.plan(GpuTelemetry(48.0, 0.0, 48.0, 0.0, "48G"), HostResources(32, 128.0, 120.0))
        self.assertEqual(p48.k_star, 1)

        # 72 GiB GPU with 40 CPUs & 160 GiB RAM -> K*=3 (~88.9% VRAM utilization!)
        p72 = scaler.plan(GpuTelemetry(72.0, 0.0, 72.0, 0.0, "72G"), HostResources(40, 192.0, 160.0))
        self.assertEqual(p72.k_star, 3)
        self.assertGreaterEqual(p72.estimated_vram_util_pct, 85.0)

        # 72 GiB GPU with only 24 CPUs -> CPU budget cleanly caps at K*=2
        p72_cpu = scaler.plan(GpuTelemetry(72.0, 0.0, 72.0, 0.0, "72G"), HostResources(24, 192.0, 160.0))
        self.assertEqual(p72_cpu.k_star, 2)
        self.assertEqual(p72_cpu.bottleneck, "cpu")

        # 96 GiB GPU with 64 CPUs -> K*=4
        p96 = scaler.plan(GpuTelemetry(96.0, 0.0, 96.0, 0.0, "96G"), HostResources(64, 256.0, 220.0))
        self.assertEqual(p96.k_star, 4)

    def test_progressive_expansion_gate_and_oom_requeue(self) -> None:
        scaler = VramAutoscaler(config=AutoscaleConfig(guard_min_gib=4.0, guard_frac=0.08, max_workers=3))
        ok, _ = scaler.can_spawn_next(GpuTelemetry(72.0, 28.0, 44.0, 32.0), active_workers=1, measured_worker_vram_gib=16.0)
        self.assertTrue(ok)
        no_vram, reason_v = scaler.can_spawn_next(
            GpuTelemetry(72.0, 56.0, 16.0, 40.0), active_workers=2, measured_worker_vram_gib=16.0
        )
        self.assertFalse(no_vram)
        self.assertIn("VRAM", reason_v)
        no_sat, reason_s = scaler.can_spawn_next(
            GpuTelemetry(72.0, 28.0, 44.0, 91.0), active_workers=1, measured_worker_vram_gib=16.0
        )
        self.assertFalse(no_sat)
        self.assertIn("saturated", reason_s)

        q = AdaptiveWorkQueue(["cohort_0", "cohort_1", "cohort_2"])
        self.assertEqual(q.claim(0, 1), ["cohort_0"])
        self.assertEqual(q.claim(1, 1), ["cohort_1"])
        self.assertEqual(q.complete(0), 1)
        self.assertEqual(q.requeue_worker_failure(1), ["cohort_1"])
        self.assertEqual(q.stats(), {"pending": 2, "in_flight": 0, "completed": 1, "downgrade_events": 1})
        # Surviving worker 0 steals failed worker 1's unfinished cohort first!
        self.assertEqual(q.claim(0, 1), ["cohort_1"])


class TestDuplexBroker(unittest.TestCase):
    def test_phase_stagger_and_zero_padding_bucketer(self) -> None:
        plan = PhaseStaggerPlan.build(num_workers=3, estimated_cycle_s=6.0)
        self.assertEqual(plan.offsets_s, (0.0, 2.0, 4.0))
        self.assertEqual(plan.incremental_delays_s(), (0.0, 2.0, 2.0))

        seen_buckets: list[int] = []
        bucketer = ZeroPaddingBucketer(key_fn=lambda x: x["seq_len"])
        items = [
            {"id": 0, "seq_len": 128},
            {"id": 1, "seq_len": 256},
            {"id": 2, "seq_len": 128},
            {"id": 3, "seq_len": 128},
        ]

        def run_bucket(b_items):
            seen_buckets.append(len(b_items))
            return [x["id"] * 10 + x["seq_len"] for x in b_items]

        out = bucketer.execute(items, run_bucket)
        self.assertEqual(out, [128, 266, 148, 158])
        self.assertEqual(sorted(seen_buckets), [1, 3])

    def test_coalescing_batch_broker_merges_concurrent_workers(self) -> None:
        batch_sizes: list[int] = []

        def infer_flat(items):
            batch_sizes.append(len(items))
            return [{"out": x["val"] + 1} for x in items]

        broker = CoalescingBatchBroker(infer_flat, max_wait_ms=25.0, max_batch_items=32)
        barrier = threading.Barrier(2)
        replies: dict[int, list[dict]] = {}

        def worker(wid: int) -> None:
            barrier.wait()
            replies[wid] = broker.submit_batch([{"val": wid * 100 + i} for i in range(5)])

        try:
            t0 = threading.Thread(target=worker, args=(0,))
            t1 = threading.Thread(target=worker, args=(1,))
            t0.start()
            t1.start()
            t0.join()
            t1.join()
        finally:
            broker.close()

        self.assertEqual([r["out"] for r in replies[0]], [1, 2, 3, 4, 5])
        self.assertEqual([r["out"] for r in replies[1]], [101, 102, 103, 104, 105])
        self.assertEqual(max(batch_sizes), 10)
        self.assertEqual(broker.metrics.coalesced_calls, 2)


class TestDaggerElision(unittest.TestCase):
    def test_elision_replay_takeover_handback_and_fail_closed(self) -> None:
        elider = DaggerComputeElider(ElisionConfig())
        cache = ReplayStateCache(checkpoint_id="ckpt_v1", layout_id=42, outputs_by_frame={0: "subtask_a", 16: "subtask_b"})

        # Replay with exact 0.0 mm drift -> skips action head & hits verified cache
        d_rep = elider.decide(
            mode=ControlMode.REPLAY,
            has_override_action=True,
            force_replan=False,
            frame=16,
            checkpoint_id="ckpt_v1",
            layout_id=42,
            prefix_drift_mm=0.0,
            replay_cache=cache,
        )
        self.assertTrue(d_rep.skip_action_head)
        self.assertEqual(d_rep.cached_high_level, "subtask_b")

        # Checkpoint mismatch -> cache auto-disables cleanly
        d_bad_ckpt = elider.decide(
            mode=ControlMode.REPLAY,
            has_override_action=True,
            force_replan=False,
            frame=16,
            checkpoint_id="ckpt_v2",
            layout_id=42,
            prefix_drift_mm=0.0,
            replay_cache=cache,
        )
        self.assertTrue(d_bad_ckpt.skip_action_head)
        self.assertIsNone(d_bad_ckpt.cached_high_level)

        # Takeover -> skips action head, runs LIVE high-level planner (never cached!)
        d_tko = elider.decide(
            mode=ControlMode.TAKEOVER,
            has_override_action=True,
            force_replan=False,
            frame=16,
            checkpoint_id="ckpt_v1",
            layout_id=42,
            prefix_drift_mm=0.0,
            replay_cache=cache,
        )
        self.assertTrue(d_tko.skip_action_head)
        self.assertIsNone(d_tko.cached_high_level)

        # Handback (force_replan=True) -> MUST run live action head!
        d_hb = elider.decide(
            mode=ControlMode.POLICY,
            has_override_action=False,
            force_replan=True,
            frame=48,
            checkpoint_id="ckpt_v1",
            layout_id=42,
        )
        self.assertFalse(d_hb.skip_action_head)

        # Fail-closed guard blocks executing any skipped action
        DaggerComputeElider.assert_executable(False, env_idx=0)
        with self.assertRaises(RuntimeError):
            DaggerComputeElider.assert_executable(True, env_idx=0)

    def test_early_cohort_exit_and_drift_healer(self) -> None:
        gate = ActiveTargetCohortGate(active_target_slots=[2, 5, 8], enabled=True)
        self.assertFalse(gate.should_exit_early(running_slots=[0, 1, 2, 3, 5, 8], step=300))
        self.assertFalse(gate.should_exit_early(running_slots=[0, 1, 3, 8], step=340))
        self.assertTrue(gate.should_exit_early(running_slots=[0, 1, 3, 4, 6, 7, 9], step=355))
        self.assertEqual(gate.triggered_step, 355)

        healer = PrefixDriftHealer(max_drift_mm=0.01)
        retries = healer.find_drifted(
            [
                {"layout_id": 101, "cohort_id": 100, "prefix_drift_mm": 0.0},
                {"layout_id": 105, "cohort_id": 100, "prefix_drift_mm": 0.24},
            ]
        )
        self.assertEqual(len(retries), 1)
        self.assertEqual(retries[0]["layout_id"], 105)
        self.assertEqual(retries[0]["retry_mode"], "isolated_single_target_cohort")

    def test_verification_window_stopper_cuts_post_settle_tail(self) -> None:
        stopper = VerificationWindowStopper(
            active_target_slots=[2, 5],
            post_release_frames=150,
            post_handback_frames=165,
            safety_margin=2,
            enabled=True,
        )
        self.assertFalse(stopper.should_stop(running_slots=[0, 1, 2, 5], current_step=200))
        self.assertEqual(stopper.mark_handback(2, handback_step=180, release_step=160), 347)
        self.assertFalse(stopper.should_stop(running_slots=[0, 1, 2, 5], current_step=350))
        self.assertEqual(stopper.mark_handback(5, handback_step=200, release_step=190), 367)
        self.assertFalse(stopper.should_stop(running_slots=[0, 1, 2, 5], current_step=366))
        self.assertTrue(stopper.should_stop(running_slots=[0, 1, 2, 5], current_step=367))
        self.assertEqual(stopper.triggered_step, 367)

    def test_broker_timeout_prevents_hang(self) -> None:
        import time as _t

        def slow_infer(items):
            _t.sleep(0.35)
            return items

        broker = CoalescingBatchBroker(slow_infer, max_wait_ms=2.0, max_batch_items=8, timeout_s=1.0)
        broker.timeout_s = 0.05
        try:
            with self.assertRaises(TimeoutError):
                broker.submit_batch([{"x": 1}])
        finally:
            broker.close()


if __name__ == "__main__":
    unittest.main()
