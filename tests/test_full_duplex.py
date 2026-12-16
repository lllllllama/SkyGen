"""Unit tests for SkyGen v0.7 Full-Duplex pipelining, RTC splicing, speculative rollback & calibrated guards."""
from __future__ import annotations

import time
import unittest

import numpy as np

from skygen.adaptive_guard import (
    CalibratedPhaseGuard,
    MonotoneGuardSpec,
    check_monotone_violation,
)
from skygen.full_duplex import (
    FullDuplexConfig,
    FullDuplexController,
    FullDuplexSlotPool,
    RTCChunkSplicer,
    RTCSpliceConfig,
    SpeculativeConfig,
)


class FullDuplexTests(unittest.TestCase):
    def test_rtc_splicer_blends_smoothly_and_preserves_discrete_gripper(self):
        splicer = RTCChunkSplicer(RTCSpliceConfig(enabled=True, blend_horizon=3, decay_alpha=0.9))
        old_tail = [np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])]
        new_chunk = [np.array([1.0, 1.0, 1.0, -1.0]) for _ in range(5)]
        out = splicer.splice(old_tail, new_chunk)
        # First blended step should be strictly between 0 and 1, monotonically approaching 1
        self.assertGreater(out[0][0], 0.5)
        self.assertLess(out[0][0], out[1][0])
        self.assertLess(out[1][0], out[2][0])
        self.assertAlmostEqual(out[3][0], 1.0)
        # Discrete gripper channel (-1.0) must NOT be smeared!
        for a in out:
            self.assertAlmostEqual(a[-1], -1.0)

    def test_full_duplex_overlaps_policy_latency_with_physics_step(self):
        # Policy takes 30ms per 8-step chunk; physics step takes 5ms -> 8 steps = 40ms > 30ms!
        # Synchronous stop-and-wait pays (30ms + 40ms) * 4 chunks = ~280ms;
        # Full-duplex overlaps chunks 1..3 completely -> ~30ms + 160ms = ~190ms (prefetch_hits >= 2)!
        def slow_policy(obs, tick):
            time.sleep(0.030)
            return [np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) for _ in range(12)]

        pos = [0.0]

        def step_fn(act):
            time.sleep(0.005)
            pos[0] += float(act[0])
            done = pos[0] >= 3.0
            return np.array([pos[0]]), done, done, {"in_contact": False}

        ctrl = FullDuplexController(
            slow_policy,
            FullDuplexConfig(replan_interval=8, chunk_horizon=12, control_hz=200.0),
        )
        try:
            ok, aborted, acts, m = ctrl.run_episode(np.array([0.0]), step_fn, max_steps=40)
        finally:
            ctrl.close()
        self.assertTrue(ok)
        self.assertFalse(aborted)
        self.assertGreaterEqual(m.prefetch_hits, 2)
        self.assertLess(m.prefetch_wait_s, 0.04)

    def test_speculative_rollback_restores_snapshot_on_large_divergence(self):
        calls = [0]

        def delayed_divergent_policy(obs, tick):
            calls[0] += 1
            if calls[0] == 1:
                return [np.array([0.1, 0.0, 0.0, 1.0]) for _ in range(2)]
            time.sleep(0.04)
            # Diverges dramatically from speculative damped continuation (+0.06 vs -1.0)
            return [np.array([-1.0, 0.0, 0.0, 1.0]) for _ in range(8)]

        state = {"x": 0.0}

        def step_fn(act):
            state["x"] += float(act[0])
            ok = state["x"] <= -2.0
            return np.array([state["x"]]), ok, ok, {}

        ctrl = FullDuplexController(
            delayed_divergent_policy,
            FullDuplexConfig(
                replan_interval=2,
                chunk_horizon=2,
                control_hz=200.0,
                speculative=SpeculativeConfig(enabled=True, max_speculative_steps=2, max_divergence_l2=0.3, enable_snapshot_rollback=True),
            ),
        )
        try:
            ok, aborted, acts, m = ctrl.run_episode(
                np.array([0.0]),
                step_fn,
                max_steps=20,
                snapshot_fn=lambda: dict(state),
                restore_fn=lambda snap: (state.update(snap) or np.array([state["x"]])),
            )
        finally:
            ctrl.close()
        self.assertTrue(ok)
        self.assertGreaterEqual(m.speculative_steps, 1)
        self.assertGreaterEqual(m.speculative_rollbacks, 1)

    def test_calibrated_phase_guard_zero_fn_on_passing_and_aborts_stalled(self):
        # Build 5 synthetic passing trajectories: [time, robot(9), obj(3), vel(12)]
        seeds = []
        for s in range(5):
            traj = []
            for t in range(41):
                u = t / 40.0
                rob = np.full(9, 0.3 * u + 0.01 * s)
                obj = np.array([0.0, 0.0, 0.12 * max(0.0, u - 0.2)])
                vel = np.zeros(12)
                traj.append(np.concatenate([[t * 0.05], rob, obj, vel]))
            seeds.append(traj)
        guard = CalibratedPhaseGuard.calibrate_from_seed_states(seeds, safety_scale=0.40, audit_frac=0.0, robot_qpos_dim=9)

        # Passing trajectory must NEVER trigger abort (0 FN!)
        for idx, traj in enumerate(seeds):
            guard.reset(traj[0], horizon=40, seed=idx + 1)
            aborted = any(guard.should_abort(traj[t], t) for t in range(1, len(traj)))
            self.assertFalse(aborted)

        # Stalled trajectory (object never moves) must abort early at checkpoint 1 or 2!
        stalled = [np.concatenate([[t * 0.05], np.full(9, 0.3 * (t / 40.0)), np.zeros(3), np.zeros(12)]) for t in range(41)]
        guard.reset(stalled[0], horizon=40, seed=99)
        abort_tick = next((t for t in range(1, len(stalled)) if guard.should_abort(stalled[t], t)), None)
        self.assertIsNotNone(abort_tick)
        self.assertLessEqual(abort_tick, 24)

    def test_monotone_guard_checks(self):
        spec = MonotoneGuardSpec(max_frames=250, max_handover_frames=130, max_insertion_frames=120, wrist_speed_limit_m_s=0.8175, control_hz=25.0)
        self.assertIsNone(check_monotone_violation(spec, frame_idx=100, handover_done_frame=None, wrist_step_delta_m=0.02))
        self.assertEqual(check_monotone_violation(spec, frame_idx=131, handover_done_frame=None), "monotone_handover_frames_exceeded")
        self.assertEqual(check_monotone_violation(spec, frame_idx=221, handover_done_frame=100), "monotone_insertion_frames_exceeded")
        self.assertEqual(check_monotone_violation(spec, frame_idx=50, wrist_step_delta_m=0.04), "monotone_wrist_speed_exceeded")

    def test_full_duplex_never_replays_stale_chunk_when_latency_exceeds_horizon(self):
        # Fast sim (0.5ms/tick) + slow 35ms policy + short 6-step chunk:
        # Must NEVER rewind back to tick 1 when chunk expires; must advance monotonically!
        plan = [np.array([float(i), 0.0, 0.0, 1.0]) for i in range(24)]

        def pol(obs, tick):
            if tick > 0:
                time.sleep(0.035)
                return [plan[min(len(plan) - 1, tick + k)].copy() for k in range(3)]
            return [plan[min(len(plan) - 1, tick + k)].copy() for k in range(6)]

        seen_x: list[float] = []

        def step_fn(act):
            time.sleep(0.0005)
            seen_x.append(float(act[0]))
            done = len(seen_x) >= 18
            return np.array([float(len(seen_x))]), done, done, {}

        ctrl = FullDuplexController(
            pol,
            FullDuplexConfig(
                replan_interval=4,
                chunk_horizon=6,
                control_hz=200.0,
                speculative=SpeculativeConfig(enabled=False),
                rtc=RTCSpliceConfig(enabled=False),
            ),
        )
        try:
            ok, aborted, acts, m = ctrl.run_episode(np.array([0.0]), step_fn, max_steps=18)
        finally:
            ctrl.close()
        self.assertTrue(ok)
        self.assertGreaterEqual(m.stale_discards, 1)
        # Every executed action index must be strictly non-decreasing (no rewinding to tick 1!)
        for i in range(1, len(seen_x)):
            self.assertGreaterEqual(seen_x[i], seen_x[i - 1])

    def test_slot_pool_bit_exact_parity_and_latency_hiding(self):
        # 4 episodes x 16 ticks, 40ms policy latency per 8-tick chunk:
        # Serial Stop-Wait would take >= 4 * 2 * 40ms = 320ms;
        # FullDuplexSlotPool(M=4) runs all 4 RPCs concurrently -> < 180ms with 100% bit-exact actions!
        plans = {ep: [np.array([float(ep * 100 + t), 1.0]) for t in range(16)] for ep in range(4)}
        recorded: dict[int, list[float]] = {ep: [] for ep in range(4)}
        slot_ticks = [0] * 4

        def reset_slot(s, ep):
            slot_ticks[s] = 0
            return np.array([0.0]), 16

        def policy(s, ep, obs, tick):
            time.sleep(0.040)
            return [plans[ep][tick + k].copy() for k in range(min(8, 16 - tick))]

        def step_slot(s, ep, act):
            recorded[ep].append(float(act[0]))
            slot_ticks[s] += 1
            done = slot_ticks[s] >= 16
            return np.array([float(slot_ticks[s])]), done, done, {}

        finished = []
        pool = FullDuplexSlotPool(num_slots=4, replan_interval=8)
        m = pool.run_episodes(
            [0, 1, 2, 3],
            reset_slot_fn=reset_slot,
            policy_fn=policy,
            step_slot_fn=step_slot,
            on_finish_fn=lambda s, ep, ok, ab, st: finished.append((ep, ok, st)),
        )
        self.assertEqual(m.episodes_qualified, 4)
        self.assertLess(m.total_wall_s, 0.22)
        for ep in range(4):
            self.assertEqual(recorded[ep], [float(ep * 100 + t) for t in range(16)])


if __name__ == "__main__":
    unittest.main()
