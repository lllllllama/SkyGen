"""Pure-stdlib contract and fault-injection tests for SkyGen's generic engine."""
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from skygen.async_bus import (
    ActionReply,
    DynamicBatcher,
    LatencyTracker,
    SharedMemoryRing,
    SlotArbiter,
    prefetch_lead,
    state_prefix_hash,
)
from skygen.backend import (
    Actor,
    Capabilities,
    EpisodeRecord,
    EpisodeSpec,
    EpisodeStore,
    GuardDecision,
    JudgeVerdict,
    MediaPipeline,
    ResetHygieneError,
    SimBackend,
    StepGuard,
    StepObs,
    TaskJudge,
    verify_clean_reset,
)
from skygen.cluster import run_multiprocess_pool
from skygen.guards import ContactCommitConfig, ContactCommitGuard, SmoothHotSwapConfig, SmoothHotSwapOTG
from skygen.media_pipeline import (
    AsyncVerifierPool,
    AtomicJsonEpisodeStore,
    BackpressureError,
    BoundedMediaPipeline,
    ProcessMediaPipeline,
    audit_episode_integrity,
)
from skygen.pool import ResidentSlotPool
from skygen.spf_bench import ArmResult, arm_from_summary, compare_spf, run_spf_benchmark
from skygen.tuning import TopologyConfig, TuningError, choose_topology


class _MockSimBackend:
    """Configurable synthetic simulator supporting partial reset, cameras, and fault injection."""

    def __init__(
        self,
        *,
        max_slots=4,
        supports_partial_reset=True,
        supports_no_cam=True,
        deterministic_replay=True,
        camera_names=("cam_a", "cam_b"),
        target_by_seed=None,
        drift_on_render=0.0,
        stale_camera_on_reset=False,
        future_camera_tick=False,
        step_sleep_s=0.0,
    ):
        self._caps = Capabilities(
            max_slots=max_slots,
            supports_partial_reset=supports_partial_reset,
            supports_no_cam=supports_no_cam,
            supports_tiled_camera=True,
            deterministic_replay=deterministic_replay,
            control_hz=20.0,
            camera_names=camera_names,
        )
        self._target_by_seed = target_by_seed or {}
        self._drift_on_render = float(drift_on_render)
        self._stale_camera = stale_camera_on_reset
        self._future_camera = future_camera_tick
        self._step_sleep_s = float(step_sleep_s)
        self._state = {}
        self.reset_all_calls = 0
        self.reset_slots_calls = 0
        self.rendered_steps = 0
        self.unrendered_steps = 0
        self.closed = False

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    def _make_cameras(self, ep_id, tick, seed):
        if self._stale_camera:
            return {c: b"STALE_CONST_FRAME" for c in self._caps.camera_names}
        return {c: f"{ep_id}:{seed}:{tick}:{c}".encode("utf-8") for c in self._caps.camera_names}

    def _reset_one(self, slot, spec, *, render):
        target = float(self._target_by_seed.get(spec.seed, 6))
        self._state[slot] = dict(spec=spec, tick=0, x=0.0, target=target, render=render)
        cams = self._make_cameras(spec.episode_id, 0, spec.seed) if render and self._caps.camera_names else None
        return StepObs(
            episode_id=spec.episode_id,
            slot=slot,
            tick=0,
            sim_time=0.0,
            state=(0.0, target),
            cameras=cams,
            camera_tick=0 if cams is not None else None,
            done=False,
        )

    def reset_all(self, specs_by_slot, *, render=True):
        self.reset_all_calls += 1
        self._state.clear()
        return {s: self._reset_one(s, sp, render=render) for s, sp in specs_by_slot.items()}

    def reset_slots(self, specs_by_slot, *, render=True):
        self.reset_slots_calls += 1
        return {s: self._reset_one(s, sp, render=render) for s, sp in specs_by_slot.items()}

    def step(self, actions_by_slot, *, render_mask=None):
        if self._step_sleep_s > 0:
            time.sleep(self._step_sleep_s)
        mask = set(actions_by_slot) if render_mask is None else set(render_mask)
        out = {}
        for slot, act in actions_by_slot.items():
            st = self._state[slot]
            st["tick"] += 1
            render_here = slot in mask
            if render_here:
                self.rendered_steps += 1
            else:
                self.unrendered_steps += 1
            drift = self._drift_on_render if render_here else 0.0
            st["x"] += float(act[0]) + drift
            done = st["x"] >= st["target"]
            cams = (
                self._make_cameras(st["spec"].episode_id, st["tick"], st["spec"].seed)
                if render_here and self._caps.camera_names
                else None
            )
            cam_tick = (st["tick"] + 1 if self._future_camera else st["tick"]) if cams is not None else None
            out[slot] = StepObs(
                episode_id=st["spec"].episode_id,
                slot=slot,
                tick=st["tick"],
                sim_time=st["tick"] / self._caps.control_hz,
                state=(st["x"], st["target"]),
                cameras=cams,
                camera_tick=cam_tick,
                done=done,
            )
        return out

    def close(self):
        self.closed = True


class _MockActor:
    """Batched synthetic actor supporting chunked replies, latency, and disconnects."""

    def __init__(self, *, chunk_len=4, latency_s=0.0, fail_seeds=None, disconnect=False):
        self.chunk_len = chunk_len
        self.latency_s = latency_s
        self.fail_seeds = set(fail_seeds or ())
        self.disconnect = disconnect
        self.calls = 0
        self.max_batch_seen = 0
        self.invalidations = []
        self.closed = False

    def request_batch(self, requests):
        self.calls += 1
        self.max_batch_seen = max(self.max_batch_seen, len(requests))
        if self.latency_s > 0:
            time.sleep(self.latency_s)
        if self.disconnect:
            raise ConnectionError("actor transport disconnected")
        replies = []
        for req in requests:
            obs = req.obs_payload
            # Failing seeds move backward (-1.0), good seeds move forward (+1.0).
            step_val = -1.0 if int(obs.info.get("seed", 0)) in self.fail_seeds or req.episode_id.startswith("bad") else 1.0
            chunk = tuple((step_val, 0.0) for _ in range(self.chunk_len))
            replies.append(
                ActionReply(
                    slot=req.slot,
                    episode_id=req.episode_id,
                    rev=req.rev,
                    request_id=req.request_id,
                    observed_tick=req.observed_tick,
                    expires_tick=req.expires_tick,
                    prefix_hash=req.prefix_hash,
                    start_tick=req.observed_tick,
                    actions=chunk,
                    latency_s=self.latency_s,
                )
            )
        return replies

    def invalidate(self, slot, episode_id, rev):
        self.invalidations.append((slot, episode_id, rev))

    def close(self):
        self.closed = True


class _NegativeXGuard:
    """Mid-clock guard aborting immediately when state[0] drops below -1.5."""

    def on_reset(self, slot, spec, obs):
        return None

    def check(self, slot, spec, obs):
        if obs.state[0] <= -1.5:
            return GuardDecision(action="abort", reason="diverged_negative")
        return GuardDecision(action="continue")


class _ReachTargetJudge:
    def __init__(self, *, sleep_s=0.0):
        self.sleep_s = sleep_s

    def judge(self, record: EpisodeRecord) -> JudgeVerdict:
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        x, target = record.states[-1]
        passed = x >= target - 1e-6
        return JudgeVerdict(passed=passed, reason=None if passed else "missed_target", metrics=dict(final_x=x))


class ContractAndResetTests(unittest.TestCase):
    def test_six_contracts_and_capabilities_validation(self):
        sim = _MockSimBackend()
        actor = _MockActor()
        guard = _NegativeXGuard()
        judge = _ReachTargetJudge()
        media = BoundedMediaPipeline()
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp)
            self.assertIsInstance(sim, SimBackend)
            self.assertIsInstance(actor, Actor)
            self.assertIsInstance(guard, StepGuard)
            self.assertIsInstance(judge, TaskJudge)
            self.assertIsInstance(media, MediaPipeline)
            self.assertIsInstance(store, EpisodeStore)
        media.close()

        for kwargs in (
            dict(max_slots=0),
            dict(max_slots=True),
            dict(max_slots=2, supports_partial_reset=1),
            dict(max_slots=2, control_hz=float("nan")),
            dict(max_slots=2, camera_names=("c0", "c0")),
        ):
            with self.assertRaises(ValueError):
                Capabilities(**kwargs)

    def test_verify_clean_reset_catches_dirty_state_and_stale_camera(self):
        caps = Capabilities(max_slots=2, camera_names=("cam_a",))
        spec1 = EpisodeSpec(episode_id="ep1", seed=1)
        spec2 = EpisodeSpec(episode_id="ep2", seed=2)
        obs1 = StepObs("ep1", 0, 0, 0.0, (0.0,), cameras={"cam_a": b"frameA"}, camera_tick=0)
        d1 = verify_clean_reset(0, spec1, obs1, caps, render=True)
        self.assertIsNotNone(d1)

        # Stale identical camera bytes across episodes must raise.
        obs2_stale = StepObs("ep2", 0, 0, 0.0, (0.0,), cameras={"cam_a": b"frameA"}, camera_tick=0)
        with self.assertRaises(ResetHygieneError):
            verify_clean_reset(0, spec2, obs2_stale, caps, render=True, previous_camera_digest=d1)

        # Dirty tick, dirty sim_time, wrong episode_id must raise.
        with self.assertRaises(ResetHygieneError):
            verify_clean_reset(0, spec2, StepObs("ep2", 0, 1, 0.0, (0.0,), cameras={"cam_a": b"B"}, camera_tick=0), caps, render=True)
        with self.assertRaises(ResetHygieneError):
            verify_clean_reset(0, spec2, StepObs("ep2", 0, 0, 0.2, (0.0,), cameras={"cam_a": b"B"}, camera_tick=0), caps, render=True)
        with self.assertRaises(ResetHygieneError):
            verify_clean_reset(0, spec2, StepObs("ep1", 0, 0, 0.0, (0.0,), cameras={"cam_a": b"B"}, camera_tick=0), caps, render=True)


class ArbiterAndBusFaultTests(unittest.TestCase):
    def test_prefetch_lead_and_latency_tracker(self):
        self.assertEqual(prefetch_lead(20.0, 0.12, 1), 4)  # ceil(2.4) + 1
        self.assertEqual(prefetch_lead(20.0, 0.0, 2), 2)
        lt = LatencyTracker(maxlen=10)
        for v in (0.01, 0.02, 0.03, 0.04, 0.10):
            lt.observe(v)
        self.assertAlmostEqual(lt.quantile(0.99), 0.10)

    def test_arbiter_rejects_late_out_of_order_cross_episode_and_prefix_drift(self):
        arb = SlotArbiter(2)
        rev1 = arb.reset_slot(0, "epA", (0.0,))
        req1 = arb.issue_request(0, "obs0", ttl_ticks=2)
        req2 = arb.issue_request(0, "obs0b", ttl_ticks=5)

        # Prefix drift rejected.
        ok, reason = arb.accept_reply(
            ActionReply(0, "epA", rev1, req1.request_id, 0, 2, "deadbeef", 0, ((1.0,),))
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "prefix_drift")

        # Advance past req1's ttl (tick 3 > expires_tick 2); late reply rejected.
        arb.advance_tick(0, 1, (1.0,))
        arb.advance_tick(0, 2, (2.0,))
        arb.advance_tick(0, 3, (3.0,))
        ok, reason = arb.accept_reply(
            ActionReply(0, "epA", rev1, req1.request_id, 0, 2, req1.prefix_hash, 0, ((1.0,), (1.0,), (1.0,), (1.0,)))
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "unknown_or_expired_request")

        # Valid req2 accepted at tick 3 and spliced cleanly from offset 3..4.
        ok, reason = arb.accept_reply(
            ActionReply(0, "epA", rev1, req2.request_id, 0, 5, req2.prefix_hash, 0, ((10.0,), (11.0,), (12.0,), (13.0,), (14.0,)))
        )
        self.assertTrue(ok, reason)
        self.assertEqual(arb.pop_action(0), (13.0,))

        # Out-of-order older request id rejected.
        ok, reason = arb.accept_reply(
            ActionReply(0, "epA", rev1, req1.request_id, 0, 2, req1.prefix_hash, 0, ((99.0,),) * 5)
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "out_of_order")

        # Reset slot to epB -> cross-episode and stale_rev replies from epA rejected.
        rev2 = arb.reset_slot(0, "epB", (0.0,))
        self.assertGreater(rev2, rev1)
        req3 = arb.issue_request(0, "obsB", ttl_ticks=4)
        ok, reason = arb.accept_reply(
            ActionReply(0, "epA", rev1, req3.request_id, 0, 4, req3.prefix_hash, 0, ((1.0,),))
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "cross_episode")
        ok, reason = arb.accept_reply(
            ActionReply(0, "epB", rev1, req3.request_id, 0, 4, req3.prefix_hash, 0, ((1.0,),))
        )
        self.assertFalse(ok)
        self.assertEqual(reason, "stale_rev")

    def test_shared_memory_ring_roundtrip_and_backpressure(self):
        ring = SharedMemoryRing(capacity=2, slot_bytes=32)
        try:
            ring.put(b"hello")
            ring.put(b"world")
            # Ring is full -> short timeout must raise TimeoutError (never silent drop).
            with self.assertRaises(TimeoutError):
                ring.put(b"overflow", timeout=0.03)
            got = []

            def consumer():
                time.sleep(0.03)
                got.append(ring.get(timeout=1.0))
                got.append(ring.get(timeout=1.0))
                got.append(ring.get(timeout=1.0))

            t = threading.Thread(target=consumer)
            t.start()
            ring.put(b"third", timeout=1.0)
            t.join(timeout=2.0)
            self.assertEqual(got, [b"hello", b"world", b"third"])
            self.assertGreater(ring.backpressure_wait_s, 0.0)
        finally:
            ring.close()


class ResidentPoolAndPipelineTests(unittest.TestCase):
    def test_continuous_slot_refill_guard_early_stop_and_prefetch(self):
        # Mix of short (3), medium (6), slow straggler (14), and doomed bad episodes.
        targets = {0: 3, 1: 14, 2: 4, 3: 5, 4: 4, 5: 3, 6: 6, 7: 4, 8: 20, 9: 20}
        specs = [
            EpisodeSpec(episode_id=f"bad_{s}" if s >= 8 else f"ok_{s}", seed=s, max_steps=25)
            for s in range(10)
        ]
        sim = _MockSimBackend(max_slots=4, supports_partial_reset=True, target_by_seed=targets)
        actor = _MockActor(chunk_len=5, latency_s=0.005)
        media = BoundedMediaPipeline(workers=2, max_queue=16)
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp)
            pool = ResidentSlotPool(
                sim,
                actor,
                _ReachTargetJudge(),
                store,
                guard=_NegativeXGuard(),
                media=media,
                max_actor_batch=8,
                actor_coalesce_s=0.002,
                prefetch_margin_steps=2,
            )
            try:
                summary = pool.run(specs, render_mode="online")
            finally:
                pool.close()

            self.assertTrue(summary.used_partial_reset)
            self.assertEqual(sim.reset_all_calls, 1)  # Cold-booted once!
            self.assertGreater(sim.reset_slots_calls, 0)  # Continuous slot refill active!
            self.assertEqual(summary.episodes_qualified, 8)
            self.assertEqual(summary.episodes_early_stopped, 2)
            self.assertGreater(summary.ticks_saved_by_guard, 30)
            self.assertEqual(media.aborted_episodes, 2)
            # Every qualified episode exists atomically in store; no aborted episode committed.
            for s in range(8):
                self.assertTrue((Path(tmp) / f"ok_{s}.json").is_file())
            for s in (8, 9):
                self.assertFalse((Path(tmp) / f"bad_{s}.json").exists())
            manifest_lines = (Path(tmp) / "manifest.jsonl").read_text().splitlines()
            self.assertEqual(len(manifest_lines), 8)
            for line in manifest_lines:
                row = json.loads(line)
                raw = (Path(tmp) / row["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), row["sha256"])

    def test_no_partial_reset_graceful_fallback_and_active_render_mask(self):
        targets = {0: 3, 1: 10, 2: 3, 3: 4}
        specs = [EpisodeSpec(episode_id=f"ep_{s}", seed=s, max_steps=15) for s in range(4)]
        sim = _MockSimBackend(max_slots=2, supports_partial_reset=False, target_by_seed=targets)
        actor = _MockActor(chunk_len=4)
        with tempfile.TemporaryDirectory() as tmp:
            pool = ResidentSlotPool(sim, actor, _ReachTargetJudge(), AtomicJsonEpisodeStore(tmp))
            try:
                summary = pool.run(specs, render_mode="online")
            finally:
                pool.close()
            self.assertFalse(summary.used_partial_reset)
            self.assertEqual(sim.reset_all_calls, 2)
            self.assertEqual(sim.reset_slots_calls, 0)
            self.assertEqual(summary.episodes_qualified, 4)
            # Active-render mask: total rendered steps == exact sum of episode lengths (3+10+3+4=20), NOT 2*10 + 2*4 = 28!
            self.assertEqual(sim.rendered_steps, 20)

    def test_actor_disconnect_does_not_hang_pool(self):
        specs = [EpisodeSpec(episode_id="ep_disc", seed=0, max_steps=5)]
        sim = _MockSimBackend(max_slots=1, supports_partial_reset=True)
        actor = _MockActor(disconnect=True)
        with tempfile.TemporaryDirectory() as tmp:
            pool = ResidentSlotPool(
                sim,
                actor,
                _ReachTargetJudge(),
                AtomicJsonEpisodeStore(tmp),
                starvation_timeout_s=0.08,
            )
            try:
                summary = pool.run(specs, render_mode="online")
            finally:
                pool.close()
            self.assertEqual(summary.episodes_qualified, 0)
            self.assertEqual(summary.episodes_early_stopped, 1)
            self.assertGreater(summary.batcher_stats["actor_errors"], 0)
            self.assertEqual(summary.arbiter_stats["dropped"].get("actor_error", 0) > 0, True)

    def test_media_backpressure_and_writer_failure_abort(self):
        # Backpressure test: slow encoder with tiny queue blocks producer without dropping frames.
        def slow_encode(cams):
            time.sleep(0.02)
            return {k: bytes(v) for k, v in cams.items()}

        pipe = BoundedMediaPipeline(encode_fn=slow_encode, workers=1, max_queue=2, put_timeout_s=2.0)
        for tick in range(5):
            pipe.submit(0, "ep_bp", tick, {"cam_a": b"x"}, tick)
        manifest = pipe.finish_episode(0, "ep_bp")
        pipe.close()
        self.assertEqual(manifest.frame_count, 5)
        self.assertGreater(pipe.backpressure_wait_s, 0.01)

        # Writer failure mid-episode must abort cleanly and prevent commit.
        def failing_encode(cams):
            raise IOError("disk full during encode")

        specs = [EpisodeSpec(episode_id="ep_wfail", seed=0, max_steps=5)]
        sim = _MockSimBackend(max_slots=1, target_by_seed={0: 3})
        media_bad = BoundedMediaPipeline(encode_fn=failing_encode, workers=1, max_queue=4)
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp)
            pool = ResidentSlotPool(sim, _MockActor(), _ReachTargetJudge(), store, media=media_bad)
            try:
                summary = pool.run(specs, render_mode="online")
            finally:
                pool.close()
            self.assertEqual(summary.episodes_qualified, 0)
            self.assertFalse(store.has_episode("ep_wfail"))
            self.assertGreater(media_bad.writer_errors, 0)

    def test_verified_replay_screens_without_cameras_and_rejects_drift(self):
        targets = {0: 4, 1: 4, 2: 20}
        specs = [
            EpisodeSpec(episode_id="ok_0", seed=0, max_steps=10),
            EpisodeSpec(episode_id="ok_1", seed=1, max_steps=10),
            EpisodeSpec(episode_id="bad_2", seed=2, max_steps=10),
        ]
        # Clean deterministic replay: bad_2 fails pass-1 with 0 rendered frames; ok_0 & ok_1 pass pass-2.
        sim_ok = _MockSimBackend(max_slots=3, supports_no_cam=True, deterministic_replay=True, target_by_seed=targets)
        media_ok = BoundedMediaPipeline(workers=2, max_queue=16)
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp)
            pool = ResidentSlotPool(
                sim_ok,
                _MockActor(),
                _ReachTargetJudge(),
                store,
                guard=_NegativeXGuard(),
                media=media_ok,
                max_replay_drift=1e-6,
            )
            try:
                summary = pool.run(specs, render_mode="verified_replay")
            finally:
                pool.close()
            self.assertEqual(summary.effective_render_mode, "verified_replay")
            self.assertEqual(summary.episodes_qualified, 2)
            self.assertEqual(summary.replay_drift_rejections, 0)
            # Only the 2 winning episodes (4 + 4 = 8 steps) were rendered in pass 2!
            self.assertEqual(sim_ok.rendered_steps, 8)
            self.assertGreater(sim_ok.unrendered_steps, 0)

        # Injected replay drift (> threshold) MUST reject winners instead of committing mismatched data.
        sim_drift = _MockSimBackend(
            max_slots=2,
            supports_no_cam=True,
            deterministic_replay=True,
            target_by_seed={0: 4},
            drift_on_render=0.05,
        )
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp)
            pool = ResidentSlotPool(
                sim_drift,
                _MockActor(),
                _ReachTargetJudge(),
                store,
                media=BoundedMediaPipeline(),
                max_replay_drift=1e-3,
            )
            try:
                summary = pool.run([EpisodeSpec(episode_id="ok_0", seed=0, max_steps=10)], render_mode="verified_replay")
            finally:
                pool.close()
            self.assertEqual(summary.episodes_qualified, 0)
            self.assertEqual(summary.replay_drift_rejections, 1)
            self.assertFalse(store.has_episode("ok_0"))

    def test_verifier_audits_causality_future_camera_readback_and_atomic_crash(self):
        good = EpisodeRecord(
            episode_id="ep_good",
            seed=0,
            slot=0,
            ticks=(0, 1, 2),
            states=((0.0,), (1.0,), (2.0,)),
            actions=((1.0,), (2.0,), (2.0,)),
            commands=((1.0,), (1.0,)),
            sim_times=(0.0, 0.05, 0.10),
            camera_ticks=(0, 1, 2),
        )
        self.assertEqual(audit_episode_integrity(good, None), [])

        # Broken causal label action[0] != state[1].
        bad_causal = EpisodeRecord(
            episode_id="ep_causal",
            seed=0,
            slot=0,
            ticks=(0, 1, 2),
            states=((0.0,), (1.0,), (2.0,)),
            actions=((9.9,), (2.0,), (2.0,)),
            commands=((1.0,), (1.0,)),
            sim_times=(0.0, 0.05, 0.10),
            camera_ticks=(0, 1, 2),
        )
        self.assertTrue(any("causal_action_mismatch" in e for e in audit_episode_integrity(bad_causal, None)))

        # Future camera frame rejected.
        bad_future = EpisodeRecord(
            episode_id="ep_future",
            seed=0,
            slot=0,
            ticks=(0, 1, 2),
            states=((0.0,), (1.0,), (2.0,)),
            actions=((1.0,), (2.0,), (2.0,)),
            commands=((1.0,), (1.0,)),
            sim_times=(0.0, 0.05, 0.10),
            camera_ticks=(0, 2, 2),
        )
        self.assertTrue(any("future_camera_frame" in e for e in audit_episode_integrity(bad_future, None)))

        # Atomic crash before rename leaves ZERO .tmp or .json artifacts.
        with tempfile.TemporaryDirectory() as tmp:
            store = AtomicJsonEpisodeStore(tmp, fail_before_rename=lambda eid: eid == "ep_crash")
            verifier = AsyncVerifierPool(_ReachTargetJudge(), store, workers=2)
            rec_crash = EpisodeRecord(
                episode_id="ep_crash",
                seed=0,
                slot=0,
                ticks=(0, 1),
                states=((0.0, 1.0), (1.0, 1.0)),
                actions=((1.0, 1.0), (1.0, 1.0)),
                commands=((1.0, 0.0),),
                sim_times=(0.0, 0.05),
                camera_ticks=(0, 1),
            )
            verifier.submit(rec_crash, None)
            outcomes = verifier.drain()
            verifier.close()
            self.assertFalse(outcomes[0].passed)
            self.assertTrue(any("commit_failed" in e for e in outcomes[0].errors))
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])
            self.assertFalse(store.has_episode("ep_crash"))

    def test_choose_topology_enforces_quality_gate_and_picks_fastest_valid(self):
        c1 = TopologyConfig(num_sim_procs=1, slots_per_proc=4, render_mode="online", encode_workers=2, policy_batch=4)
        c2 = TopologyConfig(num_sim_procs=2, slots_per_proc=8, render_mode="online", encode_workers=4, policy_batch=16)
        c3_degraded = TopologyConfig(num_sim_procs=4, slots_per_proc=16, render_mode="verified_replay", encode_workers=4, policy_batch=32)

        def measure(cfg: TopologyConfig):
            if cfg == c1:
                return (10.0, 10, 10, True)  # 1.0 ep/s, 100% quality
            if cfg == c2:
                return (2.0, 10, 10, True)   # 5.0 ep/s, 100% quality
            # Fastest raw speed, but loses 1/10 qualified episodes -> MUST be rejected!
            return (0.5, 9, 10, True)

        chosen, evidence = choose_topology(measure, [c1, c2, c3_degraded], repeats=3, min_quality_pass_rate=1.0)
        self.assertEqual(chosen, c2)
        self.assertEqual(evidence["reason"], "fastest_significant")
        self.assertFalse(evidence["candidates"][c3_degraded.key()]["accepted"])
        self.assertTrue(any(r["reason"] == "quality_degraded" for r in evidence["rejected"]))

        # If all candidates degrade quality, TuningError is raised.
        with self.assertRaises(TuningError):
            choose_topology(lambda _: (1.0, 8, 10, True), [c1, c2], repeats=2, min_quality_pass_rate=1.0)

    def test_process_media_pipeline_shm_roundtrip_and_abort(self):
        pipe = ProcessMediaPipeline(capacity=4, slot_bytes=4096, compress_level=1, put_timeout_s=3.0)
        try:
            for tick in range(6):
                pipe.submit(0, "ep_proc_ok", tick, {"cam_a": f"frame-{tick}".encode("utf-8"), "cam_b": b"0123456789"}, tick)
            manifest = pipe.finish_episode(0, "ep_proc_ok")
            self.assertEqual(manifest.frame_count, 6)
            self.assertEqual(manifest.camera_ticks, (0, 1, 2, 3, 4, 5))
            self.assertEqual(pipe.committed_frames, 6)

            pipe.submit(0, "ep_proc_abort", 0, {"cam_a": b"abc"}, 0)
            pipe.abort_episode(0, "ep_proc_abort")
            with self.assertRaises(BackpressureError):
                pipe.finish_episode(0, "ep_proc_abort")
        finally:
            pipe.close()

    def test_spf_benchmark_decomposition_and_quality_guard(self):
        specs = [EpisodeSpec(episode_id=f"s_{i}", seed=i, max_steps=12) for i in range(6)]
        s = ArmResult("S", wall_s=12.0, cold_boot_s=6.0, warm_s=6.0, attempted=6, qualified_ids=tuple(sp.episode_id for sp in specs), early_stopped=0, ticks_executed=72, ticks_saved=0, replay_drift_rejections=0, metadata={})
        p = ArmResult("P", wall_s=4.0, cold_boot_s=1.0, warm_s=3.0, attempted=6, qualified_ids=tuple(sp.episode_id for sp in specs), early_stopped=0, ticks_executed=72, ticks_saved=0, replay_drift_rejections=0, metadata={})
        f = ArmResult("F", wall_s=1.0, cold_boot_s=0.2, warm_s=0.8, attempted=6, qualified_ids=tuple(sp.episode_id for sp in specs), early_stopped=0, ticks_executed=48, ticks_saved=24, replay_drift_rejections=0, metadata={})

        res = run_spf_benchmark(specs, run_serial=lambda _: s, run_parallel=lambda _: p, run_full=lambda _: f)
        self.assertTrue(res["quality"]["non_inferior"])
        self.assertAlmostEqual(res["speedup"]["parallel_gain_P_over_S"], 3.0)
        self.assertAlmostEqual(res["speedup"]["skygen_arch_gain_F_over_P"], 4.0)
        self.assertAlmostEqual(res["speedup"]["total_gain_F_over_S"], 12.0)
        self.assertAlmostEqual(res["speedup"]["product_check"], 12.0)

        # If F loses a qualified episode on common seeds, quality_non_inferior is False and official gain is suppressed.
        f_degraded = ArmResult("F", wall_s=0.8, cold_boot_s=0.2, warm_s=0.6, attempted=6, qualified_ids=tuple(sp.episode_id for sp in specs[:5]), early_stopped=1, ticks_executed=40, ticks_saved=32, replay_drift_rejections=0, metadata={})
        bad = compare_spf(s, p, f_degraded, max_quality_drop=0.0)
        self.assertFalse(bad["quality"]["non_inferior"])
        self.assertEqual(bad["quality"]["lost_in_F"], ["s_5"])
        self.assertIsNone(bad["speedup"]["total_gain_F_over_S"])
        self.assertIsNone(bad["speedup"]["skygen_arch_gain_F_over_P"])

    def test_multiprocess_shared_actor_broker(self):
        specs = [EpisodeSpec(episode_id=f"mp_{i}", seed=i, max_steps=10) for i in range(8)]
        shared_actor = _MockActor(chunk_len=4, latency_s=0.004)
        with tempfile.TemporaryDirectory() as tmp:
            mp_sum = run_multiprocess_pool(
                specs,
                num_procs=2,
                actor=shared_actor,
                worker_fn=_mp_worker_entry,
                worker_kwargs=dict(store_root=tmp),
                broker_max_batch=16,
                broker_coalesce_s=0.003,
            )
            self.assertEqual(mp_sum.num_procs, 2)
            self.assertEqual(mp_sum.episodes_attempted, 8)
            self.assertEqual(mp_sum.episodes_qualified, 8)
            self.assertGreater(shared_actor.calls, 0)
            self.assertGreater(mp_sum.broker_stats["requests_dispatched"], 0)

    def test_batch_coupled_forbids_partial_refill_and_keeps_cohort_locked(self):
        step_sizes = []

        class _CoupledSim(_MockSimBackend):
            def __init__(self):
                super().__init__(max_slots=3, supports_partial_reset=True, target_by_seed={0: 2, 1: 6, 2: 4})
                self._caps = Capabilities(
                    max_slots=3,
                    supports_partial_reset=True,
                    supports_no_cam=True,
                    deterministic_replay=True,
                    batch_coupled=True,
                    camera_names=("cam_a",),
                )

            def reset_slots(self, specs_by_slot, *, render=True):
                raise AssertionError("batch_coupled backend must never receive reset_slots")

            def step(self, actions_by_slot, *, render_mask=None):
                step_sizes.append(len(actions_by_slot))
                return super().step(actions_by_slot, render_mask=render_mask)

        sim = _CoupledSim()
        specs = [EpisodeSpec(episode_id=f"c_{i}", seed=i, max_steps=10) for i in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            pool = ResidentSlotPool(
                sim,
                _MockActor(chunk_len=4),
                _ReachTargetJudge(),
                AtomicJsonEpisodeStore(tmp),
                guard=_NegativeXGuard(),
            )
            try:
                summary = pool.run(specs, render_mode="online")
            finally:
                pool.close()
            self.assertFalse(summary.used_partial_reset)
            self.assertEqual(summary.episodes_qualified, 3)
            # Every step kept the full 3-slot cohort intact (never shrank to 2 or 1).
            self.assertTrue(all(n == 3 for n in step_sizes), step_sizes)

    def test_contact_commit_guard_and_smooth_hotswap_default_off_and_opt_in(self):
        spec = EpisodeSpec(episode_id="g0", seed=0, max_steps=10)
        obs = StepObs(episode_id="g0", slot=0, tick=1, sim_time=0.05, state=(-2.0, 0.0), info={"in_contact": True})

        # Default OFF: forwards inner guard verbatim and OTG is bit-exact passthrough.
        g_off = ContactCommitGuard(inner=_NegativeXGuard())
        g_off.on_reset(0, spec, obs)
        self.assertFalse(g_off.enabled)
        self.assertEqual(g_off.check(0, spec, obs).action, "abort")

        otg_off = SmoothHotSwapOTG()
        self.assertFalse(otg_off.enabled)
        self.assertEqual(otg_off.filter(0, (1.0, -2.5)), (1.0, -2.5))

        # Opt-in ON: protects committed contact window and bounds jump on hotswap.
        g_on = ContactCommitGuard(inner=_NegativeXGuard(), config=ContactCommitConfig(enabled=True, min_commit_ticks=3))
        g_on.on_reset(0, spec, obs)
        dec = g_on.check(0, spec, obs)
        self.assertEqual(dec.action, "continue")
        self.assertEqual(dec.reason, "contact_commit_protected")

        otg_on = SmoothHotSwapOTG(SmoothHotSwapConfig(enabled=True, max_delta_per_step=0.1, max_accel_per_step=0.05, blend_steps=4))
        otg_on.reset_slot(0, (0.0, 0.0))
        otg_on.trigger_hotswap(0)
        first = otg_on.filter(0, (1.0, -1.0))
        self.assertLessEqual(abs(first[0]), 0.050001)
        self.assertLessEqual(abs(first[1]), 0.050001)

    def test_public_repo_hygiene_ci(self):
        import re

        root = Path(__file__).resolve().parents[1]
        bad = re.compile(r"BEGIN [A-Z ]*PRIVATE KEY|/home/[a-z0-9_-]+/|C:\\Users\\")
        hits = []
        for p in root.rglob("*.py"):
            if p.name == "test_engine.py":
                continue
            if bad.search(p.read_text(encoding="utf-8", errors="replace")):
                hits.append(str(p.relative_to(root)))
        self.assertEqual(hits, [], f"Local/private paths or keys found in public SkyGen: {hits}")


def _mp_worker_entry(worker_id, specs, actor_proxy, *, store_root):
    sim = _MockSimBackend(max_slots=2, supports_partial_reset=True, target_by_seed={s.seed: 4 for s in specs})
    store = AtomicJsonEpisodeStore(Path(store_root) / f"w{worker_id}")
    pool = ResidentSlotPool(sim, actor_proxy, _ReachTargetJudge(), store, guard=_NegativeXGuard())
    try:
        return pool.run(specs, render_mode="online")
    finally:
        pool.close()


if __name__ == "__main__":
    unittest.main()
