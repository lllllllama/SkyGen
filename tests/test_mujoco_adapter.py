"""Real-physics contract and S/P/F benchmark tests for the thin MuJoCo adapter."""
import tempfile
import time
import unittest

try:
    import mujoco as _mj  # noqa: F401
    _HAS_MUJOCO = True
except ImportError:
    _HAS_MUJOCO = False

from skygen.backend import EpisodeSpec
from skygen.media_pipeline import AtomicJsonEpisodeStore, BoundedMediaPipeline
from skygen.pool import ResidentSlotPool
from skygen.spf_bench import arm_from_summary, run_spf_benchmark


@unittest.skipUnless(_HAS_MUJOCO, "Install requirements-sim.txt (mujoco)")
class MuJoCoAdapterTests(unittest.TestCase):
    def test_mujoco_adapter_runs_online_and_verified_replay(self):
        from skygen.adapters.mujoco_stack import (
            MuJoCoStackBackend,
            StackSkillActor,
            StackSlipGuard,
            StackTaskJudge,
        )
        from skygen.stack import STEPS

        specs = [EpisodeSpec(episode_id=f"mj_{s}", seed=s, max_steps=STEPS) for s in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            sim = MuJoCoStackBackend(max_slots=4, with_camera=False)
            pool = ResidentSlotPool(
                sim,
                StackSkillActor(chunk_len=16),
                StackTaskJudge(),
                AtomicJsonEpisodeStore(tmp),
                guard=StackSlipGuard(),
                max_replay_drift=1e-6,
            )
            try:
                summary = pool.run(specs, render_mode="verified_replay")
            finally:
                pool.close()
            self.assertTrue(summary.used_partial_reset)
            self.assertEqual(summary.effective_render_mode, "verified_replay")
            self.assertEqual(summary.episodes_attempted, 4)
            self.assertEqual(summary.episodes_qualified, 4)
            self.assertEqual(summary.replay_drift_rejections, 0)

    def test_mujoco_spf_benchmark_parity(self):
        from skygen.adapters.mujoco_stack import (
            MuJoCoStackBackend,
            StackSkillActor,
            StackSlipGuard,
            StackTaskJudge,
        )
        from skygen.stack import STEPS

        specs = [EpisodeSpec(episode_id=f"spf_{s}", seed=s, max_steps=STEPS) for s in range(4)]

        def run_arm(arm_name, max_slots, partial, use_guard, mode):
            with tempfile.TemporaryDirectory() as tmp:
                t0 = time.monotonic()
                sim = MuJoCoStackBackend(max_slots=max_slots, with_camera=False)
                if not partial:
                    # Override capability flag to measure non-refill barrier arm P.
                    from dataclasses import replace
                    sim._caps = replace(sim._caps, supports_partial_reset=False)
                boot_s = time.monotonic() - t0
                pool = ResidentSlotPool(
                    sim,
                    StackSkillActor(chunk_len=16),
                    StackTaskJudge(),
                    AtomicJsonEpisodeStore(tmp),
                    guard=StackSlipGuard() if use_guard else None,
                    media=BoundedMediaPipeline(workers=2, max_queue=16),
                    max_replay_drift=1e-6,
                )
                try:
                    summary = pool.run(specs, render_mode=mode)
                finally:
                    pool.close()
                return arm_from_summary(arm_name, summary, cold_boot_s=boot_s)

        res = run_spf_benchmark(
            specs,
            run_serial=lambda _: run_arm("S", 1, False, False, "none"),
            run_parallel=lambda _: run_arm("P", 4, False, False, "none"),
            run_full=lambda _: run_arm("F", 4, True, True, "verified_replay"),
        )
        self.assertTrue(res["quality"]["non_inferior"])
        self.assertEqual(res["quality"]["lost_in_F"], [])
        self.assertEqual(res["arms"]["F"]["qualified"], 4)


if __name__ == "__main__":
    unittest.main()
