"""State, backpressure, cluster partition and RGB readback regressions."""
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("numpy") and find_spec("mujoco"), "Install requirements-sim.txt")
class StreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from skygen import frames, stack, stream, merge
        cls.np, cls.frames, cls.stack, cls.s, cls.merge = np, frames, stack, stream, merge
        cls.skill = stream.read_skill(Path("examples/stack.json"))

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def launch(self, name, **kw):
        return self.s.produce(self.root/name, "cpu", 2, 991, 3, 2, self.skill,
                              progress=False, **kw)

    def test_overlap_has_identical_output(self):
        a, b = self.launch("a"), self.launch("b", overlap=False)
        self.assertEqual(a["accepted"], 6)
        self.assertEqual(a["layout_digest"], b["layout_digest"])
        for file in (self.root/"a").glob("*.npz"):
            with self.np.load(file) as left, self.np.load(self.root/"b"/file.name) as right:
                for key in left:
                    self.np.testing.assert_array_equal(left[key], right[key])
        self.assertEqual(len(list(self.frames.episodes(self.root/"a", 0))), 6)

    def test_vectorized_judge_matches_single(self):
        np = self.np
        pool = self.s.CPU(1)
        self.addCleanup(pool.close)
        row, _ = pool.simulate(range(12), 100)
        for dtype in (np.float32, np.float64):
            q = row["state"].astype(dtype)
            v = row["velocity"].astype(dtype)
            q[1, self.stack.ENDS["lift"], 7] = .05
            q[2, -1, 5] += .01
            q[3, -2, 7] += .003
            q[4, -4:, [5, 12]] += .01
            q[5, -1, 8] = .5
            q[6, -1, 2] = .12
            v[7, -2, 7] = .1
            v[8, -1, 6] = .01
            q[9, -1, 3] = .035
            single = [self.stack.judge(s, vel) for s, vel in zip(q, v)]
            self.assertEqual(len(set(single)), 8)
            self.assertEqual(self.s.judge_batch(q, v).tolist(), single)

    def test_cpu_recovers_only_bad_slot(self):
        cpu = self.s.CPU(2)
        self.addCleanup(cpu.close)
        data, _ = cpu.simulate(range(3), 100)
        data["velocity"][1, -1, 7] = .1
        result = self.s.finish_batch(self.root, 0, (data, {}), range(3), set(), cpu, 100)
        self.assertEqual((result["primary"], result["recovered"]), (2, 1))
        with self.np.load(self.root/"recovery-00000.npz") as f:
            self.assertEqual(f["seed"].tolist(), [1])

    def test_transient_slip_cannot_pass_on_good_final_state(self):
        cpu = self.s.CPU(1)
        self.addCleanup(cpu.close)
        data, _ = cpu.simulate(range(1), 100)
        data["state"][0, 66, 5] += .007
        self.assertEqual(self.stack.judge(data["state"][0], data["velocity"][0]), "ok")
        self.assertEqual(self.s.validate(data).tolist(), ["guard_slip"])

    def test_writer_failure_prevents_completion(self):
        with patch.object(self.s, "checked_write", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.launch("fail")
        self.assertFalse((self.root/"fail/report.json").exists())

    def test_replay_commands_and_detect_corruption(self):
        from skygen.replay import sample
        self.launch("source")
        root = self.root/"source"
        self.assertEqual(sample([root], workers=1)["within"], 6)
        path = root/"primary-00000.npz"
        with self.np.load(path, allow_pickle=False) as file:
            data = dict(file)
        data["command"][0, :, 3:] = .052
        self.np.savez(path, **data)
        self.assertLess(sample([root], workers=1)["replay_ok"], 6)
        data["action"][0, 1, 2] += .05
        self.np.savez(path, **data)
        with self.assertRaises(ValueError):
            sample([root], workers=1)

    def test_duplicate_missing_or_unmatched_farm(self):
        a, b = [self.launch(str(i), rank=i, shards=2) for i in range(2)]
        merged = self.merge.summarize([b, a])
        self.assertEqual(merged["accepted"], 12)
        self.assertAlmostEqual(merged["seconds"], (b["ended_ns"]-a["started_ns"])/1e9)
        for bad in ([a, a], [b], [a, dict(b, first=991)], [a, dict(b, layout_digest="")],
                    [a, dict(b, accepted=5)], [a, dict(b, backend="warp")]):
            with self.assertRaises(ValueError):
                self.merge.summarize(bad)

    def test_lossless_zip(self):
        np = self.np
        data = dict(seed=np.array(3), rgb=np.arange(240, dtype="uint8").reshape(2, 4, 10, 3),
                    instruction="Stack the blocks.")
        for level in (0, 1, 6):
            path = self.root/f"{level}.npz"
            self.frames.write_episode(path, data, level)
            with np.load(path, allow_pickle=False) as file:
                for k in data:
                    np.testing.assert_array_equal(file[k], data[k])
            with self.assertRaises(FileExistsError):
                self.frames.write_episode(path, data, level)
