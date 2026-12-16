"""Integration and negative controls for the optional physical backend."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


@unittest.skipUnless(find_spec("mujoco") and find_spec("numpy"), "Install requirements-sim.txt")
class TestStack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import numpy as np
        from skygen import generate, stack
        cls.np, cls.stack, cls.gen = np, stack, generate
        cls.pool = stack.Pool(2)
        cls.skill = generate.read_skill(Path("examples/stack.json"))

    @classmethod
    def tearDownClass(cls):
        cls.pool.close()

    def test_actual_contact_and_release(self):
        for seed, verdict, row in self.pool.simulate([10001, 10002], self.skill["approach_mm"]):
            self.assertEqual(verdict, "ok")
            self.gen.verify(row, seed)
            lift = self.stack.ENDS["lift"]
            self.assertGreater(row["state"][lift, 7], .1)
            self.assertGreater(row["state"][lift, 3], row["command"][lift-1, 3])
            self.assertLess(abs(row["state"][-1, 7] - .075), .001)
            self.assertGreater(row["state"][-1, 3], .05)

    def test_missing_grip_aborts(self):
        with patch.object(self.stack, "CLOSED", self.stack.OPEN):
            _, failure, row = next(self.pool.simulate([69]))
        self.assertEqual(failure, "guard_lift")
        self.assertIsNone(row)

    def test_float32_readback_rejects_a_dropped_frame(self):
        seed, _, src = next(self.pool.simulate([81]))
        row = {k: (v if k == "seed" else v.astype("float32")) for k, v in src.items()}
        self.gen.verify(row, seed)
        row["t"][11] = row["t"][10]
        with self.assertRaises(ValueError):
            self.gen.verify(row, seed)

    def test_false_positive_and_alignment_controls(self):
        seed, _, source = next(self.pool.simulate([24]))
        for name, ix, value in [("action", (0, 2), .11), ("t", 1, 17),
                                ("state", (-1, 5), .3), ("velocity", (-2, 7), .1),
                                ("state", (15, 3), float("nan")), ("command", (1, 2), 1)]:
            row = {k: v.copy() for k, v in source.items()}
            row[name][ix] = value
            with self.subTest(field=name), self.assertRaises(ValueError):
                self.gen.verify(row, seed)

    def test_pair_with_partial_shard(self):
        with TemporaryDirectory() as tmp:
            a, b = [self.gen.run(Path(tmp)/str(n), n, 123, 7, 4, self.skill, False) for n in (1, 2)]
            self.assertEqual(a["sha256"], b["sha256"])
            self.assertEqual(a["accepted"], 7)
            self.assertEqual(a["events"][-1][1:], [7, 7])
            self.assertEqual(len(list((Path(tmp)/"2").glob("*.npz"))), 2)
            with self.assertRaises(FileExistsError):
                self.gen.run(Path(tmp)/"1", 1, 123, 7, 4, self.skill, False)

    def test_skill_boundary(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"plan.json"
            for change in [dict(arm="left"), dict(approach_mm=65), dict(steps=[])]:
                path.write_text(json.dumps(self.skill | change))
                with self.assertRaises(ValueError):
                    self.gen.read_skill(path)

    def test_only_failed_seeds_are_retried(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"recovered"
            result = self.gen.run(dest, 2, 10000, 3, 2, self.skill, False,
                                  seed_list=[10003, 10087, 10241])
            self.assertEqual(result["accepted"], 3)
            seeds = []
            for path in sorted(dest.glob("*.npz")):
                with self.np.load(path) as data:
                    seeds.extend(data["seed"].tolist())
            self.assertEqual(seeds, [10003, 10087, 10241])
            with self.assertRaises(ValueError):
                self.gen.run(dest, 2, 1, 2, 4, self.skill, False, seed_list=[1, 1])
