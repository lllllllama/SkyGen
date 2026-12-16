import threading
import unittest
from io import BytesIO

import numpy as np
from PIL import Image

from skygen.batched import rollout
from skygen.reuse import HoldCache
from skygen.triview import ThreeView, VIEWS, tune


def views():
    return {name: dict(color=np.full((8, 10, 4), i, dtype=np.uint8),
                       intrinsic_matrix=np.eye(3), extrinsic_matrix=np.eye(4))
            for i, name in enumerate(VIEWS)}


class CaptureTest(unittest.TestCase):
    def test_order_ownership_and_partial_batch(self):
        frame = views()
        rows = []
        with ThreeView(rows.append, workers=2, batch=3, depth=1) as pipe:
            for i in range(8):
                for v in frame.values():
                    v["color"].fill(20*i)
                    v["extrinsic_matrix"][0, 3] = i
                pipe.submit(i, frame)
        self.assertEqual(pipe.committed, 8)
        for i, row in enumerate(rows):
            self.assertEqual(set(row), set(VIEWS))
            for view in row.values():
                self.assertEqual(view["extrinsic_matrix"][0, 3], i)
                with Image.open(BytesIO(view["colors"])) as im:
                    self.assertEqual(im.getpixel((0, 0)), (i*20,)*3)

    def test_gap_or_invalid_frame(self):
        with ThreeView(lambda x: None) as pipe:
            pipe.submit(3, views())
            with self.assertRaises(ValueError):
                pipe.submit(5, views())
            for key in VIEWS:
                frame = views()
                del frame[key]
                with self.assertRaises(ValueError):
                    pipe.submit(4, frame)
            frame = views()
            frame[VIEWS[0]]["intrinsic_matrix"][0, 0] = np.nan
            with self.assertRaises(ValueError):
                pipe.submit(4, frame)
        with self.assertRaises(ValueError):
            pipe.submit(4, views())

    def test_codec_failure_cannot_commit(self):
        def fail(*args):
            raise IOError("codec failed")

        rows = []
        with self.assertRaises(IOError):
            with ThreeView(rows.append, encode=fail) as pipe:
                pipe.submit(0, views())
        self.assertEqual(rows, [])

    def test_calibrate(self):
        w,b,evidence = tune([views(), views()], repeats=1)
        self.assertEqual(evidence["selected"], dict(workers=w, batch=b))
        self.assertEqual(evidence["rejected"], [])

    def test_abort_discards_uncommitted_buffers(self):
        rows = []
        with self.assertRaises(KeyError):
            with ThreeView(rows.append, batch=1) as pipe:
                pipe.submit(0, views())
                raise KeyError("failed simulation")
        self.assertEqual(rows, [])


class HoldTest(unittest.TestCase):
    def test_reset_drift_expiration_slots_and_failed_solve(self):
        cache = HoldCache(horizon=1)
        target = np.arange(7.)
        solves = []

        def solve():
            solves.append(1)
            return {"status": "Success", "joint_value": np.zeros(6)}

        def step(index, drift=0.):
            return cache.resolve(index, target, lambda: np.zeros(6)+drift, solve)

        step(0)["joint_value"][0] = 10.
        self.assertEqual(step(0)["joint_value"][0], 0.)
        step(0)
        step(1)
        step(1, .003)
        target[0] += .00001
        step(0)
        self.assertEqual((cache.hits,len(solves)), (1,5))
        cache.reset()
        self.assertIsNone(cache.resolve(0,target,None,lambda: None))
        step(0)
        self.assertEqual(cache.hits,0)


class BatchTest(unittest.TestCase):
    def test_finished_slots_and_state_queries(self):
        owner = threading.get_ident()
        active = []

        def read(i, label):
            self.assertEqual(threading.get_ident(), owner)
            return i + label

        def policy(i, chan):
            for tick in range(i+1):
                self.assertEqual(chan.read(tick),i+tick)
                chan.step(chan.observation + 1)
            return chan.observation

        def advance(actions):
            self.assertEqual(threading.get_ident(), owner)
            active.append(list(actions))
            return actions

        result = rollout({0: 1, 1: 8}, policy, advance, read)
        self.assertEqual(result, {0: 2, 1: 10})
        self.assertEqual(active, [[0,1],[1]])

    def test_bad_batch_and_expert_failure(self):
        with self.assertRaises(ValueError):
            rollout({0: 0}, lambda i,c:c.step(1), lambda a:{1:0}, None)

        def fail(i, chan):
            if i == 1:
                raise ArithmeticError("failed")
            chan.step(0)

        with self.assertRaises(ArithmeticError):
            rollout({0: 0,1: 1}, fail, None, None)


if __name__ == "__main__":
    unittest.main()
