"""Unit tests for SkyGen v0.9 DynamicPolicyBatcher & MPPolicyClient."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import time
import unittest

import numpy as np

from skygen.policy_server import (
    BatcherConfig,
    DynamicPolicyBatcher,
    MPPolicyClient,
    run_mp_policy_server,
)


def _dummy_mp_infer():
    def _fn(payloads):
        # Simulate GPU sub-linear batch latency: fixed 10 ms + 0.2 ms/item
        time.sleep(0.010 + 0.0002 * len(payloads))
        return [np.asarray(p, dtype=np.float32) * 2.0 + 1.0 for p in payloads]
    return _fn


class PolicyServerTests(unittest.TestCase):
    def test_dynamic_batcher_coalesces_and_preserves_exact_outputs(self) -> None:
        def infer_batch(xs):
            time.sleep(0.008)
            return [float(x) * 3.0 + 1.0 for x in xs]

        # Serialized B=1 baseline
        b_serial = DynamicPolicyBatcher(infer_batch, BatcherConfig(enable_batching=False))
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as pool:
            out_s = list(pool.map(b_serial.submit, range(16)))
        t_serial = time.perf_counter() - t0
        m_serial = b_serial.close()

        # Coalesced dynamic batcher
        b_dyn = DynamicPolicyBatcher(infer_batch, BatcherConfig(max_batch_size=16, max_wait_ms=4.0))
        t1 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=16) as pool:
            out_d = list(pool.map(b_dyn.submit, range(16)))
        t_dyn = time.perf_counter() - t1
        m_dyn = b_dyn.close()

        self.assertEqual(out_s, out_d)
        self.assertEqual(m_serial.total_batches, 16)
        self.assertLess(m_dyn.total_batches, 8)
        self.assertGreater(m_dyn.mean_batch_size, 2.0)
        self.assertLess(t_dyn, t_serial * 0.6)

    def test_mp_policy_server_multiplexes_multiple_slots_exact(self) -> None:
        ctx = mp.get_context("spawn")
        req_q = ctx.Queue()
        reply_qs = [ctx.Queue(), ctx.Queue()]
        stats_q = ctx.Queue()
        cfg = BatcherConfig(max_batch_size=8, max_wait_ms=5.0, enable_batching=True)
        srv = ctx.Process(target=run_mp_policy_server, args=(req_q, reply_qs, _dummy_mp_infer, cfg, stats_q))
        srv.start()
        try:
            ready = stats_q.get(timeout=15.0)
            self.assertEqual(ready["status"], "ready")
            c0 = MPPolicyClient(0, req_q, reply_qs[0])
            c1 = MPPolicyClient(1, req_q, reply_qs[1])
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = []
                for i in range(8):
                    cli = c0 if i % 2 == 0 else c1
                    arr = np.full((4,), float(i), dtype=np.float32)
                    futs.append((i, pool.submit(cli.call, arr)))
                for i, fut in futs:
                    res = fut.result(timeout=10.0)
                    np.testing.assert_allclose(res, np.full((4,), float(i) * 2.0 + 1.0, dtype=np.float32))
            c0.close()
            c1.close()
            req_q.put(None)
            done = stats_q.get(timeout=15.0)
            self.assertEqual(done["status"], "done")
            self.assertEqual(done["metrics"]["total_requests"], 8)
            self.assertGreaterEqual(done["metrics"]["max_observed_batch"], 2)
        finally:
            srv.join(timeout=10.0)


if __name__ == "__main__":
    unittest.main()
