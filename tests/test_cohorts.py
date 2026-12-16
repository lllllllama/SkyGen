import unittest

from skygen.cohorts import (
    compose_slot_assignment,
    pinned_batches,
    summarize_paired_ab,
    verify_slot_order,
)


class PinnedBatchTests(unittest.TestCase):
    def test_same_requests_at_different_widths(self):
        requests = [("a", 7), ("b", 1), ("c", 3), ("d", 4)]
        single = pinned_batches(requests, slots=8, max_targets=1)
        parallel = pinned_batches(requests, slots=8, max_targets=4)
        self.assertEqual(parallel, [{1: "b", 3: "c", 4: "d", 7: "a"}])
        self.assertEqual([len(b) for b in single], [1] * 4)
        self.assertEqual({s: k for b in single for s, k in b.items()}, parallel[0])

    def test_repeated_slot_stays_in_order(self):
        requests = [("x", 0), ("y", 2), ("a", 3), ("b", 3), ("c", 3)]
        batches = pinned_batches(requests, slots=4, max_targets=2)
        self.assertEqual(batches, [{0: "x", 3: "a"}, {2: "y", 3: "b"}, {3: "c"}])
        self.assertEqual(pinned_batches([], slots=4, max_targets=2), [])

    def test_invalid_requests(self):
        for rows in [[("x", 0), ("x", 1)], [("x", -1)], [("x", 2)], [("x", False)]]:
            with self.assertRaises(ValueError):
                pinned_batches(rows, slots=2, max_targets=2)
        for width in (0, 3, True, 1.5):
            with self.assertRaises(ValueError):
                pinned_batches([], slots=2, max_targets=width)

    def test_compose_and_verify_slot_order(self):
        fillers = [100, 101, 102, 103, 104, 105]
        targets = {1: 201, 3: 103, 4: 304}
        order = compose_slot_assignment(targets, fillers, slots=6)
        self.assertEqual(order, [100, 201, 102, 103, 304, 105])
        verify_slot_order(order, [100, 201, 102, 103, 304, 105])
        # Reject silently sorted order that breaks pinned slots.
        with self.assertRaises(ValueError):
            verify_slot_order(sorted(order), order)
        # Reject duplicate trial ID colliding with an unassigned filler slot.
        with self.assertRaises(ValueError):
            compose_slot_assignment({1: 100}, fillers, slots=6)
        # Reject wrong filler count or invalid slot.
        with self.assertRaises(ValueError):
            compose_slot_assignment({0: 999}, fillers[:5], slots=6)
        with self.assertRaises(ValueError):
            compose_slot_assignment({6: 999}, fillers, slots=6)

    def test_summarize_paired_ab_ratios_and_guards(self):
        pairs = [
            dict(
                order="AB",
                a=dict(gpu_uuid="GPU-1", seconds=400.0, warm_seconds=300.0, queue_seconds=5.0,
                       qualified=["t1", "t2"], official_qualified=[]),
                b=dict(gpu_uuid="GPU-1", seconds=100.0, warm_seconds=75.0, queue_seconds=0.0,
                       qualified=["t2", "t1"], official_qualified=[]),
            ),
            dict(
                order="BA",
                a=dict(gpu_uuid="GPU-2", seconds=440.0, warm_seconds=340.0, queue_seconds=2.0,
                       qualified=["t1", "t2"], official_qualified=[]),
                b=dict(gpu_uuid="GPU-2", seconds=110.0, warm_seconds=85.0, queue_seconds=1.0,
                       qualified=["t1", "t2"], official_qualified=[]),
            ),
        ]
        summary = summarize_paired_ab(pairs, expected_targets=["t1", "t2"])
        self.assertAlmostEqual(summary["speedup_ratio"], 4.0)
        self.assertAlmostEqual(summary["warm_speedup_ratio"], 4.0)
        # Zero official passes -> no official speedup ratio.
        self.assertIsNone(summary["official_speedup_ratio"])
        self.assertEqual(summary["a_queue_seconds"], 7.0)
        self.assertEqual(summary["b_queue_seconds"], 1.0)

        # Missing target in B removes speedup ratio.
        degraded = [dict(
            order="AB",
            a=dict(gpu_uuid="GPU-1", seconds=400.0, qualified=["t1", "t2"]),
            b=dict(gpu_uuid="GPU-1", seconds=100.0, qualified=["t1"]),
        )]
        self.assertIsNone(summarize_paired_ab(degraded, expected_targets=["t1", "t2"])["speedup_ratio"])

        # Mismatched GPU UUID is rejected.
        with self.assertRaises(ValueError):
            summarize_paired_ab([dict(
                order="AB",
                a=dict(gpu_uuid="GPU-1", seconds=10.0, qualified=["t1"]),
                b=dict(gpu_uuid="GPU-2", seconds=5.0, qualified=["t1"]),
            )], expected_targets=["t1"])
