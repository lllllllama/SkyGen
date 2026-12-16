"""Unit tests for skygen.tuning auto-selection and bounded backoff controller."""
import ast
import json
from pathlib import Path
import sys
import unittest

from skygen.tuning import BackoffController, TuningError, choose


def _assert_strict_json(testcase, payload):
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    testcase.assertIsInstance(decoded, dict)
    return decoded


class ChooseTests(unittest.TestCase):
    def test_fair_rotating_order_and_json_evidence(self):
        calls = []
        # 645 frames = 3 views * 215 steps
        latencies = {(1, 1): 1.20, (2, 2): 0.72, (3, 2): 0.50, (4, 4): 0.49}

        def measure(w, b):
            calls.append((w, b))
            return (latencies[(w, b)], 645, True)

        workers, batch, evidence = choose(measure)
        self.assertEqual((workers, batch), (3, 2))
        self.assertEqual(
            calls,
            [
                (1, 1), (2, 2), (3, 2), (4, 4),
                (2, 2), (3, 2), (4, 4), (1, 1),
                (3, 2), (4, 4), (1, 1), (2, 2),
            ],
        )
        decoded = _assert_strict_json(self, evidence)
        self.assertEqual(decoded["selected"], {"workers": 3, "batch": 2})
        self.assertEqual(decoded["reason"], "kept_smaller_within_margin")
        self.assertEqual(decoded["target_frames"], 645)
        self.assertEqual(decoded["rejected"], [])
        self.assertEqual(decoded["valid_seconds"]["3x2"], [0.50, 0.50, 0.50])
        self.assertEqual(len(decoded["order"]), 3)

    def test_insignificant_speedup_prefers_smaller_config(self):
        # Within 5% of best -> pick smallest (1, 1), regardless of candidate input order.
        latencies = {(1, 1): 1.00, (2, 2): 0.98, (3, 2): 0.97, (4, 4): 0.96}
        workers, batch, evidence = choose(
            lambda w, b: (latencies[(w, b)], 600, True),
            candidates=((4, 4), (3, 2), (2, 2), (1, 1)),
            repeats=3,
        )
        self.assertEqual((workers, batch), (1, 1))
        self.assertEqual(evidence["reason"], "kept_smaller_within_margin")
        _assert_strict_json(self, evidence)

        # Exact tie also keeps smallest config.
        w2, b2, ev2 = choose(lambda w, b: (0.8, 600, True))
        self.assertEqual((w2, b2), (1, 1))
        self.assertEqual(ev2["reason"], "kept_smaller_within_margin")

    def test_noise_outlier_and_high_jitter(self):
        # 1) Single huge outlier spike on genuinely faster (2, 2) must not fool median.
        samples = {
            (1, 1): [1.00, 1.01, 0.99],
            (2, 2): [0.50, 2.80, 0.51],
            (3, 2): [0.50, 0.50, 0.50],
            (4, 4): [0.49, 0.51, 0.50],
        }
        idx = {k: 0 for k in samples}

        def measure_outlier(w, b):
            i = idx[(w, b)]
            idx[(w, b)] += 1
            return (samples[(w, b)][i], 645, True)

        workers, batch, evidence = choose(measure_outlier)
        self.assertEqual((workers, batch), (2, 2))
        self.assertEqual(evidence["valid_seconds"]["2x2"], [0.50, 2.80, 0.51])
        _assert_strict_json(self, evidence)

        # 2) High symmetric jitter around same true speed: +6% median gain inside MAD noise -> pick smaller.
        noisy = {
            (1, 1): [100 / 92.0, 100 / 100.0, 100 / 108.0],  # fps: 92, 100, 108 (MAD=8)
            (2, 2): [100 / 98.0, 100 / 106.0, 100 / 114.0],  # fps: 98, 106, 114 (MAD=8)
        }
        n_idx = {k: 0 for k in noisy}

        def measure_noisy(w, b):
            i = n_idx[(w, b)]
            n_idx[(w, b)] += 1
            return (noisy[(w, b)][i], 100, True)

        w2, b2, ev2 = choose(measure_noisy, candidates=((1, 1), (2, 2)), repeats=3)
        self.assertEqual((w2, b2), (1, 1))
        self.assertEqual(ev2["reason"], "kept_smaller_within_margin")
        _assert_strict_json(self, ev2)

        # 3) Linear call-index drift across equal-speed configs is damped by fair rotation.
        step = 0

        def measure_drift(w, b):
            nonlocal step
            sec = 1.0 + 0.01 * step
            step += 1
            return (sec, 645, True)

        w3, b3, ev3 = choose(measure_drift)
        self.assertEqual((w3, b3), (1, 1))
        self.assertEqual(ev3["reason"], "kept_smaller_within_margin")
        _assert_strict_json(self, ev3)

        # 4) repeats=1 works cleanly without MAD distortion.
        w4, b4, ev4 = choose(
            lambda w, b: (0.5 if w == 2 else 1.0, 645, True),
            candidates=((1, 1), (2, 2)),
            repeats=1,
        )
        self.assertEqual((w4, b4), (2, 2))
        self.assertEqual(ev4["reason"], "fastest_significant")

    def test_failure_injection_rejects_bad_candidates(self):
        # (4, 4) is fastest on 2 rounds but raises on round 1 -> must be rejected.
        # (3, 2) returns correct=False once -> must be rejected.
        # (1, 1) returns invalid NaN/non-bool/overflow -> must be rejected.
        # Only (2, 2) is clean on all 3 repeats.
        seen = {}

        def measure(w, b):
            n = seen.get((w, b), 0)
            seen[(w, b)] = n + 1
            if (w, b) == (4, 4):
                if n == 1:
                    raise RuntimeError("encoder pipe broken")
                return (0.20, 645, True)
            if (w, b) == (3, 2):
                return (0.30, 645, n != 2)
            if (w, b) == (1, 1):
                bad = [
                    (float("nan"), 645, True),
                    (1e-320, 645, True),
                    (1.0, 645, 1),
                ]
                return bad[n]
            return (0.60, 645, True)

        workers, batch, evidence = choose(measure)
        self.assertEqual((workers, batch), (2, 2))
        decoded = _assert_strict_json(self, evidence)
        self.assertEqual(decoded["reason"], "only_valid_candidate")
        self.assertEqual(decoded["valid_seconds"]["4x4"], [0.20, 0.20])
        self.assertFalse(decoded["candidates"]["4x4"]["accepted"])
        self.assertIsNone(decoded["candidates"]["4x4"]["median_fps"])
        reasons = {entry["reason"] for entry in decoded["rejected"]}
        self.assertEqual(
            reasons, {"exception", "incorrect", "invalid_seconds", "invalid_correct"}
        )

    def test_invalid_return_shapes_and_types_rejected(self):
        bad_returns = [
            None,
            "123",
            (1.0, 645),
            (True, 645, True),
            (0.0, 645, True),
            (-0.5, 645, True),
            (float("inf"), 645, True),
            (1.0, 645.0, True),
            (1.0, True, True),
            (1.0, 0, True),
        ]
        pos = 0

        def measure(w, b):
            nonlocal pos
            if (w, b) == (2, 2):
                item = bad_returns[pos]
                pos += 1
                return item
            return (0.5, 645, True)

        workers, batch, evidence = choose(
            measure, candidates=((1, 1), (2, 2)), repeats=len(bad_returns)
        )
        self.assertEqual((workers, batch), (1, 1))
        decoded = _assert_strict_json(self, evidence)
        self.assertEqual(len(decoded["rejected"]), len(bad_returns))
        self.assertFalse(decoded["candidates"]["2x2"]["accepted"])

    def test_dropped_frames_and_frame_mismatch(self):
        # 1) High concurrency (4, 4) drops frames consistently; (3, 2) drops once;
        #    slow (1, 1) drops frames from camera ring buffer; only (2, 2) gets all 645.
        counts = {}

        def measure(w, b):
            n = counts.get((w, b), 0)
            counts[(w, b)] = n + 1
            if (w, b) == (1, 1):
                return (1.0, 600, True)
            if (w, b) == (2, 2):
                return (0.6, 645, True)
            if (w, b) == (3, 2):
                return (0.4, 640 if n == 1 else 645, True)
            return (0.2, 500, True)

        workers, batch, evidence = choose(measure)
        self.assertEqual((workers, batch), (2, 2))
        decoded = _assert_strict_json(self, evidence)
        self.assertEqual(decoded["target_frames"], 645)
        self.assertEqual(len(decoded["valid_seconds"]["3x2"]), 2)
        self.assertTrue(
            all(e["reason"] == "dropped_frames" for e in decoded["rejected"])
        )

        # 2) Single bogus extra-frame spike on (2, 2) must not poison consistent (1, 1).
        c2 = {}

        def measure_overcount(w, b):
            n = c2.get((w, b), 0)
            c2[(w, b)] = n + 1
            if (w, b) == (2, 2):
                return (0.3, 650 if n == 0 else 645, True)
            return (0.8, 645, True)

        w2, b2, ev2 = choose(measure_overcount, candidates=((1, 1), (2, 2)), repeats=3)
        self.assertEqual((w2, b2), (1, 1))
        self.assertEqual(ev2["target_frames"], 645)
        self.assertEqual([e["reason"] for e in ev2["rejected"]], ["frame_mismatch"])

    def test_all_candidates_rejected_raises_with_json_evidence(self):
        # 1) All wrong (correct_bool=False)
        with self.assertRaises(TuningError) as ctx:
            choose(lambda w, b: (0.5, 645, False))
        decoded = _assert_strict_json(self, ctx.exception.evidence)
        self.assertIsNone(decoded["selected"])
        self.assertEqual(decoded["reason"], "no_valid_candidate")
        self.assertEqual(len(decoded["rejected"]), 12)

        # 2) Mixed failures across all 4 candidates (exception, NaN, False, inconsistent drop)
        calls = {}

        def all_bad(w, b):
            n = calls.get((w, b), 0)
            calls[(w, b)] = n + 1
            if (w, b) == (1, 1):
                raise OSError("disk full")
            if (w, b) == (2, 2):
                return (float("nan"), 645, True)
            if (w, b) == (3, 2):
                return (0.5, 645, False)
            return (0.4, 645 if n == 0 else 600, True)

        with self.assertRaises(TuningError) as ctx2:
            choose(all_bad)
        decoded2 = _assert_strict_json(self, ctx2.exception.evidence)
        self.assertIsNone(decoded2["selected"])
        self.assertEqual(decoded2["target_frames"], 645)
        self.assertEqual(decoded2["valid_seconds"]["4x4"], [0.4])

        # 3) Uniform drop caught when expected_frames is specified
        with self.assertRaises(TuningError) as ctx3:
            choose(lambda w, b: (0.5, 600, True), expected_frames=645)
        decoded3 = _assert_strict_json(self, ctx3.exception.evidence)
        self.assertTrue(
            all(e["reason"] == "dropped_frames" for e in decoded3["rejected"])
        )

    def test_choose_argument_validation_and_dedup(self):
        with self.assertRaises(TypeError):
            choose("not-callable")
        for kw in [
            dict(candidates=()),
            dict(candidates=((0, 1),)),
            dict(candidates=((1, 0),)),
            dict(candidates=((True, 1),)),
            dict(candidates=((65, 1),)),
            dict(candidates=((1, 65),)),
            dict(candidates=((1, 2, 3),)),
            dict(repeats=0),
            dict(repeats=True),
            dict(min_gain=-0.1),
            dict(min_gain=float("nan")),
            dict(expected_frames=0),
            dict(expected_frames=True),
        ]:
            with self.assertRaises(ValueError):
                choose(lambda w, b: (1.0, 100, True), **kw)

        seen = []
        w, b, ev = choose(
            lambda w, b: (seen.append((w, b)) or (1.0 / w, 100, True)),
            candidates=((1, 1), (2, 2), (1, 1)),
            repeats=2,
        )
        self.assertEqual((w, b), (2, 2))
        self.assertEqual(len(seen), 4)
        self.assertEqual(ev["reason"], "fastest_significant")


class BackoffControllerTests(unittest.TestCase):
    def test_slow_degradation_steps_down_and_stays_bounded(self):
        ctrl = BackoffController(
            4, 4, baseline_fps=100.0, min_workers=1, max_workers=4,
            min_batch=1, max_batch=4, min_ratio=0.8, patience=2,
        )
        # Gradual slowdown from 100 fps down to 20 fps in steps of 5 fps
        fps_series = list(range(100, 15, -5))
        trajectory = [ctrl.observe(100.0 / fps, 100, True) for fps in fps_series]

        # 100, 95, 90, 85, 80 -> all >= 80, remain (4, 4)
        self.assertEqual(trajectory[:5], [(4, 4)] * 5)
        # 75 (strike 1 -> still 4,4), 70 (strike 2 -> step down 3,3)
        self.assertEqual(trajectory[5], (4, 4))
        self.assertEqual(trajectory[6], (3, 3))
        # 65 (strike 1), 60 (strike 2 -> 2,2)
        self.assertEqual(trajectory[7], (3, 3))
        self.assertEqual(trajectory[8], (2, 2))
        # 55 (strike 1), 50 (strike 2 -> 1,1)
        self.assertEqual(trajectory[9], (2, 2))
        self.assertEqual(trajectory[10], (1, 1))
        # All subsequent degraded observations stay strictly bounded at (1, 1)
        self.assertTrue(all(pair == (1, 1) for pair in trajectory[10:]))
        snap = _assert_strict_json(self, ctrl.snapshot())
        self.assertEqual(snap["step_downs"], 3)
        self.assertEqual((snap["workers"], snap["batch"]), (1, 1))
        self.assertLess(snap["degraded_streak"], ctrl.patience)

    def test_noise_resets_streak_and_contention_relief_stabilizes(self):
        ctrl = BackoffController(4, 4, baseline_fps=100.0, min_ratio=0.8, patience=2)
        # Isolated noisy dips never step down
        for fps in (100, 50, 98, 45, 102, 60, 99):
            self.assertEqual(ctrl.observe(100.0 / fps, 100, True), (4, 4))
        self.assertEqual(ctrl.step_downs, 0)

        # Two consecutive degraded windows drop to (3, 3); then throughput recovers -> stays (3, 3)
        self.assertEqual(ctrl.observe(100.0 / 60, 100, True), (4, 4))
        self.assertEqual(ctrl.observe(100.0 / 58, 100, True), (3, 3))
        for fps in (95, 97, 99, 100, 102):
            self.assertEqual(ctrl.observe(100.0 / fps, 100, True), (3, 3))
        self.assertEqual(ctrl.step_downs, 1)

    def test_failure_injection_and_asymmetric_bounds(self):
        ctrl = BackoffController(
            3, 2, baseline_fps=100.0, min_workers=1, max_workers=3,
            min_batch=1, max_batch=2, expected_frames=645, patience=2,
        )
        # Dropped frame + incorrect -> step down (3, 2) -> (2, 2)
        self.assertEqual(ctrl.observe(5.0, 600, True), (3, 2))
        self.assertEqual(ctrl.observe(5.0, 645, False), (2, 2))
        # NaN + exception -> step down (2, 2) -> (1, 1)
        self.assertEqual(ctrl.observe(float("nan"), 645, True), (2, 2))
        self.assertEqual(ctrl.record_failure("OSError"), (1, 1))
        # Further failures stay clamped at (1, 1)
        for _ in range(10):
            self.assertEqual(ctrl.record_failure("timeout"), (1, 1))
        snap = _assert_strict_json(self, ctrl.snapshot())
        self.assertEqual(snap["step_downs"], 2)
        self.assertIsNone(snap["last_fps"])

        # Batch-only backoff when already at min_workers=1, bounded by min_batch=2
        b_ctrl = BackoffController(1, 4, baseline_fps=100.0, min_batch=2, patience=1)
        self.assertEqual(b_ctrl.observe(2.0, 100, True), (1, 3))
        self.assertEqual(b_ctrl.observe(2.0, 100, True), (1, 2))
        self.assertEqual(b_ctrl.observe(2.0, 100, True), (1, 2))

    def test_from_evidence_and_bounded_event_buffer(self):
        latencies = {(1, 1): 1.0, (2, 2): 0.6, (3, 2): 0.45, (4, 4): 0.30}
        w, b, ev = choose(lambda w, b: (latencies[(w, b)], 645, True))
        self.assertEqual((w, b), (4, 4))
        ctrl = BackoffController.from_evidence(ev, patience=1, max_events=2)
        self.assertEqual((ctrl.workers, ctrl.batch), (4, 4))
        self.assertIsNone(ctrl.expected_frames)
        self.assertAlmostEqual(ctrl.baseline_fps, 645 / 0.30)

        # Step down once on slow batch, then observe healthy smaller batch (3 * 645 frames)
        # without false dropped-frame trigger; per-call expected_frames catches true drop.
        self.assertEqual(ctrl.observe(4.0, 4 * 645, True, expected_frames=4 * 645), (3, 3))
        self.assertEqual(ctrl.observe(0.9, 3 * 645, True, expected_frames=3 * 645), (3, 3))
        self.assertEqual(ctrl.observe(0.9, 3 * 645 - 5, True, expected_frames=3 * 645), (2, 2))
        with self.assertRaises(ValueError):
            ctrl.observe(0.5, 645, True, expected_frames=0)

        for _ in range(10):
            ctrl.observe(1.0, 645, True)
        snap = _assert_strict_json(self, ctrl.snapshot())
        self.assertEqual((snap["workers"], snap["batch"]), (1, 1))
        self.assertEqual(len(snap["events"]), 2)  # strictly bounded by max_events=2

        # Validation checks
        with self.assertRaises(ValueError):
            BackoffController.from_evidence({"selected": None})
        for args, kw in [
            ((0, 1), {}),
            ((2, 2), dict(min_workers=3)),
            ((4, 4), dict(max_workers=2)),
            ((2, 2), dict(min_ratio=0.0)),
            ((2, 2), dict(min_ratio=1.2)),
            ((2, 2), dict(baseline_fps=float("inf"))),
            ((2, 2), dict(patience=0)),
            ((2, 2), dict(max_events=0)),
        ]:
            with self.assertRaises(ValueError):
                BackoffController(*args, **kw)

    def test_pure_stdlib_imports(self):
        src = Path(__file__).resolve().parents[1] / "skygen" / "tuning.py"
        tree = ast.parse(src.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(imported.issubset(sys.stdlib_module_names), imported)


if __name__ == "__main__":
    unittest.main()
