"""Unit tests for SkyGen v0.8 Multi-Layout & Multi-Task Diversity Scheduler."""
from __future__ import annotations

import unittest

import numpy as np

from skygen.layout_scheduler import (
    LayoutSpec,
    LayoutUniquenessGuard,
    MultiTaskGuardRegistry,
    TaskAffinityLayoutScheduler,
    compute_layout_fingerprint,
)


def _make_layout(task_id: str, idx: int, rng: np.random.Generator) -> LayoutSpec:
    obj_xyz = rng.uniform(-0.2, 0.2, size=6)
    init_state = np.concatenate([[0.0], np.zeros(9), obj_xyz, np.zeros(15)])
    fp = compute_layout_fingerprint(task_id, init_state=init_state)
    return LayoutSpec(
        layout_id=f"{task_id}_L{idx:03d}",
        task_id=task_id,
        scene_uri=f"/scenes/{task_id}.bddl",
        seed=idx,
        layout_fingerprint=fp,
        object_coords=tuple(float(v) for v in obj_xyz),
    )


class LayoutSchedulerTests(unittest.TestCase):
    def test_uniqueness_guard_rejects_duplicate_layout_and_computes_spatial_spread(self):
        rng = np.random.default_rng(7)
        guard = LayoutUniquenessGuard(strict_unique=True)
        l0 = _make_layout("task_a", 0, rng)
        l1 = _make_layout("task_a", 1, rng)
        l2 = _make_layout("task_b", 2, rng)
        self.assertTrue(guard.register(l0))
        self.assertTrue(guard.register(l1))
        self.assertTrue(guard.register(l2))
        with self.assertRaises(ValueError):
            guard.register(l0)
        rep = guard.report()
        self.assertEqual(rep.total_episodes, 3)
        self.assertEqual(rep.unique_layouts, 3)
        self.assertEqual(rep.unique_tasks, 2)
        self.assertAlmostEqual(rep.unique_layout_ratio, 1.0)
        self.assertGreater(rep.mean_pairwise_obj_dist_m, 0.05)
        self.assertEqual(rep.duplicate_rejections, 1)

    def test_task_affinity_scheduler_dramatically_cuts_scene_rebuilds_across_heterogeneous_layouts(self):
        rng = np.random.default_rng(19)
        # 8 distinct tasks x 10 strictly unique layouts each = 80 unique layouts!
        layouts = [_make_layout(f"task_{t}", i, rng) for i in range(10) for t in range(8)]
        # Naive round-robin over interleaved layouts rebuilds scene on EVERY single episode (80 rebuilds!)
        naive_shards = [layouts[w::8] for w in range(8)]
        # Wait: if tasks are interleaved mod 8, shuffle randomly to represent unscheduled multi-layout queue
        shuffled = list(layouts)
        rng.shuffle(shuffled)
        shuffled_shards = [shuffled[w::8] for w in range(8)]
        naive_rebuilds = TaskAffinityLayoutScheduler.count_scene_rebuilds(shuffled_shards)

        sched = TaskAffinityLayoutScheduler(shuffled, strict_unique=True)
        aff_shards = sched.partition_by_affinity(num_workers=8)
        aff_rebuilds = TaskAffinityLayoutScheduler.count_scene_rebuilds(aff_shards)

        self.assertEqual(sum(len(s) for s in aff_shards), 80)
        self.assertEqual(sched.diversity_report.unique_layouts, 80)
        self.assertEqual(aff_rebuilds, 8)  # Exactly 1 scene build per task across 8 workers!
        self.assertGreater(naive_rebuilds, 50)

    def test_multitask_guard_registry_calibrates_distinct_tasks_independently(self):
        reg = MultiTaskGuardRegistry()
        for tid, scale in (("pick_bowl", 0.12), ("open_drawer", 0.25)):
            trajs = []
            for s in range(4):
                traj = [
                    np.concatenate([[t * 0.05], np.full(9, 0.2 * (t / 30.0)), np.array([scale * max(0.0, t / 30.0 - 0.2), 0.0, 0.0]), np.zeros(12)])
                    for t in range(31)
                ]
                trajs.append(traj)
            reg.calibrate_task(tid, trajs, safety_scale=0.40, audit_frac=0.0, robot_qpos_dim=9)

        reg2 = MultiTaskGuardRegistry.from_dict(reg.to_dict())
        g_bowl = reg2.build_guard("pick_bowl")
        g_drawer = reg2.build_guard("open_drawer")
        self.assertIsNotNone(g_bowl)
        self.assertIsNotNone(g_drawer)
        assert g_bowl is not None and g_drawer is not None
        # Drawer task has ~2x larger object displacement threshold than bowl task
        self.assertGreater(
            g_drawer.config.checkpoints[-1].min_obj_displacement,
            g_bowl.config.checkpoints[-1].min_obj_displacement * 1.5,
        )


if __name__ == "__main__":
    unittest.main()
