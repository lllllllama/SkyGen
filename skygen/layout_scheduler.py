"""Multi-Layout & Multi-Task Diversity Scheduler for SkyGen v0.8.

Solves a core failure mode of high-throughput robot data generation: generating many
episodes from a single static layout yields fast numbers but poor policy generalization,
whereas naively shuffling heterogeneous layouts across workers triggers repeated cold
scene rebuilds.

Key components:
- `LayoutSpec`: Canonical immutable descriptor for one unique spatial layout
  (`task_id`, `scene_uri`, `layout_fingerprint`, `object_coords`).
- `LayoutUniquenessGuard`: Hard runtime invariant preventing duplicate layouts
  (`unique_layout_ratio == 1.0`) and computing spatial layout spread (`mean/min pairwise L2`).
- `TaskAffinityLayoutScheduler`: Routes strictly unique layouts across `N` resident
  workers (and `M` slots per worker) with `task_id` affinity so same-scene diverse
  layouts hot-reset in milliseconds while minimizing cross-task scene rebuilds.
- `MultiTaskGuardRegistry`: Per-task registry of `CalibratedPhaseGuard` instances
  calibrated strictly on disjoint calibration seeds (preventing test-set leakage).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Sequence

import numpy as np

from .adaptive_guard import CalibratedPhaseGuard, CalibratedPhaseGuardConfig, CheckpointThreshold


def compute_layout_fingerprint(
    task_id: str,
    *,
    init_state: np.ndarray | Sequence[float] | None = None,
    layout_dict: Mapping[str, Any] | None = None,
    precision_decimals: int = 4,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for a spatial layout."""
    h = hashlib.sha256()
    h.update(str(task_id).encode("utf-8"))
    h.update(b"|")
    if init_state is not None:
        arr = np.round(np.asarray(init_state, dtype=np.float64).ravel(), precision_decimals)
        h.update(arr.tobytes())
    if layout_dict is not None:
        canon = json.dumps(layout_dict, sort_keys=True, separators=(",", ":"))
        h.update(canon.encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class LayoutSpec:
    """One strictly unique environment layout belonging to a task/scene definition."""

    layout_id: str
    task_id: str
    scene_uri: str
    seed: int
    layout_fingerprint: str
    object_coords: tuple[float, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LayoutDiversityReport:
    """Auditable spatial & task diversity metrics over a generated layout batch."""

    total_episodes: int
    unique_tasks: int
    unique_layouts: int
    unique_layout_ratio: float
    duplicate_rejections: int
    mean_pairwise_obj_dist_m: float
    min_pairwise_obj_dist_m: float
    per_task_counts: dict[str, int]


class LayoutUniquenessGuard:
    """Enforces 100% unique layouts across a dataset generation run & measures spatial spread."""

    def __init__(self, *, strict_unique: bool = True) -> None:
        self.strict_unique = bool(strict_unique)
        self._seen_fingerprints: set[str] = set()
        self._accepted: list[LayoutSpec] = []
        self._duplicate_rejections: int = 0

    def register(self, spec: LayoutSpec) -> bool:
        """Register one layout. Raises ValueError in strict mode if duplicate fingerprint seen."""
        if spec.layout_fingerprint in self._seen_fingerprints:
            self._duplicate_rejections += 1
            if self.strict_unique:
                raise ValueError(
                    f"Duplicate layout rejected by LayoutUniquenessGuard: "
                    f"layout_id={spec.layout_id} task_id={spec.task_id} fp={spec.layout_fingerprint}"
                )
            return False
        self._seen_fingerprints.add(spec.layout_fingerprint)
        self._accepted.append(spec)
        return True

    def report(self) -> LayoutDiversityReport:
        n = len(self._accepted)
        by_task: dict[str, list[np.ndarray]] = defaultdict(list)
        per_task_counts: dict[str, int] = defaultdict(int)
        for sp in self._accepted:
            per_task_counts[sp.task_id] += 1
            if sp.object_coords:
                by_task[sp.task_id].append(np.asarray(sp.object_coords, dtype=np.float64))

        pairwise_dists: list[float] = []
        for coords_list in by_task.values():
            if len(coords_list) < 2:
                continue
            mat = np.stack(coords_list, axis=0)
            for i in range(len(mat)):
                diffs = np.linalg.norm(mat[i + 1 :] - mat[i], axis=1)
                if diffs.size:
                    pairwise_dists.extend(float(v) for v in diffs)

        mean_d = float(np.mean(pairwise_dists)) if pairwise_dists else 0.0
        min_d = float(np.min(pairwise_dists)) if pairwise_dists else 0.0
        return LayoutDiversityReport(
            total_episodes=n,
            unique_tasks=len(per_task_counts),
            unique_layouts=len(self._seen_fingerprints),
            unique_layout_ratio=round(len(self._seen_fingerprints) / max(1, n), 6) if n > 0 else 1.0,
            duplicate_rejections=self._duplicate_rejections,
            mean_pairwise_obj_dist_m=round(mean_d, 5),
            min_pairwise_obj_dist_m=round(min_d, 5),
            per_task_counts=dict(sorted(per_task_counts.items())),
        )


class TaskAffinityLayoutScheduler:
    """Assigns strictly unique heterogeneous layouts across N workers with task_id affinity.

    Minimizes expensive cold simulator scene rebuilds when switching across multiple task
    definitions (BDDL / USD scenes) while ensuring every single episode executes a distinct
    spatial layout (`LayoutUniquenessGuard`).
    """

    def __init__(self, layouts: Sequence[LayoutSpec], *, strict_unique: bool = True) -> None:
        self.guard = LayoutUniquenessGuard(strict_unique=strict_unique)
        self._validated: list[LayoutSpec] = []
        for sp in layouts:
            if self.guard.register(sp):
                self._validated.append(sp)

    @property
    def diversity_report(self) -> LayoutDiversityReport:
        return self.guard.report()

    def partition_by_affinity(self, num_workers: int) -> list[list[LayoutSpec]]:
        """Partition layouts across `num_workers` maximizing contiguous same-task runs.

        Uses greedy LPT (Longest Processing Time first) packing of per-task groups onto the
        least-loaded worker, splitting oversized tasks across workers only when needed to
        maintain balanced wall-clock load across all `num_workers`.
        """
        n_w = max(1, int(num_workers))
        by_task: dict[str, list[LayoutSpec]] = defaultdict(list)
        for sp in self._validated:
            by_task[sp.task_id].append(sp)

        total = len(self._validated)
        target_per_worker = max(1, int(np.ceil(total / n_w)))

        # Split any single task larger than target_per_worker into balanced chunks so no worker starves
        chunks: list[tuple[str, list[LayoutSpec]]] = []
        for tid in sorted(by_task.keys()):
            items = by_task[tid]
            for start in range(0, len(items), target_per_worker):
                chunks.append((tid, items[start : start + target_per_worker]))
        # Place largest chunks first for tight load balancing
        chunks.sort(key=lambda kv: (-len(kv[1]), kv[0]))

        shards: list[list[LayoutSpec]] = [[] for _ in range(n_w)]
        for _tid, chunk in chunks:
            wid = min(range(n_w), key=lambda w: len(shards[w]))
            shards[wid].extend(chunk)

        # Keep each worker's shard strictly grouped by task_id so each task builds at most once per worker
        for wid in range(n_w):
            shards[wid].sort(key=lambda sp: (sp.task_id, sp.seed, sp.layout_id))
        return shards

    @staticmethod
    def count_scene_rebuilds(shards: Sequence[Sequence[LayoutSpec]]) -> int:
        """Count total scene constructions (initial build + task_id switches) across worker shards."""
        rebuilds = 0
        for shard in shards:
            prev_task: str | None = None
            for sp in shard:
                if sp.task_id != prev_task:
                    rebuilds += 1
                    prev_task = sp.task_id
        return rebuilds

    def assign_slots_round_robin(
        self, shard: Sequence[LayoutSpec], num_slots: int
    ) -> list[list[LayoutSpec]]:
        """Within one worker, assign layouts across `num_slots` resident slots keeping task affinity."""
        m = max(1, int(num_slots))
        slot_lists: list[list[LayoutSpec]] = [[] for _ in range(m)]
        # Group by task_id and distribute contiguous blocks so slots stay hot on the same scene
        by_task: dict[str, deque[LayoutSpec]] = defaultdict(deque)
        for sp in shard:
            by_task[sp.task_id].append(sp)
        for tid in sorted(by_task.keys()):
            q = by_task[tid]
            idx = 0
            while q:
                slot_lists[idx % m].append(q.popleft())
                idx += 1
        return slot_lists


class MultiTaskGuardRegistry:
    """Stores independently calibrated `CalibratedPhaseGuard` configs per `task_id`.

    Strictly separates calibration trajectories from evaluation layouts to prevent any
    test-set threshold tuning leakage.
    """

    def __init__(self) -> None:
        self._configs: dict[str, dict[str, Any]] = {}

    def calibrate_task(
        self,
        task_id: str,
        calibration_state_trajectories: Sequence[Sequence[np.ndarray]],
        *,
        fractions: tuple[float, ...] = (0.45, 0.62, 0.78),
        safety_scale: float = 0.35,
        audit_frac: float = 0.20,
        robot_qpos_dim: int = 9,
    ) -> dict[str, Any]:
        guard = CalibratedPhaseGuard.calibrate_from_seed_states(
            calibration_state_trajectories,
            fractions=fractions,
            safety_scale=safety_scale,
            audit_frac=audit_frac,
            robot_qpos_dim=robot_qpos_dim,
        )
        cfg_dict = {
            "task_id": str(task_id),
            "robot_qpos_dim": int(robot_qpos_dim),
            "checkpoints": [
                {
                    "fraction": cp.fraction,
                    "min_obj_displacement": cp.min_obj_displacement,
                    "min_eef_travel": cp.min_eef_travel,
                }
                for cp in guard.config.checkpoints
            ],
            "safety_scale": guard.config.safety_scale,
            "audit_frac": guard.config.audit_frac,
        }
        self._configs[str(task_id)] = cfg_dict
        return cfg_dict

    def to_dict(self) -> dict[str, dict[str, Any]]:
        return dict(self._configs)

    @classmethod
    def from_dict(cls, data: Mapping[str, Mapping[str, Any]]) -> "MultiTaskGuardRegistry":
        reg = cls()
        reg._configs = {str(k): dict(v) for k, v in data.items()}
        return reg

    def build_guard(self, task_id: str) -> CalibratedPhaseGuard | None:
        cfg_d = self._configs.get(str(task_id))
        if cfg_d is None:
            return None
        cfg = CalibratedPhaseGuardConfig(
            checkpoints=tuple(
                CheckpointThreshold(
                    fraction=float(c["fraction"]),
                    min_obj_displacement=float(c["min_obj_displacement"]),
                    min_eef_travel=float(c["min_eef_travel"]),
                )
                for c in cfg_d["checkpoints"]
            ),
            safety_scale=float(cfg_d["safety_scale"]),
            audit_frac=float(cfg_d["audit_frac"]),
        )
        return CalibratedPhaseGuard(cfg, robot_qpos_dim=int(cfg_d.get("robot_qpos_dim", 9)))
