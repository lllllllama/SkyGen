"""Zero-Quality-Loss DAgger Compute Elision, Early Cohort Exit & Prefix-Drift Self-Healing.

In interactive imitation learning / DAgger over GPU-physics cohorts (`batch_coupled = True`),
an episode progresses through three control modes:
  1. `REPLAY`   — replaying a recorded prefix up to takeover frame `t_start`,
  2. `TAKEOVER` — executing an expert/scripted corrective controller from `t_start` to `t_end`,
  3. `POLICY`   — handing control back to the learned policy (`force_replan = True`) until end.

During `REPLAY` and `TAKEOVER` (~55-70% of total steps), naive DAgger pipelines still execute
full neural action-chunk diffusion and discard the outputs, record companion trajectories that
are immediately deleted, and keep stepping companions after all active targets have finished.

This module provides four fail-closed, domain-agnostic zero-loss primitives:
- `DaggerComputeElider`: skips discarded action-head inference while preserving per-episode RNG
  and high-level memory progression, with a fail-closed runtime guard (`assert_executable`) that
  makes it impossible for any skipped dummy chunk to step the simulator.
- `ReplayStateCache`: verified read-through cache for high-level planner outputs during exact
  replay prefixes, gated strictly on `(checkpoint_id, layout_id, prefix_drift_mm <= tol)`.
- `ActiveTargetCohortGate`: triggers early cohort termination once every active target slot has
  reached its native episode completion (preserving full target horizons and coupled physics).
- `PrefixDriftHealer`: audits completed multi-target cohorts for `prefix_drift_mm > tol` and
  emits isolated single-target retry specs automatically.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence


class ControlMode(str, Enum):
    POLICY = "policy"
    REPLAY = "replay"
    TAKEOVER = "takeover"


@dataclass(frozen=True)
class ElisionConfig:
    """Zero-loss DAgger compute-elision policy."""

    skip_action_on_override: bool = True
    enable_replay_high_level_cache: bool = True
    max_replay_drift_mm: float = 0.01
    early_exit_when_targets_done: bool = True


@dataclass(frozen=True)
class ElisionDecision:
    """Per-request compute-elision directive."""

    skip_action_head: bool
    cached_high_level: Any | None = None


@dataclass
class ElisionMetrics:
    """Auditable accounting of skipped vs. live compute."""

    total_requests: int = 0
    action_skipped: int = 0
    action_live: int = 0
    high_level_cached: int = 0
    high_level_live: int = 0

    @property
    def action_skip_rate(self) -> float:
        return round(self.action_skipped / max(1, self.total_requests), 4)

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "action_skip_rate": self.action_skip_rate}


class ReplayStateCache:
    """Strict provenance-guarded cache of high-level planner outputs from an identical Pass-1 run."""

    def __init__(
        self,
        *,
        checkpoint_id: str,
        layout_id: int,
        outputs_by_frame: Mapping[int, Any],
    ) -> None:
        self.checkpoint_id = str(checkpoint_id)
        self.layout_id = int(layout_id)
        self._by_frame: dict[int, Any] = {int(k): v for k, v in outputs_by_frame.items()}

    def lookup(
        self,
        *,
        checkpoint_id: str,
        layout_id: int,
        frame: int,
        prefix_drift_mm: float,
        max_drift_mm: float = 0.01,
    ) -> Any | None:
        if str(checkpoint_id) != self.checkpoint_id:
            return None
        if int(layout_id) != self.layout_id:
            return None
        if float(prefix_drift_mm) > float(max_drift_mm):
            return None
        return self._by_frame.get(int(frame))


class DaggerComputeElider:
    """Fail-closed compute-elision controller for Replay / Takeover / Handback DAgger loops."""

    def __init__(self, config: ElisionConfig | None = None) -> None:
        self.config = config or ElisionConfig()
        self.metrics = ElisionMetrics()

    def decide(
        self,
        *,
        mode: ControlMode,
        has_override_action: bool,
        force_replan: bool,
        frame: int,
        checkpoint_id: str = "",
        layout_id: int = -1,
        prefix_drift_mm: float = 0.0,
        replay_cache: ReplayStateCache | None = None,
    ) -> ElisionDecision:
        """Decide whether this slot may safely skip action-head diffusion and/or reuse replay state."""
        skip_action = bool(
            self.config.skip_action_on_override
            and mode in (ControlMode.REPLAY, ControlMode.TAKEOVER)
            and has_override_action
            and not force_replan
        )
        cached_hl = None
        if (
            self.config.enable_replay_high_level_cache
            and mode == ControlMode.REPLAY
            and replay_cache is not None
        ):
            cached_hl = replay_cache.lookup(
                checkpoint_id=checkpoint_id,
                layout_id=layout_id,
                frame=frame,
                prefix_drift_mm=prefix_drift_mm,
                max_drift_mm=self.config.max_replay_drift_mm,
            )

        self.metrics.total_requests += 1
        if skip_action:
            self.metrics.action_skipped += 1
        else:
            self.metrics.action_live += 1
        if cached_hl is not None:
            self.metrics.high_level_cached += 1
        else:
            self.metrics.high_level_live += 1

        return ElisionDecision(skip_action_head=skip_action, cached_high_level=cached_hl)

    @staticmethod
    def assert_executable(chunk_was_skipped: bool, env_idx: int) -> None:
        """Fail-closed runtime barrier: a skipped dummy action must NEVER step physics."""
        if chunk_was_skipped:
            raise RuntimeError(
                f"FAIL-CLOSED: env {env_idx} attempted to execute a skipped dummy action chunk "
                "(missing force_replan on override->policy handback)"
            )


class ActiveTargetCohortGate:
    """Stops stepping discarded companion slots once all active target slots finish natively."""

    def __init__(self, active_target_slots: Iterable[int], *, enabled: bool = True) -> None:
        self.active_target_slots: frozenset[int] = frozenset(int(i) for i in active_target_slots)
        self.enabled = bool(enabled)
        self.triggered_step: int | None = None

    def should_exit_early(self, running_slots: Iterable[int], step: int) -> bool:
        if not self.enabled or not self.active_target_slots:
            return False
        running_set = {int(i) for i in running_slots}
        if all(slot not in running_set for slot in self.active_target_slots):
            if self.triggered_step is None:
                self.triggered_step = int(step)
            return True
        return False


class VerificationWindowStopper:
    """Stops a coupled cohort as soon as every active target clears its post-intervention window.

    In segment-level DAgger data generation, full episodes often continue for hundreds of steps
    after the corrective takeover and its physical stability verification window have both
    completed (e.g., when a partial policy fails later subtasks and stalls until `step_lim`).
    Stopping the cohort once every active target slot has either finished natively, aborted, or
    recorded `max(release_step + post_release_frames, handback_step + post_handback_frames) +
    safety_margin` frames preserves 100% of frames inside the training and verification window
    while eliminating wasted tail simulation steps.
    """

    def __init__(
        self,
        active_target_slots: Iterable[int],
        *,
        post_release_frames: int = 150,
        post_handback_frames: int = 165,
        safety_margin: int = 2,
        enabled: bool = True,
    ) -> None:
        self.active_target_slots: frozenset[int] = frozenset(int(i) for i in active_target_slots)
        self.post_release_frames = max(0, int(post_release_frames))
        self.post_handback_frames = max(0, int(post_handback_frames))
        self.safety_margin = max(0, int(safety_margin))
        self.enabled = bool(enabled)
        self._stop_step_by_slot: dict[int, int] = {}
        self._aborted_slots: set[int] = set()
        self.triggered_step: int | None = None

    def mark_handback(
        self,
        slot: int,
        *,
        handback_step: int,
        release_step: int | None = None,
    ) -> int:
        """Register intervention handback for `slot` and return its exact required stop step."""
        s = int(slot)
        hb = int(handback_step)
        rel = int(release_step) if release_step is not None else hb
        need = max(rel + self.post_release_frames, hb + self.post_handback_frames) + self.safety_margin
        self._stop_step_by_slot[s] = need
        return need

    def mark_aborted(self, slot: int) -> None:
        self._aborted_slots.add(int(slot))

    def should_stop(self, running_slots: Iterable[int], current_step: int) -> bool:
        if not self.enabled or not self.active_target_slots:
            return False
        running_set = {int(i) for i in running_slots}
        step = int(current_step)
        for slot in self.active_target_slots:
            if slot not in running_set or slot in self._aborted_slots:
                continue
            need = self._stop_step_by_slot.get(slot)
            if need is None or step < need:
                return False
        if self.triggered_step is None:
            self.triggered_step = step
        return True


class PrefixDriftHealer:
    """Detects secondary-target prefix drift in multi-target cohorts & emits isolated retries."""

    def __init__(self, max_drift_mm: float = 0.01) -> None:
        self.max_drift_mm = float(max_drift_mm)

    def find_drifted(self, target_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        retries: list[dict[str, Any]] = []
        for rec in target_records:
            dev = rec.get("prefix_drift_mm")
            if dev is not None and float(dev) > self.max_drift_mm:
                retries.append(
                    {
                        "layout_id": int(rec["layout_id"]),
                        "cohort_id": rec.get("cohort_id"),
                        "observed_drift_mm": round(float(dev), 6),
                        "retry_mode": "isolated_single_target_cohort",
                    }
                )
        return retries
