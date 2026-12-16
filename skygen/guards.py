"""Optional, default-OFF task-agnostic control guards for SkyGen rollouts.

Per architectural design discipline, both components default to `enabled=False`
so Phase 1 bit-exact / zero-tolerance data generation paths remain untouched
unless explicitly opted in by a downstream controller or hybrid policy pipeline.

- `ContactCommitGuard`: protects active contact / grasp phases from mid-phase
  interruption or premature replanning until contact stabilizes or times out.
- `SmoothHotSwapOTG`: online jerk/acceleration-bounded trajectory smoother for
  bumpless handoff between policy chunks or controller regimes (zero task
  hardcoding; operates purely on generic continuous command vectors).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

from .backend import EpisodeSpec, GuardDecision, StepObs


@dataclass(frozen=True)
class ContactCommitConfig:
    """Configuration for ContactCommitGuard (disabled by default)."""

    enabled: bool = False
    min_commit_ticks: int = 8
    max_commit_ticks: int = 40
    contact_info_key: str = "in_contact"


class ContactCommitGuard:
    """Opt-in StepGuard wrapper that prevents aborting during a committed contact window.

    When `enabled=False` (default), forwards strictly to `inner` (or returns
    `continue` if `inner is None`) with zero behavioral side effects.
    """

    def __init__(self, inner=None, config: ContactCommitConfig | None = None):
        self._inner = inner
        self._cfg = config or ContactCommitConfig(enabled=False)
        self._commit_remaining: dict[int, int] = {}
        self._commit_elapsed: dict[int, int] = {}

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    def on_reset(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> None:
        self._commit_remaining[slot] = 0
        self._commit_elapsed[slot] = 0
        if self._inner is not None:
            self._inner.on_reset(slot, spec, obs)

    def is_committed(self, slot: int) -> bool:
        return self._cfg.enabled and self._commit_remaining.get(slot, 0) > 0

    def check(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> GuardDecision:
        base = self._inner.check(slot, spec, obs) if self._inner is not None else GuardDecision(action="continue")
        if not self._cfg.enabled:
            return base
        info = obs.info if isinstance(obs.info, Mapping) else {}
        in_contact = bool(info.get(self._cfg.contact_info_key, False))
        if in_contact:
            elapsed = self._commit_elapsed.get(slot, 0) + 1
            self._commit_elapsed[slot] = elapsed
            if elapsed == 1:
                self._commit_remaining[slot] = self._cfg.min_commit_ticks
            elif self._commit_remaining.get(slot, 0) > 0:
                self._commit_remaining[slot] -= 1
            if elapsed > self._cfg.max_commit_ticks:
                self._commit_remaining[slot] = 0
        else:
            self._commit_elapsed[slot] = 0
            self._commit_remaining[slot] = 0

        # Protect committed contact from soft abort (never suppress native succeed or fatal physics/non-finite abort).
        if (
            base.action == "abort"
            and base.reason not in ("non_finite_state", "physics_unstable")
            and self._commit_remaining.get(slot, 0) > 0
        ):
            return GuardDecision(
                action="continue",
                reason="contact_commit_protected",
                metrics={"commit_remaining": self._commit_remaining[slot]},
            )
        return base


@dataclass(frozen=True)
class SmoothHotSwapConfig:
    """Configuration for online bounded-velocity/acceleration smoothing (disabled by default)."""

    enabled: bool = False
    max_delta_per_step: float = 0.05
    max_accel_per_step: float = 0.02
    blend_steps: int = 6


class SmoothHotSwapOTG:
    """Task-agnostic online trajectory filter for bumpless policy/controller handoffs.

    When `enabled=False` (default), `filter()` returns the target command verbatim
    (bit-exact passthrough). When `enabled=True`, smoothly blends across regime
    switches while bounding per-step velocity and acceleration deltas.
    """

    def __init__(self, config: SmoothHotSwapConfig | None = None):
        self._cfg = config or SmoothHotSwapConfig(enabled=False)
        self._last_cmd: dict[int, tuple[float, ...]] = {}
        self._last_vel: dict[int, tuple[float, ...]] = {}
        self._swap_countdown: dict[int, int] = {}

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    def reset_slot(self, slot: int, initial_cmd: Sequence[float] | None = None) -> None:
        if initial_cmd is None:
            self._last_cmd.pop(slot, None)
            self._last_vel.pop(slot, None)
        else:
            vec = tuple(float(x) for x in initial_cmd)
            self._last_cmd[slot] = vec
            self._last_vel[slot] = (0.0,) * len(vec)
        self._swap_countdown[slot] = 0

    def trigger_hotswap(self, slot: int) -> None:
        if self._cfg.enabled:
            self._swap_countdown[slot] = max(1, int(self._cfg.blend_steps))

    def filter(self, slot: int, target_cmd: Sequence[float]) -> tuple[float, ...]:
        tgt = tuple(float(x) for x in target_cmd)
        if not self._cfg.enabled:
            return tgt
        if slot not in self._last_cmd or len(self._last_cmd[slot]) != len(tgt):
            self._last_cmd[slot] = tgt
            self._last_vel[slot] = (0.0,) * len(tgt)
            self._swap_countdown[slot] = 0
            return tgt

        prev = self._last_cmd[slot]
        prev_v = self._last_vel[slot]
        rem = self._swap_countdown.get(slot, 0)
        if rem > 0:
            alpha = 1.0 / float(rem + 1)
            blended = tuple(p + alpha * (t - p) for p, t in zip(prev, tgt))
            self._swap_countdown[slot] = rem - 1
        else:
            blended = tgt

        max_v = float(self._cfg.max_delta_per_step)
        max_a = float(self._cfg.max_accel_per_step)
        out = []
        new_v = []
        for p, b, pv in zip(prev, blended, prev_v):
            desired_v = b - p
            # Clamp acceleration first, then velocity.
            dv = desired_v - pv
            if abs(dv) > max_a:
                desired_v = pv + math.copysign(max_a, dv)
            if abs(desired_v) > max_v:
                desired_v = math.copysign(max_v, desired_v)
            out.append(p + desired_v)
            new_v.append(desired_v)
        res = tuple(out)
        self._last_cmd[slot] = res
        self._last_vel[slot] = tuple(new_v)
        return res
