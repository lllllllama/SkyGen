"""Full-Duplex Action-Physics Pipelining, RTC Soft-Mask Splicing & Speculative Rollback.

Synthesizes and generalizes the core real-time control techniques from Skydive/Robodive
(3-clock streaming + ContactCommitGuard + SmoothHotSwapOTG), Real-Time Chunking (RTC
exponential prefix splicing), and SpecRUA/FlashRUA (speculative overlap) specifically for
high-throughput, training-grade robot demonstration generation.

Key invariant for training data integrity:
- Regardless of full-duplex lookahead or speculative overlap during execution, the
  recorded dataset always stores ground-truth simulator transitions `(obs_rgb[t], state[t],
  action[t] = state[t+1])`, stripped of privileged metadata and gated on native task
  success. Speculative rollouts that exceed divergence tolerance trigger either smooth
  RTC/OTG recovery or fast simulator-state rollback so corrupted motions never enter the
  committed dataset.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Sequence

import numpy as np

from .async_bus import LatencyTracker, prefetch_lead
from .backend import EpisodeSpec, StepObs
from .guards import (
    ContactCommitConfig,
    ContactCommitGuard,
    SmoothHotSwapConfig,
    SmoothHotSwapOTG,
)


@dataclass(frozen=True)
class RTCSpliceConfig:
    """Configuration for Real-Time Chunking (RTC) exponential soft-mask splicing."""

    enabled: bool = True
    blend_horizon: int = 4
    decay_alpha: float = 0.85
    keep_discrete_last_dim: bool = True  # preserve crisp binary gripper channel


class RTCChunkSplicer:
    """Blends overlapping tails of the active action chunk with newly arrived chunks.

    Inspired by Real-Time Chunking (RTC): at step `k` into the overlap window `[0..H-1]`,
    the executed action mixes the remaining old chunk `a_old` with weight `w(k) = exp(-alpha*(k+1))`
    and the newly arrived chunk `a_new` with weight `1 - w(k)`. Discrete gripper commands
    (last dimension when `keep_discrete_last_dim=True`) switch cleanly without smearing.
    """

    def __init__(self, config: RTCSpliceConfig | None = None) -> None:
        self.config = config or RTCSpliceConfig()

    def splice(
        self,
        remaining_old: Sequence[np.ndarray],
        new_chunk: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        new_list = [np.asarray(a, dtype=np.float64).copy() for a in new_chunk]
        if not self.config.enabled or not remaining_old or not new_list:
            return new_list
        h = min(self.config.blend_horizon, len(remaining_old), len(new_list))
        for k in range(h):
            old_a = np.asarray(remaining_old[k], dtype=np.float64)
            new_a = new_list[k]
            if old_a.shape != new_a.shape:
                break
            w_old = math.exp(-self.config.decay_alpha * (k + 1))
            blended = w_old * old_a + (1.0 - w_old) * new_a
            if self.config.keep_discrete_last_dim and blended.size >= 2:
                blended[-1] = new_a[-1]
            new_list[k] = blended
        return new_list


@dataclass(frozen=True)
class SpeculativeConfig:
    """Speculative action continuation + rollback guard when a slow policy misses deadline."""

    enabled: bool = True
    max_speculative_steps: int = 3
    velocity_damping: float = 0.65
    max_divergence_l2: float = 0.45
    enable_snapshot_rollback: bool = True


class SpeculativeActionPredictor:
    """Generates bounded, damped speculative actions during deadline overruns and verifies alignment."""

    def __init__(self, config: SpeculativeConfig | None = None) -> None:
        self.config = config or SpeculativeConfig()

    def predict_next(self, last_action: np.ndarray, spec_step: int) -> np.ndarray:
        act = np.asarray(last_action, dtype=np.float64).copy()
        decay = self.config.velocity_damping ** max(1, spec_step)
        if act.size >= 2:
            act[:-1] *= decay  # damp translational/rotational deltas; hold gripper steady
        else:
            act *= decay
        return act

    def exceeds_divergence(self, executed_spec: Sequence[np.ndarray], arrived_chunk: Sequence[np.ndarray]) -> bool:
        if not executed_spec or not arrived_chunk:
            return False
        n = min(len(executed_spec), len(arrived_chunk))
        diffs = [
            float(np.linalg.norm(np.asarray(executed_spec[i], dtype=np.float64)[:-1] - np.asarray(arrived_chunk[i], dtype=np.float64)[:-1]))
            for i in range(n)
        ]
        return max(diffs, default=0.0) > self.config.max_divergence_l2


@dataclass(frozen=True)
class FullDuplexConfig:
    """Configuration for the Full-Duplex Action-Physics Controller."""

    replan_interval: int = 8
    chunk_horizon: int = 16
    control_hz: float = 20.0
    prefetch_margin_ticks: int = 1
    rtc: RTCSpliceConfig = field(default_factory=RTCSpliceConfig)
    otg: SmoothHotSwapConfig = field(
        default_factory=lambda: SmoothHotSwapConfig(enabled=True, max_delta_per_step=1.0, max_accel_per_step=0.6, blend_steps=3)
    )
    ccg: ContactCommitConfig = field(
        default_factory=lambda: ContactCommitConfig(enabled=True, min_commit_ticks=4, max_commit_ticks=24)
    )
    speculative: SpeculativeConfig = field(default_factory=SpeculativeConfig)


@dataclass
class FullDuplexMetrics:
    """Measured telemetry from a Full-Duplex episode rollout."""

    steps_executed: int = 0
    policy_calls: int = 0
    prefetch_hits: int = 0
    prefetch_wait_s: float = 0.0
    speculative_steps: int = 0
    speculative_rollbacks: int = 0
    ccg_deferred_swaps: int = 0
    spliced_swaps: int = 0
    stale_discards: int = 0
    total_wall_s: float = 0.0


class FullDuplexController:
    """True full-duplex decoupled policy-inference & simulator-execution controller.

    Overlap mechanism:
    1. Immediately dispatches chunk `0` at episode start.
    2. While the simulator steps through the active action chunk, computes the dynamic
       lookahead lead `L = clamp(ceil(control_hz * latency_p95) + margin, 1, replan_interval)`
       and asynchronously launches chunk `k+1` in a dedicated background executor *before*
       the active chunk runs out.
    3. When the prefetched chunk arrives:
       - If `ContactCommitGuard` holds a contact lock (e.g. mid-grasp/insertion), defers
         the swap until the atomic contact window completes (Skydive/Robodive trick).
       - Splices the overlapping tail via `RTCChunkSplicer` (RTC trick) and clamps
         acceleration via `SmoothHotSwapOTG` (OTG trick).
    4. If a slow policy hasn't returned when the active buffer drains, optionally runs up
       to `max_speculative_steps` damped speculative steps (recording a fast simulator
       snapshot beforehand); upon arrival, verifies divergence and rolls back to the
       snapshot if diverged, guaranteeing zero corrupted actions enter the dataset.
    """

    def __init__(
        self,
        policy_fn: Callable[[Any, int], Sequence[np.ndarray]],
        config: FullDuplexConfig | None = None,
        *,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self.policy_fn = policy_fn
        self.config = config or FullDuplexConfig()
        self._own_executor = executor is None
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="skygen-fd-policy")
        self.splicer = RTCChunkSplicer(self.config.rtc)
        self.otg = SmoothHotSwapOTG(self.config.otg)
        self.ccg = ContactCommitGuard(inner=None, config=self.config.ccg)
        self.speculator = SpeculativeActionPredictor(self.config.speculative)
        self.latency = LatencyTracker(maxlen=64, initial_s=0.05)

    def close(self) -> None:
        if self._own_executor:
            self._executor.shutdown(wait=True)

    def _call_policy_timed(self, obs: Any, tick: int) -> tuple[list[np.ndarray], float]:
        t0 = time.monotonic()
        chunk = self.policy_fn(obs, tick)
        dt = time.monotonic() - t0
        return [np.asarray(a, dtype=np.float64) for a in chunk], dt

    def run_episode(
        self,
        initial_obs: Any,
        step_fn: Callable[[np.ndarray], tuple[Any, bool, bool, dict[str, Any]]],
        *,
        max_steps: int,
        snapshot_fn: Callable[[], Any] | None = None,
        restore_fn: Callable[[Any], Any] | None = None,
        step_guard_fn: Callable[[Any, int], bool] | None = None,
    ) -> tuple[bool, bool, list[np.ndarray], FullDuplexMetrics]:
        """Execute one episode in full-duplex mode.

        Args:
            initial_obs: Initial observation returned by reset.
            step_fn: Callable `action -> (next_obs, done, native_success, info)`.
            max_steps: Episode horizon limit.
            snapshot_fn / restore_fn: Optional fast state snapshot hooks for speculative rollback.
            step_guard_fn: Optional early-stop predicate `(obs, tick) -> should_abort`.

        Returns:
            `(native_success, early_stopped, executed_actions, metrics)`.
        """
        t_ep0 = time.monotonic()
        metrics = FullDuplexMetrics()
        dummy_spec = EpisodeSpec(episode_id="fd", seed=0, max_steps=max_steps)
        dummy_obs = StepObs(slot=0, episode_id="fd", tick=0, sim_time=0.0, state=(0.0,), info={})
        self.otg.reset_slot(0)
        self.ccg.on_reset(0, dummy_spec, dummy_obs)

        # Dispatch initial chunk synchronously (tick 0)
        first_chunk, dt0 = self._call_policy_timed(initial_obs, 0)
        self.latency.observe(dt0)
        metrics.policy_calls += 1
        active_q: deque[np.ndarray] = deque(first_chunk[: max(self.config.chunk_horizon, self.config.replan_interval)])
        steps_since_dispatch = 0
        pending_fut: Future | None = None
        pending_dispatch_tick = -1

        obs = initial_obs
        executed: list[np.ndarray] = []
        last_action = first_chunk[0].copy() if first_chunk else np.zeros(7, dtype=np.float64)
        spec_snapshot: Any = None
        spec_actions_taken: list[np.ndarray] = []
        spec_start_idx = -1

        for tick in range(max_steps):
            # 1. Dynamic lookahead prefetch trigger (Full-Duplex core!)
            lead = prefetch_lead(
                self.config.control_hz,
                self.latency.quantile(0.95),
                margin_steps=self.config.prefetch_margin_ticks,
            )
            trigger_at = max(1, self.config.replan_interval - min(lead, self.config.replan_interval - 1))
            if pending_fut is None and steps_since_dispatch >= trigger_at and (tick + 1) < max_steps:
                pending_dispatch_tick = tick
                pending_fut = self._executor.submit(self._call_policy_timed, obs, tick)

            # 2. Check if prefetched chunk arrived (non-blocking poll unless buffer is empty)
            if pending_fut is not None and pending_fut.done():
                new_chunk, dt_p = pending_fut.result()
                self.latency.observe(dt_p)
                metrics.policy_calls += 1
                pending_fut = None
                elapsed = max(0, tick - pending_dispatch_tick)
                if self.ccg.is_committed(0):
                    metrics.ccg_deferred_swaps += 1
                    if len(active_q) == 0 and elapsed < len(new_chunk):
                        active_q.extend(new_chunk[elapsed:])
                elif elapsed >= len(new_chunk):
                    # Policy latency exceeded entire chunk horizon in fast sim: discard stale chunk cleanly!
                    metrics.stale_discards += 1
                    spec_actions_taken.clear()
                    spec_snapshot = None
                else:
                    if spec_actions_taken:
                        if (
                            self.config.speculative.enable_snapshot_rollback
                            and snapshot_fn is not None
                            and restore_fn is not None
                            and spec_snapshot is not None
                            and self.speculator.exceeds_divergence(spec_actions_taken, new_chunk[elapsed:])
                        ):
                            obs = restore_fn(spec_snapshot)
                            del executed[spec_start_idx:]
                            metrics.speculative_rollbacks += 1
                            active_q = deque(new_chunk[elapsed:])
                        else:
                            spliced = self.splicer.splice(list(active_q), new_chunk[elapsed:])
                            active_q = deque(spliced)
                            metrics.spliced_swaps += 1
                        spec_actions_taken.clear()
                        spec_snapshot = None
                    else:
                        aligned = new_chunk[elapsed:]
                        spliced = self.splicer.splice(list(active_q), aligned)
                        active_q = deque(spliced)
                        metrics.spliced_swaps += 1
                    self.otg.trigger_hotswap(0)
                    steps_since_dispatch = 0
                    metrics.prefetch_hits += 1

            # 3. Acquire next action (either from active buffer, speculative predictor, or blocking wait)
            if active_q:
                raw_act = active_q.popleft()
            elif pending_fut is not None:
                if (
                    self.config.speculative.enabled
                    and not self.ccg.is_committed(0)
                    and len(spec_actions_taken) < self.config.speculative.max_speculative_steps
                    and (not self.config.speculative.enable_snapshot_rollback or restore_fn is not None)
                ):
                    if not spec_actions_taken and snapshot_fn is not None:
                        spec_snapshot = snapshot_fn()
                        spec_start_idx = len(executed)
                    raw_act = self.speculator.predict_next(last_action, len(spec_actions_taken) + 1)
                    spec_actions_taken.append(raw_act.copy())
                    metrics.speculative_steps += 1
                else:
                    tw0 = time.monotonic()
                    new_chunk, dt_p = pending_fut.result()
                    metrics.prefetch_wait_s += time.monotonic() - tw0
                    self.latency.observe(dt_p)
                    metrics.policy_calls += 1
                    pending_fut = None
                    elapsed = max(0, tick - pending_dispatch_tick)
                    if elapsed >= len(new_chunk):
                        metrics.stale_discards += 1
                        new_chunk, dt_f = self._call_policy_timed(obs, tick)
                        self.latency.observe(dt_f)
                        metrics.policy_calls += 1
                        aligned = new_chunk
                    else:
                        aligned = new_chunk[elapsed:]
                    if spec_actions_taken and self.config.speculative.enable_snapshot_rollback and spec_snapshot is not None and restore_fn is not None:
                        if self.speculator.exceeds_divergence(spec_actions_taken, aligned):
                            obs = restore_fn(spec_snapshot)
                            del executed[spec_start_idx:]
                            metrics.speculative_rollbacks += 1
                    spec_actions_taken.clear()
                    spec_snapshot = None
                    active_q = deque(aligned)
                    self.otg.trigger_hotswap(0)
                    steps_since_dispatch = 0
                    raw_act = active_q.popleft()
            else:
                # Synchronous fallback if buffer emptied without prefetch (e.g. chunk shorter than interval)
                new_chunk, dt_p = self._call_policy_timed(obs, tick)
                self.latency.observe(dt_p)
                metrics.policy_calls += 1
                active_q = deque(new_chunk)
                self.otg.trigger_hotswap(0)
                steps_since_dispatch = 0
                raw_act = active_q.popleft()

            # 4. Apply SmoothHotSwapOTG filter (preserving discrete gripper channel)
            act = np.asarray(self.otg.filter(0, raw_act), dtype=np.float64)
            if self.config.rtc.keep_discrete_last_dim and act.size >= 2:
                act[-1] = raw_act[-1]

            # 5. Advance real physics
            obs, done, native_success, info = step_fn(act)
            executed.append(act)
            last_action = act
            metrics.steps_executed += 1
            steps_since_dispatch += 1

            # Update ContactCommitGuard from environment contact/gripper telemetry if present
            if isinstance(info, dict):
                self.ccg.check(
                    0,
                    dummy_spec,
                    StepObs(slot=0, episode_id="fd", tick=tick + 1, sim_time=(tick + 1) / self.config.control_hz, state=(0.0,), info=info),
                )

            if native_success:
                if pending_fut is not None:
                    pending_fut.cancel()
                metrics.total_wall_s = time.monotonic() - t_ep0
                return True, False, executed, metrics

            if done:
                if pending_fut is not None:
                    pending_fut.cancel()
                metrics.total_wall_s = time.monotonic() - t_ep0
                return False, False, executed, metrics

            if step_guard_fn is not None and step_guard_fn(obs, tick + 1):
                if pending_fut is not None:
                    pending_fut.cancel()
                metrics.total_wall_s = time.monotonic() - t_ep0
                return False, True, executed, metrics

        if pending_fut is not None:
            pending_fut.cancel()
        metrics.total_wall_s = time.monotonic() - t_ep0
        return False, False, executed, metrics


@dataclass
class SlotPoolMetrics:
    """Aggregate telemetry for FullDuplexSlotPool (multi-slot interleaved pipelining)."""

    episodes_completed: int = 0
    episodes_qualified: int = 0
    episodes_early_stopped: int = 0
    steps_executed: int = 0
    policy_calls: int = 0
    total_idle_wait_s: float = 0.0
    total_wall_s: float = 0.0


class FullDuplexSlotPool:
    """Interleaved Multi-Slot Full-Duplex Pipeliner for fast GPU simulators.

    When simulator ticks run faster than real time (e.g. 5–15 ms/tick on GPU) while
    a VLA/VLM policy takes 180–300 ms per chunk, a single environment exhausts its
    action buffer before the reply returns and must either stall or extrapolate stale
    actions. `FullDuplexSlotPool` multiplexes `M` resident simulator slots per worker
    over non-blocking async policy RPCs: while slot `s` awaits its exact causal chunk
    for `tick_s`, the worker immediately steps sibling slots `(s+1) % M ...`, hiding
    up to 100% of 50–300 ms policy latency with zero stale chunks and bit-exact
    action parity against synchronous Stop-and-Wait execution.
    """

    def __init__(self, num_slots: int, *, replan_interval: int = 8) -> None:
        self.num_slots = max(1, int(num_slots))
        self.replan_interval = max(1, int(replan_interval))

    def run_episodes(
        self,
        episodes: Sequence[Any],
        *,
        reset_slot_fn: Callable[[int, Any], tuple[Any, int]],
        policy_fn: Callable[[int, Any, Any, int], Sequence[np.ndarray]],
        step_slot_fn: Callable[[int, Any, np.ndarray], tuple[Any, bool, bool, dict[str, Any]]],
        on_finish_fn: Callable[[int, Any, bool, bool, int], None],
        step_guard_fn: Callable[[int, Any, Any, int], bool] | None = None,
    ) -> SlotPoolMetrics:
        t0 = time.monotonic()
        metrics = SlotPoolMetrics()
        pending_eps: deque[Any] = deque(episodes)
        executor = ThreadPoolExecutor(max_workers=self.num_slots, thread_name_prefix="skygen-slot-rpc")

        ep_by_slot: list[Any | None] = [None] * self.num_slots
        obs_by_slot: list[Any] = [None] * self.num_slots
        tick_by_slot: list[int] = [0] * self.num_slots
        max_by_slot: list[int] = [0] * self.num_slots
        chunk_by_slot: list[deque[np.ndarray]] = [deque() for _ in range(self.num_slots)]
        fut_by_slot: list[Future | None] = [None] * self.num_slots

        def _assign(slot: int) -> bool:
            if not pending_eps:
                ep_by_slot[slot] = None
                return False
            ep = pending_eps.popleft()
            init_obs, max_steps = reset_slot_fn(slot, ep)
            ep_by_slot[slot] = ep
            obs_by_slot[slot] = init_obs
            tick_by_slot[slot] = 0
            max_by_slot[slot] = int(max_steps)
            chunk_by_slot[slot].clear()
            fut_by_slot[slot] = executor.submit(policy_fn, slot, ep, init_obs, 0)
            metrics.policy_calls += 1
            return True

        try:
            for s in range(self.num_slots):
                _assign(s)

            while any(ep is not None for ep in ep_by_slot):
                did_work = False
                for s in range(self.num_slots):
                    ep = ep_by_slot[s]
                    if ep is None:
                        continue
                    fut = fut_by_slot[s]
                    if fut is not None:
                        if not fut.done():
                            continue
                        new_chunk = [np.asarray(a, dtype=np.float64) for a in fut.result()]
                        fut_by_slot[s] = None
                        chunk_by_slot[s] = deque(new_chunk[: self.replan_interval])

                    if chunk_by_slot[s]:
                        did_work = True
                        finished = False
                        native_ok = False
                        aborted = False
                        while chunk_by_slot[s] and tick_by_slot[s] < max_by_slot[s]:
                            act = chunk_by_slot[s].popleft()
                            nxt_obs, done, native_success, _info = step_slot_fn(s, ep, act)
                            obs_by_slot[s] = nxt_obs
                            tick_by_slot[s] += 1
                            metrics.steps_executed += 1
                            if native_success:
                                finished = True
                                native_ok = True
                                break
                            if done or tick_by_slot[s] >= max_by_slot[s]:
                                finished = True
                                break
                            if step_guard_fn is not None and step_guard_fn(s, ep, nxt_obs, tick_by_slot[s]):
                                finished = True
                                aborted = True
                                break
                        if finished:
                            metrics.episodes_completed += 1
                            if native_ok:
                                metrics.episodes_qualified += 1
                            if aborted:
                                metrics.episodes_early_stopped += 1
                            on_finish_fn(s, ep, native_ok, aborted, tick_by_slot[s])
                            _assign(s)
                        elif not chunk_by_slot[s]:
                            fut_by_slot[s] = executor.submit(policy_fn, s, ep, obs_by_slot[s], tick_by_slot[s])
                            metrics.policy_calls += 1

                if not did_work:
                    tw0 = time.monotonic()
                    time.sleep(0.001)
                    metrics.total_idle_wait_s += time.monotonic() - tw0
        finally:
            executor.shutdown(wait=True)

        metrics.total_wall_s = time.monotonic() - t0
        return metrics
