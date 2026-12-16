"""Resident multi-slot rollout pool with continuous refill and three-clock bus.

Generalizes skygen.resident into a backend-agnostic orchestration engine:
- Cold-boots the simulator backend and actor once across arbitrarily many tasks.
- Continuous Slot Refill when `capabilities.supports_partial_reset` is True;
  gracefully degrades to resident multi-batch + active render mask otherwise.
- Fast physics clock never blocks on slow policy calls or media/verification I/O.
- Mid-clock StepGuard aborts doomed episodes immediately and recycles slots.
- Slow actor clock coalesces requests via DynamicBatcher and arbitrates replies
  strictly through SlotArbiter with predictive prefetch ceil(r * L99) + m.
"""
from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Mapping, Sequence

from .async_bus import DynamicBatcher, SlotArbiter, prefetch_lead
from .backend import (
    Actor,
    EpisodeRecord,
    EpisodeSpec,
    GuardDecision,
    MediaPipeline,
    SimBackend,
    StepGuard,
    StepObs,
    TaskJudge,
    verify_clean_reset,
)
from .media_pipeline import AsyncVerifierPool, VerifiedReplayRunner, VerifyOutcome


class _NoopGuard:
    def on_reset(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> None:
        return None

    def check(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> GuardDecision:
        return GuardDecision(action="continue")


class _SlotBuffer:
    __slots__ = (
        "spec",
        "ticks",
        "states",
        "commands",
        "sim_times",
        "camera_ticks",
        "last_obs",
        "terminated_reason",
    )

    def __init__(self, spec: EpisodeSpec, obs: StepObs):
        self.spec = spec
        self.ticks = [obs.tick]
        self.states = [obs.state]
        self.commands: list[tuple[float, ...]] = []
        self.sim_times = [obs.sim_time]
        self.camera_ticks = [obs.camera_tick if obs.camera_tick is not None else obs.tick]
        self.last_obs = obs
        self.terminated_reason = "running"

    def record_step(self, command: tuple[float, ...], next_obs: StepObs) -> None:
        self.commands.append(command)
        self.ticks.append(next_obs.tick)
        self.states.append(next_obs.state)
        self.sim_times.append(next_obs.sim_time)
        self.camera_ticks.append(next_obs.camera_tick if next_obs.camera_tick is not None else next_obs.tick)
        self.last_obs = next_obs

    def to_record(self, slot: int, render_mode: str) -> EpisodeRecord:
        actions = tuple(self.states[1:] + [self.states[-1]])
        meta = dict(self.spec.metadata)
        if isinstance(self.last_obs.info, Mapping):
            meta["final_info"] = {
                k: v
                for k, v in self.last_obs.info.items()
                if isinstance(v, (bool, int, float, str, type(None)))
            }
        return EpisodeRecord(
            episode_id=self.spec.episode_id,
            seed=self.spec.seed,
            slot=slot,
            ticks=tuple(self.ticks),
            states=tuple(self.states),
            actions=actions,
            commands=tuple(self.commands),
            sim_times=tuple(self.sim_times),
            camera_ticks=tuple(self.camera_ticks) if render_mode != "none" else (),
            terminated_reason=self.terminated_reason,
            render_mode=render_mode,
            metadata=meta,
        )


@dataclass(frozen=True)
class PoolSummary:
    """Complete timing, throughput, and fault-accounting summary for one run."""

    wall_s: float
    warm_s: float
    episodes_attempted: int
    episodes_qualified: int
    episodes_rejected: int
    episodes_early_stopped: int
    ticks_executed: int
    ticks_saved_by_guard: int
    effective_qualified_per_s: float
    used_partial_reset: bool
    effective_render_mode: str
    starvation_ticks: int
    starvation_s: float
    replay_drift_rejections: int
    verifier_cpu_s: float
    arbiter_stats: dict[str, Any]
    batcher_stats: dict[str, Any]
    outcomes: tuple[VerifyOutcome, ...]


class ResidentSlotPool:
    """Backend-agnostic resident pool integrating all six SkyGen contracts."""

    def __init__(
        self,
        backend: SimBackend,
        actor: Actor,
        judge: TaskJudge,
        store: Any,
        *,
        guard: StepGuard | None = None,
        media: MediaPipeline | None = None,
        replay_backend: SimBackend | None = None,
        verifier_workers: int = 2,
        max_actor_batch: int = 16,
        actor_coalesce_s: float = 0.002,
        prefetch_margin_steps: int = 1,
        request_ttl_ticks: int = 8,
        starvation_timeout_s: float = 2.0,
        max_camera_lag: int = 0,
        action_atol: float = 0.0,
        max_replay_drift: float = 1e-3,
        decode_check=None,
    ):
        self._backend = backend
        self._caps = backend.capabilities
        self._actor = actor
        self._judge = judge
        self._store = store
        self._guard = guard if guard is not None else _NoopGuard()
        self._media = media
        self._replay_backend = replay_backend
        self._prefetch_margin = prefetch_margin_steps
        self._request_ttl_ticks = request_ttl_ticks
        self._starvation_timeout_s = float(starvation_timeout_s)
        self._max_replay_drift = float(max_replay_drift)

        self._arbiter = SlotArbiter(self._caps.max_slots)
        self._batcher = DynamicBatcher(
            actor,
            max_batch_size=max_actor_batch,
            max_wait_s=actor_coalesce_s,
        )
        self._verifier = AsyncVerifierPool(
            judge,
            store,
            workers=verifier_workers,
            max_camera_lag=max_camera_lag,
            action_atol=action_atol,
            decode_check=decode_check,
        )
        self._last_cam_digest: dict[int, str | None] = {i: None for i in range(self._caps.max_slots)}

    def _resolve_render_mode(self, requested: str) -> str:
        if requested == "verified_replay":
            if self._caps.supports_no_cam and (
                (self._replay_backend is not None and self._replay_backend.capabilities.deterministic_replay)
                or self._caps.deterministic_replay
            ):
                return "verified_replay"
            return "online"
        return requested

    def _effective_prefetch_lead(self) -> int:
        l99 = self._batcher.latency.quantile(0.99)
        return prefetch_lead(self._caps.control_hz, l99, self._prefetch_margin)

    def _drain_batcher(self) -> None:
        for reply in self._batcher.drain_replies():
            self._arbiter.accept_reply(reply)

    def _maybe_prefetch(self, active: Mapping[int, _SlotBuffer]) -> None:
        lead = self._effective_prefetch_lead()
        for slot, buf in active.items():
            if self._arbiter.queue_len(slot) <= lead and not self._arbiter.has_inflight(slot):
                req = self._arbiter.issue_request(
                    slot,
                    buf.last_obs,
                    ttl_ticks=self._request_ttl_ticks,
                )
                self._batcher.submit(req, block=True, timeout=0.5)

    def _ensure_actions(self, active: Mapping[int, _SlotBuffer]) -> tuple[dict[int, tuple[float, ...]], int, float]:
        """Collect one validated action per active slot; wait only on true starvation."""
        actions: dict[int, tuple[float, ...]] = {}
        starvation_ticks = 0
        starvation_s = 0.0
        self._drain_batcher()
        self._maybe_prefetch(active)

        missing = []
        for slot in active:
            act = self._arbiter.pop_action(slot)
            if act is not None:
                actions[slot] = act
            else:
                missing.append(slot)

        if not missing:
            return actions, 0, 0.0

        t_wait0 = time.monotonic()
        deadline = t_wait0 + self._starvation_timeout_s
        while missing:
            starvation_ticks += 1
            for slot in list(missing):
                if not self._arbiter.has_inflight(slot):
                    req = self._arbiter.issue_request(
                        slot,
                        active[slot].last_obs,
                        ttl_ticks=self._request_ttl_ticks,
                    )
                    self._batcher.submit(req, block=True, timeout=0.2)
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            replies = self._batcher.wait_for_reply(min(0.02, rem))
            for reply in replies:
                self._arbiter.accept_reply(reply)
            for slot in list(missing):
                act = self._arbiter.pop_action(slot)
                if act is not None:
                    actions[slot] = act
                    missing.remove(slot)
        starvation_s = max(0.0, time.monotonic() - t_wait0)
        return actions, starvation_ticks, starvation_s

    def _init_slot(self, slot: int, spec: EpisodeSpec, obs: StepObs, *, render: bool) -> _SlotBuffer:
        digest = verify_clean_reset(
            slot,
            spec,
            obs,
            self._caps,
            render=render,
            previous_camera_digest=self._last_cam_digest[slot],
        )
        if digest is not None:
            self._last_cam_digest[slot] = digest
        self._arbiter.reset_slot(slot, spec.episode_id, obs.state)
        self._guard.on_reset(slot, spec, obs)
        buf = _SlotBuffer(spec, obs)
        if render and self._media is not None and obs.cameras is not None:
            ct = obs.camera_tick if obs.camera_tick is not None else obs.tick
            self._media.submit(slot, spec.episode_id, obs.tick, obs.cameras, ct)
        return buf

    def _finalize_slot(
        self,
        slot: int,
        buf: _SlotBuffer,
        *,
        aborted: bool,
        render_mode: str,
        replay_candidates: list[tuple[EpisodeSpec, EpisodeRecord]],
    ) -> list[VerifyOutcome]:
        rev = self._arbiter.invalidate(slot)
        self._actor.invalidate(slot, buf.spec.episode_id, rev)
        use_media = render_mode == "online" and self._media is not None and bool(self._caps.camera_names)
        if aborted:
            if use_media:
                self._media.abort_episode(slot, buf.spec.episode_id)
            return [
                VerifyOutcome(
                    episode_id=buf.spec.episode_id,
                    passed=False,
                    errors=(f"guard_aborted:{buf.terminated_reason}",),
                    verdict=None,
                    receipt=None,
                    verify_s=0.0,
                )
            ]

        record = buf.to_record(
            slot,
            render_mode="none" if (render_mode == "verified_replay" or not self._caps.camera_names) else render_mode,
        )
        if render_mode == "verified_replay":
            verdict = self._judge.judge(record)
            if verdict.passed:
                replay_candidates.append((buf.spec, record))
                return []
            return [
                VerifyOutcome(
                    episode_id=buf.spec.episode_id,
                    passed=False,
                    errors=(f"pass1_screen_rejected:{verdict.reason}",),
                    verdict=verdict,
                    receipt=None,
                    verify_s=0.0,
                )
            ]

        manifest = None
        if use_media:
            try:
                manifest = self._media.finish_episode(slot, buf.spec.episode_id)
            except Exception as exc:
                return [
                    VerifyOutcome(
                        episode_id=buf.spec.episode_id,
                        passed=False,
                        errors=(f"media_failed:{exc}",),
                        verdict=None,
                        receipt=None,
                        verify_s=0.0,
                    )
                ]
        self._verifier.submit(record, manifest)
        return []

    def run(self, specs: Sequence[EpisodeSpec], *, render_mode: str = "online") -> PoolSummary:
        """Execute all specs on the resident pool and return full quality/speed metrics."""
        t_start = time.monotonic()
        pending = deque(specs)
        if not pending:
            return PoolSummary(
                wall_s=0.0,
                warm_s=0.0,
                episodes_attempted=0,
                episodes_qualified=0,
                episodes_rejected=0,
                episodes_early_stopped=0,
                ticks_executed=0,
                ticks_saved_by_guard=0,
                effective_qualified_per_s=0.0,
                used_partial_reset=self._caps.supports_partial_reset,
                effective_render_mode=self._resolve_render_mode(render_mode),
                starvation_ticks=0,
                starvation_s=0.0,
                replay_drift_rejections=0,
                verifier_cpu_s=0.0,
                arbiter_stats=self._arbiter.stats(),
                batcher_stats=self._batcher.stats(),
                outcomes=(),
            )

        eff_mode = self._resolve_render_mode(render_mode)
        online_render = eff_mode == "online"
        batch_coupled = self._caps.batch_coupled
        # Opus Q1/core invariant: GPU PhysX / batch-coupled solvers forbid partial
        # slot refill and per-slot early removal, which alter batch composition.
        use_partial = self._caps.supports_partial_reset and not batch_coupled
        max_slots = self._caps.max_slots

        direct_outcomes: list[VerifyOutcome] = []
        replay_candidates: list[tuple[EpisodeSpec, EpisodeRecord]] = []
        early_stopped = 0
        ticks_executed = 0
        ticks_saved = 0
        total_starv_ticks = 0
        total_starv_s = 0.0
        replay_drift_rejects = 0

        t_warm0 = time.monotonic()
        if use_partial:
            # Continuous Slot Refill: fill all slots once, then reset each slot as soon as it finishes.
            initial_assign: dict[int, EpisodeSpec] = {}
            for slot in range(max_slots):
                if not pending:
                    break
                initial_assign[slot] = pending.popleft()
            obs_map = self._backend.reset_all(initial_assign, render=online_render)
            active: dict[int, _SlotBuffer] = {
                s: self._init_slot(s, sp, obs_map[s], render=online_render) for s, sp in initial_assign.items()
            }
            while active:
                actions, st_ticks, st_s = self._ensure_actions(active)
                total_starv_ticks += st_ticks
                total_starv_s += st_s

                # Starved slots (e.g. actor disconnected permanently) abort cleanly instead of hanging.
                starved = [s for s in active if s not in actions]
                for slot in starved:
                    buf = active.pop(slot)
                    buf.terminated_reason = "actor_starvation"
                    early_stopped += 1
                    direct_outcomes.extend(
                        self._finalize_slot(slot, buf, aborted=True, render_mode=eff_mode, replay_candidates=replay_candidates)
                    )
                if not active:
                    break

                render_mask = set(active) if online_render else set()
                next_obs_map = self._backend.step(actions, render_mask=render_mask)
                ticks_executed += len(actions)

                finished_slots: list[tuple[int, bool]] = []
                for slot, cmd in actions.items():
                    buf = active[slot]
                    obs = next_obs_map[slot]
                    buf.record_step(cmd, obs)
                    self._arbiter.advance_tick(slot, obs.tick, obs.state)
                    if online_render and self._media is not None and obs.cameras is not None:
                        ct = obs.camera_tick if obs.camera_tick is not None else obs.tick
                        self._media.submit(slot, buf.spec.episode_id, obs.tick, obs.cameras, ct)

                    decision = self._guard.check(slot, buf.spec, obs)
                    if decision.action == "abort":
                        buf.terminated_reason = decision.reason or "guard_abort"
                        early_stopped += 1
                        ticks_saved += max(0, buf.spec.max_steps - obs.tick)
                        finished_slots.append((slot, True))
                    elif decision.action == "succeed":
                        buf.terminated_reason = decision.reason or "guard_succeed"
                        finished_slots.append((slot, False))
                    elif obs.done or obs.tick >= buf.spec.max_steps:
                        buf.terminated_reason = "done" if obs.done else "max_steps"
                        finished_slots.append((slot, False))

                refill_assign: dict[int, EpisodeSpec] = {}
                for slot, aborted in finished_slots:
                    buf = active.pop(slot)
                    direct_outcomes.extend(
                        self._finalize_slot(slot, buf, aborted=aborted, render_mode=eff_mode, replay_candidates=replay_candidates)
                    )
                    if pending:
                        refill_assign[slot] = pending.popleft()
                if refill_assign:
                    refill_obs = self._backend.reset_slots(refill_assign, render=online_render)
                    for slot, sp in refill_assign.items():
                        active[slot] = self._init_slot(slot, sp, refill_obs[slot], render=online_render)
        else:
            # Automatic fallback when backend lacks partial_reset OR is batch_coupled:
            # resident multi-batch; if batch_coupled=True, keep full cohort locked
            # together synchronously until every slot terminates (zero batch mutation).
            while pending:
                batch_assign: dict[int, EpisodeSpec] = {}
                for slot in range(max_slots):
                    if not pending:
                        break
                    batch_assign[slot] = pending.popleft()
                obs_map = self._backend.reset_all(batch_assign, render=online_render)
                active = {
                    s: self._init_slot(s, sp, obs_map[s], render=online_render) for s, sp in batch_assign.items()
                }
                coupled_done: dict[int, bool] = {}
                last_cmd_by_slot: dict[int, tuple[float, ...]] = {}
                while active:
                    if batch_coupled:
                        live_subset = {s: b for s, b in active.items() if s not in coupled_done}
                        if not live_subset:
                            break
                        live_actions, st_ticks, st_s = self._ensure_actions(live_subset)
                        total_starv_ticks += st_ticks
                        total_starv_s += st_s
                        for slot in [s for s in live_subset if s not in live_actions]:
                            active[slot].terminated_reason = "actor_starvation"
                            early_stopped += 1
                            coupled_done[slot] = True
                        if len(coupled_done) == len(active):
                            break
                        # Keep full cohort composition intact in backend.step().
                        actions = {}
                        for slot in active:
                            if slot in live_actions:
                                actions[slot] = live_actions[slot]
                                last_cmd_by_slot[slot] = live_actions[slot]
                            else:
                                actions[slot] = last_cmd_by_slot.get(slot, active[slot].last_obs.state)
                        render_mask = set(active) if online_render else set()
                        next_obs_map = self._backend.step(actions, render_mask=render_mask)
                        ticks_executed += len(actions)
                        for slot, cmd in actions.items():
                            if slot in coupled_done:
                                continue
                            buf = active[slot]
                            obs = next_obs_map[slot]
                            buf.record_step(cmd, obs)
                            self._arbiter.advance_tick(slot, obs.tick, obs.state)
                            if online_render and self._media is not None and obs.cameras is not None:
                                ct = obs.camera_tick if obs.camera_tick is not None else obs.tick
                                self._media.submit(slot, buf.spec.episode_id, obs.tick, obs.cameras, ct)
                            # In batch_coupled mode, honor terminal done/max_steps and fatal non-finite only.
                            if obs.done or obs.tick >= buf.spec.max_steps:
                                buf.terminated_reason = "done" if obs.done else "max_steps"
                                coupled_done[slot] = False
                        if len(coupled_done) == len(active):
                            for slot, buf in list(active.items()):
                                aborted = coupled_done[slot]
                                direct_outcomes.extend(
                                    self._finalize_slot(
                                        slot,
                                        buf,
                                        aborted=aborted,
                                        render_mode=eff_mode,
                                        replay_candidates=replay_candidates,
                                    )
                                )
                            active.clear()
                        continue

                    actions, st_ticks, st_s = self._ensure_actions(active)
                    total_starv_ticks += st_ticks
                    total_starv_s += st_s
                    for slot in [s for s in active if s not in actions]:
                        buf = active.pop(slot)
                        buf.terminated_reason = "actor_starvation"
                        early_stopped += 1
                        direct_outcomes.extend(
                            self._finalize_slot(slot, buf, aborted=True, render_mode=eff_mode, replay_candidates=replay_candidates)
                        )
                    if not active:
                        break
                    render_mask = set(active) if online_render else set()
                    next_obs_map = self._backend.step(actions, render_mask=render_mask)
                    ticks_executed += len(actions)
                    for slot, cmd in actions.items():
                        buf = active[slot]
                        obs = next_obs_map[slot]
                        buf.record_step(cmd, obs)
                        self._arbiter.advance_tick(slot, obs.tick, obs.state)
                        if online_render and self._media is not None and obs.cameras is not None:
                            ct = obs.camera_tick if obs.camera_tick is not None else obs.tick
                            self._media.submit(slot, buf.spec.episode_id, obs.tick, obs.cameras, ct)
                        decision = self._guard.check(slot, buf.spec, obs)
                        if decision.action == "abort":
                            buf.terminated_reason = decision.reason or "guard_abort"
                            early_stopped += 1
                            ticks_saved += max(0, buf.spec.max_steps - obs.tick)
                            active.pop(slot)
                            direct_outcomes.extend(
                                self._finalize_slot(slot, buf, aborted=True, render_mode=eff_mode, replay_candidates=replay_candidates)
                            )
                        elif decision.action == "succeed" or obs.done or obs.tick >= buf.spec.max_steps:
                            buf.terminated_reason = (
                                decision.reason or "guard_succeed"
                                if decision.action == "succeed"
                                else ("done" if obs.done else "max_steps")
                            )
                            active.pop(slot)
                            direct_outcomes.extend(
                                self._finalize_slot(slot, buf, aborted=False, render_mode=eff_mode, replay_candidates=replay_candidates)
                            )

        # Pass 2 for verified_replay mode: render ONLY pass-1 winners with strict drift & judge gate.
        if eff_mode == "verified_replay" and replay_candidates:
            r_backend = self._replay_backend if self._replay_backend is not None else self._backend
            runner = VerifiedReplayRunner(
                r_backend,
                self._judge,
                self._media,
                max_state_drift=self._max_replay_drift,
            )
            for spec, p1_rec in replay_candidates:
                res = runner.replay_and_render(spec, p1_rec, slot=0)
                if res.accepted and res.record is not None:
                    self._verifier.submit(res.record, res.media, precomputed_verdict=res.pass2_verdict)
                else:
                    direct_outcomes.append(
                        VerifyOutcome(
                            episode_id=spec.episode_id,
                            passed=False,
                            errors=(res.reason or "replay_rejected",),
                            verdict=res.pass2_verdict,
                            receipt=None,
                            verify_s=0.0,
                        )
                    )
            replay_drift_rejects = runner.drift_rejected

        all_outcomes = list(direct_outcomes) + self._verifier.drain()
        wall_s = max(1e-9, time.monotonic() - t_start)
        warm_s = max(1e-9, time.monotonic() - t_warm0)
        qualified = sum(1 for o in all_outcomes if o.passed)
        rejected = len(all_outcomes) - qualified
        return PoolSummary(
            wall_s=wall_s,
            warm_s=warm_s,
            episodes_attempted=len(specs),
            episodes_qualified=qualified,
            episodes_rejected=rejected,
            episodes_early_stopped=early_stopped,
            ticks_executed=ticks_executed,
            ticks_saved_by_guard=ticks_saved,
            effective_qualified_per_s=qualified / wall_s,
            used_partial_reset=use_partial,
            effective_render_mode=eff_mode,
            starvation_ticks=total_starv_ticks,
            starvation_s=total_starv_s,
            replay_drift_rejections=replay_drift_rejects,
            verifier_cpu_s=self._verifier.total_verify_s,
            arbiter_stats=self._arbiter.stats(),
            batcher_stats=self._batcher.stats(),
            outcomes=tuple(all_outcomes),
        )

    def close(self) -> None:
        self._batcher.close()
        self._verifier.close()
        if self._media is not None:
            self._media.close()
        self._actor.close()
        self._backend.close()
        if self._replay_backend is not None and self._replay_backend is not self._backend:
            self._replay_backend.close()
        self._store.close()
