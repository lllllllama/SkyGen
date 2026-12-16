"""Multi-process co-resident simulator pool with shared coalescing actor broker.

Enables K resident simulator processes on one physical GPU to share ONE policy
/ actor instance via a coalescing cross-process DynamicBatcher, lifting low
single-process GPU utilization without duplicating model weights in VRAM.
"""
from dataclasses import dataclass
import multiprocessing as mp
import queue
import threading
import time
from typing import Any, Callable, Sequence

from .async_bus import ActionReply, ActionRequest, DynamicBatcher
from .backend import EpisodeSpec
from .media_pipeline import VerifyOutcome
from .pool import PoolSummary


def _is_pos_int(value):
    return type(value) is int and value >= 1


class _IPCActorProxy:
    """Worker-side Actor proxy forwarding ActionRequests to the parent SharedActorBroker."""

    def __init__(self, worker_id: int, req_q, reply_q):
        self._worker_id = worker_id
        self._req_q = req_q
        self._reply_q = reply_q
        self._pending: dict[int, ActionReply] = {}

    def request_batch(self, requests: Sequence[ActionRequest]) -> list[ActionReply]:
        want_ids = [r.request_id for r in requests]
        self._req_q.put((self._worker_id, list(requests)))
        out = []
        for req_id in want_ids:
            while req_id not in self._pending:
                msg = self._reply_q.get()
                if isinstance(msg, list):
                    for rep in msg:
                        self._pending[rep.request_id] = rep
                else:
                    self._pending[msg.request_id] = msg
            out.append(self._pending.pop(req_id))
        return out

    def invalidate(self, slot: int, episode_id: str, rev: int) -> None:
        return None

    def close(self) -> None:
        return None


class SharedActorBroker:
    """Parent-process coalescing broker serving K simulator processes with ONE Actor."""

    def __init__(
        self,
        actor,
        req_q,
        reply_queues: dict[int, Any],
        *,
        max_batch_size: int = 32,
        max_wait_s: float = 0.003,
        batch_coupled: bool = False,
    ):
        self._actor = actor
        self._req_q = req_q
        self._reply_queues = reply_queues
        self._batch_coupled = bool(batch_coupled)
        self._batcher = None if self._batch_coupled else DynamicBatcher(actor, max_batch_size=max_batch_size, max_wait_s=max_wait_s)
        self._stop = threading.Event()
        self._owners: dict[int, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self._seq = 1
        self._coupled_batches = 0
        self._coupled_requests = 0
        self._in_thread = threading.Thread(target=self._pump_in, name="skygen-broker-in", daemon=True)
        self._out_thread = None if self._batch_coupled else threading.Thread(target=self._pump_out, name="skygen-broker-out", daemon=True)
        self._in_thread.start()
        if self._out_thread is not None:
            self._out_thread.start()

    def _pump_in(self):
        while not self._stop.is_set():
            try:
                item = self._req_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            worker_id, reqs = item
            if self._batch_coupled:
                # Never merge across clients/cohorts: execute each worker's intact batch atomically.
                t0 = time.monotonic()
                try:
                    replies = list(self._actor.request_batch(reqs))
                except Exception as exc:
                    lat = time.monotonic() - t0
                    replies = [
                        ActionReply(
                            slot=r.slot,
                            episode_id=r.episode_id,
                            rev=r.rev,
                            request_id=r.request_id,
                            observed_tick=r.observed_tick,
                            expires_tick=r.expires_tick,
                            prefix_hash=r.prefix_hash,
                            start_tick=r.observed_tick,
                            actions=(),
                            latency_s=lat,
                            error=f"{type(exc).__name__}: {exc}",
                        )
                        for r in reqs
                    ]
                with self._lock:
                    self._coupled_batches += 1
                    self._coupled_requests += len(reqs)
                self._reply_queues[worker_id].put(replies)
                continue
            for req in reqs:
                with self._lock:
                    global_id = self._seq
                    self._seq += 1
                    self._owners[global_id] = (worker_id, req.request_id)
                wrapped = ActionRequest(
                    slot=req.slot,
                    episode_id=req.episode_id,
                    rev=req.rev,
                    request_id=global_id,
                    observed_tick=req.observed_tick,
                    expires_tick=req.expires_tick,
                    prefix_hash=req.prefix_hash,
                    obs_payload=req.obs_payload,
                    created_mono=req.created_mono,
                )
                self._batcher.submit(wrapped, block=True, timeout=1.0)

    def _pump_out(self):
        while not self._stop.is_set():
            replies = self._batcher.wait_for_reply(0.05)
            if not replies:
                continue
            by_worker: dict[int, list[ActionReply]] = {}
            for rep in replies:
                with self._lock:
                    owner = self._owners.pop(rep.request_id, None)
                if owner is None:
                    continue
                worker_id, orig_req_id = owner
                unwrapped = ActionReply(
                    slot=rep.slot,
                    episode_id=rep.episode_id,
                    rev=rep.rev,
                    request_id=orig_req_id,
                    observed_tick=rep.observed_tick,
                    expires_tick=rep.expires_tick,
                    prefix_hash=rep.prefix_hash,
                    start_tick=rep.start_tick,
                    actions=rep.actions,
                    latency_s=rep.latency_s,
                    error=rep.error,
                )
                by_worker.setdefault(worker_id, []).append(unwrapped)
            for wid, batch in by_worker.items():
                self._reply_queues[wid].put(batch)

    def stats(self) -> dict[str, Any]:
        if self._batch_coupled:
            with self._lock:
                return {
                    "batch_coupled": True,
                    "batches_dispatched": self._coupled_batches,
                    "requests_dispatched": self._coupled_requests,
                }
        return self._batcher.stats()

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self._req_q.put_nowait(None)
        except Exception:
            pass
        self._in_thread.join(timeout=2.0)
        if self._batcher is not None:
            self._batcher.close()
        if self._out_thread is not None:
            self._out_thread.join(timeout=2.0)


def _worker_main(worker_id: int, worker_fn, specs: list[EpisodeSpec], req_q, reply_q, result_q, worker_kwargs: dict):
    t0 = time.monotonic()
    actor_proxy = _IPCActorProxy(worker_id, req_q, reply_q)
    try:
        summary = worker_fn(worker_id, specs, actor_proxy, **worker_kwargs)
        result_q.put(("ok", worker_id, summary, time.monotonic() - t0))
    except Exception as exc:
        import traceback
        result_q.put(("err", worker_id, f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}", time.monotonic() - t0))


@dataclass(frozen=True)
class MultiProcessSummary:
    """Aggregated summary across K co-resident simulator processes."""

    num_procs: int
    wall_s: float
    episodes_attempted: int
    episodes_qualified: int
    episodes_rejected: int
    episodes_early_stopped: int
    ticks_executed: int
    ticks_saved_by_guard: int
    effective_qualified_per_s: float
    broker_stats: dict[str, Any]
    worker_summaries: tuple[PoolSummary, ...]
    outcomes: tuple[VerifyOutcome, ...]


def run_multiprocess_pool(
    specs: Sequence[EpisodeSpec],
    *,
    num_procs: int,
    actor,
    worker_fn: Callable[..., PoolSummary],
    worker_kwargs: dict[str, Any] | None = None,
    broker_max_batch: int = 32,
    broker_coalesce_s: float = 0.003,
    batch_coupled: bool = False,
) -> MultiProcessSummary:
    """Shard specs across K concurrent simulator processes sharing ONE Actor via SharedActorBroker."""
    if not _is_pos_int(num_procs):
        raise ValueError(f"num_procs must be positive int, got {num_procs!r}")
    spec_list = list(specs)
    if not spec_list:
        raise ValueError("specs must not be empty")
    k = min(num_procs, len(spec_list))
    shards: list[list[EpisodeSpec]] = [[] for _ in range(k)]
    for idx, sp in enumerate(spec_list):
        shards[idx % k].append(sp)

    ctx = mp.get_context("spawn")
    req_q = ctx.Queue(maxsize=max(64, k * 32))
    reply_queues = {wid: ctx.Queue() for wid in range(k)}
    result_q = ctx.Queue()

    broker = SharedActorBroker(
        actor,
        req_q,
        reply_queues,
        max_batch_size=broker_max_batch,
        max_wait_s=broker_coalesce_s,
        batch_coupled=batch_coupled,
    )
    t0 = time.monotonic()
    procs = [
        ctx.Process(
            target=_worker_main,
            args=(wid, worker_fn, shards[wid], req_q, reply_queues[wid], result_q, dict(worker_kwargs or {})),
            daemon=True,
        )
        for wid in range(k)
    ]
    try:
        for p in procs:
            p.start()
        worker_results: dict[int, PoolSummary] = {}
        errors = []
        for _ in range(k):
            status, wid, payload, _dt = result_q.get()
            if status == "ok":
                worker_results[wid] = payload
            else:
                errors.append(f"worker {wid}: {payload}")
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
        if errors:
            raise RuntimeError("MultiProcessPool worker failure:\n" + "\n".join(errors))
    finally:
        broker.close()

    wall_s = max(1e-9, time.monotonic() - t0)
    ordered = tuple(worker_results[i] for i in range(k))
    outcomes = tuple(o for s in ordered for o in s.outcomes)
    # Guard against duplicate episode_ids across workers.
    ep_ids = [o.episode_id for o in outcomes]
    if len(set(ep_ids)) != len(ep_ids):
        raise RuntimeError("Duplicate episode_id across multiprocess workers")
    qualified = sum(s.episodes_qualified for s in ordered)
    return MultiProcessSummary(
        num_procs=k,
        wall_s=wall_s,
        episodes_attempted=len(spec_list),
        episodes_qualified=qualified,
        episodes_rejected=sum(s.episodes_rejected for s in ordered),
        episodes_early_stopped=sum(s.episodes_early_stopped for s in ordered),
        ticks_executed=sum(s.ticks_executed for s in ordered),
        ticks_saved_by_guard=sum(s.ticks_saved_by_guard for s in ordered),
        effective_qualified_per_s=qualified / wall_s,
        broker_stats=broker.stats(),
        worker_summaries=ordered,
        outcomes=outcomes,
    )
