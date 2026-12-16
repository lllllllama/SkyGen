"""Three-clock asynchronous action bus, strict slot arbiter, and dynamic batcher.

Implements:
- SlotArbiter: strict (episode_id, rev, request_id, observed_tick, expires_tick,
  prefix_hash) validation so late, out-of-order, cross-episode, or prefix-drifted
  actor replies can never contaminate robot control or training labels.
- Predictive prefetch horizon ceil(r * L99) + m (Robodive + RTC style).
- DynamicBatcher: non-blocking coalescing batcher decoupling slow policy/actor
  inference from the fast physics clock.
- SharedMemoryRing: pure-stdlib bounded shared-memory ring buffer with explicit
  backpressure for cross-process zero-copy frame/observation handoff.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import math
from multiprocessing import shared_memory
import queue
import struct
import threading
import time
from typing import Any, Callable, Sequence


def _is_int(value):
    return type(value) is int


def _is_finite(value, *, positive=False):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return ok and (value > 0.0 if positive else value >= 0.0)


def state_prefix_hash(prefix_hash: str, tick: int, state: Sequence[float]) -> str:
    """Deterministic rolling hash binding a control prefix to observed states."""
    h = hashlib.sha256()
    h.update(prefix_hash.encode("ascii"))
    h.update(struct.pack("<I", tick))
    for v in state:
        h.update(struct.pack("<d", float(v)))
    return h.hexdigest()[:16]


def prefetch_lead(control_hz: float, latency_p99_s: float, margin_steps: int = 1) -> int:
    """Compute predictive prefetch lead ceil(r * L99) + m in control ticks."""
    if not _is_finite(control_hz, positive=True):
        raise ValueError(f"control_hz must be finite > 0, got {control_hz!r}")
    if not _is_finite(latency_p99_s, positive=False):
        raise ValueError(f"latency_p99_s must be finite >= 0, got {latency_p99_s!r}")
    if not _is_int(margin_steps) or margin_steps < 0:
        raise ValueError(f"margin_steps must be int >= 0, got {margin_steps!r}")
    return int(math.ceil(control_hz * latency_p99_s)) + margin_steps


class LatencyTracker:
    """Bounded rolling latency window for online L50 / L95 / L99 estimation."""

    def __init__(self, maxlen: int = 256, initial_s: float = 0.0):
        if not _is_int(maxlen) or maxlen < 1:
            raise ValueError("maxlen must be positive int")
        if not _is_finite(initial_s, positive=False):
            raise ValueError("initial_s must be finite >= 0")
        self._samples = deque(maxlen=maxlen)
        self._initial_s = float(initial_s)

    def observe(self, latency_s: float) -> None:
        if _is_finite(latency_s, positive=False):
            self._samples.append(float(latency_s))

    def quantile(self, q: float) -> float:
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        if not self._samples:
            return self._initial_s
        ordered = sorted(self._samples)
        idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered))) - 1))
        return ordered[idx]

    def summary(self) -> dict[str, float]:
        return dict(
            count=len(self._samples),
            p50_s=self.quantile(0.50),
            p95_s=self.quantile(0.95),
            p99_s=self.quantile(0.99),
        )


@dataclass(frozen=True)
class ActionRequest:
    """Versioned, deadline-bounded action request emitted by a simulator slot."""

    slot: int
    episode_id: str
    rev: int
    request_id: int
    observed_tick: int
    expires_tick: int
    prefix_hash: str
    obs_payload: Any
    created_mono: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class ActionReply:
    """Versioned action chunk returned by an Actor."""

    slot: int
    episode_id: str
    rev: int
    request_id: int
    observed_tick: int
    expires_tick: int
    prefix_hash: str
    start_tick: int
    actions: tuple[tuple[float, ...], ...]
    latency_s: float = 0.0
    error: str | None = None


class _SlotState:
    __slots__ = (
        "slot",
        "episode_id",
        "rev",
        "current_tick",
        "prefix_hash",
        "pending_requests",
        "last_committed_request_id",
        "action_queue",
        "queue_start_tick",
    )

    def __init__(self, slot: int):
        self.slot = slot
        self.episode_id = ""
        self.rev = 0
        self.current_tick = 0
        self.prefix_hash = ""
        self.pending_requests: dict[int, tuple[int, int, str]] = {}
        self.last_committed_request_id = 0
        self.action_queue: deque[tuple[float, ...]] = deque()
        self.queue_start_tick = 0


class SlotArbiter:
    """Per-slot strict version, freshness, order, and prefix-hash arbiter.

    Guarantees that late, out-of-order, cross-episode, or prefix-drifted replies
    are dropped cleanly and never enter the action queue.
    """

    def __init__(self, num_slots: int, *, require_exact_prefix: bool = False):
        if not _is_int(num_slots) or num_slots < 1:
            raise ValueError("num_slots must be positive int")
        self._slots = {i: _SlotState(i) for i in range(num_slots)}
        self._next_request_id = 1
        self._require_exact_prefix = bool(require_exact_prefix)
        self.accepted = 0
        self.dropped = Counter()

    def _get(self, slot: int) -> _SlotState:
        if slot not in self._slots:
            raise ValueError(f"Unknown slot {slot!r}")
        return self._slots[slot]

    def reset_slot(self, slot: int, episode_id: str, initial_state: Sequence[float]) -> int:
        """Bind a slot to a new episode and bump rev to invalidate all in-flight replies."""
        st = self._get(slot)
        st.rev += 1
        st.episode_id = str(episode_id)
        st.current_tick = 0
        st.prefix_hash = state_prefix_hash("init", 0, initial_state)
        st.pending_requests.clear()
        st.last_committed_request_id = 0
        st.action_queue.clear()
        st.queue_start_tick = 0
        return st.rev

    def invalidate(self, slot: int) -> int:
        """Invalidate queued actions and in-flight requests on guard trigger or replan."""
        st = self._get(slot)
        st.rev += 1
        st.pending_requests.clear()
        st.action_queue.clear()
        st.queue_start_tick = st.current_tick
        return st.rev

    def advance_tick(self, slot: int, new_tick: int, state: Sequence[float]) -> str:
        """Advance slot tick after a physics step and update rolling prefix hash."""
        st = self._get(slot)
        if not _is_int(new_tick) or new_tick != st.current_tick + 1:
            raise ValueError(f"Non-consecutive tick on slot {slot}: {new_tick} after {st.current_tick}")
        st.current_tick = new_tick
        st.prefix_hash = state_prefix_hash(st.prefix_hash, new_tick, state)
        # Drop expired pending requests eagerly.
        for req_id in [k for k, (_, exp, _) in st.pending_requests.items() if exp < new_tick]:
            del st.pending_requests[req_id]
        # Discard any queued actions targeting past ticks.
        while st.action_queue and st.queue_start_tick < new_tick:
            st.action_queue.popleft()
            st.queue_start_tick += 1
        if not st.action_queue:
            st.queue_start_tick = new_tick
        return st.prefix_hash

    def rev_of(self, slot: int) -> int:
        return self._get(slot).rev

    def tick_of(self, slot: int) -> int:
        return self._get(slot).current_tick

    def queue_len(self, slot: int) -> int:
        return len(self._get(slot).action_queue)

    def has_inflight(self, slot: int) -> bool:
        return bool(self._get(slot).pending_requests)

    def pop_action(self, slot: int) -> tuple[float, ...] | None:
        st = self._get(slot)
        while st.action_queue and st.queue_start_tick < st.current_tick:
            st.action_queue.popleft()
            st.queue_start_tick += 1
        if not st.action_queue or st.queue_start_tick != st.current_tick:
            return None
        act = st.action_queue.popleft()
        st.queue_start_tick += 1
        return act

    def issue_request(
        self,
        slot: int,
        obs_payload: Any,
        *,
        ttl_ticks: int,
        prefix_hash: str | None = None,
    ) -> ActionRequest:
        if not _is_int(ttl_ticks) or ttl_ticks < 0:
            raise ValueError(f"ttl_ticks must be int >= 0, got {ttl_ticks!r}")
        st = self._get(slot)
        req_id = self._next_request_id
        self._next_request_id += 1
        ph = st.prefix_hash if prefix_hash is None else str(prefix_hash)
        expires = st.current_tick + ttl_ticks
        st.pending_requests[req_id] = (st.current_tick, expires, ph)
        return ActionRequest(
            slot=slot,
            episode_id=st.episode_id,
            rev=st.rev,
            request_id=req_id,
            observed_tick=st.current_tick,
            expires_tick=expires,
            prefix_hash=ph,
            obs_payload=obs_payload,
        )

    def accept_reply(self, reply: ActionReply) -> tuple[bool, str]:
        """Validate reply strictly and splice valid future actions into the slot queue."""
        if reply.slot not in self._slots:
            self.dropped["unknown_slot"] += 1
            return False, "unknown_slot"
        st = self._slots[reply.slot]
        if reply.error:
            st.pending_requests.pop(reply.request_id, None)
            self.dropped["actor_error"] += 1
            return False, "actor_error"
        if reply.episode_id != st.episode_id:
            self.dropped["cross_episode"] += 1
            return False, "cross_episode"
        if reply.rev != st.rev:
            self.dropped["stale_rev"] += 1
            return False, "stale_rev"
        if reply.request_id <= st.last_committed_request_id:
            self.dropped["out_of_order"] += 1
            return False, "out_of_order"
        pending = st.pending_requests.pop(reply.request_id, None)
        if pending is None:
            self.dropped["unknown_or_expired_request"] += 1
            return False, "unknown_or_expired_request"
        req_obs_tick, req_expires, req_prefix = pending
        if reply.observed_tick != req_obs_tick or reply.expires_tick != req_expires:
            self.dropped["header_mismatch"] += 1
            return False, "header_mismatch"
        if reply.observed_tick > st.current_tick:
            self.dropped["future_tick"] += 1
            return False, "future_tick"
        if st.current_tick > reply.expires_tick:
            self.dropped["expired"] += 1
            return False, "expired"
        if reply.prefix_hash != req_prefix:
            self.dropped["prefix_drift"] += 1
            return False, "prefix_drift"
        if self._require_exact_prefix and reply.prefix_hash != st.prefix_hash:
            self.dropped["prefix_drift"] += 1
            return False, "prefix_drift"
        if not reply.actions or not _is_int(reply.start_tick):
            self.dropped["empty_chunk"] += 1
            return False, "empty_chunk"

        # Splice only actions from current_tick onward (prevents overwriting past steps).
        offset = st.current_tick - reply.start_tick
        if offset < 0:
            self.dropped["future_start_tick"] += 1
            return False, "future_start_tick"
        if offset >= len(reply.actions):
            self.dropped["obsolete_chunk"] += 1
            return False, "obsolete_chunk"

        tail = [tuple(float(v) for v in a) for a in reply.actions[offset:]]
        for act in tail:
            if not act or any(not math.isfinite(v) for v in act):
                self.dropped["invalid_action"] += 1
                return False, "invalid_action"

        st.action_queue = deque(tail)
        st.queue_start_tick = st.current_tick
        st.last_committed_request_id = reply.request_id
        # Drop any older pending requests superseded by this newer reply.
        for old_id in [k for k in st.pending_requests if k < reply.request_id]:
            del st.pending_requests[old_id]
        self.accepted += 1
        return True, "ok"

    def stats(self) -> dict[str, Any]:
        return dict(accepted=self.accepted, dropped=dict(self.dropped))


class DynamicBatcher:
    """Coalescing async actor batcher decoupling slow inference from physics."""

    def __init__(
        self,
        actor,
        *,
        max_batch_size: int = 16,
        max_wait_s: float = 0.002,
        max_queue: int = 256,
    ):
        if not _is_int(max_batch_size) or max_batch_size < 1:
            raise ValueError("max_batch_size must be positive int")
        if not _is_finite(max_wait_s, positive=False):
            raise ValueError("max_wait_s must be finite >= 0")
        if not _is_int(max_queue) or max_queue < 1:
            raise ValueError("max_queue must be positive int")
        self._actor = actor
        self._max_batch = max_batch_size
        self._max_wait_s = float(max_wait_s)
        self._in_q: queue.Queue[ActionRequest | None] = queue.Queue(maxsize=max_queue)
        self._out_q: queue.Queue[ActionReply] = queue.Queue()
        self._stop = threading.Event()
        self.batches_dispatched = 0
        self.requests_dispatched = 0
        self.actor_errors = 0
        self.latency = LatencyTracker()
        self._thread = threading.Thread(target=self._run, name="skygen-batcher", daemon=True)
        self._thread.start()

    def submit(self, request: ActionRequest, *, block: bool = False, timeout: float = 0.0) -> bool:
        if self._stop.is_set():
            return False
        try:
            self._in_q.put(request, block=block, timeout=timeout)
            return True
        except queue.Full:
            return False

    def drain_replies(self, *, max_items: int = 1024) -> list[ActionReply]:
        out = []
        for _ in range(max_items):
            try:
                out.append(self._out_q.get_nowait())
            except queue.Empty:
                break
        return out

    def wait_for_reply(self, timeout_s: float) -> list[ActionReply]:
        """Block briefly until at least one reply arrives (used only on slot starvation)."""
        out = self.drain_replies()
        if out or timeout_s <= 0:
            return out
        try:
            out.append(self._out_q.get(timeout=timeout_s))
        except queue.Empty:
            return out
        out.extend(self.drain_replies())
        return out

    def _run(self):
        while not self._stop.is_set():
            try:
                first = self._in_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if first is None:
                break
            batch = [first]
            deadline = time.monotonic() + self._max_wait_s
            while len(batch) < self._max_batch:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._in_q.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop.set()
                    break
                batch.append(nxt)

            t0 = time.monotonic()
            self.batches_dispatched += 1
            self.requests_dispatched += len(batch)
            try:
                replies = list(self._actor.request_batch(batch))
                dt = time.monotonic() - t0
                if len(replies) != len(batch):
                    raise RuntimeError(f"Actor returned {len(replies)} replies for {len(batch)} requests")
                self.latency.observe(dt)
                for reply in replies:
                    self._out_q.put(reply)
            except Exception as exc:
                self.actor_errors += 1
                dt = time.monotonic() - t0
                err_msg = f"{type(exc).__name__}: {exc}"
                for req in batch:
                    self._out_q.put(
                        ActionReply(
                            slot=req.slot,
                            episode_id=req.episode_id,
                            rev=req.rev,
                            request_id=req.request_id,
                            observed_tick=req.observed_tick,
                            expires_tick=req.expires_tick,
                            prefix_hash=req.prefix_hash,
                            start_tick=req.observed_tick,
                            actions=(),
                            latency_s=dt,
                            error=err_msg,
                        )
                    )

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        try:
            self._in_q.put_nowait(None)
        except queue.Full:
            pass
        self._thread.join(timeout=2.0)

    def stats(self) -> dict[str, Any]:
        return dict(
            batches_dispatched=self.batches_dispatched,
            requests_dispatched=self.requests_dispatched,
            actor_errors=self.actor_errors,
            mean_batch_size=(self.requests_dispatched / self.batches_dispatched) if self.batches_dispatched else 0.0,
            latency=self.latency.summary(),
        )


class SharedMemoryRing:
    """Bounded zero-copy shared-memory byte ring with explicit backpressure.

    Layout per slot: 4-byte uint32 payload length + raw bytes up to `slot_bytes`.
    Never drops entries silently; blocks on `put` when full until space frees
    or raises TimeoutError.
    """

    def __init__(self, *, capacity: int, slot_bytes: int):
        if not _is_int(capacity) or capacity < 1:
            raise ValueError("capacity must be positive int")
        if not _is_int(slot_bytes) or slot_bytes < 1:
            raise ValueError("slot_bytes must be positive int")
        self.capacity = capacity
        self.slot_bytes = slot_bytes
        self._stride = 4 + slot_bytes
        self._shm = shared_memory.SharedMemory(create=True, size=self.capacity * self._stride)
        self._lock = threading.Lock()
        self._not_full = threading.Condition(self._lock)
        self._not_empty = threading.Condition(self._lock)
        self._head = 0
        self._tail = 0
        self._count = 0
        self._closed = False
        self.backpressure_wait_s = 0.0

    @property
    def name(self) -> str:
        return self._shm.name

    def put(self, payload: bytes, *, timeout: float | None = None) -> int:
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise TypeError("payload must be bytes-like")
        n = len(payload)
        if n > self.slot_bytes:
            raise ValueError(f"payload size {n} exceeds slot_bytes {self.slot_bytes}")
        t0 = time.monotonic()
        with self._not_full:
            while self._count == self.capacity and not self._closed:
                if not self._not_full.wait(timeout=timeout):
                    raise TimeoutError("SharedMemoryRing put timed out under backpressure")
            if self._closed:
                raise RuntimeError("SharedMemoryRing is closed")
            idx = self._tail
            off = idx * self._stride
            struct.pack_into("<I", self._shm.buf, off, n)
            self._shm.buf[off + 4 : off + 4 + n] = payload
            self._tail = (self._tail + 1) % self.capacity
            self._count += 1
            self.backpressure_wait_s += max(0.0, time.monotonic() - t0)
            self._not_empty.notify()
            return idx

    def get(self, *, timeout: float | None = None) -> bytes | None:
        with self._not_empty:
            while self._count == 0 and not self._closed:
                if not self._not_empty.wait(timeout=timeout):
                    raise TimeoutError("SharedMemoryRing get timed out")
            if self._count == 0 and self._closed:
                return None
            idx = self._head
            off = idx * self._stride
            (n,) = struct.unpack_from("<I", self._shm.buf, off)
            data = bytes(self._shm.buf[off + 4 : off + 4 + n])
            self._head = (self._head + 1) % self.capacity
            self._count -= 1
            self._not_full.notify()
            return data

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._not_full.notify_all()
            self._not_empty.notify_all()
        try:
            self._shm.close()
        finally:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass
