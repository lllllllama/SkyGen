"""Phase-Staggered Full-Duplex & Zero-Padding Coalescing Broker for Multi-Worker GPU Simulators.

Eliminates two structural utilization losses in coupled GPU-physics + VLA/VLM data generation:
1. **Lockstep Sawtooth Idling**: When `K` independent simulator workers run in lockstep against
   a shared GPU policy server, they alternate between idle-inference and idle-simulation.
   `PhaseStaggerPlan` computes wall-clock startup offsets (`w * cycle_s / K`) that interleave
   simulation stepping with GPU inference WITHOUT altering per-episode frame indices or physics.
2. **Sequential `B=1` Forward Passes**: Many VLM / high-level planner / keyframe-selector paths
   run variable-length prompts sequentially at `B=1`. `ZeroPaddingBucketer` partitions requests
   by exact shape signature (zero padding overhead or positional drift) and restores caller
   order, while `CoalescingBatchBroker` merges concurrent multi-worker batches arriving within
   a bounded `max_wait_ms` window into unified GPU calls.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import queue
import threading
import time
from typing import Any, Callable, Hashable, Sequence


@dataclass(frozen=True)
class PhaseStaggerPlan:
    """Zero-drift wall-clock stagger schedule for `K` co-resident simulator workers."""

    num_workers: int
    estimated_cycle_s: float
    offsets_s: tuple[float, ...]

    @classmethod
    def build(cls, num_workers: int, estimated_cycle_s: float = 6.0) -> "PhaseStaggerPlan":
        k = max(1, int(num_workers))
        cycle = max(0.0, float(estimated_cycle_s))
        if k == 1 or cycle == 0.0:
            offsets = tuple(0.0 for _ in range(k))
        else:
            offsets = tuple(round(w * (cycle / k), 4) for w in range(k))
        return cls(num_workers=k, estimated_cycle_s=cycle, offsets_s=offsets)

    def incremental_delays_s(self) -> tuple[float, ...]:
        """Sleep deltas between spawning consecutive workers `0, 1, ..., K-1`."""
        deltas = [0.0]
        for i in range(1, len(self.offsets_s)):
            deltas.append(round(max(0.0, self.offsets_s[i] - self.offsets_s[i - 1]), 4))
        return tuple(deltas)


class ZeroPaddingBucketer:
    """Group variable-shape requests into exact-shape buckets (zero padding) & restore order."""

    def __init__(self, key_fn: Callable[[Any], Hashable]) -> None:
        self._key_fn = key_fn
        self.bucket_histogram: dict[int, int] = defaultdict(int)

    def execute(
        self,
        items: Sequence[Any],
        run_bucket_fn: Callable[[list[Any]], Sequence[Any]],
        fallback_single_fn: Callable[[Any], Any] | None = None,
    ) -> list[Any]:
        n = len(items)
        if n == 0:
            return []
        buckets: dict[Hashable, list[tuple[int, Any]]] = defaultdict(list)
        for idx, item in enumerate(items):
            buckets[self._key_fn(item)].append((idx, item))

        outputs: dict[int, Any] = {}
        for entries in buckets.values():
            b = len(entries)
            self.bucket_histogram[b] += 1
            batch_items = [item for _, item in entries]
            try:
                res = list(run_bucket_fn(batch_items))
                if len(res) != b:
                    raise RuntimeError(f"run_bucket_fn returned {len(res)} outputs for bucket size {b}")
                for (idx, _), out in zip(entries, res):
                    outputs[idx] = out
            except Exception:
                if fallback_single_fn is None:
                    raise
                for idx, item in entries:
                    outputs[idx] = fallback_single_fn(item)
        return [outputs[i] for i in range(n)]


@dataclass
class BrokerMetrics:
    """Telemetry for coalesced multi-worker micro-batching."""

    submitted_calls: int = 0
    executed_batches: int = 0
    coalesced_calls: int = 0
    total_items: int = 0
    max_batch_items: int = 0
    total_queue_wait_ms: float = 0.0

    @property
    def mean_batch_items(self) -> float:
        return round(self.total_items / max(1, self.executed_batches), 2)

    @property
    def mean_queue_wait_ms(self) -> float:
        return round(self.total_queue_wait_ms / max(1, self.submitted_calls), 3)

    def to_dict(self) -> dict[str, Any]:
        return {
            "submitted_calls": self.submitted_calls,
            "executed_batches": self.executed_batches,
            "coalesced_calls": self.coalesced_calls,
            "total_items": self.total_items,
            "mean_batch_items": self.mean_batch_items,
            "max_batch_items": self.max_batch_items,
            "mean_queue_wait_ms": self.mean_queue_wait_ms,
        }


class CoalescingBatchBroker:
    """Thread-safe bounded-window coalescer for `K` concurrent batch-vectorized workers.

    Each worker submits a sub-batch (e.g., `E=10` active environments). Requests arriving within
    `max_wait_ms` (e.g., `3 ms`) are concatenated into one flat GPU call, executed atomically,
    and sliced back to every worker in exact order. Setting `max_wait_ms <= 0` bypasses the
    background queue with zero added latency for `K=1` deployments.
    """

    def __init__(
        self,
        infer_flat_fn: Callable[[list[Any]], Sequence[Any]],
        *,
        max_wait_ms: float = 3.0,
        max_batch_items: int = 40,
        timeout_s: float = 300.0,
    ) -> None:
        self._infer_flat_fn = infer_flat_fn
        self.max_wait_ms = max(0.0, float(max_wait_ms))
        self.max_batch_items = max(1, int(max_batch_items))
        self.timeout_s = max(1.0, float(timeout_s))
        self._exec_lock = threading.Lock()
        self._q: "queue.Queue[tuple[list[Any], threading.Event, list[Any], float] | None]" = queue.Queue()
        self._stop = threading.Event()
        self._fatal_exc: BaseException | None = None
        self.metrics = BrokerMetrics()
        self._thread: threading.Thread | None = None
        if self.max_wait_ms > 0.0:
            self._thread = threading.Thread(target=self._serve_loop, name="skygen-duplex-broker", daemon=True)
            self._thread.start()

    def submit_batch(self, items: Sequence[Any]) -> list[Any]:
        payload = list(items)
        if not payload:
            return []
        if self.max_wait_ms <= 0.0 or self._thread is None:
            with self._exec_lock:
                out = list(self._infer_flat_fn(payload))
                self.metrics.submitted_calls += 1
                self.metrics.executed_batches += 1
                self.metrics.total_items += len(payload)
                self.metrics.max_batch_items = max(self.metrics.max_batch_items, len(payload))
                return out

        if self._fatal_exc is not None:
            raise RuntimeError("duplex broker worker previously terminated with fatal error") from self._fatal_exc
        if not self._thread.is_alive():
            raise RuntimeError("duplex broker worker thread is not alive")
        ev = threading.Event()
        box: list[Any] = []
        self._q.put((payload, ev, box, time.monotonic()))
        deadline = time.monotonic() + self.timeout_s
        while not ev.wait(timeout=min(1.0, max(0.05, deadline - time.monotonic()))):
            if self._fatal_exc is not None:
                raise RuntimeError("duplex broker worker failed while waiting") from self._fatal_exc
            if not self._thread.is_alive() and not ev.is_set():
                raise RuntimeError("duplex broker worker thread died while waiting")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"CoalescingBatchBroker.submit_batch timed out after {self.timeout_s:.1f}s")
        status, value = box[0]
        if status == "err":
            raise value
        return value

    def _collect(self):
        first = self._q.get()
        if first is None:
            return None
        group = [first]
        total = len(first[0])
        deadline = time.monotonic() + self.max_wait_ms / 1000.0
        while total < self.max_batch_items:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                while total < self.max_batch_items:
                    try:
                        nxt = self._q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._q.put(None)
                        return group
                    if total + len(nxt[0]) > self.max_batch_items:
                        self._q.put(nxt)
                        return group
                    group.append(nxt)
                    total += len(nxt[0])
                break
            try:
                nxt = self._q.get(timeout=min(rem, 0.001))
            except queue.Empty:
                continue
            if nxt is None:
                self._q.put(None)
                return group
            if total + len(nxt[0]) > self.max_batch_items:
                self._q.put(nxt)
                return group
            group.append(nxt)
            total += len(nxt[0])
        return group

    def _drain_with_error(self, exc: BaseException) -> None:
        while True:
            try:
                nxt = self._q.get_nowait()
            except queue.Empty:
                break
            if nxt is None:
                continue
            _, ev, box, _ = nxt
            if not box:
                box.append(("err", exc))
                ev.set()

    def _serve_loop(self) -> None:
        try:
            while not self._stop.is_set():
                group = self._collect()
                if group is None:
                    break
                t_exec = time.monotonic()
                flat: list[Any] = []
                spans: list[tuple[int, int]] = []
                wait_ms = 0.0
                for payload, _, _, t_sub in group:
                    start = len(flat)
                    flat.extend(payload)
                    spans.append((start, len(flat)))
                    wait_ms += (t_exec - t_sub) * 1000.0
                try:
                    with self._exec_lock:
                        outputs = list(self._infer_flat_fn(flat))
                    if len(outputs) != len(flat):
                        raise RuntimeError(f"infer_flat_fn returned {len(outputs)} items for {len(flat)} inputs")
                    self.metrics.submitted_calls += len(group)
                    self.metrics.executed_batches += 1
                    if len(group) > 1:
                        self.metrics.coalesced_calls += len(group)
                    self.metrics.total_items += len(flat)
                    self.metrics.max_batch_items = max(self.metrics.max_batch_items, len(flat))
                    self.metrics.total_queue_wait_ms += wait_ms
                    for (_, ev, box, _), (s, e) in zip(group, spans):
                        box.append(("ok", outputs[s:e]))
                        ev.set()
                except BaseException as exc:
                    for _, ev, box, _ in group:
                        box.append(("err", exc))
                        ev.set()
        except BaseException as fatal:
            self._fatal_exc = fatal
            self._drain_with_error(fatal)

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._q.put(None)
            self._thread.join(timeout=5.0)
