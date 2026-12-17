"""Dynamic Micro-Batch Policy Server for Full-Duplex Multi-Slot Simulation Co-Execution.

Solves the primary GPU utilization bottleneck in real visuomotor / VLA data generation:
when `N` simulator workers run alongside a GPU neural policy (ACT, Diffusion Policy,
OpenVLA, Pi0, etc.), unbatched stop-wait workers serialize tiny `B=1` forward passes
while idling CPU physics. Paired with `FullDuplexSlotPool` (`M` interleaved unique-layout
slots per worker), `DynamicPolicyBatcher` coalesces concurrent in-flight visual
observations into GPU-saturated micro-batches (`B = 16..32`) with bounded queueing delay,
achieving deterministic zero-degradation outputs while fully overlapping CPU physics with
batched GPU inference.
"""
from __future__ import annotations

from dataclasses import dataclass
import multiprocessing as mp
import queue
import threading
import time
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class BatcherConfig:
    """Tuning parameters for dynamic coalescing micro-batch policy inference."""

    max_batch_size: int = 32
    max_wait_ms: float = 4.0
    min_batch_size: int = 1
    enable_batching: bool = True  # False => strict B=1 serialized baseline (Stop-Wait)

    def __post_init__(self) -> None:
        if self.max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if self.max_wait_ms < 0.0:
            raise ValueError("max_wait_ms must be >= 0.0")
        if self.min_batch_size < 1:
            raise ValueError("min_batch_size must be >= 1")


@dataclass
class BatcherMetrics:
    """Runtime telemetry proving GPU batch saturation and server latency."""

    total_requests: int = 0
    total_batches: int = 0
    max_observed_batch: int = 0
    total_forward_s: float = 0.0
    total_queue_wait_s: float = 0.0
    batch_sizes: list[int] | None = None

    @property
    def mean_batch_size(self) -> float:
        return round(self.total_requests / max(1, self.total_batches), 2)

    @property
    def mean_forward_ms(self) -> float:
        return round(self.total_forward_s / max(1, self.total_batches) * 1000.0, 2)

    @property
    def throughput_req_per_s(self) -> float:
        return round(self.total_requests / max(1e-9, self.total_forward_s), 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "total_batches": self.total_batches,
            "mean_batch_size": self.mean_batch_size,
            "max_observed_batch": self.max_observed_batch,
            "mean_forward_ms": self.mean_forward_ms,
            "total_forward_s": round(self.total_forward_s, 3),
            "throughput_req_per_s": self.throughput_req_per_s,
        }


class DynamicPolicyBatcher:
    """In-process / thread-safe coalescing micro-batcher for any batched policy callable.

    `infer_batch_fn(payloads: list[Any]) -> list[Any]` receives a batch of observation
    payloads and returns a list of action chunks of equal length.
    """

    def __init__(
        self,
        infer_batch_fn: Callable[[Sequence[Any]], Sequence[Any]],
        config: BatcherConfig | None = None,
    ) -> None:
        self._infer_batch_fn = infer_batch_fn
        self.config = config or BatcherConfig()
        self._req_q: queue.Queue[tuple[Any, threading.Event, list[Any], float] | None] = queue.Queue()
        self._stop = threading.Event()
        self.metrics = BatcherMetrics(batch_sizes=[])
        self._thread = threading.Thread(target=self._serve_loop, name="skygen-policy-batcher", daemon=True)
        self._thread.start()

    def submit(self, payload: Any) -> Any:
        """Submit a single observation payload and block the caller thread until its reply is ready."""
        ev = threading.Event()
        box: list[Any] = []
        self._req_q.put((payload, ev, box, time.monotonic()))
        ev.wait()
        status, value = box[0]
        if status == "err":
            raise value
        return value

    def _collect_batch(self) -> list[tuple[Any, threading.Event, list[Any], float]] | None:
        first = self._req_q.get()
        if first is None:
            return None
        batch = [first]
        if not self.config.enable_batching or self.config.max_batch_size == 1:
            return batch
        deadline = time.monotonic() + (self.config.max_wait_ms / 1000.0)
        while len(batch) < self.config.max_batch_size:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                # Drain any immediately queued items without blocking
                while len(batch) < self.config.max_batch_size:
                    try:
                        nxt = self._req_q.get_nowait()
                    except queue.Empty:
                        break
                    if nxt is None:
                        self._req_q.put(None)
                        return batch
                    batch.append(nxt)
                break
            try:
                nxt = self._req_q.get(timeout=min(rem, 0.001))
            except queue.Empty:
                if len(batch) >= self.config.min_batch_size and time.monotonic() >= deadline:
                    break
                continue
            if nxt is None:
                self._req_q.put(None)
                return batch
            batch.append(nxt)
        return batch

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            batch = self._collect_batch()
            if batch is None:
                break
            t_start = time.monotonic()
            payloads = [item[0] for item in batch]
            q_wait = sum(t_start - item[3] for item in batch)
            try:
                outputs = list(self._infer_batch_fn(payloads))
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"infer_batch_fn returned {len(outputs)} outputs for {len(batch)} requests"
                    )
                dt = time.monotonic() - t_start
                self.metrics.total_requests += len(batch)
                self.metrics.total_batches += 1
                self.metrics.max_observed_batch = max(self.metrics.max_observed_batch, len(batch))
                self.metrics.total_forward_s += dt
                self.metrics.total_queue_wait_s += q_wait
                if self.metrics.batch_sizes is not None:
                    self.metrics.batch_sizes.append(len(batch))
                for item, out in zip(batch, outputs):
                    item[2].append(("ok", out))
                    item[1].set()
            except Exception as exc:
                for item in batch:
                    item[2].append(("err", exc))
                    item[1].set()

    def close(self) -> BatcherMetrics:
        if not self._stop.is_set():
            self._stop.set()
            self._req_q.put(None)
            self._thread.join(timeout=5.0)
        return self.metrics


def run_mp_policy_server(
    req_q: mp.Queue,
    reply_qs: list[mp.Queue],
    build_infer_fn: Callable[[], Callable[[Sequence[Any]], Sequence[Any]]],
    config: BatcherConfig,
    stats_q: mp.Queue,
) -> None:
    """Dedicated GPU process serving batched policy inference for `N` simulator worker processes.

    Protocol:
      Request tuple:  `(worker_id: int, req_id: int, payload: Any)` or `None` to shut down.
      Reply tuple:    `(req_id: int, output: Any)` put into `reply_qs[worker_id]`.
    """
    infer_fn = build_infer_fn()
    metrics = BatcherMetrics()
    max_bs = 1 if not config.enable_batching else config.max_batch_size
    wait_s = config.max_wait_ms / 1000.0

    # Signal ready to parent
    stats_q.put({"status": "ready"})

    while True:
        first = req_q.get()
        if first is None:
            break
        batch = [first]
        if max_bs > 1:
            deadline = time.monotonic() + wait_s
            while len(batch) < max_bs:
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    while len(batch) < max_bs:
                        try:
                            nxt = req_q.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            req_q.put(None)
                            break
                        batch.append(nxt)
                    break
                try:
                    nxt = req_q.get(timeout=min(rem, 0.001))
                except queue.Empty:
                    continue
                if nxt is None:
                    req_q.put(None)
                    break
                batch.append(nxt)

        t0 = time.monotonic()
        payloads = [item[2] for item in batch]
        outputs = list(infer_fn(payloads))
        dt = time.monotonic() - t0
        metrics.total_requests += len(batch)
        metrics.total_batches += 1
        metrics.max_observed_batch = max(metrics.max_observed_batch, len(batch))
        metrics.total_forward_s += dt
        for (wid, req_id, _), out in zip(batch, outputs):
            reply_qs[wid].put((req_id, out))

    stats_q.put({"status": "done", "metrics": metrics.to_dict()})


class MPPolicyClient:
    """Thread-safe per-worker client multiplexing `M` slot threads onto one worker reply queue."""

    def __init__(self, worker_id: int, req_q: mp.Queue, reply_q: mp.Queue) -> None:
        self._wid = int(worker_id)
        self._req_q = req_q
        self._reply_q = reply_q
        self._lock = threading.Lock()
        self._next_id = 1
        self._waiters: dict[int, tuple[threading.Event, list[Any]]] = {}
        self._closed = False
        self._rx_thread = threading.Thread(target=self._rx_loop, name=f"skygen-rx-w{worker_id}", daemon=True)
        self._rx_thread.start()

    def _rx_loop(self) -> None:
        while not self._closed:
            try:
                item = self._reply_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if item is None:
                break
            req_id, out = item
            with self._lock:
                entry = self._waiters.pop(req_id, None)
            if entry is not None:
                ev, box = entry
                box.append(out)
                ev.set()

    def call(self, payload: Any) -> Any:
        ev = threading.Event()
        box: list[Any] = []
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._waiters[rid] = (ev, box)
        self._req_q.put((self._wid, rid, payload))
        ev.wait()
        return box[0]

    def close(self) -> None:
        self._closed = True
        try:
            self._reply_q.put(None)
        except Exception:
            pass
        self._rx_thread.join(timeout=2.0)
