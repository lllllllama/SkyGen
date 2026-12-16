"""Dual-track media pipeline, physics-first verified replay, and async verification.

Guarantees:
- BoundedMediaPipeline applies explicit backpressure when full and never drops
  frames silently; writer faults poison and discard uncommitted episodes cleanly.
- VerifiedReplayRunner enforces the two-pass physics-first redline: pass-1
  screens with cameras disabled, pass-2 renders winners only and strictly rejects
  any trajectory whose replayed state drifts beyond tolerance or flips verdict.
- AsyncVerifierPool overlaps CPU causal/camera/readback/judge audits with GPU
  simulation and commits atomically through EpisodeStore (.tmp -> manifest).
"""
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import os
from pathlib import Path
import queue
import struct
import threading
import time
import zlib
from typing import Any, Callable, Mapping, Sequence

from .backend import (
    CommitReceipt,
    EpisodeRecord,
    EpisodeSpec,
    JudgeVerdict,
    MediaManifest,
    SimBackend,
    TaskJudge,
    verify_clean_reset,
)


def _is_int(value):
    return type(value) is int


def _default_encode(cameras: Mapping[str, Any]) -> dict[str, bytes]:
    encoded = {}
    for name in sorted(cameras):
        payload = cameras[name]
        if isinstance(payload, (bytes, bytearray, memoryview)):
            encoded[name] = bytes(payload)
        elif hasattr(payload, "tobytes"):
            encoded[name] = payload.tobytes()
        else:
            encoded[name] = json.dumps(payload, sort_keys=True).encode("utf-8")
    return encoded


def _l2_distance(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        return math.inf
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class BackpressureError(RuntimeError):
    """Raised when media encoding/writing stalls past hard timeout or fails."""


class BoundedMediaPipeline:
    """Asynchronous bounded-queue media encoder/writer with strict backpressure.

    Never drops frames silently: blocks producer when the queue reaches
    `max_queue` (recording `backpressure_wait_s`), and poisons any episode whose
    encoding or writing fails so partial media can never be committed.
    """

    def __init__(
        self,
        *,
        encode_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] = _default_encode,
        workers: int = 2,
        max_queue: int = 16,
        put_timeout_s: float = 5.0,
    ):
        if not _is_int(workers) or workers < 1:
            raise ValueError("workers must be positive int")
        if not _is_int(max_queue) or max_queue < 1:
            raise ValueError("max_queue must be positive int")
        self._encode_fn = encode_fn
        self._put_timeout_s = float(put_timeout_s)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="skygen-media")
        self._sem = threading.BoundedSemaphore(max_queue)
        self._lock = threading.Lock()
        self._episodes: dict[str, list[tuple[int, int, Future]]] = {}
        self._aborted: set[str] = set()
        self._closed = False
        self.submitted_frames = 0
        self.committed_frames = 0
        self.aborted_episodes = 0
        self.backpressure_wait_s = 0.0
        self.writer_errors = 0

    def submit(
        self,
        slot: int,
        episode_id: str,
        tick: int,
        cameras: Mapping[str, Any],
        camera_tick: int,
    ) -> None:
        if self._closed:
            raise RuntimeError("BoundedMediaPipeline is closed")
        with self._lock:
            if episode_id in self._aborted:
                return
            rows = self._episodes.setdefault(episode_id, [])
            if rows and tick != rows[-1][0] + 1:
                raise ValueError(f"Non-consecutive media tick {tick} for {episode_id}")

        # Explicit backpressure: wait for capacity instead of dropping frames.
        t0 = time.monotonic()
        acquired = self._sem.acquire(timeout=self._put_timeout_s)
        self.backpressure_wait_s += max(0.0, time.monotonic() - t0)
        if not acquired:
            raise BackpressureError(f"Media pipeline backpressure timeout for {episode_id} tick {tick}")

        # Detach shallow dict copy so caller cannot mutate references in flight.
        detached = dict(cameras)

        def _work():
            try:
                return self._encode_fn(detached)
            finally:
                self._sem.release()

        try:
            fut = self._pool.submit(_work)
        except BaseException:
            self._sem.release()
            raise

        with self._lock:
            if episode_id in self._aborted:
                fut.cancel()
                return
            self._episodes.setdefault(episode_id, []).append((tick, camera_tick, fut))
            self.submitted_frames += 1

    def abort_episode(self, slot: int, episode_id: str) -> None:
        with self._lock:
            self._aborted.add(episode_id)
            rows = self._episodes.pop(episode_id, [])
            self.aborted_episodes += 1
        for _, _, fut in rows:
            fut.cancel()

    def finish_episode(self, slot: int, episode_id: str) -> MediaManifest:
        with self._lock:
            if episode_id in self._aborted:
                raise BackpressureError(f"Episode {episode_id} media was aborted")
            rows = self._episodes.pop(episode_id, [])
        refs = []
        cam_ticks = []
        digest = hashlib.sha256()
        try:
            for tick, cam_tick, fut in rows:
                encoded = fut.result()
                refs.append(dict(tick=tick, camera_tick=cam_tick, views=dict(encoded)))
                cam_ticks.append(cam_tick)
                digest.update(str(tick).encode("ascii"))
                for cam_name in sorted(encoded):
                    val = encoded[cam_name]
                    digest.update(cam_name.encode("utf-8"))
                    digest.update(val if isinstance(val, (bytes, bytearray)) else repr(val).encode("utf-8"))
        except Exception as exc:
            self.writer_errors += 1
            self.abort_episode(slot, episode_id)
            raise BackpressureError(f"Media encoding failed for {episode_id}: {exc}") from exc

        self.committed_frames += len(refs)
        return MediaManifest(
            episode_id=episode_id,
            frame_count=len(refs),
            camera_refs=tuple(refs),
            camera_ticks=tuple(cam_ticks),
            digest=digest.hexdigest(),
        )

    def close(self) -> None:
        self._closed = True
        self._pool.shutdown(wait=True, cancel_futures=True)


def _shm_media_worker(shm_name: str, capacity: int, slot_bytes: int, in_q, out_q, compress_level: int):
    """Separate OS process consuming frames from SharedMemory free of parent GIL."""
    shm = shared_memory.SharedMemory(name=shm_name)
    stride = 4 + slot_bytes
    try:
        while True:
            item = in_q.get()
            if item is None:
                break
            ring_idx, episode_id, tick, cam_tick, meta = item
            try:
                off = ring_idx * stride
                (n,) = struct.unpack_from("<I", shm.buf, off)
                raw = bytes(shm.buf[off + 4 : off + 4 + n])
                # Encode/compress off the simulator process GIL.
                encoded = zlib.compress(raw, level=compress_level)
                digest = hashlib.sha256(encoded).hexdigest()
                out_q.put(("ok", ring_idx, episode_id, tick, cam_tick, meta, len(encoded), digest))
            except Exception as exc:
                out_q.put(("err", ring_idx, episode_id, tick, cam_tick, meta, f"{type(exc).__name__}: {exc}", ""))
    finally:
        shm.close()


class ProcessMediaPipeline:
    """GIL-free out-of-process SharedMemory ring media pipeline with explicit backpressure.

    Writes packed frame payloads into pre-allocated SharedMemory slots, hands
    slot indices to a dedicated worker process, and blocks on full ring slots
    instead of ever dropping frames silently.
    """

    def __init__(
        self,
        *,
        capacity: int = 8,
        slot_bytes: int = 1024 * 1024,
        compress_level: int = 1,
        put_timeout_s: float = 5.0,
    ):
        if not _is_int(capacity) or capacity < 1:
            raise ValueError("capacity must be positive int")
        if not _is_int(slot_bytes) or slot_bytes < 64:
            raise ValueError("slot_bytes must be int >= 64")
        self.capacity = capacity
        self.slot_bytes = slot_bytes
        self._stride = 4 + slot_bytes
        self._put_timeout_s = float(put_timeout_s)
        self._ctx = mp.get_context("spawn")
        self._shm = shared_memory.SharedMemory(create=True, size=capacity * self._stride)
        self._in_q = self._ctx.Queue(maxsize=capacity)
        self._out_q = self._ctx.Queue()
        self._free_slots: queue.Queue[int] = queue.Queue()
        for idx in range(capacity):
            self._free_slots.put(idx)
        self._episodes: dict[str, list[dict[str, Any]]] = {}
        self._pending_count: dict[str, int] = {}
        self._errors: dict[str, str] = {}
        self._aborted: set[str] = set()
        self._closed = False
        self.submitted_frames = 0
        self.committed_frames = 0
        self.aborted_episodes = 0
        self.backpressure_wait_s = 0.0
        self.writer_errors = 0
        self._proc = self._ctx.Process(
            target=_shm_media_worker,
            args=(self._shm.name, capacity, slot_bytes, self._in_q, self._out_q, compress_level),
            daemon=True,
        )
        self._proc.start()

    def _drain_completed(self, *, block: bool = False, timeout: float = 0.05) -> None:
        first = True
        while True:
            try:
                msg = self._out_q.get(block=(block and first), timeout=timeout)
            except queue.Empty:
                break
            first = False
            status, ring_idx, ep_id, tick, cam_tick, meta, val, digest = msg
            self._free_slots.put(ring_idx)
            self._pending_count[ep_id] = max(0, self._pending_count.get(ep_id, 1) - 1)
            if ep_id in self._aborted:
                continue
            if status == "ok":
                self._episodes.setdefault(ep_id, []).append(
                    dict(tick=tick, camera_tick=cam_tick, views=meta, encoded_bytes=val, digest=digest)
                )
            else:
                self.writer_errors += 1
                self._errors[ep_id] = str(val)

    def submit(
        self,
        slot: int,
        episode_id: str,
        tick: int,
        cameras: Mapping[str, Any],
        camera_tick: int,
    ) -> None:
        if self._closed:
            raise RuntimeError("ProcessMediaPipeline is closed")
        if episode_id in self._aborted:
            return
        if not self._proc.is_alive():
            raise BackpressureError("Media worker process exited unexpectedly")

        # Serialize camera frame dict into raw payload bytes.
        chunks = []
        meta = {}
        for cam in sorted(cameras):
            raw = cameras[cam]
            b = bytes(raw) if isinstance(raw, (bytes, bytearray, memoryview)) else (
                raw.tobytes() if hasattr(raw, "tobytes") else repr(raw).encode("utf-8")
            )
            meta[cam] = len(b)
            chunks.append(struct.pack("<I", len(b)) + b)
        payload = b"".join(chunks)
        if len(payload) > self.slot_bytes:
            raise ValueError(f"Frame payload {len(payload)} exceeds slot_bytes {self.slot_bytes}")

        t0 = time.monotonic()
        deadline = t0 + self._put_timeout_s
        ring_idx = None
        while ring_idx is None:
            self._drain_completed(block=False)
            try:
                ring_idx = self._free_slots.get_nowait()
            except queue.Empty:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    self.backpressure_wait_s += max(0.0, time.monotonic() - t0)
                    raise BackpressureError(f"SHM media ring full timeout on {episode_id} tick {tick}")
                self._drain_completed(block=True, timeout=min(0.05, rem))
        self.backpressure_wait_s += max(0.0, time.monotonic() - t0)

        off = ring_idx * self._stride
        struct.pack_into("<I", self._shm.buf, off, len(payload))
        self._shm.buf[off + 4 : off + 4 + len(payload)] = payload
        self._pending_count[episode_id] = self._pending_count.get(episode_id, 0) + 1
        self._in_q.put((ring_idx, episode_id, tick, camera_tick, meta), timeout=self._put_timeout_s)
        self.submitted_frames += 1

    def abort_episode(self, slot: int, episode_id: str) -> None:
        self._aborted.add(episode_id)
        self._episodes.pop(episode_id, None)
        self.aborted_episodes += 1

    def finish_episode(self, slot: int, episode_id: str) -> MediaManifest:
        if episode_id in self._aborted:
            raise BackpressureError(f"Episode {episode_id} media was aborted")
        deadline = time.monotonic() + max(5.0, self._put_timeout_s)
        while self._pending_count.get(episode_id, 0) > 0:
            rem = deadline - time.monotonic()
            if rem <= 0 or not self._proc.is_alive():
                raise BackpressureError(f"Timed out waiting for worker media flush on {episode_id}")
            self._drain_completed(block=True, timeout=min(0.05, rem))
        self._drain_completed(block=False)
        if episode_id in self._errors:
            raise BackpressureError(f"Worker media error on {episode_id}: {self._errors.pop(episode_id)}")
        rows = sorted(self._episodes.pop(episode_id, []), key=lambda r: r["tick"])
        digest = hashlib.sha256()
        for r in rows:
            digest.update(str(r["tick"]).encode("ascii"))
            digest.update(r["digest"].encode("ascii"))
        self.committed_frames += len(rows)
        return MediaManifest(
            episode_id=episode_id,
            frame_count=len(rows),
            camera_refs=tuple(rows),
            camera_ticks=tuple(r["camera_tick"] for r in rows),
            digest=digest.hexdigest(),
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.is_alive():
                self._in_q.put(None, timeout=1.0)
                self._proc.join(timeout=3.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=1.0)
        finally:
            try:
                self._shm.close()
            finally:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass


@dataclass(frozen=True)
class ReplayAuditResult:
    """Outcome of physics-first verified replay (Pass 2)."""

    accepted: bool
    reason: str | None
    record: EpisodeRecord | None
    media: MediaManifest | None
    max_state_drift: float
    pass2_verdict: JudgeVerdict | None
    fallback_to_online: bool = False


class VerifiedReplayRunner:
    """Pass-2 deterministic replay renderer enforcing strict state & verdict parity.

    Only episodes that passed Pass-1 headless physics screening enter here.
    Replays exact Pass-1 commands with rendering enabled, compares every tick's
    state against Pass-1, re-judges on Pass-2, and rejects on any drift or flip.
    """

    def __init__(
        self,
        backend: SimBackend,
        judge: TaskJudge,
        media: BoundedMediaPipeline | None = None,
        *,
        max_state_drift: float = 1e-3,
    ):
        if not math.isfinite(max_state_drift) or max_state_drift < 0.0:
            raise ValueError("max_state_drift must be finite >= 0")
        self._backend = backend
        self._judge = judge
        self._media = media
        self._max_state_drift = float(max_state_drift)
        self.replayed = 0
        self.drift_rejected = 0
        self.verdict_rejected = 0

    def replay_and_render(
        self,
        spec: EpisodeSpec,
        pass1_record: EpisodeRecord,
        *,
        slot: int = 0,
    ) -> ReplayAuditResult:
        caps = self._backend.capabilities
        if not caps.deterministic_replay:
            return ReplayAuditResult(
                accepted=False,
                reason="backend_not_deterministic_replay",
                record=None,
                media=None,
                max_state_drift=math.inf,
                pass2_verdict=None,
                fallback_to_online=True,
            )

        self.replayed += 1
        obs_map = (
            self._backend.reset_slots({slot: spec}, render=True)
            if caps.supports_partial_reset
            else self._backend.reset_all({slot: spec}, render=True)
        )
        obs = obs_map[slot]
        verify_clean_reset(slot, spec, obs, caps, render=True)

        states = [obs.state]
        sim_times = [obs.sim_time]
        ticks = [obs.tick]
        cam_ticks = [obs.camera_tick if obs.camera_tick is not None else obs.tick]
        use_media = self._media is not None and bool(caps.camera_names)
        if use_media and obs.cameras is not None:
            self._media.submit(slot, spec.episode_id, obs.tick, obs.cameras, cam_ticks[-1])

        max_drift = _l2_distance(obs.state, pass1_record.states[0])
        commands = pass1_record.commands
        for idx, cmd in enumerate(commands):
            next_map = self._backend.step({slot: cmd}, render_mask={slot})
            obs = next_map[slot]
            if idx + 1 < len(pass1_record.states):
                drift = _l2_distance(obs.state, pass1_record.states[idx + 1])
                if drift > max_drift:
                    max_drift = drift
            if idx + 1 < len(pass1_record.ticks):
                states.append(obs.state)
                sim_times.append(obs.sim_time)
                ticks.append(obs.tick)
                ct = obs.camera_tick if obs.camera_tick is not None else obs.tick
                cam_ticks.append(ct)
                if use_media and obs.cameras is not None:
                    self._media.submit(slot, spec.episode_id, obs.tick, obs.cameras, ct)

        if max_drift > self._max_state_drift or len(states) != len(pass1_record.states):
            self.drift_rejected += 1
            if use_media:
                self._media.abort_episode(slot, spec.episode_id)
            return ReplayAuditResult(
                accepted=False,
                reason=f"replay_drift:{max_drift:.6g}>{self._max_state_drift:.6g}",
                record=None,
                media=None,
                max_state_drift=max_drift,
                pass2_verdict=None,
                fallback_to_online=True,
            )

        actions = tuple(states[1:] + [states[-1]])
        meta2 = dict(pass1_record.metadata, max_replay_drift=max_drift)
        if isinstance(obs.info, Mapping):
            meta2["final_info"] = {
                k: v
                for k, v in obs.info.items()
                if isinstance(v, (bool, int, float, str, type(None)))
            }
        pass2_record = EpisodeRecord(
            episode_id=spec.episode_id,
            seed=spec.seed,
            slot=slot,
            ticks=tuple(ticks),
            states=tuple(states),
            actions=actions,
            commands=tuple(commands),
            sim_times=tuple(sim_times),
            camera_ticks=tuple(cam_ticks) if caps.camera_names else (),
            terminated_reason=pass1_record.terminated_reason,
            render_mode="verified_replay",
            metadata=meta2,
        )
        verdict = self._judge.judge(pass2_record)
        if not verdict.passed:
            self.verdict_rejected += 1
            if use_media:
                self._media.abort_episode(slot, spec.episode_id)
            return ReplayAuditResult(
                accepted=False,
                reason=f"replay_judge_failed:{verdict.reason}",
                record=pass2_record,
                media=None,
                max_state_drift=max_drift,
                pass2_verdict=verdict,
                fallback_to_online=True,
            )

        manifest = self._media.finish_episode(slot, spec.episode_id) if use_media else None
        return ReplayAuditResult(
            accepted=True,
            reason=None,
            record=pass2_record,
            media=manifest,
            max_state_drift=max_drift,
            pass2_verdict=verdict,
            fallback_to_online=False,
        )


def audit_episode_integrity(
    record: EpisodeRecord,
    media: MediaManifest | None,
    *,
    max_camera_lag: int = 0,
    action_atol: float = 0.0,
    decode_check: Callable[[Mapping[str, Any]], bool] | None = None,
) -> list[str]:
    """Verify causality (action[t]==state[t+1]), camera zero-future/lag, and readback."""
    errors = []
    n = len(record.states)
    if n < 2:
        return ["too_few_frames"]
    if len(record.ticks) != n or len(record.actions) != n or len(record.sim_times) != n:
        errors.append("length_mismatch")
        return errors

    # Consecutive ticks and non-decreasing sim_times.
    for i in range(n):
        if record.ticks[i] != i:
            errors.append(f"nonconsecutive_tick:{i}")
            break
        if i > 0 and record.sim_times[i] < record.sim_times[i - 1]:
            errors.append(f"nonmonotonic_time:{i}")
            break

    # Causality: action[t] == state[t+1] (and action[-1] == state[-1]).
    for i in range(n):
        expected = record.states[i + 1] if i + 1 < n else record.states[-1]
        actual = record.actions[i]
        if len(actual) != len(expected):
            errors.append(f"action_dim_mismatch:{i}")
            break
        if any(not math.isfinite(x) for x in actual):
            errors.append(f"nonfinite_action:{i}")
            break
        if any(abs(a - b) > action_atol for a, b in zip(actual, expected)):
            errors.append(f"causal_action_mismatch:{i}")
            break

    # Camera alignment: zero future frames (camera_tick <= tick) and lag <= max_camera_lag.
    cam_ticks = media.camera_ticks if media is not None else record.camera_ticks
    if cam_ticks:
        if len(cam_ticks) != n:
            errors.append("camera_frame_count_mismatch")
        else:
            for i, ct in enumerate(cam_ticks):
                if ct > record.ticks[i]:
                    errors.append(f"future_camera_frame:{i}:{ct}>{record.ticks[i]}")
                    break
                if record.ticks[i] - ct > max_camera_lag:
                    errors.append(f"camera_lag_exceeded:{i}:{record.ticks[i] - ct}>{max_camera_lag}")
                    break

    # Media readback integrity check.
    if media is not None:
        if media.frame_count != n or len(media.camera_refs) != n:
            errors.append("media_manifest_incomplete")
        elif decode_check is not None:
            for ref in media.camera_refs:
                try:
                    ok = bool(decode_check(ref))
                except Exception:
                    ok = False
                if not ok:
                    errors.append(f"media_readback_corrupt:{ref.get('tick')}")
                    break
    return errors


class AtomicJsonEpisodeStore:
    """Pure-stdlib atomic episode store (.tmp -> fsync -> rename + manifest SHA-256)."""

    def __init__(self, root: Path | str, *, fail_before_rename: Callable[[str], bool] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest = self.root / "manifest.jsonl"
        self._lock = threading.Lock()
        self._fail_before_rename = fail_before_rename

    def _final_path(self, episode_id: str) -> Path:
        return self.root / f"{episode_id}.json"

    def has_episode(self, episode_id: str) -> bool:
        return self._final_path(episode_id).is_file()

    def commit(
        self,
        record: EpisodeRecord,
        media: MediaManifest | None,
        verdict: JudgeVerdict,
    ) -> CommitReceipt:
        final = self._final_path(record.episode_id)
        if final.exists():
            raise FileExistsError(f"Episode already committed: {record.episode_id}")
        tmp = self.root / f".{record.episode_id}.{os.getpid()}.{threading.get_ident()}.tmp"
        payload = dict(
            episode_id=record.episode_id,
            seed=record.seed,
            slot=record.slot,
            ticks=list(record.ticks),
            states=[list(s) for s in record.states],
            actions=[list(a) for a in record.actions],
            commands=[list(c) for c in record.commands],
            sim_times=list(record.sim_times),
            camera_ticks=list(record.camera_ticks),
            terminated_reason=record.terminated_reason,
            render_mode=record.render_mode,
            verdict=dict(passed=verdict.passed, reason=verdict.reason, metrics=dict(verdict.metrics)),
            media_digest=media.digest if media is not None else None,
            media_frames=media.frame_count if media is not None else 0,
            metadata=dict(record.metadata),
        )
        raw = (json.dumps(payload, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        try:
            with tmp.open("wb") as fp:
                fp.write(raw)
                fp.flush()
                os.fsync(fp.fileno())
            if self._fail_before_rename is not None and self._fail_before_rename(record.episode_id):
                raise IOError(f"Injected write crash before atomic rename for {record.episode_id}")
            os.replace(tmp, final)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        receipt = CommitReceipt(
            episode_id=record.episode_id,
            path=str(final),
            sha256=digest,
            bytes_written=len(raw),
        )
        entry = json.dumps(
            dict(episode_id=receipt.episode_id, path=final.name, sha256=receipt.sha256, bytes=receipt.bytes_written),
            sort_keys=True,
        )
        with self._lock:
            with self._manifest.open("a", encoding="utf-8") as mf:
                mf.write(entry + "\n")
                mf.flush()
        return receipt

    def close(self) -> None:
        return None


@dataclass(frozen=True)
class VerifyOutcome:
    """Result of one background verification + atomic commit job."""

    episode_id: str
    passed: bool
    errors: tuple[str, ...]
    verdict: JudgeVerdict | None
    receipt: CommitReceipt | None
    verify_s: float


class AsyncVerifierPool:
    """Background verification and atomic commit pool overlapped with GPU stepping."""

    def __init__(
        self,
        judge: TaskJudge,
        store: AtomicJsonEpisodeStore | Any,
        *,
        workers: int = 2,
        max_camera_lag: int = 0,
        action_atol: float = 0.0,
        decode_check: Callable[[Mapping[str, Any]], bool] | None = None,
    ):
        if not _is_int(workers) or workers < 1:
            raise ValueError("workers must be positive int")
        self._judge = judge
        self._store = store
        self._max_camera_lag = max_camera_lag
        self._action_atol = float(action_atol)
        self._decode_check = decode_check
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="skygen-verify")
        self._futures: list[Future[VerifyOutcome]] = []
        self.total_verify_s = 0.0

    def submit(
        self,
        record: EpisodeRecord,
        media: MediaManifest | None,
        *,
        precomputed_verdict: JudgeVerdict | None = None,
    ) -> Future[VerifyOutcome]:
        fut = self._pool.submit(self._run_one, record, media, precomputed_verdict)
        self._futures.append(fut)
        return fut

    def _run_one(
        self,
        record: EpisodeRecord,
        media: MediaManifest | None,
        precomputed_verdict: JudgeVerdict | None,
    ) -> VerifyOutcome:
        t0 = time.monotonic()
        errors = audit_episode_integrity(
            record,
            media,
            max_camera_lag=self._max_camera_lag,
            action_atol=self._action_atol,
            decode_check=self._decode_check,
        )
        verdict = precomputed_verdict
        if not errors:
            if verdict is None:
                verdict = self._judge.judge(record)
            if not verdict.passed:
                errors.append(f"judge_failed:{verdict.reason}")
        receipt = None
        if not errors and verdict is not None and verdict.passed:
            try:
                receipt = self._store.commit(record, media, verdict)
            except Exception as exc:
                errors.append(f"commit_failed:{type(exc).__name__}:{exc}")
        dt = time.monotonic() - t0
        return VerifyOutcome(
            episode_id=record.episode_id,
            passed=not errors,
            errors=tuple(errors),
            verdict=verdict,
            receipt=receipt,
            verify_s=dt,
        )

    def drain(self) -> list[VerifyOutcome]:
        outcomes = []
        pending, self._futures = self._futures, []
        for fut in pending:
            res = fut.result()
            self.total_verify_s += res.verify_s
            outcomes.append(res)
        return outcomes

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)
