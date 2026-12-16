"""Bounded concurrency/batch auto-tuning and runtime backoff for capture & topology."""
from collections import deque
from dataclasses import dataclass
import math
import statistics

DEFAULT_CANDIDATES = ((1, 1), (2, 2), (3, 2), (4, 4))
MAX_WORKERS = 64
MAX_BATCH = 64


class TuningError(RuntimeError):
    """Raised when no candidate satisfies correctness and completeness gates."""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


def _is_pos_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_finite(value, *, strictly_positive=True):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return ok and (value > 0.0 if strictly_positive else value >= 0.0)


def _key(workers, batch):
    return f"{workers}x{batch}"


def _mad(values, med):
    return float(statistics.median(abs(v - med) for v in values))


def _validate_candidates(candidates, max_workers, max_batch):
    if not _is_pos_int(max_workers) or not _is_pos_int(max_batch):
        raise ValueError("max_workers and max_batch must be positive ints")
    try:
        raw_items = list(candidates)
    except TypeError as exc:
        raise ValueError("candidates must be an iterable of (workers, batch)") from exc
    if not raw_items:
        raise ValueError("candidates must not be empty")
    seen = {}
    for item in raw_items:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Invalid candidate entry: {item!r}")
        workers, batch = item
        if not _is_pos_int(workers) or not _is_pos_int(batch):
            raise ValueError(f"Candidate values must be positive ints: {item!r}")
        if workers > max_workers or batch > max_batch:
            raise ValueError(f"Candidate {item!r} exceeds bounds ({max_workers}, {max_batch})")
        seen[(workers, batch)] = None
    return list(seen)


def _validate_measurement(raw):
    if not isinstance(raw, (tuple, list)) or len(raw) != 3:
        return None, None, None, ("invalid_result", f"expected 3-tuple, got {type(raw).__name__}")
    seconds, frames, correct = raw
    if not isinstance(correct, bool):
        return None, None, None, ("invalid_correct", f"expected bool, got {type(correct).__name__}")
    if not correct:
        return None, None, None, ("incorrect", "correct_bool is False")
    if not _is_finite(seconds):
        return None, None, None, ("invalid_seconds", f"non-positive or non-finite seconds: {seconds!r}")
    if not _is_pos_int(frames):
        return None, None, None, ("invalid_frames", f"non-positive or non-int frames: {frames!r}")
    sec = float(seconds)
    fps = frames / sec
    if not math.isfinite(fps) or fps <= 0.0:
        return None, None, None, ("invalid_seconds", f"throughput overflow for seconds={sec!r}")
    return sec, frames, fps, None


def _significantly_faster(challenger, incumbent, min_gain):
    c_fps, c_mad = challenger
    i_fps, i_mad = incumbent
    return (
        c_fps > i_fps
        and c_fps >= i_fps * (1.0 + min_gain)
        and (c_fps - i_fps) > max(c_mad, i_mad)
    )


def choose(
    measure,
    candidates=DEFAULT_CANDIDATES,
    repeats=3,
    *,
    min_gain=0.05,
    expected_frames=None,
    max_workers=MAX_WORKERS,
    max_batch=MAX_BATCH,
):
    """Select bounded (workers, batch) by median throughput on equal complete frames."""
    if not callable(measure):
        raise TypeError("measure must be callable")
    if not _is_pos_int(repeats):
        raise ValueError("repeats must be a positive int")
    if not _is_finite(min_gain, strictly_positive=False):
        raise ValueError("min_gain must be a finite number >= 0")
    if expected_frames is not None and not _is_pos_int(expected_frames):
        raise ValueError("expected_frames must be a positive int or None")

    uniq = _validate_candidates(candidates, max_workers, max_batch)
    n = len(uniq)
    schedule = [[uniq[(r + i) % n] for i in range(n)] for r in range(repeats)]

    prelim = {cand: [] for cand in uniq}
    rejected_events = []
    seq = 0
    for round_idx, round_order in enumerate(schedule):
        for cand in round_order:
            workers, batch = cand
            try:
                raw = measure(workers, batch)
            except Exception as exc:
                rejected_events.append((seq, dict(
                    workers=workers, batch=batch, round=round_idx,
                    reason="exception", detail=f"{type(exc).__name__}: {str(exc)[:160]}",
                )))
            else:
                sec, frames, fps, err = _validate_measurement(raw)
                if err is not None:
                    rejected_events.append((seq, dict(
                        workers=workers, batch=batch, round=round_idx,
                        reason=err[0], detail=err[1][:160],
                    )))
                else:
                    prelim[cand].append((seq, round_idx, sec, frames, fps))
            seq += 1

    if expected_frames is not None:
        target_frames = expected_frames
    else:
        consistent = [
            rows[0][3] for rows in prelim.values()
            if len(rows) == repeats and len({row[3] for row in rows}) == 1
        ]
        all_frames = [row[3] for rows in prelim.values() for row in rows]
        target_frames = max(consistent) if consistent else (max(all_frames) if all_frames else None)

    valid_seconds, cand_evidence, eligible = {}, {}, {}
    for cand in uniq:
        workers, batch = cand
        key = _key(workers, batch)
        good_secs, good_fps = [], []
        for row_seq, round_idx, sec, frames, fps in prelim[cand]:
            if target_frames is not None and frames != target_frames:
                reason = "dropped_frames" if frames < target_frames else "frame_mismatch"
                op = "<" if frames < target_frames else "!="
                rejected_events.append((row_seq, dict(
                    workers=workers, batch=batch, round=round_idx,
                    reason=reason, detail=f"frames={frames} {op} target={target_frames}",
                )))
            else:
                good_secs.append(sec)
                good_fps.append(fps)
        valid_seconds[key] = good_secs
        accepted = len(good_secs) == repeats
        if accepted:
            med_s = float(statistics.median(good_secs))
            med_fps = float(statistics.median(good_fps))
            mad_fps = _mad(good_fps, med_fps)
            eligible[cand] = (med_fps, mad_fps)
        else:
            med_s = med_fps = mad_fps = None
        cand_evidence[key] = dict(
            workers=workers, batch=batch, valid_seconds=list(good_secs),
            median_seconds=med_s, median_fps=med_fps, mad_fps=mad_fps, accepted=accepted,
        )

    rejected_events.sort(key=lambda item: item[0])
    evidence = dict(
        selected=None,
        reason="no_valid_candidate",
        target_frames=target_frames,
        repeats=repeats,
        min_gain=float(min_gain),
        order=[[[w, b] for w, b in row] for row in schedule],
        valid_seconds=valid_seconds,
        candidates=cand_evidence,
        rejected=[entry for _, entry in rejected_events],
    )
    if not eligible:
        raise TuningError("No valid candidate passed tuning checks", evidence)

    ordered = sorted(eligible)
    chosen = ordered[-1]
    for cand in ordered:
        if not any(
            other != cand and _significantly_faster(eligible[other], eligible[cand], min_gain)
            for other in ordered
        ):
            chosen = cand
            break

    max_fps = max(stats[0] for stats in eligible.values())
    if len(eligible) == 1:
        reason = "only_valid_candidate"
    elif eligible[chosen][0] == max_fps and any(
        other != chosen and _significantly_faster(eligible[chosen], eligible[other], min_gain)
        for other in ordered
    ):
        reason = "fastest_significant"
    else:
        reason = "kept_smaller_within_margin"

    evidence["selected"] = {"workers": chosen[0], "batch": chosen[1]}
    evidence["reason"] = reason
    return chosen[0], chosen[1], evidence


class BackoffController:
    """Bounded degradation guard that lowers concurrency on consecutive slowdowns/errors."""

    def __init__(
        self,
        workers,
        batch,
        *,
        baseline_fps=None,
        min_workers=1,
        max_workers=None,
        min_batch=1,
        max_batch=None,
        min_ratio=0.8,
        patience=2,
        expected_frames=None,
        max_events=32,
    ):
        max_w = workers if max_workers is None else max_workers
        max_b = batch if max_batch is None else max_batch
        if not (_is_pos_int(min_workers) and _is_pos_int(max_w) and _is_pos_int(workers)):
            raise ValueError("workers bounds must be positive ints")
        if not (_is_pos_int(min_batch) and _is_pos_int(max_b) and _is_pos_int(batch)):
            raise ValueError("batch bounds must be positive ints")
        if not (min_workers <= workers <= max_w) or not (min_batch <= batch <= max_b):
            raise ValueError("initial (workers, batch) must lie within bounds")
        if baseline_fps is not None and not _is_finite(baseline_fps):
            raise ValueError("baseline_fps must be finite and > 0")
        if not (_is_finite(min_ratio) and min_ratio <= 1.0):
            raise ValueError("min_ratio must be in (0, 1]")
        if not _is_pos_int(patience):
            raise ValueError("patience must be a positive int")
        if expected_frames is not None and not _is_pos_int(expected_frames):
            raise ValueError("expected_frames must be a positive int or None")
        if not _is_pos_int(max_events):
            raise ValueError("max_events must be a positive int")

        self.workers, self.batch = workers, batch
        self.min_workers, self.max_workers = min_workers, max_w
        self.min_batch, self.max_batch = min_batch, max_b
        self.baseline_fps = None if baseline_fps is None else float(baseline_fps)
        self.min_ratio = float(min_ratio)
        self.patience = patience
        self.expected_frames = expected_frames
        self.degraded_streak = 0
        self.observations = 0
        self.degraded_count = 0
        self.step_downs = 0
        self.last_fps = None
        self._events = deque(maxlen=max_events)

    @classmethod
    def from_evidence(cls, evidence, **kwargs):
        selected = evidence.get("selected") if isinstance(evidence, dict) else None
        if not isinstance(selected, dict):
            raise ValueError("evidence has no selected configuration")
        workers, batch = selected.get("workers"), selected.get("batch")
        stats = evidence.get("candidates", {}).get(_key(workers, batch), {})
        kwargs.setdefault("baseline_fps", stats.get("median_fps"))
        return cls(workers, batch, **kwargs)

    def _record_degraded(self, reason, fps=None):
        self.degraded_count += 1
        self.degraded_streak += 1
        if self.degraded_streak < self.patience:
            return (self.workers, self.batch)
        self.degraded_streak = 0
        prev = (self.workers, self.batch)
        if self.workers > self.min_workers:
            self.workers -= 1
            self.batch = max(self.min_batch, min(self.batch, self.workers))
        elif self.batch > self.min_batch:
            self.batch -= 1
        if (self.workers, self.batch) != prev:
            self.step_downs += 1
            self._events.append(dict(
                observation=self.observations, reason=reason, fps=fps,
                **{"from": list(prev), "to": [self.workers, self.batch]},
            ))
        return (self.workers, self.batch)

    def record_failure(self, reason="exception"):
        """Record an execution failure without valid timing metrics."""
        self.observations += 1
        self.last_fps = None
        tag = reason if isinstance(reason, str) and reason else "failure"
        return self._record_degraded(tag[:80])

    def observe(self, seconds, frames, correct=True, *, expected_frames=None):
        """Update degradation state from one window and return bounded (workers, batch)."""
        if expected_frames is not None and not _is_pos_int(expected_frames):
            raise ValueError("expected_frames must be a positive int or None")
        self.observations += 1
        _, count, fps, err = _validate_measurement((seconds, frames, correct))
        if err is not None:
            self.last_fps = None
            return self._record_degraded(err[0])
        target = self.expected_frames if expected_frames is None else expected_frames
        if target is not None and count != target:
            self.last_fps = None
            return self._record_degraded("dropped_frames" if count < target else "frame_mismatch")
        self.last_fps = fps
        if self.baseline_fps is None:
            self.baseline_fps = fps
            self.degraded_streak = 0
            return (self.workers, self.batch)
        if fps < self.baseline_fps * self.min_ratio:
            return self._record_degraded("slow_throughput", fps)
        self.degraded_streak = 0
        return (self.workers, self.batch)

    def snapshot(self):
        """Return a JSON-serializable summary of current bounded state."""
        return dict(
            workers=self.workers,
            batch=self.batch,
            bounds=dict(
                min_workers=self.min_workers, max_workers=self.max_workers,
                min_batch=self.min_batch, max_batch=self.max_batch,
            ),
            baseline_fps=self.baseline_fps,
            last_fps=self.last_fps,
            min_ratio=self.min_ratio,
            patience=self.patience,
            degraded_streak=self.degraded_streak,
            observations=self.observations,
            degraded_count=self.degraded_count,
            step_downs=self.step_downs,
            events=list(self._events),
        )


@dataclass(frozen=True)
class TopologyConfig:
    """Hardware execution topology scanned by choose_topology."""

    num_sim_procs: int
    slots_per_proc: int
    render_mode: str = "online"
    encode_workers: int = 2
    policy_batch: int = 8

    def __post_init__(self):
        for name in ("num_sim_procs", "slots_per_proc", "encode_workers", "policy_batch"):
            val = getattr(self, name)
            if not _is_pos_int(val):
                raise ValueError(f"{name} must be a positive int, got {val!r}")
        if self.render_mode not in ("online", "verified_replay", "none"):
            raise ValueError(f"Unsupported render_mode: {self.render_mode!r}")

    def key(self) -> str:
        return (
            f"p{self.num_sim_procs}_s{self.slots_per_proc}_{self.render_mode}"
            f"_e{self.encode_workers}_b{self.policy_batch}"
        )

    def footprint(self) -> tuple[int, int, int, int, str]:
        return (
            self.num_sim_procs * self.slots_per_proc,
            self.num_sim_procs,
            self.encode_workers,
            self.policy_batch,
            self.render_mode,
        )

    def as_dict(self) -> dict:
        return dict(
            num_sim_procs=self.num_sim_procs,
            slots_per_proc=self.slots_per_proc,
            render_mode=self.render_mode,
            encode_workers=self.encode_workers,
            policy_batch=self.policy_batch,
        )


def _validate_topology_result(raw, min_quality_pass_rate):
    if not isinstance(raw, (tuple, list)) or len(raw) != 4:
        return None, None, None, None, ("invalid_result", "expected 4-tuple (seconds, qualified, attempted, correct)")
    seconds, qualified, attempted, correct = raw
    if not isinstance(correct, bool) or not correct:
        return None, None, None, None, ("incorrect", "correct flag is False or invalid")
    if not _is_finite(seconds):
        return None, None, None, None, ("invalid_seconds", f"invalid seconds {seconds!r}")
    if not _is_pos_int(attempted) or not isinstance(qualified, int) or isinstance(qualified, bool) or not 0 <= qualified <= attempted:
        return None, None, None, None, ("invalid_counts", f"qualified={qualified!r} attempted={attempted!r}")
    pass_rate = qualified / attempted
    if pass_rate < min_quality_pass_rate:
        return None, None, None, None, (
            "quality_degraded",
            f"pass_rate={pass_rate:.4f} < min={min_quality_pass_rate:.4f}",
        )
    if qualified == 0:
        return None, None, None, None, ("zero_qualified", "no qualified episodes produced")
    tps = qualified / float(seconds)
    return float(seconds), qualified, pass_rate, tps, None


def choose_topology(
    measure,
    candidates,
    repeats=3,
    *,
    min_gain=0.05,
    min_quality_pass_rate=1.0,
):
    """Select highest effective qualified throughput topology without quality loss.

    `measure(cfg: TopologyConfig)` must return `(seconds, qualified, attempted, correct)`.
    Candidates whose quality pass rate drops below `min_quality_pass_rate` are rejected.
    """
    if not callable(measure):
        raise TypeError("measure must be callable")
    if not _is_pos_int(repeats):
        raise ValueError("repeats must be positive int")
    if not _is_finite(min_gain, strictly_positive=False):
        raise ValueError("min_gain must be finite >= 0")
    if not _is_finite(min_quality_pass_rate, strictly_positive=False) or min_quality_pass_rate > 1.0:
        raise ValueError("min_quality_pass_rate must be in [0, 1]")

    uniq = []
    seen = set()
    for c in candidates:
        if not isinstance(c, TopologyConfig):
            raise ValueError(f"Expected TopologyConfig, got {type(c).__name__}")
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    if not uniq:
        raise ValueError("candidates must not be empty")

    n = len(uniq)
    schedule = [[uniq[(r + i) % n] for i in range(n)] for r in range(repeats)]
    prelim = {c: [] for c in uniq}
    rejected = []
    for round_idx, row in enumerate(schedule):
        for cfg in row:
            try:
                raw = measure(cfg)
            except Exception as exc:
                rejected.append(dict(config=cfg.as_dict(), round=round_idx, reason="exception", detail=str(exc)[:160]))
                continue
            sec, qual, rate, tps, err = _validate_topology_result(raw, min_quality_pass_rate)
            if err is not None:
                rejected.append(dict(config=cfg.as_dict(), round=round_idx, reason=err[0], detail=err[1][:160]))
            else:
                prelim[cfg].append((sec, qual, rate, tps))

    eligible = {}
    cand_evidence = {}
    for cfg in uniq:
        rows = prelim[cfg]
        accepted = len(rows) == repeats
        if accepted:
            med_tps = float(statistics.median(r[3] for r in rows))
            mad_tps = _mad([r[3] for r in rows], med_tps)
            med_s = float(statistics.median(r[0] for r in rows))
            min_rate = min(r[2] for r in rows)
            eligible[cfg] = (med_tps, mad_tps)
        else:
            med_tps = mad_tps = med_s = min_rate = None
        cand_evidence[cfg.key()] = dict(
            config=cfg.as_dict(),
            accepted=accepted,
            valid_runs=len(rows),
            median_seconds=med_s,
            median_qualified_per_s=med_tps,
            mad_qualified_per_s=mad_tps,
            min_pass_rate=min_rate,
        )

    evidence = dict(
        selected=None,
        reason="no_valid_topology",
        repeats=repeats,
        min_gain=float(min_gain),
        min_quality_pass_rate=float(min_quality_pass_rate),
        candidates=cand_evidence,
        rejected=rejected,
    )
    if not eligible:
        raise TuningError("No topology passed quality and timing gates", evidence)

    ordered = sorted(eligible, key=lambda c: c.footprint())
    chosen = ordered[-1]
    for cfg in ordered:
        if not any(
            other != cfg and _significantly_faster(eligible[other], eligible[cfg], min_gain)
            for other in ordered
        ):
            chosen = cfg
            break

    max_tps = max(v[0] for v in eligible.values())
    if len(eligible) == 1:
        reason = "only_valid_topology"
    elif eligible[chosen][0] == max_tps and any(
        other != chosen and _significantly_faster(eligible[chosen], eligible[other], min_gain)
        for other in ordered
    ):
        reason = "fastest_significant"
    else:
        reason = "kept_smaller_within_margin"

    evidence["selected"] = chosen.as_dict()
    evidence["reason"] = reason
    return chosen, evidence
