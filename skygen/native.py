"""Minimal stdlib native-collection adapter for RoboDojo-style dual-arm stack_blocks.

Callback-injected driver with 14-D command/state/action separation, physical-step
and camera alignment audits, and 6-stage timing. Does not import or copy private
repositories and does not claim native simulator or hardware measurements.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

SCHEMA_VERSION = "skygen.native.episode.v1"
DEFAULT_TASK = "stack_blocks"
DOF = 14
GRIPPER_INDICES = (6, 13)
JOINT_NAMES = (
    "left_j1", "left_j2", "left_j3", "left_j4", "left_j5", "left_j6", "left_gripper",
    "right_j1", "right_j2", "right_j3", "right_j4", "right_j5", "right_j6", "right_gripper",
)
DEFAULT_CAMERAS = ("head", "left_wrist", "right_wrist")
STAGES = ("reset", "plan", "step", "render", "write", "readback")
_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_MISSING = object()


class NativeError(ValueError):
    """Structured failure raised during validation, alignment, write, or readback."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class CameraSample:
    name: str
    frame_id: int
    capture_physics_step: int
    valid: bool = True
    calibration_id: str = ""
    digest: str = ""


@dataclass(frozen=True)
class Observation:
    task: str
    episode_id: str
    control_step: int
    physics_step: int
    state: tuple[float, ...]
    cameras: dict[str, CameraSample]
    last_command: tuple[float, ...] | None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NativeConfig:
    task: str = DEFAULT_TASK
    max_steps: int = 550
    physics_hz: int = 250
    control_hz: int = 25
    expected_substeps: int | None = 10
    cameras: tuple[str, ...] = DEFAULT_CAMERAS
    max_camera_lag_substeps: int = 0
    max_camera_skew_substeps: int = 0
    require_fresh_frames: bool = True
    gripper_bounds: tuple[float, float] | None = (0.0, 1.0)
    joint_bounds: tuple[float, float] | None = None
    stop_on_success: bool = False
    provenance: str = "injected_external_unverified"

    def __post_init__(self) -> None:
        if not isinstance(self.task, str) or not self.task:
            raise ValueError("task must be non-empty str")
        for k, v, lo in (
            ("max_steps", self.max_steps, 1), ("physics_hz", self.physics_hz, 1),
            ("control_hz", self.control_hz, 1), ("max_camera_lag_substeps", self.max_camera_lag_substeps, 0),
            ("max_camera_skew_substeps", self.max_camera_skew_substeps, 0),
        ):
            if type(v) is not int or v < lo:
                raise ValueError(f"{k} must be int >= {lo}")
        if self.expected_substeps is not None and (type(self.expected_substeps) is not int or self.expected_substeps < 1):
            raise ValueError("expected_substeps must be None or int >= 1")
        if (not self.cameras or len(set(self.cameras)) != len(self.cameras)
                or any(not isinstance(c, str) or not c for c in self.cameras)):
            raise ValueError("cameras must be unique non-empty strings")
        for k, b in (("gripper_bounds", self.gripper_bounds), ("joint_bounds", self.joint_bounds)):
            if b is not None and (len(b) != 2 or any(_not_num(x) or not math.isfinite(x) for x in b) or b[0] > b[1]):
                raise ValueError(f"invalid {k}")


def _not_num(v: Any) -> bool:
    return isinstance(v, bool) or not isinstance(v, (int, float))


def _get(obj: Any, key: str, default: Any = _MISSING) -> Any:
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _strict_int(v: Any, label: str, *, minimum: int | None = None) -> int:
    if type(v) is not int:
        raise NativeError("invalid_type", f"{label} must be int")
    if minimum is not None and v < minimum:
        raise NativeError("invalid_value", f"{label} must be >= {minimum}")
    return v


def _strict_bool(v: Any, label: str) -> bool:
    if type(v) is not bool:
        raise NativeError("invalid_type", f"{label} must be bool")
    return v


def _validate_id(episode_id: Any) -> str:
    if not isinstance(episode_id, str) or episode_id in (".", "..") or not _ID_RE.fullmatch(episode_id):
        raise NativeError("invalid_episode_id", f"unsafe episode_id: {episode_id!r}")
    return episode_id


def validate_vec14(
    vec: Any, *, label: str, gripper_bounds: tuple[float, float] | None = (0.0, 1.0),
    joint_bounds: tuple[float, float] | None = None,
) -> tuple[float, ...]:
    if isinstance(vec, (str, bytes, bytearray, Mapping)) or not isinstance(vec, Sequence) or len(vec) != DOF:
        raise NativeError("invalid_vector", f"{label} must be a {DOF}-D sequence")
    out: list[float] = []
    for i, raw in enumerate(vec):
        if _not_num(raw) or not math.isfinite(float(raw)):
            raise NativeError("invalid_vector", f"{label}[{i}] must be a finite real number")
        val = float(raw)
        bounds = gripper_bounds if i in GRIPPER_INDICES else joint_bounds
        if bounds is not None and not (bounds[0] <= val <= bounds[1]):
            raise NativeError("out_of_bounds", f"{label}[{i}]={val} outside {bounds}")
        out.append(val)
    return tuple(out)


def _coerce_sample(name: str, raw: Any) -> CameraSample:
    fid, cstep = _get(raw, "frame_id"), _get(raw, "capture_physics_step")
    if fid is _MISSING or cstep is _MISSING:
        raise NativeError("camera_schema", f"camera {name!r} missing frame_id or capture_physics_step")
    s_name, valid = _get(raw, "name", name), _get(raw, "valid", True)
    cal, dig, payload = _get(raw, "calibration_id", ""), _get(raw, "digest", ""), _get(raw, "payload", None)
    if not dig and isinstance(payload, (bytes, bytearray)):
        dig = hashlib.sha256(bytes(payload)).hexdigest()
    if s_name != name or not isinstance(cal, str) or not isinstance(dig, str):
        raise NativeError("camera_schema", f"camera {name!r} invalid metadata")
    return CameraSample(
        name, _strict_int(fid, f"camera[{name}].frame_id", minimum=0),
        _strict_int(cstep, f"camera[{name}].capture_physics_step", minimum=0),
        _strict_bool(valid, f"camera[{name}].valid"), cal, dig,
    )


def _coerce_cameras(raw: Any, expected: tuple[str, ...]) -> dict[str, CameraSample]:
    by_name: dict[str, CameraSample] = {}
    if isinstance(raw, Mapping):
        for k, v in raw.items():
            if not isinstance(k, str):
                raise NativeError("camera_schema", "camera map keys must be str")
            by_name[k] = _coerce_sample(k, v)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        for item in raw:
            name = _get(item, "name", None)
            if not isinstance(name, str) or not name or name in by_name:
                raise NativeError("camera_schema", f"invalid or duplicate camera {name!r}")
            by_name[name] = _coerce_sample(name, item)
    else:
        raise NativeError("camera_schema", "render() must return camera mapping or sequence")
    missing, extra = [c for c in expected if c not in by_name], [c for c in by_name if c not in expected]
    if missing:
        raise NativeError("camera_missing", f"missing cameras: {missing}")
    if extra:
        raise NativeError("camera_unexpected", f"unexpected cameras: {extra}")
    return {c: by_name[c] for c in expected}


class AlignmentTracker:
    """Incremental physics-step and multi-camera alignment auditor."""

    def __init__(self, cfg: NativeConfig) -> None:
        self.cfg = cfg
        self.start_pstep: int | None = None
        self.last_pstep: int | None = None
        self.deltas: list[int] = []
        self.prev_cam: dict[str, CameraSample] = {}
        self.cal_by_cam: dict[str, str] = {}
        self.max_lag = 0
        self.max_skew = 0
        self.issues: list[str] = []

    def check(self, k: int, pstep: int, raw_frame: Any) -> dict[str, CameraSample] | None:
        if type(pstep) is not int or pstep < 0:
            self.issues.append(f"step={k}:invalid_physics_step")
            return None
        if self.start_pstep is None:
            self.start_pstep = pstep
        else:
            d = pstep - self.last_pstep
            self.deltas.append(d)
            if d <= 0:
                self.issues.append(f"step={k}:non_monotonic_physics_delta={d}")
            elif self.cfg.expected_substeps is not None and d != self.cfg.expected_substeps:
                self.issues.append(f"step={k}:substep_mismatch={d}!={self.cfg.expected_substeps}")
        self.last_pstep = pstep
        try:
            cams = _coerce_cameras(raw_frame, self.cfg.cameras)
        except NativeError as exc:
            self.issues.append(f"step={k}:{exc.code}:{exc.detail}")
            return None
        caps: list[int] = []
        for name in self.cfg.cameras:
            s = cams[name]
            entry = raw_frame.get(name) if isinstance(raw_frame, Mapping) else None
            if isinstance(entry, Mapping) and "lag_substeps" in entry:
                if type(entry["lag_substeps"]) is not int or entry["lag_substeps"] != pstep - s.capture_physics_step:
                    self.issues.append(f"step={k}:cam={name}:lag_field_mismatch")
            if not s.valid:
                self.issues.append(f"step={k}:cam={name}:invalid_frame")
            lag = pstep - s.capture_physics_step
            if lag < 0:
                self.issues.append(f"step={k}:cam={name}:future_frame(cap={s.capture_physics_step}>phys={pstep})")
            else:
                self.max_lag = max(self.max_lag, lag)
                if lag > self.cfg.max_camera_lag_substeps:
                    self.issues.append(f"step={k}:cam={name}:lag_exceeded({lag}>{self.cfg.max_camera_lag_substeps})")
            if name in self.prev_cam and self.cfg.require_fresh_frames:
                if s.frame_id <= self.prev_cam[name].frame_id:
                    self.issues.append(f"step={k}:cam={name}:stale_frame_id({s.frame_id}<={self.prev_cam[name].frame_id})")
                if s.capture_physics_step <= self.prev_cam[name].capture_physics_step:
                    self.issues.append(f"step={k}:cam={name}:stale_capture_step({s.capture_physics_step}<={self.prev_cam[name].capture_physics_step})")
            if s.calibration_id and self.cal_by_cam.setdefault(name, s.calibration_id) != s.calibration_id:
                self.issues.append(f"step={k}:cam={name}:calibration_changed")
            self.prev_cam[name] = s
            caps.append(s.capture_physics_step)
        skew = (max(caps) - min(caps)) if caps else 0
        self.max_skew = max(self.max_skew, skew)
        if skew > self.cfg.max_camera_skew_substeps:
            self.issues.append(f"step={k}:camera_skew_exceeded({skew}>{self.cfg.max_camera_skew_substeps})")
        return cams

    def summary(self) -> dict[str, Any]:
        return {
            "ok": self.start_pstep is not None and not self.issues,
            "physics_step_start": self.start_pstep,
            "physics_step_end": self.last_pstep,
            "expected_substeps": self.cfg.expected_substeps,
            "observed_substeps_min": min(self.deltas) if self.deltas else None,
            "observed_substeps_max": max(self.deltas) if self.deltas else None,
            "max_camera_lag_substeps": self.max_lag,
            "max_camera_skew_substeps": self.max_skew,
            "issues": list(self.issues) if self.start_pstep is not None else (list(self.issues) or ["empty_physics_steps"]),
        }


def audit_alignment(physics_steps: Sequence[int], camera_frames: Sequence[Mapping[str, Any]], cfg: NativeConfig) -> dict[str, Any]:
    tracker = AlignmentTracker(cfg)
    if len(physics_steps) != len(camera_frames):
        tracker.issues.append(f"length_mismatch:physics={len(physics_steps)},cameras={len(camera_frames)}")
    for k in range(min(len(physics_steps), len(camera_frames))):
        tracker.check(k, physics_steps[k], camera_frames[k])
    return tracker.summary()


def canonical_checksum(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def decode_json_strict(text: str) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise NativeError("readback_corrupt", "duplicate JSON keys")
        return obj

    def reject_const(token: str) -> Any:
        raise NativeError("readback_corrupt", f"non-finite JSON constant: {token}")

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=reject_const)
    except NativeError:
        raise
    except (ValueError, TypeError, RecursionError) as exc:
        raise NativeError("readback_corrupt", f"malformed JSON: {exc}") from None


def verify_episode_payload(loaded: Any, cfg: NativeConfig) -> dict[str, Any]:
    """Standalone readback audit for a persisted episode JSON payload."""
    if not isinstance(loaded, Mapping):
        raise NativeError("readback_corrupt", "payload must be a JSON object")
    got = loaded.get("checksum_sha256")
    body = {k: v for k, v in loaded.items() if k != "checksum_sha256"}
    if not isinstance(got, str) or not got or canonical_checksum(body) != got:
        raise NativeError("readback_checksum", "missing or mismatched checksum_sha256")
    if (body.get("schema") != SCHEMA_VERSION or body.get("task") != cfg.task or body.get("dof") != DOF
            or body.get("joint_names") != list(JOINT_NAMES) or body.get("action_semantics") != "next_state"
            or body.get("command_semantics") != "applied_env_command"):
        raise NativeError("readback_schema", "episode schema or semantics mismatch")
    _validate_id(body.get("episode_id"))
    n = _strict_int(body.get("num_steps"), "num_steps", minimum=1)
    states, cmds, acts, psteps, cams = (body.get(k) for k in ("states", "commands", "actions", "physics_steps", "cameras"))
    if (not all(isinstance(x, list) for x in (states, cmds, acts, psteps, cams))
            or len(states) != n + 1 or len(cmds) != n or len(acts) != n or len(psteps) != n + 1 or len(cams) != n + 1):
        raise NativeError("readback_shape", "trajectory array lengths mismatch")
    ps = [validate_vec14(v, label=f"readback.states[{i}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds) for i, v in enumerate(states)]
    for i, v in enumerate(cmds):
        validate_vec14(v, label=f"readback.commands[{i}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds)
    pa = [validate_vec14(v, label=f"readback.actions[{i}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds) for i, v in enumerate(acts)]
    for t in range(n):
        if pa[t] != ps[t + 1]:
            raise NativeError("readback_label_mismatch", f"action[{t}] != state[{t + 1}]")
    term = body.get("terminal")
    if not isinstance(term, Mapping) or term.get("success") is not True:
        raise NativeError("readback_not_success", "readback terminal.success is not True")
    audit = audit_alignment(psteps, cams, cfg)
    if not audit["ok"] or body.get("alignment_audit") != audit:
        raise NativeError("readback_alignment", "; ".join(audit["issues"]) or "stored alignment_audit mismatch")
    return audit


def verify_readback(loaded: Any, expected_body: Mapping[str, Any], expected_checksum: str, cfg: NativeConfig) -> dict[str, Any]:
    if not isinstance(loaded, Mapping) or loaded.get("checksum_sha256") != expected_checksum:
        raise NativeError("readback_checksum", "checksum mismatch against written episode")
    audit = verify_episode_payload(loaded, cfg)
    if {k: v for k, v in loaded.items() if k != "checksum_sha256"} != expected_body:
        raise NativeError("readback_mismatch", "readback payload differs from written episode")
    return audit


class JsonFileStore:
    """Atomic staging-file JSON store. Failed episodes never commit final files."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, episode_id: str, payload: dict[str, Any]) -> Path:
        safe_id = _validate_id(episode_id)
        staging, final = self.root / f"{safe_id}.json.tmp", self.root / f"{safe_id}.json"
        if final.exists():
            raise NativeError("duplicate_episode", f"artifact already committed: {final.name}")
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        try:
            with staging.open("w", encoding="utf-8", newline="\n") as fh:
                fh.write(raw)
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            self.discard(staging)
            raise
        return staging

    def readback(self, ref: Path) -> dict[str, Any]:
        return decode_json_strict(Path(ref).read_text(encoding="utf-8"))

    def commit(self, ref: Path) -> Path:
        staging = Path(ref)
        if staging.suffix != ".tmp":
            raise NativeError("commit_error", f"unexpected staging path: {staging.name}")
        final = staging.with_suffix("")
        if final.exists():
            raise NativeError("duplicate_episode", f"artifact already committed: {final.name}")
        os.replace(staging, final)
        return final

    def discard(self, ref: Path) -> None:
        try:
            Path(ref).unlink(missing_ok=True)
        except OSError:
            pass


class MemoryEpisodeStore:
    """In-memory JSON-serialized store for zero-disk smoke runs and unit tests."""

    def __init__(self) -> None:
        self._staged: dict[str, bytes] = {}
        self.committed: dict[str, bytes] = {}

    def write(self, episode_id: str, payload: dict[str, Any]) -> str:
        safe_id = _validate_id(episode_id)
        if safe_id in self.committed:
            raise NativeError("duplicate_episode", f"artifact already committed: {safe_id}")
        self._staged[safe_id] = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return safe_id

    def readback(self, ref: str) -> dict[str, Any]:
        return decode_json_strict(self._staged[ref].decode("utf-8"))

    def commit(self, ref: str) -> str:
        if ref in self.committed:
            raise NativeError("duplicate_episode", f"artifact already committed: {ref}")
        self.committed[ref] = self._staged.pop(ref)
        return ref

    def discard(self, ref: str) -> None:
        self._staged.pop(ref, None)


def _summarize_timings(samples: Mapping[str, Sequence[int]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for stage in STAGES:
        vals = sorted(samples.get(stage, ()))
        n = len(vals)
        if not n:
            out[stage] = dict(calls=0, total_ms=0.0, mean_ms=0.0, max_ms=0.0, p95_ms=0.0)
            continue
        tot = sum(vals)
        out[stage] = dict(
            calls=n, total_ms=round(tot / 1e6, 4), mean_ms=round((tot / n) / 1e6, 4),
            max_ms=round(vals[-1] / 1e6, 4), p95_ms=round(vals[math.ceil(0.95 * n) - 1] / 1e6, 4),
        )
    return out


class NativeCollector:
    """Minimal native-collection driver with injected callbacks and 6-stage timing."""

    def __init__(
        self, *, reset: Callable[[str, int | None], Any], step: Callable[[tuple[float, ...]], Any],
        render: Callable[[], Any], plan: Callable[[Observation], Any],
        plan_reset: Callable[[Observation], None] | None = None,
        store: Any = None, output_dir: str | Path | None = None,
        config: NativeConfig | None = None, clock_ns: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if store is not None and output_dir is not None:
            raise ValueError("provide at most one of store or output_dir")
        self._reset, self._step, self._render, self._plan, self._plan_reset = reset, step, render, plan, plan_reset
        self.store = store if store is not None else (JsonFileStore(output_dir) if output_dir is not None else MemoryEpisodeStore())
        self.config = config or NativeConfig()
        self._clock_ns = clock_ns

    def collect_episode(
        self, episode_id: str, seed: int | None = None, *, _stage_sink: dict[str, list[int]] | None = None,
    ) -> dict[str, Any]:
        cfg = self.config
        samples: dict[str, list[int]] = {s: [] for s in STAGES}
        wall_t0, staging_ref, overrides, term_reason = self._clock_ns(), None, 0, None
        states, commands, actions, psteps, cam_frames = [], [], [], [], []
        tracker = AlignmentTracker(cfg)

        def run_stage(stage: str, err_code: str, fn: Callable[[], Any], *, fold_last: bool = False) -> Any:
            t0 = self._clock_ns()
            try:
                return fn()
            except NativeError:
                raise
            except Exception as exc:
                raise NativeError(err_code, f"{type(exc).__name__}: {exc}") from None
            finally:
                dt = max(0, self._clock_ns() - t0)
                if fold_last:
                    samples[stage][-1] += dt
                    if _stage_sink is not None:
                        _stage_sink[stage][-1] += dt
                else:
                    samples[stage].append(dt)
                    if _stage_sink is not None:
                        _stage_sink[stage].append(dt)

        def report(ok: bool, code: str | None = None, detail: str | None = None,
                   ref: Any = None, csum: str | None = None, audit: dict[str, Any] | None = None) -> dict[str, Any]:
            if not ok and staging_ref is not None:
                try:
                    self.store.discard(staging_ref)
                except Exception:
                    pass
            return {
                "episode_id": str(episode_id), "task": cfg.task, "seed": seed, "succeeded": ok,
                "status": "ok" if ok else "failed", "failure_code": code, "failure_detail": detail,
                "terminal_reason": term_reason, "num_steps": len(commands), "command_overrides": overrides,
                "wall_ms": round(max(0, self._clock_ns() - wall_t0) / 1e6, 4),
                "timings": _summarize_timings(samples), "audit": audit or tracker.summary(),
                "artifact_ref": (str(ref) if isinstance(ref, Path) else ref) if ok else None,
                "checksum_sha256": csum if ok else None, "provenance": cfg.provenance,
            }

        try:
            safe_id = _validate_id(episode_id)
            if seed is not None:
                _strict_int(seed, "seed")
            r0 = run_stage("reset", "reset_error", lambda: self._reset(safe_id, seed))
            s0_raw, p0_raw = _get(r0, "state"), _get(r0, "physics_step")
            if s0_raw is _MISSING or p0_raw is _MISSING:
                raise NativeError("reset_schema", "reset() must return {state, physics_step}")
            states.append(validate_vec14(s0_raw, label="state[0]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds))
            psteps.append(_strict_int(p0_raw, "physics_step[0]", minimum=0))
            last_info = dict(_get(r0, "info", {})) if isinstance(_get(r0, "info", {}), Mapping) else {}

            cam0 = tracker.check(0, psteps[0], run_stage("render", "render_error", self._render))
            if cam0 is not None:
                cam_frames.append(cam0)
            if tracker.issues:
                raise NativeError("alignment_error", "; ".join(tracker.issues))

            if self._plan_reset is not None:
                obs0 = Observation(cfg.task, safe_id, 0, psteps[0], states[0], dict(cam_frames[0]), None, dict(last_info))
                run_stage("plan", "plan_error", lambda: self._plan_reset(obs0))

            done = task_success = terminated = truncated = False
            for t in range(cfg.max_steps):
                obs = Observation(cfg.task, safe_id, t, psteps[t], states[t], dict(cam_frames[t]),
                                  commands[-1] if commands else None, dict(last_info))
                raw_plan = run_stage("plan", "plan_error", lambda: self._plan(obs))
                if raw_plan is None:
                    term_reason = "planner_returned_none"
                    raise NativeError("planner_aborted", term_reason)
                if isinstance(raw_plan, Mapping) or hasattr(raw_plan, "abort") or hasattr(raw_plan, "command"):
                    abort = _strict_bool(_get(raw_plan, "abort", False), f"plan[{t}].abort")
                    cmd_raw, reason = _get(raw_plan, "command", None), str(_get(raw_plan, "reason", ""))
                    if abort or cmd_raw is None:
                        term_reason = reason or "planner_aborted"
                        raise NativeError("planner_aborted", term_reason)
                else:
                    cmd_raw = raw_plan
                req_cmd = validate_vec14(cmd_raw, label=f"command[{t}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds)

                raw_s = run_stage("step", "step_error", lambda: self._step(req_cmd))
                sn_raw, pn_raw = _get(raw_s, "state"), _get(raw_s, "physics_step")
                if sn_raw is _MISSING or pn_raw is _MISSING:
                    raise NativeError("step_schema", "step() must return {state, physics_step}")
                next_state = validate_vec14(sn_raw, label=f"state[{t + 1}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds)
                next_pstep = _strict_int(pn_raw, f"physics_step[{t + 1}]", minimum=0)
                terminated = _strict_bool(_get(raw_s, "terminated", False), f"terminated[{t}]")
                truncated = _strict_bool(_get(raw_s, "truncated", False), f"truncated[{t}]")
                task_success = _strict_bool(_get(raw_s, "success", False), f"success[{t}]")
                applied_raw = _get(raw_s, "applied_command", None)
                actual_cmd = req_cmd if applied_raw is None else validate_vec14(
                    applied_raw, label=f"applied_command[{t}]", gripper_bounds=cfg.gripper_bounds, joint_bounds=cfg.joint_bounds
                )
                overrides += int(actual_cmd != req_cmd)

                cam_n = tracker.check(t + 1, next_pstep, run_stage("render", "render_error", self._render))
                states.append(next_state)
                commands.append(actual_cmd)
                actions.append(next_state)  # label action[t] = state[t+1]
                psteps.append(next_pstep)
                if cam_n is not None:
                    cam_frames.append(cam_n)
                info_n = _get(raw_s, "info", {})
                last_info = dict(info_n) if isinstance(info_n, Mapping) else {}
                if tracker.issues:
                    raise NativeError("alignment_error", "; ".join(tracker.issues))
                if cfg.stop_on_success and task_success:
                    done, term_reason = True, "success"
                    break
                if terminated or truncated:
                    done = True
                    term_reason = f"{'terminated' if terminated else 'truncated'}_{'success' if task_success else 'failure'}"
                    break

            if not done:
                term_reason = "max_steps_exceeded"
                raise NativeError("max_steps_exceeded", f"reached max_steps={cfg.max_steps} without termination")
            if not commands:
                raise NativeError("zero_steps", "episode ended with zero executed steps")
            if not task_success:
                raise NativeError("task_failed", f"terminal_reason={term_reason}")

            audit = tracker.summary()
            body: dict[str, Any] = {
                "schema": SCHEMA_VERSION, "provenance": cfg.provenance, "task": cfg.task,
                "episode_id": safe_id, "seed": seed, "dof": DOF, "joint_names": list(JOINT_NAMES),
                "action_semantics": "next_state", "command_semantics": "applied_env_command",
                "physics_hz": cfg.physics_hz, "control_hz": cfg.control_hz,
                "expected_physics_substeps": cfg.expected_substeps, "num_steps": len(commands),
                "command_overrides": overrides,
                "terminal": {"terminated": terminated, "truncated": truncated, "success": True, "reason": term_reason},
                "states": [list(v) for v in states], "commands": [list(v) for v in commands],
                "actions": [list(v) for v in actions], "physics_steps": list(psteps),
                "cameras": [
                    {
                        name: {
                            "frame_id": s.frame_id, "capture_physics_step": s.capture_physics_step,
                            "lag_substeps": psteps[k] - s.capture_physics_step, "valid": s.valid,
                            "calibration_id": s.calibration_id, "digest": s.digest,
                        }
                        for name, s in fmap.items()
                    }
                    for k, fmap in enumerate(cam_frames)
                ],
                "alignment_audit": audit,
            }
            csum = canonical_checksum(body)
            payload = dict(body, checksum_sha256=csum)
            staging_ref = run_stage("write", "write_error", lambda: self.store.write(safe_id, payload))
            audit = run_stage(
                "readback", "readback_error",
                lambda: verify_readback(self.store.readback(staging_ref), body, csum, cfg),
            )
            committed = run_stage("write", "commit_error", lambda: self.store.commit(staging_ref), fold_last=True)
            staging_ref = None
            return report(True, ref=committed, csum=csum, audit=audit)
        except NativeError as exc:
            return report(False, exc.code, exc.detail)

    def collect_batch(self, specs: Sequence[tuple[str, int | None]]) -> dict[str, Any]:
        wall_t0 = self._clock_ns()
        sink: dict[str, list[int]] = {s: [] for s in STAGES}
        episodes = [self.collect_episode(ep_id, seed, _stage_sink=sink) for ep_id, seed in specs]
        attempted = len(episodes)
        succeeded = sum(1 for ep in episodes if ep["succeeded"])
        reasons = Counter(ep["failure_code"] or "unknown" for ep in episodes if not ep["succeeded"])
        return {
            "task": self.config.task, "provenance": self.config.provenance, "attempted": attempted,
            "succeeded": succeeded, "failed": attempted - succeeded,
            "success_rate": round(succeeded / attempted, 4) if attempted else 0.0,
            "total_steps_accepted": sum(ep["num_steps"] for ep in episodes if ep["succeeded"]),
            "total_steps_executed": sum(ep["num_steps"] for ep in episodes),
            "wall_ms": round(max(0, self._clock_ns() - wall_t0) / 1e6, 4),
            "timings": _summarize_timings(sink), "failure_reasons": dict(reasons), "episodes": episodes,
        }
