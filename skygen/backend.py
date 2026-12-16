"""Backend-agnostic six-plugin contracts and reset-hygiene checks for SkyGen.

Adapters for MuJoCo/MJWarp, Isaac Sim, LIBERO, or ManiSkill implement only
thin wrappers around these six contracts so the scheduling, arbitration,
media, and verification core stays completely task- and simulator-agnostic.
"""
from dataclasses import dataclass, field
import hashlib
import math
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


def _is_int(value):
    return type(value) is int


def _is_finite(value, *, positive=False):
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return ok and (value > 0.0 if positive else True)


def _check_finite_vector(vec, label):
    if not isinstance(vec, (tuple, list)):
        try:
            vec = tuple(vec)
        except TypeError as exc:
            raise ValueError(f"{label} must be a numeric sequence") from exc
    if not vec:
        raise ValueError(f"{label} must be non-empty")
    out = []
    for item in vec:
        if not _is_finite(item):
            raise ValueError(f"{label} contains non-finite value {item!r}")
        out.append(float(item))
    return tuple(out)


def _digest_camera_payload(cameras):
    if not cameras:
        return None
    h = hashlib.sha256()
    for name in sorted(cameras):
        h.update(str(name).encode("utf-8"))
        h.update(b"\0")
        payload = cameras[name]
        if isinstance(payload, (bytes, bytearray, memoryview)):
            h.update(payload)
        elif hasattr(payload, "tobytes"):
            h.update(payload.tobytes())
        else:
            h.update(repr(payload).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


@dataclass(frozen=True)
class Capabilities:
    """Declarative simulator backend capabilities driving automatic degradation."""

    max_slots: int
    supports_partial_reset: bool = False
    supports_no_cam: bool = False
    supports_tiled_camera: bool = False
    deterministic_replay: bool = False
    batch_coupled: bool = False
    control_hz: float = 20.0
    camera_names: tuple[str, ...] = ()

    def __post_init__(self):
        if not _is_int(self.max_slots) or self.max_slots < 1:
            raise ValueError(f"max_slots must be a positive int, got {self.max_slots!r}")
        for attr in (
            "supports_partial_reset",
            "supports_no_cam",
            "supports_tiled_camera",
            "deterministic_replay",
            "batch_coupled",
        ):
            if type(getattr(self, attr)) is not bool:
                raise ValueError(f"{attr} must be a bool")
        if not _is_finite(self.control_hz, positive=True):
            raise ValueError(f"control_hz must be finite and > 0, got {self.control_hz!r}")
        cams = tuple(self.camera_names)
        if any(not isinstance(c, str) or not c.strip() for c in cams) or len(set(cams)) != len(cams):
            raise ValueError(f"Invalid camera_names: {self.camera_names!r}")
        object.__setattr__(self, "camera_names", cams)


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable work item assigned to a simulator slot."""

    episode_id: str
    seed: int
    max_steps: int = 500
    slot_hint: int | None = None
    render_mode: str = "online"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.episode_id, str) or not self.episode_id.strip():
            raise ValueError("episode_id must be a non-empty string")
        if any(ch in self.episode_id for ch in ("/", "\\", "..", "\0")):
            raise ValueError(f"Unsafe episode_id: {self.episode_id!r}")
        if not _is_int(self.seed) or self.seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {self.seed!r}")
        if not _is_int(self.max_steps) or self.max_steps < 1:
            raise ValueError(f"max_steps must be a positive int, got {self.max_steps!r}")
        if self.slot_hint is not None and (not _is_int(self.slot_hint) or self.slot_hint < 0):
            raise ValueError(f"slot_hint must be a non-negative int or None, got {self.slot_hint!r}")
        if self.render_mode not in ("online", "verified_replay", "none"):
            raise ValueError(f"Unsupported render_mode: {self.render_mode!r}")


@dataclass(frozen=True)
class StepObs:
    """One synchronized observation emitted by a simulator slot."""

    episode_id: str
    slot: int
    tick: int
    sim_time: float
    state: tuple[float, ...]
    cameras: Mapping[str, Any] | None = None
    camera_tick: int | None = None
    done: bool = False
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.episode_id, str) or not self.episode_id:
            raise ValueError("StepObs.episode_id must be non-empty")
        if not _is_int(self.slot) or self.slot < 0:
            raise ValueError(f"Invalid StepObs.slot {self.slot!r}")
        if not _is_int(self.tick) or self.tick < 0:
            raise ValueError(f"Invalid StepObs.tick {self.tick!r}")
        if not _is_finite(self.sim_time) or self.sim_time < 0.0:
            raise ValueError(f"Invalid StepObs.sim_time {self.sim_time!r}")
        object.__setattr__(self, "state", _check_finite_vector(self.state, "StepObs.state"))
        if self.camera_tick is not None and (not _is_int(self.camera_tick) or self.camera_tick < 0):
            raise ValueError(f"Invalid StepObs.camera_tick {self.camera_tick!r}")
        if type(self.done) is not bool:
            raise ValueError("StepObs.done must be bool")


@dataclass(frozen=True)
class GuardDecision:
    """Fast local mid-clock decision from a StepGuard."""

    action: str = "continue"  # "continue" | "abort" | "succeed"
    reason: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.action not in ("continue", "abort", "succeed"):
            raise ValueError(f"Invalid GuardDecision.action: {self.action!r}")


@dataclass(frozen=True)
class JudgeVerdict:
    """Independent terminal judgment of a completed episode."""

    passed: bool
    reason: str | None = None
    metrics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if type(self.passed) is not bool:
            raise ValueError("JudgeVerdict.passed must be bool")


@dataclass(frozen=True)
class MediaManifest:
    """Committed media references and integrity metadata for one episode."""

    episode_id: str
    frame_count: int
    camera_refs: tuple[Mapping[str, Any], ...]
    camera_ticks: tuple[int, ...]
    digest: str


@dataclass(frozen=True)
class EpisodeRecord:
    """Complete episode trace handed off to background verification and storage."""

    episode_id: str
    seed: int
    slot: int
    ticks: tuple[int, ...]
    states: tuple[tuple[float, ...], ...]
    actions: tuple[tuple[float, ...], ...]
    commands: tuple[tuple[float, ...], ...]
    sim_times: tuple[float, ...]
    camera_ticks: tuple[int, ...] = ()
    terminated_reason: str = "done"
    render_mode: str = "online"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CommitReceipt:
    """Atomic persistence receipt emitted by EpisodeStore."""

    episode_id: str
    path: str
    sha256: str
    bytes_written: int


@runtime_checkable
class SimBackend(Protocol):
    """Contract 1: Simulator execution & reset backend."""

    @property
    def capabilities(self) -> Capabilities: ...

    def reset_all(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]: ...

    def reset_slots(self, specs_by_slot: Mapping[int, EpisodeSpec], *, render: bool = True) -> dict[int, StepObs]: ...

    def step(
        self,
        actions_by_slot: Mapping[int, Sequence[float]],
        *,
        render_mask: set[int] | None = None,
    ) -> dict[int, StepObs]: ...

    def close(self) -> None: ...


@runtime_checkable
class Actor(Protocol):
    """Contract 2: Batched policy / expert action source (sync or remote)."""

    def request_batch(self, requests: Sequence[Any]) -> Sequence[Any]: ...

    def invalidate(self, slot: int, episode_id: str, rev: int) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class StepGuard(Protocol):
    """Contract 3: Mid-clock local guard for irreversible failures and early stops."""

    def on_reset(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> None: ...

    def check(self, slot: int, spec: EpisodeSpec, obs: StepObs) -> GuardDecision: ...


@runtime_checkable
class TaskJudge(Protocol):
    """Contract 4: Independent terminal task success judge."""

    def judge(self, record: EpisodeRecord) -> JudgeVerdict: ...


@runtime_checkable
class MediaPipeline(Protocol):
    """Contract 5: Asynchronous media encoding / capture pipeline."""

    def submit(
        self,
        slot: int,
        episode_id: str,
        tick: int,
        cameras: Mapping[str, Any],
        camera_tick: int,
    ) -> None: ...

    def finish_episode(self, slot: int, episode_id: str) -> MediaManifest: ...

    def abort_episode(self, slot: int, episode_id: str) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class EpisodeStore(Protocol):
    """Contract 6: Atomic verified episode store."""

    def commit(
        self,
        record: EpisodeRecord,
        media: MediaManifest | None,
        verdict: JudgeVerdict,
    ) -> CommitReceipt: ...

    def has_episode(self, episode_id: str) -> bool: ...

    def close(self) -> None: ...


class ResetHygieneError(RuntimeError):
    """Raised when a simulator slot leaks state, time, or camera frames across resets."""


def verify_clean_reset(
    slot: int,
    spec: EpisodeSpec,
    obs: StepObs,
    capabilities: Capabilities,
    *,
    render: bool,
    previous_camera_digest: str | None = None,
    time_eps: float = 1e-9,
) -> str | None:
    """Validate state, clock, and fresh camera capture after resetting a slot.

    Returns the fresh camera digest (if cameras were rendered) so callers can
    detect frozen/stale camera buffers on subsequent resets of the same slot.
    """
    if obs.slot != slot:
        raise ResetHygieneError(f"Slot mismatch after reset: expected {slot}, got {obs.slot}")
    if obs.episode_id != spec.episode_id:
        raise ResetHygieneError(
            f"Episode ID leaked on slot {slot}: expected {spec.episode_id!r}, got {obs.episode_id!r}"
        )
    if obs.tick != 0:
        raise ResetHygieneError(f"Dirty tick after reset on slot {slot}: {obs.tick}")
    if obs.sim_time > time_eps:
        raise ResetHygieneError(f"Dirty sim_time after reset on slot {slot}: {obs.sim_time}")
    if obs.done:
        raise ResetHygieneError(f"Slot {slot} returned done=True immediately after reset")
    if render and capabilities.camera_names:
        if not obs.cameras or set(obs.cameras) != set(capabilities.camera_names):
            raise ResetHygieneError(
                f"Incomplete camera set on reset for slot {slot}: got {sorted(obs.cameras or ())}"
            )
        if obs.camera_tick is not None and obs.camera_tick != 0:
            raise ResetHygieneError(
                f"Stale camera_tick={obs.camera_tick} on reset for slot {slot}"
            )
        digest = _digest_camera_payload(obs.cameras)
        if previous_camera_digest is not None and digest == previous_camera_digest:
            raise ResetHygieneError(
                f"Stale camera frame reused across episodes on slot {slot}"
            )
        return digest
    return None
