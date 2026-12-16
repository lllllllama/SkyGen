"""Layer 1: Generic streaming teacher / multi-stage agent actor for SkyGen.

Implements SkyGen's `Actor` protocol with:
- Three-clock decoupling (fast physics stepping + mid-clock ContactCommitGuard +
  smooth regime handoff via SmoothHotSwapOTG).
- Explicit "Privileged Teacher / Pure-RGB Dataset" separation: the teacher policy
  may consume exact simulator object poses from `StepObs.info["privileged_state"]`
  to drive analytical/IK skills at zero vision latency, while `strip_privileged_info`
  ensures committed datasets contain ONLY pure RGB images, causal proprioception,
  and native `check_success()` labels (zero privileged leakage into training sets).
- Zero simulator or task hardcoding: concrete skill primitives are supplied via
  the generic `TeacherSkillFn` protocol.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from .async_bus import ActionReply, ActionRequest
from .backend import EpisodeRecord, StepObs
from .guards import (
    ContactCommitConfig,
    ContactCommitGuard,
    SmoothHotSwapConfig,
    SmoothHotSwapOTG,
)

# Generic skill callable: (obs: StepObs, privileged: Mapping[str, Any] | None, horizon: int)
# -> (action_chunk: Sequence[Sequence[float]], regime_tag: str)
TeacherSkillFn = Callable[
    [StepObs, Mapping[str, Any] | None, int],
    tuple[Sequence[Sequence[float]], str],
]


@dataclass(frozen=True)
class StreamingTeacherConfig:
    """Configuration for StreamingTeacherActor."""

    chunk_len: int = 8
    use_privileged_teacher: bool = True
    privileged_info_key: str = "privileged_state"
    enable_smooth_hotswap: bool = False
    hotswap_config: SmoothHotSwapConfig = SmoothHotSwapConfig(enabled=False)
    enable_contact_commit: bool = False
    contact_config: ContactCommitConfig = ContactCommitConfig(enabled=False)


_PRIVILEGED_TOKENS = ("privileged", "object_pose", "gt_pose", "ground_truth", "sim_state")


def _is_privileged_key(key: str, privileged_key: str) -> bool:
    low = str(key).lower()
    return key == privileged_key or any(tok in low for tok in _PRIVILEGED_TOKENS)


def strip_privileged_info(
    record: EpisodeRecord | Mapping[str, Any], *, privileged_key: str = "privileged_state"
) -> EpisodeRecord | dict[str, Any]:
    """Return a sanitized EpisodeRecord or dict with all privileged teacher keys stripped.

    Guarantees that datasets generated with a privileged analytical/IK teacher
    contain ONLY pure-vision observations, causal proprioception, and native
    verification metadata before persistence to disk.
    """
    if isinstance(record, Mapping):
        clean_dict: dict[str, Any] = {}
        for k, v in record.items():
            if _is_privileged_key(str(k), privileged_key):
                continue
            if isinstance(v, Mapping):
                clean_dict[k] = {
                    ik: iv for ik, iv in v.items() if not _is_privileged_key(str(ik), privileged_key)
                }
            else:
                clean_dict[k] = v
        clean_dict["teacher_privileged_stripped"] = True
        return clean_dict

    clean_meta: dict[str, Any] = {}
    for k, v in (record.metadata or {}).items():
        if _is_privileged_key(str(k), privileged_key):
            continue
        if k == "final_info" and isinstance(v, Mapping):
            clean_meta[k] = {
                ik: iv
                for ik, iv in v.items()
                if not _is_privileged_key(str(ik), privileged_key)
            }
        else:
            clean_meta[k] = v
    clean_meta["teacher_privileged_stripped"] = True
    return EpisodeRecord(
        episode_id=record.episode_id,
        seed=record.seed,
        slot=record.slot,
        ticks=record.ticks,
        states=record.states,
        actions=record.actions,
        commands=record.commands,
        sim_times=record.sim_times,
        camera_ticks=record.camera_ticks,
        terminated_reason=record.terminated_reason,
        render_mode=record.render_mode,
        metadata=clean_meta,
    )


class StreamingTeacherActor:
    """Generic streaming multi-stage teacher implementing SkyGen's `Actor` contract.

    Supports both:
    - Exact bit-identical replay paths (`enable_smooth_hotswap=False`, default).
    - Streaming teacher data-generation paths (`enable_smooth_hotswap=True`,
      `enable_contact_commit=True`) with smooth regime handoffs and privileged
      teacher -> pure-RGB dataset decoupling.
    """

    def __init__(
        self,
        skill_fn: TeacherSkillFn,
        *,
        config: StreamingTeacherConfig | None = None,
    ):
        self._skill_fn = skill_fn
        self._cfg = config or StreamingTeacherConfig()
        otg_cfg = (
            SmoothHotSwapConfig(
                enabled=True,
                max_delta_per_step=self._cfg.hotswap_config.max_delta_per_step,
                max_accel_per_step=self._cfg.hotswap_config.max_accel_per_step,
                blend_steps=self._cfg.hotswap_config.blend_steps,
            )
            if self._cfg.enable_smooth_hotswap
            else SmoothHotSwapConfig(enabled=False)
        )
        self._otg = SmoothHotSwapOTG(otg_cfg)
        self._last_regime: dict[int, str] = {}
        self.calls = 0
        self.requests_served = 0
        self.hotswaps_triggered = 0

    def make_guard(self, inner=None) -> ContactCommitGuard:
        """Create a paired ContactCommitGuard honoring this teacher's configuration."""
        cfg = (
            ContactCommitConfig(
                enabled=True,
                min_commit_ticks=self._cfg.contact_config.min_commit_ticks,
                max_commit_ticks=self._cfg.contact_config.max_commit_ticks,
                contact_info_key=self._cfg.contact_config.contact_info_key,
            )
            if self._cfg.enable_contact_commit
            else ContactCommitConfig(enabled=False)
        )
        return ContactCommitGuard(inner=inner, config=cfg)

    def request_batch(self, requests: Sequence[ActionRequest]) -> list[ActionReply]:
        if not requests:
            return []
        self.calls += 1
        replies: list[ActionReply] = []
        for req in requests:
            obs: StepObs = req.obs_payload
            info = obs.info if isinstance(obs.info, Mapping) else {}
            priv = (
                info.get(self._cfg.privileged_info_key)
                if self._cfg.use_privileged_teacher and isinstance(info.get(self._cfg.privileged_info_key), Mapping)
                else None
            )
            raw_chunk, regime = self._skill_fn(obs, priv, self._cfg.chunk_len)
            prev_regime = self._last_regime.get(req.slot)
            if prev_regime is not None and regime != prev_regime:
                self._otg.trigger_hotswap(req.slot)
                if self._otg.enabled:
                    self.hotswaps_triggered += 1
            self._last_regime[req.slot] = regime

            filtered = tuple(self._otg.filter(req.slot, cmd) for cmd in raw_chunk)
            if not filtered:
                raise RuntimeError(f"StreamingTeacherActor received empty chunk for {req.episode_id}")
            self.requests_served += 1
            replies.append(
                ActionReply(
                    slot=req.slot,
                    episode_id=req.episode_id,
                    rev=req.rev,
                    request_id=req.request_id,
                    observed_tick=req.observed_tick,
                    expires_tick=req.expires_tick,
                    prefix_hash=req.prefix_hash,
                    start_tick=req.observed_tick,
                    actions=filtered,
                )
            )
        return replies

    def invalidate(self, slot: int, episode_id: str, rev: int) -> None:
        self._last_regime.pop(slot, None)
        self._otg.reset_slot(slot)

    def close(self) -> None:
        self._last_regime.clear()
