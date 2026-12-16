"""Anti-forgery S / P / F three-arm benchmark harness for SkyGen.

Decomposes total effective qualified throughput gain on the exact same seed set
and same physical hardware into:
- Arm S (Serial): single-slot cold-per-episode baseline.
- Arm P (Naive Parallel): N-slot batch barrier without continuous refill,
  early-stop guards, async prefetch, or verified replay.
- Arm F (Full SkyGen): resident slot pool + continuous refill + StepGuard +
  three-clock async batcher/arbiter + active render mask / verified replay +
  overlapped verification.

Reports F/S = (P/S parallel multiplier) * (F/P SkyGen architectural gain) ONLY
while explicitly flagging any quality regression on common seeds.
"""
from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

from .backend import EpisodeSpec
from .pool import PoolSummary


@dataclass(frozen=True)
class ArmResult:
    """Measured outcome of one benchmark arm (S, P, or F) on the common seed set."""

    arm: str
    wall_s: float
    cold_boot_s: float
    warm_s: float
    attempted: int
    qualified_ids: tuple[str, ...]
    early_stopped: int
    ticks_executed: int
    ticks_saved: int
    replay_drift_rejections: int
    metadata: dict[str, Any]

    @property
    def qualified_count(self) -> int:
        return len(self.qualified_ids)

    @property
    def pass_rate(self) -> float:
        return (self.qualified_count / self.attempted) if self.attempted else 0.0

    @property
    def qualified_per_s(self) -> float:
        return (self.qualified_count / self.wall_s) if self.wall_s > 0 else 0.0


def arm_from_summary(arm: str, summary: PoolSummary, *, cold_boot_s: float = 0.0, metadata: dict[str, Any] | None = None) -> ArmResult:
    """Convert a PoolSummary (including cold boot wall time) into an ArmResult."""
    if arm not in ("S", "P", "F"):
        raise ValueError(f"Expected arm in ('S', 'P', 'F'), got {arm!r}")
    total_wall = float(cold_boot_s) + float(summary.wall_s)
    if not math.isfinite(total_wall) or total_wall <= 0.0:
        raise ValueError("total wall_s must be finite > 0")
    qual = tuple(sorted(o.episode_id for o in summary.outcomes if o.passed))
    return ArmResult(
        arm=arm,
        wall_s=total_wall,
        cold_boot_s=float(cold_boot_s),
        warm_s=float(summary.warm_s),
        attempted=summary.episodes_attempted,
        qualified_ids=qual,
        early_stopped=summary.episodes_early_stopped,
        ticks_executed=summary.ticks_executed,
        ticks_saved=summary.ticks_saved_by_guard,
        replay_drift_rejections=summary.replay_drift_rejections,
        metadata=dict(metadata or {}),
    )


def compare_spf(
    serial: ArmResult,
    parallel: ArmResult,
    full: ArmResult,
    *,
    max_quality_drop: float = 0.0,
) -> dict[str, Any]:
    """Compare S, P, F on common seeds and decompose total speedup cleanly."""
    for expected, item in (("S", serial), ("P", parallel), ("F", full)):
        if item.arm != expected:
            raise ValueError(f"Expected arm {expected}, got {item.arm}")
    if not (serial.attempted == parallel.attempted == full.attempted > 0):
        raise ValueError("All three arms must evaluate the exact same non-empty seed count")
    if not math.isfinite(max_quality_drop) or max_quality_drop < 0.0:
        raise ValueError("max_quality_drop must be finite >= 0")

    s_set, p_set, f_set = set(serial.qualified_ids), set(parallel.qualified_ids), set(full.qualified_ids)
    lost_in_p = sorted(s_set - p_set)
    lost_in_f = sorted(s_set - f_set)
    gained_in_f = sorted(f_set - s_set)

    q_drop_f = max(0.0, serial.pass_rate - full.pass_rate)
    quality_non_inferior = (q_drop_f <= max_quality_drop + 1e-12) and (full.replay_drift_rejections == 0)

    def _ratio(num: float, den: float) -> float | None:
        if den <= 0.0 or num <= 0.0:
            return None
        return num / den

    # Effective qualified throughput ratios (qualified_ep / s).
    p_over_s = _ratio(parallel.qualified_per_s, serial.qualified_per_s)
    f_over_p = _ratio(full.qualified_per_s, parallel.qualified_per_s)
    f_over_s = _ratio(full.qualified_per_s, serial.qualified_per_s)

    return dict(
        attempted=serial.attempted,
        arms={
            a.arm: dict(
                wall_s=a.wall_s,
                cold_boot_s=a.cold_boot_s,
                warm_s=a.warm_s,
                qualified=a.qualified_count,
                pass_rate=a.pass_rate,
                qualified_per_s=a.qualified_per_s,
                early_stopped=a.early_stopped,
                ticks_executed=a.ticks_executed,
                ticks_saved=a.ticks_saved,
                replay_drift_rejections=a.replay_drift_rejections,
            )
            for a in (serial, parallel, full)
        },
        quality=dict(
            common_qualified_S=len(s_set),
            common_qualified_P=len(p_set),
            common_qualified_F=len(f_set),
            lost_in_P=lost_in_p,
            lost_in_F=lost_in_f,
            gained_in_F=gained_in_f,
            pass_rate_delta_F_vs_S=full.pass_rate - serial.pass_rate,
            non_inferior=quality_non_inferior,
        ),
        speedup=dict(
            parallel_gain_P_over_S=p_over_s,
            skygen_arch_gain_F_over_P=f_over_p if quality_non_inferior else None,
            total_gain_F_over_S=f_over_s if quality_non_inferior else None,
            raw_total_gain_F_over_S=f_over_s,
            product_check=(p_over_s * f_over_p) if (p_over_s and f_over_p) else None,
        ),
    )


def run_spf_benchmark(
    specs: Sequence[EpisodeSpec],
    *,
    run_serial: Callable[[Sequence[EpisodeSpec]], ArmResult],
    run_parallel: Callable[[Sequence[EpisodeSpec]], ArmResult],
    run_full: Callable[[Sequence[EpisodeSpec]], ArmResult],
    max_quality_drop: float = 0.0,
) -> dict[str, Any]:
    """Execute S, P, F on identical specs and return decomposed comparison."""
    spec_list = list(specs)
    if not spec_list:
        raise ValueError("specs must not be empty")
    res_s = run_serial(spec_list)
    res_p = run_parallel(spec_list)
    res_f = run_full(spec_list)
    return compare_spf(res_s, res_p, res_f, max_quality_drop=max_quality_drop)
