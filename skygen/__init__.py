"""SkyGen — Full-Duplex Action-Physics Pipelining & Verified Parallel Demonstration Generation."""

__version__ = "0.7.0"

from skygen.adaptive_guard import CalibratedPhaseGuard, MonotoneGuardSpec, check_monotone_violation
from skygen.full_duplex import (
    FullDuplexConfig,
    FullDuplexController,
    FullDuplexMetrics,
    FullDuplexSlotPool,
    RTCChunkSplicer,
    RTCSpliceConfig,
    SlotPoolMetrics,
    SpeculativeActionPredictor,
    SpeculativeConfig,
)

__all__ = [
    "__version__",
    "CalibratedPhaseGuard",
    "MonotoneGuardSpec",
    "check_monotone_violation",
    "FullDuplexConfig",
    "FullDuplexController",
    "FullDuplexMetrics",
    "FullDuplexSlotPool",
    "RTCChunkSplicer",
    "RTCSpliceConfig",
    "SlotPoolMetrics",
    "SpeculativeActionPredictor",
    "SpeculativeConfig",
]
