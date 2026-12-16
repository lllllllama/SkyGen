"""SkyGen — Full-Duplex Multi-Layout Action-Physics Pipelining & Verified Data Generation."""

__version__ = "0.8.0"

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
from skygen.layout_scheduler import (
    LayoutDiversityReport,
    LayoutSpec,
    LayoutUniquenessGuard,
    MultiTaskGuardRegistry,
    TaskAffinityLayoutScheduler,
    compute_layout_fingerprint,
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
    "LayoutDiversityReport",
    "LayoutSpec",
    "LayoutUniquenessGuard",
    "MultiTaskGuardRegistry",
    "TaskAffinityLayoutScheduler",
    "compute_layout_fingerprint",
]
