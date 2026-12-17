"""Adaptive VRAM-Aware Auto-Scaler & Dynamic Work Queue for GPU-Physics Simulators.

When co-locating a neural policy server (VLA / Diffusion / ACT) and vectorized GPU-physics
simulators (e.g., Isaac Sim / Isaac Lab / ManiSkill) on a single GPU, static concurrency
settings either under-utilize large GPUs (e.g., 35-40% VRAM on 72-80 GiB accelerators) or OOM
on smaller GPUs (24-48 GiB) and heavier scene assets.

`VramAutoscaler` replaces hardcoded worker counts with a two-stage adaptive sizing contract:
1. Compute safe initial concurrency `K*` across GPU VRAM, host RAM, and CPU core budgets:
       K* = min(
           max_workers,
           floor((M_total - M_server - M_batch_peak - M_guard) / M_sim_worker),
           floor((R_avail - R_server) / R_sim_worker),
           floor((C_avail - C_server) / C_sim_worker),
       )
   with safety guard `M_guard = max(guard_min_gib, guard_frac * M_total)`.
2. Gate progressive worker launches (`can_spawn_next`) against live NVML telemetry so expansion
   halts immediately when VRAM headroom drops below `M_guard` or GPU compute saturates.
3. Pair with `AdaptiveWorkQueue` for work-stealing and OOM auto-downgrade: if any worker exits
   unexpectedly, unfinished cohorts are atomically re-queued for surviving resident workers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Deque, Sequence


@dataclass(frozen=True)
class GpuTelemetry:
    """Live single-GPU memory and compute snapshot."""

    total_gib: float
    used_gib: float
    free_gib: float
    util_pct: float
    name: str = "unknown"


@dataclass(frozen=True)
class HostResources:
    """Effective host CPU and memory allocation visible to the job."""

    cpus_avail: int
    ram_total_gib: float
    ram_avail_gib: float


@dataclass(frozen=True)
class WorkerFootprint:
    """Memory and CPU budget estimates per shared policy server and simulator worker."""

    server_vram_gib: float = 12.0
    server_batch_peak_gib: float = 3.0
    sim_worker_vram_gib: float = 16.0
    server_ram_gib: float = 16.0
    sim_worker_ram_gib: float = 28.0
    server_cpus: int = 4
    sim_worker_cpus: int = 10


@dataclass(frozen=True)
class AutoscaleConfig:
    """Safety guardrails for progressive GPU saturation."""

    guard_min_gib: float = 4.0
    guard_frac: float = 0.08
    max_workers: int = 4
    saturation_util_pct: float = 88.0
    max_queue_wait_ms: float = 40.0

    def guard_gib(self, total_vram_gib: float) -> float:
        return max(self.guard_min_gib, self.guard_frac * float(total_vram_gib))


@dataclass(frozen=True)
class ScalePlan:
    """Auditable resource-allocation decision produced by `VramAutoscaler`."""

    k_star: int
    bottleneck: str
    limits: dict[str, int]
    guard_gib: float
    estimated_peak_vram_gib: float
    estimated_vram_util_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def probe_nvidia_smi(gpu_index: int = 0) -> GpuTelemetry | None:
    """Query live GPU memory and utilization via `nvidia-smi` without creating a CUDA context."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={int(gpu_index)}",
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5.0,
        ).strip()
        if not out:
            return None
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) < 5:
            return None
        return GpuTelemetry(
            name=parts[0],
            total_gib=round(float(parts[1]) / 1024.0, 2),
            used_gib=round(float(parts[2]) / 1024.0, 2),
            free_gib=round(float(parts[3]) / 1024.0, 2),
            util_pct=round(float(parts[4]), 1),
        )
    except Exception:
        return None


def probe_host_resources() -> HostResources:
    """Read effective CPU count and available host RAM (respects Slurm cgroup env vars)."""
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 8)
    ram_total_gib = 64.0
    ram_avail_gib = 56.0
    slurm_mem_mib = os.environ.get("SLURM_MEM_PER_NODE")
    if slurm_mem_mib and slurm_mem_mib.isdigit():
        ram_total_gib = round(int(slurm_mem_mib) / 1024.0, 2)
        ram_avail_gib = round(ram_total_gib * 0.90, 2)
    elif Path("/proc/meminfo").is_file():
        mem: dict[str, float] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            toks = v.strip().split()
            if toks and toks[0].isdigit():
                mem[k] = int(toks[0]) / (1024.0 * 1024.0)
        if "MemTotal" in mem:
            ram_total_gib = round(mem["MemTotal"], 2)
        if "MemAvailable" in mem:
            ram_avail_gib = round(mem["MemAvailable"], 2)
    return HostResources(cpus_avail=max(1, cpus), ram_total_gib=ram_total_gib, ram_avail_gib=ram_avail_gib)


class VramAutoscaler:
    """Adaptive concurrency planner and runtime expansion gate for shared-GPU co-execution."""

    def __init__(
        self,
        footprint: WorkerFootprint | None = None,
        config: AutoscaleConfig | None = None,
    ) -> None:
        self.footprint = footprint or WorkerFootprint()
        self.config = config or AutoscaleConfig()

    def plan(
        self,
        gpu: GpuTelemetry,
        host: HostResources,
        *,
        available_work_items: int | None = None,
    ) -> ScalePlan:
        """Compute safe concurrency `K*` from GPU VRAM, host RAM, and CPU budgets."""
        fp = self.footprint
        cfg = self.config
        guard = cfg.guard_gib(gpu.total_gib)

        vram_usable = gpu.total_gib - fp.server_vram_gib - fp.server_batch_peak_gib - guard
        k_vram = max(1, int(math.floor(vram_usable / max(0.1, fp.sim_worker_vram_gib)))) if vram_usable > 0 else 1

        ram_usable = host.ram_avail_gib - fp.server_ram_gib
        k_ram = max(1, int(math.floor(ram_usable / max(0.1, fp.sim_worker_ram_gib)))) if ram_usable > 0 else 1

        cpu_usable = host.cpus_avail - fp.server_cpus
        k_cpu = max(1, int(math.floor(cpu_usable / max(1, fp.sim_worker_cpus)))) if cpu_usable > 0 else 1

        limits = {
            "vram": k_vram,
            "ram": k_ram,
            "cpu": k_cpu,
            "max_workers": int(cfg.max_workers),
        }
        if available_work_items is not None and available_work_items > 0:
            limits["work_items"] = int(available_work_items)
        k_star = max(1, min(limits.values()))
        bottleneck = min(limits, key=lambda name: limits[name])
        est_peak = round(fp.server_vram_gib + fp.server_batch_peak_gib + k_star * fp.sim_worker_vram_gib, 2)
        est_pct = round(100.0 * est_peak / max(0.1, gpu.total_gib), 1)
        return ScalePlan(
            k_star=k_star,
            bottleneck=bottleneck,
            limits=limits,
            guard_gib=round(guard, 2),
            estimated_peak_vram_gib=est_peak,
            estimated_vram_util_pct=est_pct,
        )

    def can_spawn_next(
        self,
        live_gpu: GpuTelemetry,
        active_workers: int,
        measured_worker_vram_gib: float,
        *,
        server_queue_wait_ms: float = 0.0,
    ) -> tuple[bool, str]:
        """Progressive expansion gate evaluated after each launched worker stabilizes."""
        cfg = self.config
        guard = cfg.guard_gib(live_gpu.total_gib)
        need = float(measured_worker_vram_gib) + guard
        if active_workers >= cfg.max_workers:
            return False, f"at max_workers={cfg.max_workers}"
        if live_gpu.free_gib < need:
            return False, f"free VRAM {live_gpu.free_gib:.1f} GiB < required {need:.1f} GiB"
        if live_gpu.util_pct >= cfg.saturation_util_pct:
            return False, f"GPU utilization saturated ({live_gpu.util_pct:.1f}% >= {cfg.saturation_util_pct:.1f}%)"
        if server_queue_wait_ms > cfg.max_queue_wait_ms:
            return False, f"policy queue wait {server_queue_wait_ms:.1f} ms > {cfg.max_queue_wait_ms:.1f} ms"
        return True, "headroom_ok"


class AdaptiveWorkQueue:
    """Thread-safe work-stealing cohort queue with OOM / crash auto-requeue."""

    def __init__(self, items: Sequence[Any]) -> None:
        self._lock = threading.Lock()
        self._pending: Deque[Any] = deque(items)
        self._in_flight: dict[int, list[Any]] = {}
        self._completed: list[Any] = []
        self._downgrade_events: int = 0

    def claim(self, worker_id: int, max_items: int = 1) -> list[Any]:
        with self._lock:
            claimed: list[Any] = []
            while self._pending and len(claimed) < max_items:
                claimed.append(self._pending.popleft())
            if claimed:
                self._in_flight.setdefault(worker_id, []).extend(claimed)
            return claimed

    def complete(self, worker_id: int, count: int | None = None) -> int:
        with self._lock:
            cur = self._in_flight.get(worker_id, [])
            if not cur:
                return 0
            n = len(cur) if count is None else min(len(cur), max(0, int(count)))
            done = cur[:n]
            self._in_flight[worker_id] = cur[n:]
            self._completed.extend(done)
            return len(done)

    def requeue_worker_failure(self, worker_id: int) -> list[Any]:
        """Atomically return unfinished items from a failed/OOM worker to the front of the queue."""
        with self._lock:
            lost = self._in_flight.pop(worker_id, [])
            for item in reversed(lost):
                self._pending.appendleft(item)
            if lost:
                self._downgrade_events += 1
            return lost

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "pending": len(self._pending),
                "in_flight": sum(len(v) for v in self._in_flight.values()),
                "completed": len(self._completed),
                "downgrade_events": self._downgrade_events,
            }
