<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: Full-Duplex Multi-Layout Pipelining & Physics-Verified Runtime for Robot Data Generation</h2>

<h4 align="center">
  <a href="README.md">简体中文</a> | <b>English</b> | <a href="#benchmarks">Benchmarks</a> | <a href="#bc-parity">Bit-Exact & BC</a> | <a href="#comparison">Comparison</a> | <a href="#quickstart">Quickstart</a> | <a href="docs/BENCHMARKS.md">Full Report</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen v0.8 1x real-time equal-N=8 multi-layout race on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><em>1× real-time side-by-side race (single-GPU LIBERO EGL, <b>equal N=8 processes</b>, <b>8 distinct scenes × 8 unique held-out layouts = 64 unique layouts</b>, equal 180 ms injected policy latency). Left: <code>Baseline Stop-and-Wait (N=8)</code> incurs 58 scene rebuilds + stalls (4,770 eps/hr). Center: <code>Skydive-style Streaming (Equal N=8 + Affinity)</code> cuts rebuilds to 8 but drains its single slot at 180 ms (7,380 eps/hr). Right: <code>SkyGen v0.8 Multi-Layout Pool (N=8×M=4 + Guard)</code> finishes all 64 unique layouts in <b>18.0 s</b> (<b>10,348 eps/hr</b>; <b>1.40× vs. same-scheduler Skydive N=8</b>, <b>2.17× whole-system vs. Base</b>, identical 18/18 qualified layout IDs, 0/27 early-stop overlap with passing layouts). <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">Download 1080p MP4 (2.7 MB)</a></em></p>

## News

- **December 2026** — Released **SkyGen v0.9**: adds **GPU-physics (Isaac Sim–class) adaptive VRAM auto-scaling and zero-loss DAgger acceleration primitives**—including `VramAutoscaler` + `AdaptiveWorkQueue` (NVML/RAM/CPU-aware optimal worker sizing $K^*$, progressive expansion saturation gate, and OOM work-stealing downgrade), `CoalescingBatchBroker` + `PhaseStaggerPlan` + `ZeroPaddingBucketer` (shared-server bounded micro-batching, zero-drift wall-clock phase staggering, and exact-shape zero-padding bucketing), `DaggerComputeElider` + `ActiveTargetCohortGate` + `PrefixDriftHealer` (replay/takeover action-head elision with fail-closed execution barrier, provenance-guarded replay state cache, active-target early cohort exit, and coupled-physics prefix-drift auto-isolation), plus `DynamicPolicyBatcher` (`107` unit tests passing).
- **December 2026** — Released **SkyGen v0.8**: adds **native multi-layout / multi-task diversity scheduling** (`LayoutUniquenessGuard` enforcing `unique_layout_ratio = 1.0`, `TaskAffinityLayoutScheduler` cutting cold scene rebuilds `7.25×`, and disjoint-calibrated `MultiTaskGuardRegistry`). Outperforms all five equal-process (`N=8`) baselines—including **equal-process `Skydive-style (N=8)`** and **equal-slot `Base_MultiSlot (N=8×M=4)`**—across 64 strictly unique layouts (`8` scenes) at `50–300 ms` policy latency, with **`38/38` SHA-256 bit-exact dataset parity** and 2-seed BC + blind-proprio ablation.
- **December 2026** — Released **SkyGen v0.7**: full-duplex multi-slot pipelining (`FullDuplexSlotPool`, `FullDuplexController`, `RTCChunkSplicer`), auto-calibrated phase guards, and single-pool in-memory 3-layer flywheel.

## Highlights

- **Adaptive VRAM saturation with coupled-physics safety (`VramAutoscaler` & `AdaptiveWorkQueue`)** — solves GPU under-utilization (and OOM crashes) when co-locating neural policies with vectorized GPU simulators (e.g., Isaac Sim). Keeps every simulator worker's native coupled physics cohort intact (`0.0000 mm` cross-cohort isolation) while dynamically computing safe worker concurrency $K^*$ from live NVML VRAM, host RAM, and CPU budgets, halting progressive expansion upon saturation, and auto-requeuing unfinished work on OOM downgrade.
- **Phase-staggered full-duplex & zero-padding coalescing (`CoalescingBatchBroker` & `ZeroPaddingBucketer`)** — interleaves `K` co-resident simulator workers via wall-clock phase offsets (never altering simulation frame indices), coalesces concurrent batches over a bounded `2–5 ms` window, and buckets variable-length multimodal/action requests by exact shape with zero padding overhead.
- **Zero-loss DAgger compute elision & self-healing (`DaggerComputeElider` & `PrefixDriftHealer`)** — safely skips discarded action-chunk diffusion during `REPLAY`/`TAKEOVER` overrides (preserving per-episode RNG progression with a fail-closed execution guard), supports provenance-guarded replay high-level caching, exits companion slots early once all active targets complete natively, and isolates any secondary target exhibiting prefix drift for automatic single-target retry.
- **Native multi-layout diversity (no single-layout duplication)** — `LayoutUniquenessGuard` fingerprints every layout (`layout_fingerprint`), enforces `unique_layout_ratio = 1.0` by default, and reports spatial pairwise object spread; `TaskAffinityLayoutScheduler` preserves 100% unique layouts while cutting cross-scene rebuilds from `58` down to `8` (1 build per BDDL scene).
- **Full-duplex multi-slot pipelining (`FullDuplexSlotPool` & `FullDuplexController`)** — combines 3-clock streaming (`ContactCommitGuard`, `SmoothHotSwapOTG`), RTC exponential soft-mask splicing (`RTCChunkSplicer`), and `M`-slot async RPC interleaving so fast GPU simulators never drain their chunk buffer at `50–300 ms` inference latency while preserving bit-exact causal actions.
- **Disjoint guard calibration & bit-exact dataset audit** — `MultiTaskGuardRegistry` calibrates envelopes strictly on held-out splits; verified **`38/38` bit-identical `(actions, proprio)` arrays** with `strip_privileged_info()`, native `check_success()`, and transparent 2-seed BC + blind-proprio integrity check.

<a id="benchmarks"></a>
## Benchmarks

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen v0.8 equal-process N=8 multi-layout latency sweep and 6-axis radar" width="100%">
</p>

<p align="center"><em>(a) <b>Strictly equal-process (N=8) multi-layout latency sweep</b> (8 distinct LIBERO-Spatial scenes × 8 disjoint held-out layouts = 64 strictly unique layouts; calibration split strictly disjoint from eval; all 6 arms match exact 18/64 = 28.12% pass rate with 0/7 audited FN flips). (b) Six-axis capability radar across related frameworks.</em></p>

### 1. Equal-Process (`N=8`) Multi-Layout Policy Latency Sweep (8 Scenes × 64 Strictly Unique Layouts, 1 GPU EGL)

> Note: Every arm executes **identical `N=8` processes, identical 64 strictly unique held-out layouts, and identical base action plans**. `Skydive-style` is evaluated at **true equal `N=8` with task-affinity routing** (8 rebuilds); `Base_MultiSlot` is evaluated at **true equal `N=8×M=4` slots** (shuffled, 58 rebuilds, no guard or async HDF5).

| Latency | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Base_MultiSlot` (`N=8×M=4`) | `Skydive-style` (**Equal `N=8`**) | **SkyGen v0.8 (`N=8×M=4`)** | vs. Base | vs. `Base+M=4` | vs. `Skydive N=8` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `9,523/h` | `9,600/h` | `8,741/h` | `9,543/h` | `11,338/h` | `10,080/h` | `1.06×` | `1.06×` | `0.89×`* |
| **`50 ms`** | `5,919/h` | `7,491/h` | `7,631/h` | `7,801/h` | `10,306/h` | **`11,019/h`** | **`1.86×`** | **`1.41×`** | **`1.07×`** |
| **`180 ms`** | `4,770/h` | `5,321/h` | `5,618/h` | `5,067/h` | `7,380/h` | **`10,348/h`** | **`2.17×`** | **`2.04×`** | **`1.40×`** |
| **`300 ms`** | `3,491/h` | `3,098/h` | `4,766/h` | `3,870/h` | `5,017/h` | **`8,819/h`** | **`2.53×`** | **`2.28×`** | **`1.76×`** |
| **Rebuilds** | `58` | `58` | `58` | `58` | `8` | **`8`** (`-7.25×`) | — | — | — |

> <sub>*Scope & caveats (single run, no multi-run CI): Equal-process (`N=8`) on 1 GPU is NOT equal in-flight concurrency (SkyGen `N=8×M=4 = 32` slots vs. `Skydive-style N=8×M=1 = 8` slots; an equal-concurrency `N=32` control remains future work). (1) Against same-scheduler `Skydive-style N=8`, SkyGen delivers `1.40× / 1.76×` at `180 / 300 ms` (`0.89×` slower at `0 ms`, where `M=1` resident pools should be used; single-run timing noise is ~`9%`, placing `1.06× / 1.07×` inside noise). (2) `1.41–2.85×` vs. `Base/Spec/Flash/Base+M=4` is a whole-system comparison that includes `TaskAffinityLayoutScheduler`'s 50 avoided scene rebuilds (`58 → 8`). (3) At `180 ms`, all 4 arms matched the exact same `18/18` qualified layout IDs (`0/27` early-stopped layouts overlapped any passing layout; `-16.4%` ticks). Object spread is `mean 2.81 cm` (`min 0.70 cm`) on a balanced `8 tasks / 8 workers` split; skewed task ratios remain future work.</sub>

<a id="bc-parity"></a>
### 2. Multi-Suite S/P/F & Unique-Layout Bit-Exact / 2-Seed BC + Blind Ablation

<p align="center">
  <img src="media/benchmarks/fig_multisuite_and_bc.png" alt="Multi-suite CalibratedPhaseGuard speedup and bit-exact 2-seed BC ablation" width="100%">
</p>

| Benchmark & Verification | Baseline | Control / Ablation | **SkyGen v0.8** | Key Result | Integrity & Audit |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial / Object / Goal** (`N=16`, 128 eps) | `S: 1.0×` | `P_res: 8.8–11.2×` | **`F: 11.6–13.0×`** | **`F/P_res = 1.07–1.37×`** | Audited FN `0/13` & `0/19`; `0` lost on Object/Goal (`Δ=-1` Spatial) |
| **MuJoCo 4.1** (`8p×2s`, 1,024 eps, 50% slip) | `S: 58.82 s` | `P: 8.92 s` | **`F: 6.57 s`** | **`F/P = 1.36×` (`8.95×` E2E)** | `512/512` (`0` lost), `-34.7%` ticks |
| **In-Memory 3-Layer Flywheel** (`160` eps, sim 180 ms VLM) | `B0: 282/h` | `B1: 15,183/h` | **`B2: 21,536/h`** | **`1.42× vs B1`** (VLM `-12.8×`) | `160/160` unique init hashes (simulated single run) |
| **Unique-Layout Bit-Exact & 2-Seed BC** (`38` unique layouts, 60-ep integrity check†) | `Base RGB: 91.7%` (`55/60`, `42.2 s`) | `Blind Proprio: 95.0%` (`57/60`) | **`SkyGen RGB: 96.7%`** (`58/60`, **`21.3 s`**) | **`38/38` bit-identical `(actions, proprio)` on tested demos** (`1.99×` @ 180 ms) | Fisher `p≈0.44` (parity); blind control reported† |

> <sub>†Scope & blind-ablation note: The SHA-256 check hashes `(actions, proprio)` arrays (excluding RGB/metadata) across all 38 tested passing layouts at `180 ms` (`N=8×M=4` vs. `N=4`, replay of 40 base demos, not production `qual/h`). Because both datasets are bit-identical, BC score differences reflect training noise (`p≈0.44`), and `BC_ProprioOnly_Blind` reaching `57/60 (95.0%)` confirms single-task BC serves strictly as an integrity check rather than a visual-quality discriminator.</sub>

<a id="comparison"></a>
## Comparison with Related Projects

| Framework | Primary Focus | Full-Duplex Overlap | Multi-Layout Affinity | Disjoint Guard | In-Memory Flywheel | Bit-Exact & Pure-RGB Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | Speculative VLM decoding | Partial (-wait) | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | Parallel async tool calls | Partial (batch) | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 3-clock streaming + OTG/CCG | **✓** (1 slot) | — | Per-ep guard | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | Object-centric $SE(3)$ expansion | — | Basic parallel | — | **✓** | Native success check |
| **SkyGen v0.8 (Ours)** | **Multi-layout full-duplex runtime** | **✓ (1-slot + M-slot)** | **✓ (100% unique)** | **✓ (Disjoint cal)** | **✓ (Single-pool)** | **✓ (38/38 SHA-256 + RGB)** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. Run full core test suite (adaptive VRAM, DAgger elision, multi-layout scheduler, full-duplex, guards)
python -m unittest discover -s tests -v

# 2. Equal-process MuJoCo 4.1 S/P/F benchmark (CPU only)
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO multi-layout equal-N=8 latency sweep (8 scenes x 64 unique layouts) & 2-seed BC blind ablation
python examples/bench_multilayout_v08.py \
  --bddl-dir <libero_spatial_bddl_dir> \
  --demo-dir <libero_spatial_demo_dir> \
  --out-dir runs/v08_multilayout
```

## Repository Structure

```text
skygen/
  vram_autoscale.py     VramAutoscaler NVML/RAM/CPU auto-sizing & AdaptiveWorkQueue OOM work-stealing
  duplex_broker.py      PhaseStaggerPlan wall-clock stagger, ZeroPaddingBucketer & CoalescingBatchBroker
  dagger_elision.py     DaggerComputeElider fail-closed elision, ActiveTargetCohortGate & PrefixDriftHealer
  policy_server.py      DynamicPolicyBatcher & MPPolicyClient cross-process micro-batch policy server
  layout_scheduler.py   LayoutUniquenessGuard, TaskAffinityLayoutScheduler & MultiTaskGuardRegistry
  full_duplex.py        FullDuplexSlotPool interleaving, FullDuplexController, RTCChunkSplicer, speculative rollback
  adaptive_guard.py     CalibratedPhaseGuard multi-checkpoint auto-calibration & MonotoneGuardSpec
  backend.py            six-contract protocols, Capabilities.batch_coupled, clean-reset verification
  pool.py               resident slot pool, continuous refill, and locked cohort stepping
  async_bus.py          three-clock bus, SlotArbiter version/drift checks, shared-memory ring
  media_pipeline.py     backpressured async media encoding, VerifiedReplayRunner, atomic store
  streaming_teacher.py  streaming teacher interface and strip_privileged_info() pure-RGB guard
  guards.py             opt-in ContactCommitGuard and SmoothHotSwapOTG
  expander.py           single-arm and bimanual object-centric SE(3) expansion
  adapters/             thin adapters for MuJoCo 4.1 and LIBERO
examples/               multi-layout equal-N sweep, multi-suite S/P/F, flywheel, and BC blind-ablation scripts
scripts/                research figure (PNG/SVG) and 1x comparison video generators
tests/                  107 contract, adaptive VRAM, DAgger elision, multi-layout, full-duplex & audit tests
docs/                   full benchmark report, dual-arm schema docs, and roadmap
```

## Acknowledgements

SkyGen draws inspiration from [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA), [OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive), [Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking), and [DexMimicGen](https://arxiv.org/abs/2410.24185), with public verification built on [MuJoCo](https://mujoco.org/) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

<p align="center">
  <img alt="Version 0.9.0" src="https://img.shields.io/badge/SkyGen-v0.9.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Tests 107 Passed" src="https://img.shields.io/badge/Tests-107%20Passed-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="Isaac Sim | LIBERO | MuJoCo" src="https://img.shields.io/badge/Sim-Isaac%20Sim%20%7C%20LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
