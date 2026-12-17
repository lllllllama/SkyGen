<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/brand/logo-dark.svg">
  <img alt="SkyGen" src="media/brand/logo-light.svg" width="310">
</picture>

<p><b>Full-Duplex Multi-Layout Pipelining &amp; Physics-Verified Runtime for Embodied Data Generation</b></p>

<p>
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="#showcase">Simulation Matrix</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#bc-parity">Bit-Exact &amp; BC</a> · <a href="#comparison">Comparison</a> · <a href="#quickstart">Quickstart</a> · <a href="docs/BENCHMARKS.md">Full Report</a>
</p>

</div>

---

**SkyGen** is a full-duplex multi-layout pipelining and physics-verified runtime (**v0.9.0**) for embodied robot trajectory generation across **LIBERO**, **MuJoCo 4.1**, and **Isaac Sim–class** GPU simulators. Combining **task-affinity layout scheduling** (`58 → 8` cold scene rebuilds, `-7.25×`), **multi-slot full-duplex micro-batching** (`1.40–1.76×` vs. same-scheduler `Skydive N=8` and `2.17–2.53×` whole-system vs. `Base` in the 180–300 ms inference-bound regime), and **disjoint-calibrated guards + SHA-256 bit-exact auditing** (`38/38` exact, `0` audited FN flips), SkyGen scales verified demonstration throughput without sacrificing layout diversity or physical fidelity.

<a id="showcase"></a>
## Embodied Simulation Matrix

<table width="100%">
  <tr>
    <td width="33.3%" valign="top">
      <a href="#benchmarks"><img src="media/showcase/card_libero_pool.png" alt="LIBERO 8-scene 64 unique layouts full-duplex pool" width="100%"></a>
      <br><b>LIBERO Multi-Scene Pool</b>
      <br><code>10,348/h</code> (<b>2.17×</b> Base / <b>1.40×</b> Skydive) · 64 unique layouts · 8 rebuilds
      <br><sub><code>python examples/bench_multilayout_v08.py</code></sub>
    </td>
    <td width="33.3%" valign="top">
      <a href="media/skygen.mp4"><img src="media/showcase/card_mujoco_stack.png" alt="MuJoCo 4.1 physics verification and calibrated phase guard" width="100%"></a>
      <br><b>MuJoCo 4.1 Physics &amp; Guard</b>
      <br><code>6.57 s</code> / 1,024 eps (<b>8.95×</b> E2E / <b>1.36×</b> vs. P) · <code>0</code> lost · <code>-34.7%</code> ticks
      <br><sub><code>python examples/bench_mujoco_spf.py</code></sub>
    </td>
    <td width="33.3%" valign="top">
      <a href="#bc-parity"><img src="media/showcase/card_dualcam_audit.png" alt="Dual-camera pure RGB and SHA-256 bit-exact dataset audit" width="100%"></a>
      <br><b>Dual-Cam Pure-RGB Audit</b>
      <br><code>38/38</code> bit-identical SHA-256 (<b>1.99×</b> wall) · 2-seed BC <code>96.7%</code> parity
      <br><sub><code>python -m unittest discover -s tests</code></sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen 1x real-time equal-process N=8 multi-layout race on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><sub>Equal-process <code>N=8</code> side-by-side speed race (single-GPU LIBERO EGL, 8 scenes × 8 unique held-out layouts = 64 strictly unique layouts, 180 ms policy latency; 0–6.2 s cold init shown at 4×, 6.2–18.0 s active race at strict <b>1× real time</b>): at <b>18.0 s</b>, <b>SkyGen (N=8×M=4 + Guard)</b> finishes <b>64/64 (100%)</b> (<code>10,348/h</code>, identical 18/18 passing layouts, 0/27 FN), while <b>Skydive-style N=8</b> is at <b>41/64 (64%, +13.2 s left)</b> and <b>Base Stop-Wait</b> is at <b>22/64 (34%, +30.3 s left)</b>. <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">Download 1080p 30fps HD MP4 (2.9 MB)</a> · <a href="media/skygen.gif">MuJoCo Capture GIF</a></sub></p>

## Runtime Stack (v0.9)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/brand/arch-dark.svg">
    <img alt="SkyGen v0.9 Runtime Architecture: Simulate, Pipeline, Elide and Capture, Verify" src="media/brand/arch-light.svg" width="100%">
  </picture>
</p>

- **01 · Multi-Layout Affinity & Adaptive VRAM Packing** — `LayoutUniquenessGuard` enforces `unique_layout_ratio = 1.0`; `TaskAffinityLayoutScheduler` cuts cross-scene cold rebuilds from `58` to `8`; `VramAutoscaler` + `AdaptiveWorkQueue` dynamically compute safe concurrency `K*` from live NVML/RAM/CPU budgets while keeping each coupled GPU simulator cohort strictly intact (`0.0000 mm` cross-cohort drift) with automatic OOM work-stealing downgrade.
- **02 · Full-Duplex Multi-Slot Pipelining & Zero-Padding Micro-Batching** — `FullDuplexSlotPool`, `FullDuplexController`, and `RTCChunkSplicer` combine 3-clock streaming with `M`-slot async RPC interleaving so fast simulators never starve at `50–300 ms` policy latency; `PhaseStaggerPlan` + `CoalescingBatchBroker` (with bounded timeout & fatal-error drain) + `ZeroPaddingBucketer` + `DynamicPolicyBatcher` add wall-clock staggering and exact-shape zero-padding batching.
- **03 · Zero-Loss DAgger Compute Elision & Verification-Window Tail Stop** — `DaggerComputeElider` skips discarded action-chunk diffusion during `REPLAY`/`TAKEOVER` overrides (preserving per-episode RNG progression with a fail-closed execution guard); `VerificationWindowStopper` halts coupled cohorts as soon as every active target clears its post-handback physical verification window, alongside `ActiveTargetCohortGate`, `PrefixDriftHealer`, and backpressured `media_pipeline` encoding.
- **04 · Disjoint-Calibrated Guards & Bit-Exact Verification** — `MultiTaskGuardRegistry` calibrates progress envelopes strictly on disjoint held-out splits (`0/27` early-stop overlap with passing layouts); every rollout passes through `strip_privileged_info()` pure-RGB stripping, native `check_success()` gating, and `per_demo_sha256` auditing (`38/38` exact).

> **Operating Regime Guide**: For **sim-bound / low-latency local policies** (`0 ms` replay or fast local policies), default to **`M=1` resident pools + `TaskAffinityLayoutScheduler` + scaling worker count `N`** to eliminate cold rebuilds with minimal VRAM (`M=4` brings no gain in the sim-bound regime). Enable **`M > 1` full-duplex multi-slot pipelining + disjoint guards** for **inference-bound remote or large VLA/diffusion policies (`50–300 ms`)** where hiding RPC latency dominates.

<a id="benchmarks"></a>
## Benchmarks

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen equal-process N=8 multi-layout latency sweep and 6-axis radar" width="100%">
</p>

<p align="center"><sub>(a) Strictly equal-process (<code>N=8</code>) multi-layout latency sweep (8 LIBERO-Spatial scenes × 8 disjoint held-out layouts = 64 unique layouts; calibration split strictly disjoint from eval; all 6 arms match exact 18/64 = 28.12% pass rate with 0/7 audited FN flips). (b) Six-axis capability radar across related frameworks.</sub></p>

### 1. Equal-Process (`N=8`) Multi-Layout Policy Latency Sweep (8 Scenes × 64 Strictly Unique Layouts, 1 GPU EGL)

| Latency | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Base_MultiSlot` (`N=8×M=4`) | `Skydive-style` (**Equal `N=8`**) | **SkyGen (`N=8×M=4`)** | vs. Base | vs. `Base+M=4` | vs. `Skydive N=8` |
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

| Benchmark & Verification | Baseline | Control / Ablation | **SkyGen** | Key Result | Integrity & Audit |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial / Object / Goal** (`N=16`, 128 eps) | `S: 1.0×` | `P_res: 8.8–11.2×` | **`F: 11.6–13.0×`** | **`F/P_res = 1.07–1.37×`** | Audited FN `0/13` & `0/19`; `0` lost on Object/Goal (`Δ=-1` Spatial) |
| **MuJoCo 4.1** (`8p×2s`, 1,024 eps, 50% slip) | `S: 58.82 s` | `P: 8.92 s` | **`F: 6.57 s`** | **`F/P = 1.36×` (`8.95×` E2E)** | `512/512` (`0` lost), `-34.7%` ticks |
| **In-Memory 3-Layer Flywheel** (`160` eps, sim 180 ms VLM) | `B0: 282/h` | `B1: 15,183/h` | **`B2: 21,536/h`** | **`1.42× vs. B1`** (VLM `-12.8×`) | `160/160` unique init hashes (simulated single run) |
| **Unique-Layout Bit-Exact & 2-Seed BC** (`38` unique layouts, 60-ep integrity check†) | `Base RGB: 91.7%` (`55/60`, `42.2 s`) | `Blind Proprio: 95.0%` (`57/60`) | **`SkyGen RGB: 96.7%`** (`58/60`, **`21.3 s`**) | **`38/38` bit-identical `(actions, proprio)`** (`1.99×` @ 180 ms) | Fisher `p≈0.44` (parity); blind control reported† |

> <sub>†Scope & blind-ablation note: The SHA-256 check hashes `(actions, proprio)` arrays (excluding RGB/metadata) across all 38 tested passing layouts at `180 ms` (`N=8×M=4` vs. `N=4`, replay of 40 base demos, not production `qual/h`). Because both datasets are bit-identical, BC score differences reflect training noise (`p≈0.44`), and `BC_ProprioOnly_Blind` reaching `57/60 (95.0%)` confirms single-task BC serves strictly as an integrity check rather than a visual-quality discriminator.</sub>

<a id="comparison"></a>
## Comparison with Related Projects

| Framework | Primary Focus | Full-Duplex Overlap | Multi-Layout Affinity | Disjoint Guard | In-Memory Flywheel | Bit-Exact & Pure-RGB Audit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | Speculative VLM decoding | Partial (-wait) | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | Parallel async tool calls | Partial (batch) | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 3-clock streaming + OTG/CCG | **✓** (1 slot) | — | Per-ep guard | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | Object-centric SE(3) expansion | — | Basic parallel | — | **✓** | Native success check |
| **SkyGen v0.9 (Ours)** | **Multi-layout full-duplex runtime** | **✓ (1-slot + M-slot)** | **✓ (100% unique)** | **✓ (Disjoint cal)** | **✓ (Single-pool)** | **✓ (38/38 SHA-256 + RGB)** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. Run full core test suite (109 tests: VRAM autoscale, DAgger elision/window stopper, timeout broker, layout scheduler, full-duplex, guards)
python -m unittest discover -s tests -v

# 2. Equal-process MuJoCo 4.1 S/P/F benchmark (CPU only)
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO multi-layout equal-N=8 latency sweep (8 scenes x 64 unique layouts) & 2-seed BC blind ablation
python examples/bench_multilayout_v08.py \
  --bddl-dir <libero_spatial_bddl_dir> \
  --demo-dir <libero_spatial_demo_dir> \
  --out-dir runs/v08_multilayout
```

<details>
<summary><b>Release History (v0.9 / v0.8 / v0.7)</b></summary>

- **December 2026 — SkyGen v0.9**: Added GPU-physics (Isaac Sim–class) adaptive VRAM auto-scaling and zero-loss DAgger primitives—`VramAutoscaler` + `AdaptiveWorkQueue`, `CoalescingBatchBroker` (with bounded timeout & fatal-drain safety) + `PhaseStaggerPlan` + `ZeroPaddingBucketer`, `DaggerComputeElider` + `VerificationWindowStopper` + `ActiveTargetCohortGate` + `PrefixDriftHealer`, plus `DynamicPolicyBatcher` (`109` core unit tests passing).
- **December 2026 — SkyGen v0.8**: Added native multi-layout / multi-task diversity scheduling (`LayoutUniquenessGuard`, `TaskAffinityLayoutScheduler`, `MultiTaskGuardRegistry`), outperforming all 5 equal-process (`N=8`) baselines across 64 unique layouts at `50–300 ms`, with `38/38` SHA-256 bit-exact parity and 2-seed BC + blind-proprio ablation.
- **December 2026 — SkyGen v0.7**: Released full-duplex multi-slot pipelining (`FullDuplexSlotPool`, `FullDuplexController`, `RTCChunkSplicer`), auto-calibrated phase guards, and single-pool in-memory 3-layer flywheel.

</details>

<details>
<summary><b>Repository Structure &amp; Docs</b></summary>

```text
skygen/
  vram_autoscale.py     VramAutoscaler NVML/RAM/CPU auto-sizing & AdaptiveWorkQueue OOM work-stealing
  duplex_broker.py      PhaseStaggerPlan stagger, ZeroPaddingBucketer & CoalescingBatchBroker (bounded timeout/drain)
  dagger_elision.py     DaggerComputeElider, VerificationWindowStopper, ActiveTargetCohortGate & PrefixDriftHealer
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
tests/                  109 contract, adaptive VRAM, DAgger elision/stopper, multi-layout, full-duplex & audit tests
docs/                   full benchmark report (BENCHMARKS.md), dual-arm schema (robodojo.md), roadmap (roadmap.md)
```

- [Full Benchmark Report (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) · [Dual-Arm Three-View Schema (`docs/robodojo.md`)](docs/robodojo.md) · [Roadmap (`docs/roadmap.md`)](docs/roadmap.md) · [Brand Guidelines (`media/brand/README.md`)](media/brand/README.md)

</details>

## Acknowledgements

SkyGen draws inspiration from [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA), [OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive), [Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking), and [DexMimicGen](https://arxiv.org/abs/2410.24185), with public verification built on [MuJoCo](https://mujoco.org/) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

<p align="center">
  <img alt="Version 0.9.0" src="https://img.shields.io/badge/SkyGen-v0.9.0-0f766e?style=flat-square&labelColor=475569" height="20"/>&nbsp;
  <img alt="Tests 109 Passed" src="https://img.shields.io/badge/Tests-109%20Passed-0f766e?style=flat-square&labelColor=475569" height="20"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="20"/>&nbsp;
  <img alt="Isaac Sim | LIBERO | MuJoCo" src="https://img.shields.io/badge/Sim-Isaac%20Sim%20%7C%20LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="20"/>
</p>
