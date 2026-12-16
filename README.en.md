<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: Full-Duplex Multi-Slot Pipelining & Physics-Verified Runtime for Robot Data Generation</h2>

<h4 align="center">
  <a href="README.md">简体中文</a> | <b>English</b> | <a href="#benchmarks">Benchmarks</a> | <a href="#bc-parity">Training Parity</a> | <a href="#comparison">Comparison</a> | <a href="#quickstart">Quickstart</a> | <a href="docs/BENCHMARKS.md">Full Report</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen v0.7 1x real-time equal-latency comparison on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><em>1× real-time side-by-side race (single-GPU LIBERO EGL, equal 180 ms policy latency, real 256×256 dual-view frames and measured timestamps). Left: <code>Baseline Stop-and-Wait (N=8)</code> blocks every 8 ticks (6,636 eps/hr). Center: <code>Skydive-style Streaming (N=1)</code> single-env reference (1,627 eps/hr; note N=1, not equal-process). Right: <code>SkyGen v0.7 Full-Duplex Pool (N=8×M=4 + Guard)</code> finishes all 48 episodes in <b>13.0 s</b> (<b>12,257 eps/hr</b>; equal-process <b>1.85× vs. Base</b>, identical 15/48 pass rate, 0/5 audited FN flips). <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">Download 1080p MP4 (2.4 MB)</a></em></p>

## News

- **December 2026** — Released **SkyGen v0.7**: introduces **full-duplex multi-slot pipelining** (`FullDuplexSlotPool`, `FullDuplexController`, `RTCChunkSplicer`), **auto-calibrated multi-checkpoint phase guards** (`CalibratedPhaseGuard`, `MonotoneGuardSpec`), and a **single-pool in-memory 3-layer flywheel**, verified on real LIBERO EGL (`0 / 50 / 180 / 300 ms` equal-process sweep, Spatial/Object/Goal suites, and pure-RGB closed-loop BC non-degradation check; `96/96` unit tests passing).
- **December 2026** — Released **SkyGen v0.6**: six-contract simulator-agnostic runtime, `Capabilities.batch_coupled` guard, L0 render-vs-physics auto-gating, and `strip_privileged_info()` pure-RGB decoupling.

## Highlights

- **Full-duplex multi-slot pipelining (`FullDuplexSlotPool` & `FullDuplexController`)** — synthesizes 3-clock streaming (`ContactCommitGuard`, `SmoothHotSwapOTG`), RTC exponential soft-mask splicing (`RTCChunkSplicer`), and speculative snapshot rollback. When GPU simulation runs faster than policy inference, interleaving `M` resident slots per worker hides `50–300 ms` inference latency with **zero stale chunks and bit-exact action parity** against Stop-and-Wait.
- **Auto-calibrated multi-checkpoint early-stop (`CalibratedPhaseGuard` & `MonotoneGuardSpec`)** — learns conservative multi-checkpoint (`45% / 62% / 78%`) progress lower bounds directly from seed demos, generalizing across LIBERO Spatial/Object/Goal without task-specific heuristics while retaining a `20%` full-horizon FN audit (0 observed FN flips across audited samples).
- **Single-pool in-memory 3-layer flywheel** — hands off verified Layer-1 seeds directly to Layer-3 object-centric $SE(3)$ expansion inside one persistent resident pool (eliminating second-phase process respawn and cutting VLM calls `12.8×`) while tracking `init_state_sha256` layout diversity.
- **Verified downstream training parity** — enforces `strip_privileged_info()`, `action[t] == state[t+1]` alignment, and native `check_success()`; pure dual-cam RGB + proprio BC policies trained on SkyGen data match or exceed baseline closed-loop success at `4.81×` lower generation time.
- **Multi-sim & coupled-solver safety** — one six-contract kernel across MuJoCo 4.1, LIBERO EGL, and dual-arm 3-view capture; `Capabilities.batch_coupled` locks cohort execution on coupled GPU physics solvers.

<a id="benchmarks"></a>
## Benchmarks

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen v0.7 equal-hardware latency sweep and 6-axis capability radar" width="100%">
</p>

<p align="center"><em>(a) Equal-process (N=8) policy latency sweep on single-GPU LIBERO-Spatial EGL (0 / 50 / 180 / 300 ms; identical seeds and plans; all N=8 arms match exact 15/48 = 31.25% pass rate with 0 FN). (b) Six-axis verified capability radar across related frameworks.</em></p>

### 1. Equal-Hardware Policy Latency Sweep (LIBERO-Spatial, 1 GPU EGL, Replan Every 8 Ticks)

> Note: `SpecRUA-style` (`-18%` wait), `FlashRUA-style` (`-35%` async batch wait), and `Skydive-style` (`N=1` 3-clock streaming) are controlled protocol implementations evaluated on the exact same simulator, GPU, seeds, and action plans to isolate runtime architecture gains cleanly.

| Policy Latency | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Skydive-style` (`N=1`) | **SkyGen v0.7 (`N=8×M=4`)** | vs. Base | vs. FlashRUA | vs. Skydive (`N=1`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `13,939/h` | `16,615/h` | `16,423/h` | `3,020/h` | `14,793/h` | `1.06×` | `0.90×`* | `4.90×` (`6.12×` qual) |
| **`50 ms`** | `11,092/h` | `12,211/h` | `12,522/h` | `2,915/h` | **`14,177/h`** | **`1.28×`** | **`1.13×`** | **`4.86×`** (`6.08×` qual) |
| **`180 ms`** | `6,636/h` | `7,483/h` | `8,213/h` | `1,627/h` | **`12,257/h`** | **`1.85×`** | **`1.49×`** | **`7.53×`** (`9.42×` qual) |
| **`300 ms`** | `4,624/h` | `5,412/h` | `5,834/h` | `1,075/h` | **`10,085/h`** | **`2.18×`** | **`1.73×`** | **`9.38×`** (`11.72×` qual) |

> <sub>*Scope note (single run): At offline `0 ms` over a short 48-ep window, `M=4` slot init amortizes over only 6 eps/proc (`0.89–0.90×` vs Spec/Flash-style); for pure `0 ms` offline runs, use the `M=1` resident pool below (`1.07–1.37×` vs `P_res`). Because `M=4` multiplexes 4 resident env slots per worker (`32` vs `8` slots), these numbers measure equal-process (`N=8`) single-GPU throughput; `Skydive-style` is a single-env (`N=1`) reference (linearly normalized per-proc at `180–300 ms` is `0.94–1.17×`; equal-process `N=8` Skydive and `Base+M=4` controls remain future work). All `N=8` arms match exact `15/48` (`31.25%`) pass rate with `0/5` observed FN flips in the small-sample audit.</sub>

<a id="bc-parity"></a>
### 2. Multi-Suite Calibrated Guard (S/P/F) & Downstream Pure-RGB BC Training Parity

<p align="center">
  <img src="media/benchmarks/fig_multisuite_and_bc.png" alt="Multi-suite CalibratedPhaseGuard speedup and pure-RGB BC training parity" width="100%">
</p>

| Benchmark & Verification | Baseline (`S` / `B0` / `Base`) | Naive Parallel (`P_cold`) | Resident (`P_res`) | **SkyGen v0.7** | Key Multiplier | Integrity & Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial** (`N=16`, 128 eps) | `1.00×` | `2.58×` | `11.15×` | **`13.04×`** | **`F/P_res = 1.17×`** | `50` early-stops, `0/13` FN (`-1` border ep) |
| **LIBERO-Object** (`N=16`, 128 eps) | `1.00×` | `1.05×` | `8.78×` | **`12.03×`** | **`F/P_res = 1.37×`** | `71` early-stops, `0/19` FN, `0` lost |
| **LIBERO-Goal** (`N=16`, 128 eps) | `1.00×` | `3.20×` | `10.88×` | **`11.64×`** | **`F/P_res = 1.07×`** | `0` early-stops, `0` lost |
| **MuJoCo 4.1** (`8p×2s`, 1,024 eps, 50% slip) | `58.82 s` | `8.92 s` (`6.60×`) | *(eq. `8p×2s`)* | **`6.57 s`** | **`F/P = 1.36×` (`8.95×` E2E)** | `512/512` (`0` lost), `-34.7%` ticks |
| **In-Memory 3-Layer Flywheel** (`160` eps, sim 180 ms VLM) | `B0: 282 qual/h` *(N=4 cold)* | `B1: 15,183/h` | — | **`B2: 21,536 qual/h`** | **`1.42× vs B1`** *(sim single run)* | VLM calls `-12.8×` (`1129→88`), `160` unique init hashes |
| **Pure-RGB BC Closed-Loop** (`30` rollouts, 1 seed†) | `Base-40`: `50.2 s` → **`93.3%`** (`28/30`) | — | `SG-40`: **`10.4 s`** → **`96.7%`** (`29/30`) | `SG-80`: **`20.9 s`** → **`93.3%`** (`28/30`) | **`4.81×` eq-N gen speedup** *(parity)* | Exact `3,154` steps, `0` privileged fields, `9/10` held-out |

> <sub>†Seed-matched dual-camera `84×84` SpatialSoftmax CNN + 9-D proprio action-chunking BC (`H=8`, 80 epochs, single seed) evaluated closed-loop in real LIBERO (`env.check_success()`) across 30 initial states (20 seen + 10 held-out). At `n=30`, `29/30` vs. `28/30` has a 95% CI spanning `-11` to `+18 pp`; this establishes **non-degraded BC parity at `4.81×` faster data generation**, not superiority in accuracy.</sub>

<a id="comparison"></a>
## Comparison with Related Projects

| Framework | Core Focus | Full-Duplex Overlap | Resident Multi-Slot Pool | Auto-Calibrated 0-FN Guard | In-Memory Seed Flywheel | Pure-RGB & BC Parity Verified |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | Speculative VLM decoding | Partial (-wait) | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | Parallel async tool calls | Partial (batch) | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 3-clock streaming + OTG/CCG | **✓** (1 env) | — | Per-ep guard | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | Object-centric $SE(3)$ expansion | — | Basic parallel | — | **✓** | Native success check |
| **SkyGen v0.7 (Ours)** | **Full-duplex multi-slot verified runtime** | **✓ (1-slot + M-slot)** | **✓ (Coupled-safe)** | **✓ (Multi-suite)** | **✓ (Single-pool)** | **✓ (Pure-RGB + BC)** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. Run full 96-test suite (full-duplex, RTC splice, multi-slot pool, calibrated guard, anti-cheat audits)
python -m unittest discover -s tests -v

# 2. Equal-process MuJoCo 4.1 S/P/F benchmark (CPU only)
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO latency sweep (0/50/180/300 ms), multi-suite S/P/F, and pure-RGB BC parity (requires LIBERO + EGL)
python examples/bench_latency_sweep_v2.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir runs/sweep
python examples/verify_bc_training_parity.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir runs/bc_parity
```

## Repository Structure

```text
skygen/
  full_duplex.py        FullDuplexSlotPool interleaving, FullDuplexController, RTCChunkSplicer, speculative rollback
  adaptive_guard.py     CalibratedPhaseGuard multi-checkpoint auto-calibration & MonotoneGuardSpec zero-FN bounds
  backend.py            six-contract protocols, Capabilities.batch_coupled, clean-reset verification
  pool.py               resident slot pool, continuous refill, and locked cohort stepping
  async_bus.py          three-clock bus, SlotArbiter version/drift checks, shared-memory ring
  media_pipeline.py     backpressured async media encoding, VerifiedReplayRunner, atomic store
  streaming_teacher.py  streaming teacher interface and strip_privileged_info() pure-RGB guard
  guards.py             opt-in ContactCommitGuard and SmoothHotSwapOTG
  expander.py           single-arm and bimanual object-centric SE(3) expansion
  adapters/             thin adapters for MuJoCo 4.1 and LIBERO
examples/               latency sweep, multi-suite S/P/F, in-memory flywheel, and BC parity scripts
scripts/                research figure (PNG/SVG) and 1x comparison video generators
tests/                  96 contract, full-duplex, calibrated guard, expansion, and anti-cheat unit tests
docs/                   full benchmark report, dual-arm schema docs, and roadmap
```

## Documentation

| Section | Description |
| :--- | :--- |
| [Full Benchmark Report](docs/BENCHMARKS.md) | Complete v0.7 tables, L0 render-vs-physics roofline ([fig3](media/benchmarks/fig3_latency_breakdown.png)), and reproduction commands |
| [Dual-Arm 3-View Capture](docs/robodojo.md) · [Native 14-D Harness](docs/native.md) | 25 Hz HDF5 schema verification, async 3-view JPEG encoding, and topology autotuning |
| [v0.5 Report (ZH)](docs/v05.md) · [v0.3 Baseline (ZH)](docs/stack.md) | Historical 4-GPU state sharding (5,699 ep/s) and earlier CPU demo |
| [Developer Guide (ZH)](docs/guide.md) · [Roadmap (ZH)](docs/roadmap.md) | Extension interfaces, release gates, and upcoming milestones |

## Acknowledgements

SkyGen draws inspiration from [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA), [OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive), [Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking), and [DexMimicGen](https://arxiv.org/abs/2410.24185), with public verification built on [MuJoCo](https://mujoco.org/) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

<p align="center">
  <img alt="Version 0.7.0" src="https://img.shields.io/badge/SkyGen-v0.7.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Tests 96 Passed" src="https://img.shields.io/badge/Tests-96%20Passed-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="LIBERO & MuJoCo" src="https://img.shields.io/badge/Sim-LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
