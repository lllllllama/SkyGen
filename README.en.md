<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: A Composable, Physics-Verified Runtime for High-Throughput Robot Data Generation</h2>

<h4 align="center">
  <a href="README.md">简体中文</a> | <b>English</b> | <a href="#benchmarks">Benchmarks</a> | <a href="#comparison">Comparison</a> | <a href="#quickstart">Quickstart</a> | <a href="docs/BENCHMARKS.md">Full Report</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen vs Baseline 1x real-time comparison on LIBERO-Spatial" width="100%">
  </a>
</p>

<p align="center"><em>1× real-time side-by-side comparison (single-GPU LIBERO-Spatial, 160 episodes, real 256×256 dual-view EGL frames, stride-2 playback). Left baseline <code>B0</code> (N=4 cold batch + simulated 180ms/8-step wait + synthetic visual noise) requires <b>169.99 s</b> (46 qualified, 974/hr); right <code>SkyGen</code> (N=16 resident pool + privileged teacher → pure-RGB strip + StepGuard early-stop) completes all 160 episodes in <b>14.77 s</b> (124 qualified, 30,229/hr; 11.5× wall / 31.0× qualified). <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">Download 1080p MP4</a></em></p>

## News

- **December 2026** — Released **SkyGen v0.6**: six-contract simulator-agnostic runtime, `Capabilities.batch_coupled` guard for coupled GPU physics solvers, L0 physics-vs-render auto-gating, auditable `StepGuard` early-stop, privileged-to-pure-RGB decoupling (`strip_privileged_info()`), $SE(3)$ expansion prototype, and real-hardware MuJoCo 4.1 / LIBERO benchmarks.
- **November 2026** — Released **SkyGen v0.5**: resident MuJoCo pools, streamed replay verification, and asynchronous three-view RGB export.

## Highlights

- **Six-contract core** — decouples simulator backend, policy/teacher, early-stop guard, native judge, media pipeline, and atomic store across MuJoCo, LIBERO, and dual-arm capture.
- **Resident pooling & L0 auto-gating** — eliminates 30%–42% repeated cold-boot overhead, trims doomed rollouts via `StepGuard`, and profiles render-to-physics cost (`c_r/c_p`) to avoid Pass 1→2 regression when EGL rendering is cheap.
- **Coupled-solver safety** — enforces full-batch cohort locking via `Capabilities.batch_coupled` on coupled GPU physics backends while enabling continuous slot refill on independent CPU/EGL workers.
- **Privileged generation, pure-RGB storage** — allows fast analytical/privileged teachers during rollout while stripping all privileged keys before HDF5 persistence.
- **Anti-cheat physical verification** — gates every committed demonstration on native `check_success()`, `action[t] == state[t+1]` alignment, and zero-drift disk replay verification.

<a id="benchmarks"></a>
## Benchmarks & Comparison

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen multi-simulator speedup bar chart and capability radar chart" width="100%">
</p>

<p align="center"><em>(a) Multi-simulator throughput speedup vs. baseline: left bars show identical-actor, identical-seed runtime S/P/F benchmarks (0 lost episodes); right bars show the single-GPU LIBERO-Spatial system pipeline contrast. (b) Six-axis capability radar comparing verified engineering coverage across related robotics agent/data frameworks.</em></p>

### 1. Real-Hardware Benchmark Summary (Single Run, Native Verification)

| Benchmark & Setup | Baseline (`S` / `B0`) | Naive Parallel (`P_cold`) | Resident (`P_res`) | **SkyGen** | vs. Baseline | vs. Resident | Integrity Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MuJoCo 4.1** (1,024 eps, 50% slip, eq. 8p×2s) | `58.82 s` (`S_warm 54.27s`) | `8.92 s` (`6.60×`) | *(eq. `8p×2s`)* | **`6.57 s`** | **`8.95×`** (`8.26×` warm) | **`1.36×`** | `512/512` (0 lost), `-34.7%` ticks |
| **LIBERO-Spatial** (240 eps, 1-GPU EGL, N=16) | `314.07 s` (`S_warm 218.90s`) | `39.58 s` (`7.93×`) | `26.26 s` (`11.96×`) | **`24.55 s`** | **`12.79×`** (`8.92×` warm) | **`1.07×`** (`1.15×` warm) | `68/68` (0 lost), `0/7` FN, `5/5` replay |
| **LIBERO-Object** (240 eps, 1-GPU EGL, N=16) | `339.28 s` (`S_warm 236.10s`) | `42.60 s` (`7.97×`) | `33.29 s` (`10.19×`) | `35.71 s`* | `9.50×` (`6.61×` warm) | `0.93×`* | `43/43` (0 lost, 0 early-stops), `5/5` replay |
| **LIBERO Pipeline** (160 eps, B1 vs. B0†) | `169.99 s` (`974/hr`) | — | `B2: 26.62 s` (`17.2×`) | **`14.77 s` (`30,229/hr`)** | **`11.5×` wall / `31.0×` qual** | — | `124/160` pass, pure RGB, `5/5` replay |

> <sub>*In the earlier LIBERO-Object run, Arm `F` conservatively included ~2.5 s of post-hoc 5-file disk replay checking inside `wall_s` (~1.00× parity with `P_res` net of spot-check). †Pipeline contrast `B1 vs. B0` combines `N=4→16`, removing simulated `180 ms/8-step` wait, and switching to a privileged teacher (`2.70×` pass rate); `B2` trails `B1` due to two-phase process spawn. Refer to rows 1–3 for isolated same-actor runtime gains.</sub>

<a id="comparison"></a>
### 2. Comparison with Related Frameworks

| Framework | Primary Focus | Reported Scope | Resident Pool & Early-Stop | L0 Auto-Gate & Coupled-Safe | 0-Drift Replay & Pure-RGB | Relation to SkyGen |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **SpecRUA** (`arXiv:2612.14929v1`) | Speculative VLM decoding | `1.18–1.23×` (decode latency) | — | — | — | Single-episode VLM speedup; plugs into Layer 1 |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | Parallel async tool calls | `2.13–5.60×` (tool latency) | — | — | — | Single-episode inference; plugs into Layer 1 |
| **Robodive** (`Skydive-RUA v5.0`) | 3-clock streaming + OTG/CCG | `6.92–9.04×` (live VLM) | Per-episode guard | — | — | Streaming control layer; complements Layer 2 |
| **DexMimicGen** (`arXiv:2410.24185`) | Object-centric $SE(3)$ expansion | `60→21,000` demos | Basic parallel | — | Native success check | Expansion paradigm; prototyped in Layer 3 |
| **SkyGen (Ours)** | **Verified multi-sim runtime** | **Eq-res `1.07–1.36×` / E2E `8.95–12.79×`** | **✓ (Verified)** | **✓ (L0 + `batch_coupled`)** | **✓ (0-drift + pure RGB)** | **Unified runtime hosting all layers** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. Run full unit-test suite
python -m unittest discover -s tests -v

# 2. Equal-process MuJoCo 4.1 S/P/F benchmark (CPU only)
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO L0 auto-gating, S/P/F, and pipeline benchmark (requires LIBERO + EGL)
python examples/bench_libero_spf.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 240 --num-procs 16
python examples/bench_libero_flywheel.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 160 --out-dir runs/flywheel
```

## Repository Structure

```text
skygen/
  backend.py            six-contract protocols, Capabilities.batch_coupled, clean-reset checks
  pool.py               resident slot pool, continuous refill, and locked cohort stepping
  async_bus.py          three-clock bus, SlotArbiter version/drift checks, shared-memory ring
  media_pipeline.py     backpressured async media encoding, VerifiedReplayRunner, atomic store
  cluster.py            multi-process SharedActorBroker and parallel pool orchestration
  streaming_teacher.py  streaming teacher interface and strip_privileged_info() pure-RGB guard
  guards.py             opt-in ContactCommitGuard and SmoothHotSwapOTG (disabled by default)
  expander.py           single-arm and bimanual object-centric SE(3) expansion prototype
  spf_bench.py          same-seed S/P/F decomposition and non-inferiority gate
  adapters/             thin adapters for MuJoCo 4.1 and LIBERO
examples/               reproducible MuJoCo and LIBERO benchmark scripts
scripts/                publication figure and 1x comparison video generators
tests/                  89 contract, scheduling, expansion, and anti-cheat audit unit tests
docs/                   detailed benchmark report, dual-arm schema docs, and roadmap
```

## Documentation

| Section | Description |
| :--- | :--- |
| [Full Benchmark Report](docs/BENCHMARKS.md) | Complete result tables, L0 render-vs-physics roofline ([fig3](media/benchmarks/fig3_latency_breakdown.png)), and reproduction commands |
| [Dual-Arm 3-View Capture](docs/robodojo.md) · [Native 14-D Harness](docs/native.md) | 25 Hz HDF5 schema verification, async 3-view JPEG encoding, and topology autotuning |
| [v0.5 Report (ZH)](docs/v05.md) · [v0.3 Baseline (ZH)](docs/stack.md) | Historical 4-GPU state sharding (5,699 ep/s) and earlier CPU demo |
| [Developer Guide (ZH)](docs/guide.md) · [Roadmap (ZH)](docs/roadmap.md) | Extension interfaces, release gates, and upcoming milestones |

## Acknowledgements

SkyGen draws inspiration from [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA), [OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive), and [DexMimicGen](https://arxiv.org/abs/2410.24185), with public verification built on [MuJoCo](https://mujoco.org/) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).

<p align="center">
  <img alt="Version 0.6.0" src="https://img.shields.io/badge/SkyGen-v0.6.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="MuJoCo 4.1" src="https://img.shields.io/badge/MuJoCo-4.1-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="LIBERO EGL" src="https://img.shields.io/badge/LIBERO-EGL-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
