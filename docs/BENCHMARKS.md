# SkyGen 3-Layer Composable Data-Generation Benchmarks

> All figures, tables, and the 1× real-time racing video below are generated directly from real simulator runs (MuJoCo 4.1 & LIBERO EGL) with strict native task verification (`env.check_success()`), zero-drift replay auditing, and pure-RGB dataset decoupling.

---

## 1× Real-Time Side-by-Side Racing Demo (LIBERO-Spatial, Single GPU)

![SkyGen 1x Real-Time Racing Demo Preview](../media/benchmarks/skygen_racing_preview.gif)

- **Full 1080p 30 FPS Video**: [skygen_racing_demo_1080p.mp4](../media/benchmarks/skygen_racing_demo_1080p.mp4)
- **What is shown**: 100% real `256×256` LIBERO EGL dual-camera frames (`agentview` + `robot0_eye_in_hand`) driven by exact measured wall-clock event traces (`160` episodes, single GPU).
  - **Left (`Baseline B0`)**: `N=4` cold-boot static batch + **simulated** `180 ms` per 8-step synchronous wait + synthetic visual noise (`28.8%` pass rate). Needs **`169.99 s`** to complete 160 episodes (`46` qualified = **`974 qual/hr`**).
  - **Right (`SkyGen B1`)**: `N=16` resident hot pool + zero simulated wait + privileged analytical teacher (`strip_privileged_info()` -> pure-RGB HDF5) + `StepGuard` early-stop (`10` early-stopped; live clip `fail_1` flagged at tick `59/92`). Finishes **all 160 episodes in `14.77 s`** (`124` qualified, `77.5%` pass = **`30,229 qual/hr`**, system-level `31.0× = 11.51× wall × 2.70× pass-rate`, `5/5` HDF5 replay verified, `0.0000` state drift; single run, stride-2 RGB clips).

---

## 1. Three-Layer Orthogonal Architecture

| Layer | Module(s) | Core Responsibility | Key Invariant / Anti-Cheat Guarantee |
| :--- | :--- | :--- | :--- |
| **Layer 1: Streaming Teacher & Control** | `skygen/streaming_teacher.py`, `skygen/guards.py` | 3-clock streaming multi-phase controller + opt-in `SmoothHotSwapOTG` & `ContactCommitGuard`; **Privileged Teacher -> Pure-RGB Store** decoupling | `strip_privileged_info()` removes all privileged keys before persistence; guards default `enabled=False` for bit-exact replay paths |
| **Layer 2: 6-Contract Runtime Engine** | `skygen/{backend,pool,async_bus,media_pipeline,cluster,tuning,spf_bench}.py` | Resident multi-process pool, dynamic work-stealing / continuous slot refill, L0 physics-vs-render auto-gating, `StepGuard` early-stop, bounded async HDF5 I/O | `Capabilities.batch_coupled` locks full-batch synchronous execution on coupled GPU physics solvers; `F/S = P/S × F/P` with `0` lost qualified seeds |
| **Layer 3: Object-Centric Seed Expander** | `skygen/expander.py` | Single-arm & bimanual (`Parallel` / `Coordination` / `Sequential`) $SE(3)$ object-centric trajectory expansion with quintic interpolation | Zero VLM/VLA inference cost during expansion; every expanded rollout must pass native `check_success()` + HDF5 readback replay |

---

## 2. Multi-Simulator Real-Hardware Results

![SkyGen Multi-Simulator Throughput & Orthogonal 3-Layer Speedup](../media/benchmarks/fig1_throughput_speedup.png)

### Comparison A — Pure Runtime Engine S/P/F (Identical Actor, Identical Seeds, Zero Synthetic Latency)

| Simulator & Workload | Arm `S` (Serial Cold) | Arm `P_cold` / `P_static` | Arm `P_res` (Resident) | **SkyGen Full (`F`)** | `F / S` | `F / P` | Integrity Gate |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MuJoCo 4.1 Stack** (`1024` eps, `50%` slip, **equal `8p×2s`**) | `58.82 s` (`8.70/s`) | `8.92 s` (`57.41/s`) | *(same `8p×2s`)* | **`6.57 s` (`77.88/s`)** | **`8.95×`** | **`1.36×`** | `512/512` (`0` lost), `-34.7%` ticks |
| **MuJoCo 4.1 Stack** (`256` eps, `70%` slip, **equal `8p×2s`**) | `14.11 s` (`5.46/s`) | `2.57 s` (`29.96/s`) | *(same `8p×2s`)* | **`2.52 s` (`30.51/s`)** | **`5.59×`** | **`1.02×`** *(spawn-bound)* | `77/77` (`0` lost), `-48.5%` ticks |
| **LIBERO-Spatial** (`240` eps, 1-GPU EGL, `N=16`, symmetric) | `314.07 s` (`779/hr`) | `39.58 s` (`6,185/hr`) | `26.26 s` (`9,321/hr`) | **`24.55 s` (`9,971/hr`)** | **`12.79×`** | **`1.61×`** vs `P_cold` / **`1.07×`** vs `P_res` | `68/68` (`0` lost), `0/7` FN, `5/5` replay |
| **LIBERO-Object** (`240` eps, 1-GPU EGL, `N=16`) | `339.28 s` (`456/hr`) | `42.60 s` (`3,634/hr`) | `33.29 s` (`4,650/hr`) | `35.71 s`* (`4,335/hr`) | `9.50×` (`6.61×` vs `S_warm`) | `0.93×`* vs `P_res` / `1.19×`* vs `P_cold` | `43/43` (`0` lost, `0` early-stops), `5/5` replay |

*\*Note: `LIBERO-Spatial` uses symmetric worker-join timing across `S/P_cold/P_res/F` (so `F` cleanly outperforms both `P_cold` (`1.61×`) and `P_res` (`1.07×`, warm `1.15×`)); in the earlier `LIBERO-Object` run, Arm `F`'s `wall_s` conservatively included ~2.5 s of post-hoc 5-file HDF5 replay verification.*

### Comparison B — End-to-End 3-Layer Agent Data-Generation Flywheel (LIBERO-Spatial, 160 eps, 1-GPU EGL)

*Protocol note: Uses real LIBERO MuJoCo/robosuite physics + real EGL rendering + native `env.check_success()`, combined with a controlled `180 ms / 8-step` synchronous VLM stop-and-wait latency & visual-vs-privileged error model.*

| Arm | Workers | Wall Time | Qualified | Native Pass Rate | Qualified / Hour | Wall Gain | Effective Qualified Gain | Integrity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`B0` Stop-and-Wait Agent** | `N=4` cold | `169.99 s` | `46 / 160` | `28.8%` | `974 / hr` | `1.00×` | `1.00×` | Native `check_success()` |
| **`B2` 3-Layer Prototype** *(10 seeds + 150 single-arm expanded, 2-phase cold spawn incl. 7.2s overhead)* | `N=16` | `26.62 s` | `124 / 160` | `77.5%` | `16,772 / hr` | `6.39×` | `17.22×` *(below B1)* | `5/5` HDF5 replay (`guard_fn_checked=0`) |
| **`B1` L1+L2 Streaming Teacher + Pool + StepGuard** | `N=16` | **`14.77 s`** | **`124 / 160`** | **`77.5%`** | **`30,229 / hr`** | **`11.51×`** | **`31.03×`** *(`11.51× × 2.70×`)* | `5/5` HDF5 replay, pure RGB (`guard_fn_checked=0`) |

---

## 3. Cross-Framework Positioning (`[Full-Text Verified]`)

![Cross-Framework Positioning & 3-Layer Matrix](../media/benchmarks/fig2_cross_framework_matrix.png)

Rather than competing with single-point cloud-VLM accelerators, SkyGen provides the **missing composable simulator runtime + privileged-to-pure-RGB teacher + zero-VLM expansion flywheel**:

- **SpecRUA (`arXiv:2612.14929v1`)**: Speculative VLM decoding (`1.18–1.23×`, latency `-15% to -19%`). Orthogonally accelerates Layer-1 VLM inference only.
- **FlashRUA v3 (`arXiv:2612.13580v3`)**: Parallel async tool calls (`2.13×` LIBERO-10 / RoboSuite, up to `5.60×` Tower of Hanoi). Single-episode agent execution only.
- **OpenDCAI Robodive (`Skydive-RUA v5.0`)**: 3-clock streaming VLM control with `SmoothHotSwapOTG` & `ContactCommitGuard` (`6.92–9.04×` vs stop-and-wait VLM on LIBERO spatial). SkyGen adopts opt-in OTG/CCG at Layer 1 and adds Layers 2 & 3 underneath.
- **DexMimicGen (`arXiv:2410.24185`)**: Object-centric `Parallel`/`Coordination`/`Sequential` $SE(3)$ expansion (`60 -> 21,000` demos, `29.1%–76.4%` generation pass rate on BiGym). SkyGen generalizes this into Layer 3 (`skygen/expander.py`) executed directly atop Layer 2's resident pool & audit pipeline.

---

## 4. Latency Profiling, L0 Auto-Gating & Early-Stop Efficiency

![Latency Breakdown, L0 Roofline & StepGuard Savings](../media/benchmarks/fig3_latency_breakdown.png)

1. **Cold-Boot Elimination**: Serial cold LIBERO spends **`31.1%`** (`99.4 s / 319.8 s`) and naive `P_cold` spends **`41.5%`** (`17.0 s / 40.9 s`) on repeated process & EGL initialization; resident pooling amortizes boot once (`6.1–7.1 s`).
2. **L0 Hardware Roofline Prevents Pass 1→2 Regression**: On modern GPU EGL, `c_r = 0.32–0.60 ms/step` vs CPU MuJoCo physics `c_p = 6.15–8.05 ms/step` (`1 + c_r/c_p = 1.05–1.07× < 1.5×`). SkyGen's L0 gate automatically selects **online resident rendering**, preventing the empirical regression observed when forcing Pass 1→2 (`5.21×` vs `7.34×` online on `N=8`).
3. **Zero-FN `StepGuard` Early-Stop**: Cuts `34.7%` (`50%` slip) to `48.5%` (`70%` slip) of total MuJoCo physics ticks with **`0` lost episodes**, and achieves **`0/7` false-negative flips** on LIBERO-Spatial via non-robot scene-object displacement (`max |Δqpos_obj| < 0.01 m` at 65% horizon).

---

## 5. Reproduction Commands

```bash
# Equal-process MuJoCo 4.1 S/P/F (0 GPU)
python examples/bench_mujoco_spf.py --episodes 1024 --procs 8 --slots 2 --slip-rate 0.5

# LIBERO L0 profiling + N=16 S/P/F (1 GPU EGL)
python examples/bench_libero_spf.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 240 --num-procs 16

# LIBERO 3-Layer Flywheel + real 256px EGL video clip capture (1 GPU EGL)
python examples/bench_libero_flywheel.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 160 --out-dir out_flywheel/

# Re-render charts & 1080p racing demo video from measured JSONs
python scripts/plot_public_benchmarks.py ...
python scripts/render_racing_demo.py ...
```
