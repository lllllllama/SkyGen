# SkyGen v0.7 Benchmark & Verification Report

> Every table, chart, and the 1× real-time comparison video below is generated directly from real simulator runs (MuJoCo 4.1 & LIBERO EGL) with native `env.check_success()` gating, `action[t] == state[t+1]` causal verification, and zero privileged metadata leakage.

---

## 1. 1× Real-Time Equal-Latency Race (LIBERO EGL, 180 ms Policy Latency)

![SkyGen v0.7 1x Real-Time Comparison Preview](../media/benchmarks/skygen_racing_preview.gif)

- **Full 1080p Video (2.40 MB)**: [skygen_racing_demo_1080p.mp4](../media/benchmarks/skygen_racing_demo_1080p.mp4)
- **Setup**: Single GPU, real `256×256` dual-camera LIBERO EGL feeds (`agentview` + `robot0_eye_in_hand`), driven by exact measured wall-clock completion events under **equal `180 ms` policy inference latency** (replan every 8 ticks, identical seeds and plans):
  - **Baseline Stop-and-Wait (`N=8`)**: Stalls synchronously every 8 ticks; finishes 48 episodes in `26.04 s` (`6,636 eps/hr`, `15/48` qualified).
  - **Skydive-style Streaming (`N=1`)**: Smooth 3-clock full-duplex streaming with zero 180 ms stalls, but single-environment bound (`1,627 eps/hr`).
  - **SkyGen v0.7 Full-Duplex Pool (`N=8 × M=4` + `CalibratedPhaseGuard`)**: Finishes all 48 episodes in **`14.10 s` wall (`13.0 s` final completion)** (`12,257 eps/hr`, equal-process **`1.85×` vs. Base**; note Skydive ran at `N=1` single-env reference), preserving exact **`15/48` (`31.25%`)** pass-rate parity with **`0/5` observed FN flips** in the small-sample audit.

---

## 2. Equal-Process Policy Latency Sweep (`0 / 50 / 180 / 300 ms`)

![SkyGen v0.7 Latency Sweep and 6-Axis Radar](../media/benchmarks/fig_paper_overview.png)

Why `FullDuplexSlotPool` outperforms single-env streaming on fast GPU simulators: when simulator ticks run at `~6–8 ms/tick` (much faster than real time) while a VLA/VLM call takes `180–300 ms`, a single environment drains its action buffer before the reply arrives and must either stall or extrapolate stale actions. Multiplexing `M=4` resident slots per worker over non-blocking async policy RPCs hides inference latency while executing **exact causal action chunks** (zero stale replay, bit-exact parity with Stop-and-Wait).

| Latency | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Skydive-style` (`N=1`) | **SkyGen v0.7 (`N=8×M=4`)** | vs. Base | vs. SpecRUA | vs. FlashRUA | vs. Skydive (`N=1`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `13,939/h` (`12.40s`) | `16,615/h` (`10.40s`) | `16,423/h` (`10.52s`) | `3,020/h` (`14.31s`) | `14,793/h` (`11.68s`) | `1.06×` | `0.89×`* | `0.90×`* | `4.90×` (`6.12×` q) |
| **`50 ms`** | `11,092/h` (`15.58s`) | `12,211/h` (`14.15s`) | `12,522/h` (`13.80s`) | `2,915/h` (`14.82s`) | **`14,177/h`** (`12.19s`) | **`1.28×`** | **`1.16×`** | **`1.13×`** | **`4.86×`** (`6.08×` q) |
| **`180 ms`** | `6,636/h` (`26.04s`) | `7,483/h` (`23.09s`) | `8,213/h` (`21.04s`) | `1,627/h` (`26.55s`) | **`12,257/h`** (`14.10s`) | **`1.85×`** | **`1.64×`** | **`1.49×`** | **`7.53×`** (`9.42×` q) |
| **`300 ms`** | `4,624/h` (`37.37s`) | `5,412/h` (`31.93s`) | `5,834/h` (`29.62s`) | `1,075/h` (`40.18s`) | **`10,085/h`** (`17.14s`) | **`2.18×`** | **`1.86×`** | **`1.73×`** | **`9.38×`** (`11.72×` q) |

*Protocol note: Every `N=8` arm ran identical 48 seeds and produced exact `15/48` (`31.25%`) qualified episodes across all 4 latencies (`0/5` FN audit flips, `20` early-stopped failures, `-16.7%` ticks). At offline `0 ms`, `M=4` slot construction overhead amortizes over only 6 episodes/proc; pure `0 ms` offline generation uses `M=1` resident pools (Section 3 below).*

---

## 3. Multi-Suite `CalibratedPhaseGuard` S/P/F & Pure-RGB BC Training Parity

![Multi-Suite Calibrated Guard and BC Training Parity](../media/benchmarks/fig_multisuite_and_bc.png)

### 3.1 Multi-Suite Same-Actor S/P/F (`N=16` Equal Procs, 1-GPU EGL, Symmetric Timing)

| Suite / Simulator | `S` (Serial Cold) | `P_cold` (Naive `N`) | `P_res` (Resident `N`) | **SkyGen `F` (`CalibratedPhaseGuard`)** | `F / S` | `F / P_cold` | **`F / P_res`** | Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial** (`128` eps, `N=16`) | `1.00×` | `2.58×` | `11.15×` | **`13.04×`** | `13.04×` | `5.06×` | **`1.17×`** | `50` early-stop, `0/13` FN, `Δqual = -1` |
| **LIBERO-Object** (`128` eps, `N=16`) | `1.00×` | `1.05×` | `8.78×` | **`12.03×`** | `12.03×` | `11.47×` | **`1.37×`** | `71` early-stop, `0/19` FN, `0` lost |
| **LIBERO-Goal** (`128` eps, `N=16`) | `1.00×` | `3.20×` | `10.88×` | **`11.64×`** | `11.64×` | `3.64×` | **`1.07×`** | `0` early-stop, `0` lost |
| **MuJoCo 4.1** (`1,024` eps, `8p×2s`, `50%` slip) | `58.82 s` | `8.92 s` | *(eq. `8p×2s`)* | **`6.57 s`** | `8.95×` | `1.36×` | **`1.36×`** | `512/512` (`0` lost), `-34.7%` ticks |

### 3.2 Single-Pool In-Memory 3-Layer Flywheel (LIBERO-Spatial, `160` eps, Simulated 180 ms VLM)

| Arm | Workers | Wall Time | Qualified | Qualified / Hour | Unique `init_state_sha256` | VLM Calls | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` Stop-and-Wait** (`32` eps) | `N=4` cold | `127.65 s` | `10 / 32` (`31.2%`) | `282 / hr` | `32` | `393` (`12.3/ep`) | `1.00×` |
| **`B1` L1+L2 Full-Duplex** (`160` eps) | `N=16` res | `25.85 s` | `109 / 160` (`68.1%`) | `15,183 / hr` | `160` | `1,129` (`7.1/ep`) | `53.84×` vs `B0` |
| **`B2` Single-Pool In-Memory 3-Layer** (`12` seeds → `148` expanded) | `N=16` res | **`17.89 s`** | **`107 / 160`** (`66.9%`) | **`21,536 / hr`** | **`160 / 160`** | **`88`** (`-12.8×` vs `B1`) | **`1.42×` vs `B1` (`76.37×` vs `B0`)** |

### 3.3 Downstream Visuomotor BC Policy Training Parity (Real LIBERO-Spatial, Pure RGB + 9-D Proprio)

Seed-matched dual-camera `84×84` SpatialSoftmax CNN + 9-D proprio action-chunking BC (`H=8`, AdamW, 80 epochs, `zero_privileged_leaked = true`), evaluated closed-loop in real LIBERO (`env.check_success()`, `30` rollouts = `20` seen + `10` strictly held-out layouts):

| Policy & Dataset | Data Gen Wall Time | Gen Speedup | Transitions | Final Loss | Closed-Loop Success (30 eps) | Seen (20) / Held-Out (10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BC_Baseline_40`** (`N=4` Stop-Wait, 180 ms) | `50.24 s` | `1.00×` | `3,154` | `0.1545` | **`93.3%`** (`28/30`) | `95%` / `90%` |
| **`BC_SkyGen_40`** (`N=8×M=4` Full-Duplex, 180 ms) | **`10.44 s`** | **`4.81×`** | **`3,154`** *(exact)* | `0.1534` | **`96.7%`** (`29/30`, *parity*) | **`100%`** / **`90%`** |
| **`BC_SkyGen_80`** (`N=8×M=4`, 2× training data) | **`20.87 s`** | **`2.41×`** *(vs Base-40)* | `6,339` | `0.1141` | **`93.3%`** (`28/30`, *parity*) | **`100%`** / `80%` |

*Statistical note: At `n=30` (single seed), `29/30` vs. `28/30` has a 95% Newcombe CI of `-11` to `+18 pp`; this establishes non-degraded BC training parity at `4.81×` faster data generation rather than an accuracy superiority claim.*

---

## 4. L0 Profiling & Reproduction

![Latency Breakdown & L0 Roofline](../media/benchmarks/fig3_latency_breakdown.png)

```bash
# Equal-process MuJoCo 4.1 S/P/F (0 GPU)
python examples/bench_mujoco_spf.py --episodes 1024 --procs 8 --slots 2 --slip-rate 0.5

# LIBERO equal-process latency sweep (0 / 50 / 180 / 300 ms, 1 GPU EGL)
python examples/bench_latency_sweep_v2.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir out_sweep/

# LIBERO 3-suite calibrated S/P/F + in-memory flywheel + 256px video clips (1 GPU EGL)
python examples/bench_full_duplex_surpass.py \
  --spatial-bddl <sp.bddl> --spatial-hdf5 <sp.hdf5> \
  --object-bddl <obj.bddl> --object-hdf5 <obj.hdf5> \
  --goal-bddl <goal.bddl> --goal-hdf5 <goal.hdf5> --out-dir out_surpass/

# LIBERO pure-RGB visuomotor BC training parity (1 GPU EGL)
python examples/verify_bc_training_parity.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir out_bc/
```
