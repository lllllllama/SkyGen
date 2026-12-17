# SkyGen v0.9 Multi-Layout Benchmark & Verification Report

> Every figure, table, and the HD comparison video below is generated directly from real simulator runs (MuJoCo 4.1 & LIBERO EGL) with `100%` unique spatial layouts (`unique_layout_ratio == 1.0`), disjoint guard calibration, native `env.check_success()` gating, and `38/38` SHA-256 bit-exact dataset verification. For **sim-bound / low-latency (`0–20 ms`)** policies, default to `M=1` resident pools + `TaskAffinityLayoutScheduler`; enable `M > 1` full-duplex pipelining in the **inference-bound (`50–300 ms`)** regime.

---

## 1. 1× Real-Time Equal-Process (`N=8`) Multi-Layout Race (`180 ms` Latency)

![SkyGen v0.8 1x Real-Time Comparison Preview](../media/benchmarks/skygen_racing_preview.gif)

- **Full 1080p 30fps HD Video (2.92 MB)**: [skygen_racing_demo_1080p.mp4](../media/benchmarks/skygen_racing_demo_1080p.mp4)
- **Workload**: `8` distinct LIBERO-Spatial BDDL scenes × `8` strictly unique held-out layouts each = **`64` strictly unique layouts** (`mean pairwise obj dist = 2.81 cm`, `0` duplicate layouts, calibration strictly disjoint on `demo_0..9`), all arms running **equal `N=8` processes** on 1 GPU at `180 ms` policy inference latency (replan every 8 ticks):
  - **Baseline Stop-and-Wait (`N=8`)**: `58` cold scene rebuilds + synchronous stalls → `48.30 s` (`4,770 eps/hr`).
  - **Base Multi-Slot (`N=8×M=4`, Shuffled)**: `58` cold scene rebuilds, no guard or async HDF5 → `45.47 s` (`5,067 eps/hr`).
  - **Skydive-style Streaming (Equal `N=8` + Affinity)**: `8` rebuilds, but single-slot `M=1` drains its buffer at `180 ms` → `31.22 s` (`7,380 eps/hr`).
  - **SkyGen v0.8 (`N=8×M=4` + Affinity + Disjoint Guard + Async H5)**: `8` rebuilds (`50` avoided rebuilds) → **`22.27 s` wall (`18.0 s` final completion, `10,348 eps/hr`)**, achieving **`1.40×` vs. same-scheduler `Skydive N=8`** and **`2.17×` whole-system vs. shuffled `Base`** (note equal-process `N=8` uses `32` vs. `8` in-flight slots), matching the exact **`18/18` qualified layout IDs** with **`0/27`** early-stop overlap on passing layouts.

---

## 2. Equal-Process (`N=8`) Multi-Layout Latency Sweep (`0 / 50 / 180 / 300 ms`)

![SkyGen v0.8 Equal-N=8 Multi-Layout Sweep & 6-Axis Radar](../media/benchmarks/fig_paper_overview.png)

| Latency | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Base_MultiSlot` (`N=8×M=4`) | `Skydive-style` (`N=8`, Aff.) | **SkyGen v0.8 (`N=8×M=4`)** | vs. Base | vs. `Base+M=4` | vs. `Skydive N=8` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `9,523/h` (`24.19s`) | `9,600/h` (`24.00s`) | `8,741/h` (`26.36s`) | `9,543/h` (`24.14s`) | `11,338/h` (`20.32s`) | `10,080/h` (`22.86s`) | `1.06×` | `1.06×` | `0.89×`* |
| **`50 ms`** | `5,919/h` (`38.93s`) | `7,491/h` (`30.76s`) | `7,631/h` (`30.19s`) | `7,801/h` (`29.54s`) | `10,306/h` (`22.36s`) | **`11,019/h`** (`20.91s`) | **`1.86×`** | **`1.41×`** | **`1.07×`** |
| **`180 ms`** | `4,770/h` (`48.30s`) | `5,321/h` (`43.30s`) | `5,618/h` (`41.01s`) | `5,067/h` (`45.47s`) | `7,380/h` (`31.22s`) | **`10,348/h`** (`22.27s`) | **`2.17×`** | **`2.04×`** | **`1.40×`** |
| **`300 ms`** | `3,491/h` (`66.00s`) | `3,098/h` (`74.37s`) | `4,766/h` (`48.35s`) | `3,870/h` (`59.53s`) | `5,017/h` (`45.93s`) | **`8,819/h`** (`26.13s`) | **`2.53×`** | **`2.28×`** | **`1.76×`** |
| **Scene Rebuilds** | `58` | `58` | `58` | `58` | `8` | **`8`** (`-7.25×`) | — | — | — |

*All 6 arms across all 4 latencies produced `18/64 (28.12%)` qualified episodes (`180 ms` verified exact `18/18` identical layout IDs and `0/27` early-stopped overlap with passing layouts; `-16.4%` ticks). Single-run timing variance is ~`9%` (note `0 ms` `10,080` < `50 ms` `11,019`, so `1.06× / 1.07×` lie within single-run noise), and `N=8×M=4` (`32` in-flight slots) vs. `Skydive N=8×M=1` (`8` slots) is equal-process rather than equal-concurrency.*

---

## 3. Multi-Suite S/P/F, In-Memory Flywheel & Unique-Layout Bit-Exact BC Audit

![Multi-Suite S/P/F and Unique-Layout Bit-Exact BC Evaluation](../media/benchmarks/fig_multisuite_and_bc.png)

### 3.1 Multi-Suite Same-Actor S/P/F (`N=16` Equal Procs, 1-GPU EGL)

| Suite / Simulator | `S` (Serial Cold) | `P_cold` | `P_res` (Resident) | **SkyGen `F`** | **`F / P_res`** | Audit |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial** (`128` eps, `N=16`) | `1.00×` | `2.58×` | `11.15×` | **`13.04×`** | **`1.17×`** | `50` early-stop, `0/13` audited FN (`Δqual = -1`) |
| **LIBERO-Object** (`128` eps, `N=16`) | `1.00×` | `1.05×` | `8.78×` | **`12.03×`** | **`1.37×`** | `71` early-stop, `0/19` audited FN, `0` lost |
| **LIBERO-Goal** (`128` eps, `N=16`) | `1.00×` | `3.20×` | `10.88×` | **`11.64×`** | **`1.07×`** | `0` early-stop, `0` lost |
| **MuJoCo 4.1** (`1,024` eps, `8p×2s`, `50%` slip) | `58.82 s` | `8.92 s` | *(eq. `8p×2s`)* | **`6.57 s`** | **`1.36×`** (`8.95×` E2E) | `512/512` (`0` lost), `-34.7%` ticks |

### 3.2 Single-Pool In-Memory 3-Layer Flywheel (`160` eps, Simulated `180 ms` VLM)

| Arm | Workers | Wall Time | Qualified | Qualified / Hour | Unique Init Hashes | VLM Calls | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` Stop-and-Wait (`32` eps) | `N=4` cold | `127.65 s` | `10 / 32` | `282 / hr` | `32` | `393` | `1.00×` |
| `B1` L1+L2 Full-Duplex (`160` eps) | `N=16` res | `25.85 s` | `109 / 160` | `15,183 / hr` | `160` | `1,129` | `53.84×` vs `B0` |
| **`B2` Single-Pool In-Memory 3-Layer** | `N=16` res | **`17.89 s`** | **`107 / 160`** | **`21,536 / hr`** | **`160 / 160`** | **`88`** (`-12.8×`) | **`1.42×` vs `B1`** *(sim single run)* |

### 3.3 Unique-Layout Bit-Exact Dataset Parity & 2-Seed BC + Blind-Proprio Ablation (`60` Closed-Loop Rollouts/Policy)

Collected `1` demonstration per **strictly unique spatial layout** (`38` qualified out of `40` unique layouts, `3,135` transitions) at `180 ms` latency:
- **Per-demo SHA-256 audit**: **`38 / 38` (`100.0%`) bit-identical `(actions, proprio)` arrays** (excluding RGB/metadata) across all 38 tested passing layouts at `180 ms` (`N=8×M=4` `21.26 s` vs. `N=4` `42.23 s`, `1.99×` wall on pre-screened demo replay).
- **2-Seed Closed-Loop Integrity Check (`seed=42, 137`; `20` seen + `10` strictly unseen layouts per seed = `60` rollouts/method, Fisher `p ≈ 0.44`)**:

| Policy | Dataset & Modalities | Total Success (`60` eps) | Held-Out Unseen (`20` eps) |
| :--- | :--- | :---: | :---: |
| **`BC_Baseline_40_RGB`** | Baseline (`38` unique layouts, dual-cam RGB + 9D proprio) | `91.7%` (`55/60`) | `90.0%` (`18/20`) |
| **`BC_SkyGen_40_RGB`** | SkyGen v0.8 (`38/38` bit-identical, dual-cam RGB + 9D proprio) | **`96.7%`** (`58/60`) | **`95.0%`** (`19/20`) |
| **`BC_ProprioOnly_Blind`** | Control (RGB zeroed out, 9D proprio only) | `95.0%` (`57/60`) | `95.0%` (`19/20`) |

*Honest ablation note: On single-task LIBERO-Spatial (`mean pairwise obj dist = 2.81 cm`), the blind proprio-only control already reaches `95.0%`, demonstrating that single-task BC alone has limited sensitivity to RGB differences; therefore, **`38/38` per-demo SHA-256 bit-identity + native `env.check_success()` + `0` privileged metadata leakage** serves as the rigorous zero-degradation proof.*

---

## 4. Reproduction Commands

```bash
# 109 core unit tests (VRAM autoscale, DAgger elision/window stopper, timeout broker, layout scheduler, full-duplex & guards)
python -m unittest discover -s tests -v

# Multi-layout equal-N=8 latency sweep (8 scenes x 64 unique layouts) + 2-seed BC blind ablation (1 GPU)
python examples/bench_multilayout_v08.py \
  --bddl-dir <libero_spatial_bddl_dir> \
  --demo-dir <libero_spatial_demo_dir> \
  --out-dir out_v08/
```
