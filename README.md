<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: 面向多布局机器人示教生成的全双工多槽流水线与物理校验运行时</h2>

<h4 align="center">
  <b>简体中文</b> | <a href="README.en.md">English</a> | <a href="#benchmarks">实验对比</a> | <a href="#bc-parity">逐位无损与 BC</a> | <a href="#comparison">项目对比</a> | <a href="#quickstart">快速开始</a> | <a href="docs/BENCHMARKS.md">详细报告</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen v0.8 1x real-time equal-N=8 multi-layout race on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><em>1× 正常时间流速同屏对照（单卡 LIBERO EGL，<b>全员等进程 N=8</b>，<b>8 场景 × 8 独立布局 = 64 个严格唯一布局</b>，同 180 ms 注入策略延迟）。左：<code>Baseline Stop-and-Wait (N=8)</code> 混排 58 次冷重建 + 停等（4,770 eps/hr）；中：<code>Skydive-style Streaming (等进程 N=8 + 亲和调度)</code> 仅 8 次冷重建但单槽排空（7,380 eps/hr）；右：<code>SkyGen v0.8 Multi-Layout Pool (N=8×M=4 + Guard)</code> 仅 <b>18.0 s</b> 跑完 64 个唯一布局（<b>10,348 eps/hr</b>，同调度器对 <code>Skydive N=8</code> <b>1.40×</b>、整系统对 <code>Base</code> <b>2.17×</b>，18/18 合格布局 ID 完全一致，27 次早停 0 误杀）。<a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">下载 1080p MP4 (2.7 MB)</a></em></p>

## News

- **2026-12** — 发布 **SkyGen v0.8**：新增 **多布局/多任务兼容调度层**（`LayoutUniquenessGuard` 强制 `unique_layout_ratio = 1.0`、`TaskAffinityLayoutScheduler` 跨场景亲和路由将冷重建压缩 `7.25×`、`MultiTaskGuardRegistry` 独立校准集分任务守卫）；在 **8 场景 × 64 唯一布局** 全员等进程（`N=8`）延迟扫描中同步超越 `Base`、`SpecRUA-style`、`FlashRUA-style`、**等进程 `Skydive-style (N=8)`** 与 **等槽位 `Base_MultiSlot (N=8×M=4)`**，并在 38 个独立布局上完成 **`38/38` SHA-256 逐字节一致** 与 2 种子 BC 闭环 + 盲视消融验证（`99/99` 单测通过）。
- **2026-12** — 发布 **SkyGen v0.7**：全双工多槽交错流水线（`FullDuplexSlotPool`、`FullDuplexController`、`RTCChunkSplicer`）、自适应多检查点守卫与单池内存态三层飞轮。

## Highlights

- **原生兼容不同布局（拒绝单布局重复采样）** — `LayoutUniquenessGuard` 对每条布局计算规范 `layout_fingerprint`，默认强制 `unique_layout_ratio = 1.0` 并输出物体空间分布度量；`TaskAffinityLayoutScheduler` 在保持 100% 独立布局的同时，将跨 8 个 BDDL 场景的冷重建次数从 `58` 次压至 `8` 次（每场景仅建 1 次）。
- **全双工多槽交错流水线（`FullDuplexSlotPool` & `FullDuplexController`）** — 融合三时钟流式（`ContactCommitGuard` + `SmoothHotSwapOTG`）、RTC 指数软掩码拼接（`RTCChunkSplicer`）与多槽异步 RPC 交错；在 GPU 仿真快于策略推理（`50–300 ms`）时彻底消除单槽缓冲排空，实现 **零过期动作、与停等基线逐动作对齐**。
- **独立校准集分任务守卫（`MultiTaskGuardRegistry`）** — 严格在独立校准拆分上为每个 `task_id` 自动标定多检查点进度下界（零测试集调参泄漏），保留 `20%` 全程假阴审计。
- **逐字节无损训练数据验证** — 在 38 个独立布局（180 ms 单配置）上经 `per_demo_sha256` 审计确认全部 `38/38` 已测样本的 `(actions, proprio)` 逐字节完全一致，强制 `strip_privileged_info()` 剥离特权键与原生 `check_success()` 验真，2 种子 BC 闭环完整性检查无退化。
- **多仿真器与耦合求解器护栏** — 统一六契约内核支持 MuJoCo 4.1、LIBERO EGL 与双臂三视角采集；`Capabilities.batch_coupled` 在耦合 GPU 求解器上自动锁定原组同步。

<a id="benchmarks"></a>
## Benchmarks

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen v0.8 equal-process N=8 multi-layout latency sweep and 6-axis radar" width="100%">
</p>

<p align="center"><em>(a) <b>全员严格等进程（N=8）多布局延迟扫描</b>（8 个 LIBERO-Spatial 场景 × 8 独立保留布局 = 64 个严格唯一布局，校准集与评测集完全隔离；全部 6 组在所有延迟档位下通过数均为 18/64 = 28.12%，抽检 0/7 假阴）。(b) 六维工程能力雷达图。</em></p>

### 1. 多布局全员等进程（`N=8`）策略延迟扫描（8 场景 × 64 严格唯一布局，1 GPU EGL）

> 注：所有方法均运行 **相同 `N=8` 进程、相同 64 个严格唯一保留布局与相同基础动作方案**；`Skydive-style` 同样配置了等进程 `N=8` 与任务亲和路由（8 次冷重建），`Base_MultiSlot` 配置了等槽位 `N=8×M=4`（混排 58 次冷重建，无早停与异步 I/O）。

| 策略延迟 | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Base_MultiSlot` (`N=8×M=4`) | `Skydive-style` (**等进程 `N=8`**) | **SkyGen v0.8 (`N=8×M=4`)** | vs Base | vs `Base+M=4` | vs `Skydive N=8` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `9,523/h` | `9,600/h` | `8,741/h` | `9,543/h` | `11,338/h` | `10,080/h` | `1.06×` | `1.06×` | `0.89×`* |
| **`50 ms`** | `5,919/h` | `7,491/h` | `7,631/h` | `7,801/h` | `10,306/h` | **`11,019/h`** | **`1.86×`** | **`1.41×`** | **`1.07×`** |
| **`180 ms`** | `4,770/h` | `5,321/h` | `5,618/h` | `5,067/h` | `7,380/h` | **`10,348/h`** | **`2.17×`** | **`2.04×`** | **`1.40×`** |
| **`300 ms`** | `3,491/h` | `3,098/h` | `4,766/h` | `3,870/h` | `5,017/h` | **`8,819/h`** | **`2.53×`** | **`2.28×`** | **`1.76×`** |
| **冷重建数** | `58` | `58` | `58` | `58` | `8` | **`8`** (`-7.25×`) | — | — | — |

> <sub>*口径与边界说明（单次运行，无多轮 CI）：本表为**等进程（`N=8`）单卡**口径，非等并发（SkyGen `N=8×M=4` 在途 32 槽 vs `Skydive-style` `N=8×M=1` 在途 8 槽；等并发 `Skydive N=32` 留待后续补齐）。① 与同用亲和调度器的 `Skydive-style N=8` 相比，`180/300 ms` 下净提速 `1.40×/1.76×`（`0 ms` 慢 `0.89×`，纯离线请用 `M=1` 常驻池；单次运行存在约 `9%` 计时波动，`0/50 ms` 的 `1.06×/1.07×` 落在单次噪声内）。② 对 `Base/Spec/Flash/Base+M=4` 的 `1.41–2.85×` 为包含亲和调度（可避免冷重建 `50` 次：`58 → 8`）在内的整系统对比。③ `180 ms` 核验全部 4 臂的 `18` 个合格布局 ID 完全相同，SkyGen `27` 次早停与合格集交集为 **`0/27`**（省 `16.4%` 步）；物体两两均距 `2.81 cm`（最小 `0.70 cm`），且 `8 场景 / 8 进程` 为均衡配比，倾斜任务配比留待后续测试。</sub>

<a id="bc-parity"></a>
### 2. 多套件 S/P/F 与独立布局逐字节一致 / 2 种子 BC 盲视消融

<p align="center">
  <img src="media/benchmarks/fig_multisuite_and_bc.png" alt="Multi-suite CalibratedPhaseGuard speedup and bit-exact 2-seed BC ablation" width="100%">
</p>

| 场景与验证项 | 基线 | 对照 / 消融 | **SkyGen v0.8** | 关键结论 | 质量与审计 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial / Object / Goal** (`N=16`, 128 局) | `S: 1.0×` | `P_res: 8.8–11.2×` | **`F: 11.6–13.0×`** | **`F/P_res = 1.07–1.37×`** | 审计假阴 `0/13` & `0/19`；Object/Goal `0` 丢单，Spatial `Δ=-1` |
| **MuJoCo 4.1** (`8p×2s`, 1,024 局, 50% 滑脱) | `S: 58.82 s` | `P: 8.92 s` | **`F: 6.57 s`** | **`F/P = 1.36×` (`8.95×` 总)** | `512/512`（`0` 丢单），省 `34.7%` 物理步 |
| **单池内存态飞轮** (`160` 局, 模拟 180 ms VLM) | `B0: 282/h` | `B1: 15,183/h` | **`B2: 21,536/h`** | **`1.42× vs B1`**（VLM `-12.8×`） | `160/160` 唯一初态哈希，模拟单次 |
| **独立布局逐位一致 & 2 种子 BC** (`38` 唯一布局, 60 局完整性检查†) | `Base RGB: 91.7%` (`55/60`, `42.2 s`) | `Blind Proprio: 95.0%` (`57/60`) | **`SkyGen RGB: 96.7%`** (`58/60`, **`21.3 s`**) | **`38/38` 已测样本 `(actions, proprio)` 逐字节一致**（180 ms 墙钟 `1.99×`） | Fisher `p≈0.44`（持平无退化）；盲视对照如实披露† |

> <sub>†如实披露口径：哈希对比覆盖全部 38 条已测成功演示的 `(actions, proprio)` 数值数组（不含 RGB/元数据，单 180 ms 重放配置，`N=8×M=4` vs `N=4`，不代表生产 `qual/h`）。两臂数据逐字节一致故 BC 差值属训练随机性（`p≈0.44`）；且单任务 LIBERO-Spatial 上将 RGB 置零的 `BC_ProprioOnly_Blind` 亦达 `57/60 (95.0%)`，说明单任务 BC 仅作完整性检查、不对视觉质量具区分力。</sub>

<a id="comparison"></a>
## Comparison with Related Projects

| 框架 | 核心机制 | 全双工异步流水 | 多布局亲和调度 | 独立标定守卫 | 内存态飞轮 | 逐位一致与纯 RGB 审计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | VLM 投机解码 | 部分（减等待） | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | 异步并行工具调用 | 部分（批重叠） | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 三时钟流式 + OTG/CCG | **✓**（单槽） | — | 单局守卫 | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | 物体中心 $SE(3)$ 扩增 | — | 基础并行 | — | **✓** | 原生成功判定 |
| **SkyGen v0.8 (Ours)** | **多布局全双工校验运行时** | **✓（单槽+多槽）** | **✓（100% 唯一布局）** | **✓（独立校准集）** | **✓（单池零重启）** | **✓（38/38 SHA-256 + 纯 RGB）** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. 运行全部 99 项核心单元测试（含多布局亲和调度、唯一布局守卫、全双工与自适应守卫）
python -m unittest discover -s tests -v

# 2. MuJoCo 4.1 等进程 S/P/F 基准（无需 GPU）
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO 多布局等进程（N=8）延迟扫描（8 场景 × 64 唯一布局）与 2 种子 BC 盲视消融（需 LIBERO + EGL）
python examples/bench_multilayout_v08.py \
  --bddl-dir <libero_spatial_bddl_dir> \
  --demo-dir <libero_spatial_demo_dir> \
  --out-dir runs/v08_multilayout
```

## Repository Structure

```text
skygen/
  layout_scheduler.py   LayoutUniquenessGuard、TaskAffinityLayoutScheduler 与 MultiTaskGuardRegistry
  full_duplex.py        FullDuplexSlotPool 多槽交错、FullDuplexController、RTCChunkSplicer 与投机回滚
  adaptive_guard.py     CalibratedPhaseGuard 多检查点自适应守卫与 MonotoneGuardSpec 单调硬边界
  backend.py            六契约接口、Capabilities.batch_coupled 与干净重置校验
  pool.py               常驻环境池、连续补槽与耦合批次同步执行
  async_bus.py          三时钟异步总线、SlotArbiter 仲裁与共享内存环
  media_pipeline.py     背压异步媒体管道、VerifiedReplayRunner 与原子入库校验
  streaming_teacher.py  流式教师接口与 strip_privileged_info() 纯 RGB 剥离
  guards.py             可选 ContactCommitGuard 与 SmoothHotSwapOTG
  expander.py           单/双臂物体中心 SE(3) 轨迹扩增
  adapters/             MuJoCo 4.1 与 LIBERO 轻量适配器
examples/               多布局等进程扫描、多套件 S/P/F、单池飞轮与 BC 盲视消融脚本
scripts/                科研图表（PNG/SVG）与 1× 正常流速对比视频渲染脚本
tests/                  99 项契约、多布局调度、全双工、自适应守卫与防作弊审计单元测试
docs/                   完整实验报告、双臂三视角格式文档与路线图
```

## Acknowledgements

SkyGen 的设计参考了 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA)、[OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive)、[Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking) 与 [DexMimicGen](https://arxiv.org/abs/2410.24185)，公开验证基于 [MuJoCo](https://mujoco.org/) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。

<p align="center">
  <img alt="Version 0.8.0" src="https://img.shields.io/badge/SkyGen-v0.8.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Tests 99 Passed" src="https://img.shields.io/badge/Tests-99%20Passed-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="LIBERO & MuJoCo" src="https://img.shields.io/badge/Sim-LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
