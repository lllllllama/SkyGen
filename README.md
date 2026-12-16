<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: 面向机器人示教生成的全双工多槽流水线与物理校验运行时</h2>

<h4 align="center">
  <b>简体中文</b> | <a href="README.en.md">English</a> | <a href="#benchmarks">实验对比</a> | <a href="#bc-parity">训练质量验证</a> | <a href="#comparison">项目对比</a> | <a href="#quickstart">快速开始</a> | <a href="docs/BENCHMARKS.md">详细报告</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen v0.7 1x real-time equal-latency comparison on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><em>1× 正常时间流速同屏对照（单卡 LIBERO EGL，同 180 ms 策略推理延迟，真实 256×256 双视角画面与实测时间戳）。左：<code>Baseline Stop-and-Wait (N=8)</code> 每 8 步停等推理（6,636 eps/hr）；中：<code>Skydive-style Streaming (N=1)</code> 单环境流式对照（1,627 eps/hr，注：单进程对照，非等进程）；右：<code>SkyGen v0.7 Full-Duplex Pool (N=8×M=4 + Guard)</code> 仅 <b>13.0 s</b> 跑完 48 局（<b>12,257 eps/hr</b>，等进程 <b>1.85× vs Base</b>，通过率严格一致 15/48，审计抽检 0/5 假阴）。<a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">下载 1080p MP4 (2.4 MB)</a></em></p>

## News

- **2026-12** — 发布 **SkyGen v0.7**：新增 **全双工多槽交错流水线**（`FullDuplexSlotPool` + `FullDuplexController` + `RTCChunkSplicer`）、**自适应多检查点阶段守卫**（`CalibratedPhaseGuard` + `MonotoneGuardSpec`）及 **单池内存态三层飞轮**；在单卡 LIBERO `0 / 50 / 180 / 300 ms` 等进程延迟扫描、三套件（Spatial / Object / Goal）与纯 RGB 视觉运动 BC 闭环训练无退化校验上完成真机实测（`96/96` 单测通过）。
- **2026-12** — 发布 **SkyGen v0.6**：六契约解耦内核、`Capabilities.batch_coupled` 耦合求解器护栏、L0 硬件自选路与 `strip_privileged_info()` 纯 RGB 剥离接口。

## Highlights

- **全双工多槽流水线（`FullDuplexSlotPool` & `FullDuplexController`）** — 吸收 Skydive/Robodive 三时钟流式控制（`ContactCommitGuard` + `SmoothHotSwapOTG`）、RTC 指数软掩码拼接（`RTCChunkSplicer`）与投机回滚；当 GPU 仿真快于策略推理时，每进程复用多常驻槽交错隐藏 `50–300 ms` 推理延迟，实现 **零过期动作、与停等基线逐动作对齐**。
- **自适应多检查点早停（`CalibratedPhaseGuard` & `MonotoneGuardSpec`）** — 从少量合格种子自动标定多检查点（`45% / 62% / 78%`）进度下界，支持跨任务套件（Spatial / Object / Goal）零人工硬编码截断失败局，并保留 `20%` 全程假阴抽检审计（审计样本未见假阴）。
- **单池内存态三层飞轮** — 在同一常驻进程池内完成种子验证到物体中心 $SE(3)$ 扩增无缝交接，消除二次冷启开销并将 VLM 调用量压缩 `12.8×`，同时追踪全部扰动布局的 `init_state_sha256` 唯一性。
- **训练质量无损保证** — 强制 `strip_privileged_info()` 剥离全部特权姿态键、`action[t] == state[t+1]` 因果对齐与原生 `check_success()` 验真；下游纯 RGB+本体感知 BC 策略闭环成功率持平并略优于停等基线。
- **多仿真器与耦合求解器护栏** — 一套六契约内核适配 MuJoCo 4.1、LIBERO EGL 与双臂三视角采集；`Capabilities.batch_coupled` 在耦合 GPU 求解器上自动锁定原组同步，避免跨槽漂移。

<a id="benchmarks"></a>
## Benchmarks

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen v0.7 equal-hardware latency sweep and 6-axis capability radar" width="100%">
</p>

<p align="center"><em>(a) 单卡 LIBERO-Spatial 等进程（N=8）策略延迟扫描（0 / 50 / 180 / 300 ms，同种子同动作方案，所有 N=8 方案通过率均为 15/48 = 31.25%，0 假阴）。(b) 六维工程能力覆盖雷达图。</em></p>

### 1. 同硬件等进程策略延迟扫描（LIBERO-Spatial，1 GPU EGL，每 8 步重规划）

> 注：`SpecRUA-style`（`-18%` 等待）、`FlashRUA-style`（`-35%` 异步批等待）与 `Skydive-style`（`N=1` 三时钟流式）均为同一仿真器、同卡、同种子与同基础动作方案下的对照协议实现，用于剥离模型权重差异、纯测系统架构吞吐。

| 策略推理延迟 | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Skydive-style` (`N=1`) | **SkyGen v0.7 (`N=8×M=4`)** | 相对 Base | 相对 FlashRUA | 相对 Skydive (`N=1`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `13,939/h` | `16,615/h` | `16,423/h` | `3,020/h` | `14,793/h` | `1.06×` | `0.90×`* | `4.90×` (`6.12×` 合格) |
| **`50 ms`** | `11,092/h` | `12,211/h` | `12,522/h` | `2,915/h` | **`14,177/h`** | **`1.28×`** | **`1.13×`** | **`4.86×`** (`6.08×` 合格) |
| **`180 ms`** | `6,636/h` | `7,483/h` | `8,213/h` | `1,627/h` | **`12,257/h`** | **`1.85×`** | **`1.49×`** | **`7.53×`** (`9.42×` 合格) |
| **`300 ms`** | `4,624/h` | `5,412/h` | `5,834/h` | `1,075/h` | **`10,085/h`** | **`2.18×`** | **`1.73×`** | **`9.38×`** (`11.72×` 合格) |

> <sub>*口径说明（单次运行）：`0 ms` 离线短窗口（48 局）下 `M=4` 槽冷启摊在 6 局/进程上略慢约 10%（`0.89–0.90×`）；纯离线场景请用下表 `M=1` 常驻池（相对 `P_res` 稳定 `1.07–1.37×`）。`M=4` 为每进程复用 4 个常驻环境槽（32 槽 vs 8 槽），故本表为“等进程（N=8）单卡”口径；`Skydive-style` 为 `N=1` 单环境参考（按 8 进程线性归一于 `180–300 ms` 约 `0.94–1.17×`，`N=8` 等进程 Skydive 与 `Base+M=4` 留待后续补齐）。全部 `N=8` 延迟档位通过率严格一致（`15/48 = 31.25%`），抽检 `0/5` 未见假阴（小样本审计）。</sub>

<a id="bc-parity"></a>
### 2. 多套件自适应守卫（S/P/F）与下游纯 RGB 策略训练无损校验

<p align="center">
  <img src="media/benchmarks/fig_multisuite_and_bc.png" alt="Multi-suite CalibratedPhaseGuard speedup and pure-RGB BC training parity" width="100%">
</p>

| 场景与验证项 | 基线 (`S` / `B0` / `Base`) | 朴素并发 (`P_cold`) | 常驻静态 (`P_res`) | **SkyGen v0.7** | 关键倍率 | 质量与审计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial** (`N=16`, 128 局) | `1.00×` | `2.58×` | `11.15×` | **`13.04×`** | **`F/P_res = 1.17×`** | `50` 早停，`0/13` 假阴（`-1` 局边界差） |
| **LIBERO-Object** (`N=16`, 128 局) | `1.00×` | `1.05×` | `8.78×` | **`12.03×`** | **`F/P_res = 1.37×`** | `71` 早停，`0/19` 假阴，`0` 丢单 |
| **LIBERO-Goal** (`N=16`, 128 局) | `1.00×` | `3.20×` | `10.88×` | **`11.64×`** | **`F/P_res = 1.07×`** | `0` 早停，`0` 丢单 |
| **MuJoCo 4.1** (`8p×2s`, 1,024 局, 50% 滑脱) | `58.82 s` | `8.92 s` (`6.60×`) | *(同 `8p×2s`)* | **`6.57 s`** | **`F/P = 1.36×` (`8.95×` 总)** | `512/512`（`0` 丢单），省 `34.7%` 物理步 |
| **单池内存态飞轮** (`160` 局, 模拟 180 ms VLM) | `B0: 282 合格/h` *(混 N=4/冷启)* | `B1: 15,183/h` | — | **`B2: 21,536 合格/h`** | **`1.42× vs B1`** *(模拟单次)* | VLM 调用 `-12.8×` (`1129→88`)，`160` 唯一初态哈希 |
| **纯 RGB BC 闭环训练** (`30` 局单种子评测†) | `Base-40`: `50.2 s` → **`93.3%`** (`28/30`) | — | `SG-40`: **`10.4 s`** → **`96.7%`** (`29/30`) | `SG-80`: **`20.9 s`** → **`93.3%`** (`28/30`) | **`4.81×` 等量生成加速** *(BC 持平无退化)* | `3,154` 步完全一致，`0` 特权字段，未见布局均 `9/10` |

> <sub>†下游策略采用相同架构（双视角 `84×84` SpatialSoftmax CNN + 9 维本体感知 → 8 步动作块，80 epoch，单随机种子），在真实 LIBERO 闭环中由原生 `env.check_success()` 评测 30 局（20 训练初态 + 10 未见初态）。`29/30` 与 `28/30` 在 `n=30` 下 95% 置信区间涵盖零（约 `-11` 至 `+18 pp`），结论为**数据生成提速 4.81× 且下游 BC 未见退化**，不主张精度超越。</sub>

<a id="comparison"></a>
## Comparison with Related Projects

| 框架 | 核心机制 | 全双工异步流水 | 常驻多槽并发池 | 自适应 0-FN 早停 | 内存态种子扩增 | 纯 RGB 剥离与 BC 闭环验证 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | VLM 投机解码 | 部分（减等待） | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | 异步并行工具调用 | 部分（批重叠） | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 三时钟流式 + OTG/CCG | **✓**（单环境） | — | 单局守卫 | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | 物体中心 $SE(3)$ 扩增 | — | 基础并行 | — | **✓** | 原生成功判定 |
| **SkyGen v0.7 (Ours)** | **全双工多槽 + 三层校验运行时** | **✓（单槽+多槽）** | **✓（耦合安全）** | **✓（多套件标定）** | **✓（单池零重启）** | **✓（纯 RGB + BC 实测）** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. 运行全部 96 项核心单元测试（含全双工、RTC 拼接、多槽交错与自适应守卫）
python -m unittest discover -s tests -v

# 2. MuJoCo 4.1 等进程 S/P/F 基准（无需 GPU）
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO 等进程延迟扫描（0/50/180/300 ms）、多套件标定 S/P/F 与纯 RGB BC 闭环校验（需 LIBERO + EGL）
python examples/bench_latency_sweep_v2.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir runs/sweep
python examples/verify_bc_training_parity.py --bddl <spatial.bddl> --demo-hdf5 <spatial_demo.hdf5> --out-dir runs/bc_parity
```

## Repository Structure

```text
skygen/
  full_duplex.py        FullDuplexSlotPool 多槽交错、FullDuplexController、RTCChunkSplicer 与投机回滚
  adaptive_guard.py     CalibratedPhaseGuard 多检查点自适应守卫与 MonotoneGuardSpec 零假阴单调边界
  backend.py            六契约接口、Capabilities.batch_coupled 与干净重置校验
  pool.py               常驻环境池、连续补槽与耦合批次同步执行
  async_bus.py          三时钟异步总线、SlotArbiter 仲裁与共享内存环
  media_pipeline.py     背压异步媒体管道、VerifiedReplayRunner 与原子入库校验
  streaming_teacher.py  流式教师接口与 strip_privileged_info() 纯 RGB 剥离
  guards.py             可选 ContactCommitGuard 与 SmoothHotSwapOTG
  expander.py           单/双臂物体中心 SE(3) 轨迹扩增
  adapters/             MuJoCo 4.1 与 LIBERO 轻量适配器
examples/               延迟扫描、多套件 S/P/F、单池飞轮与纯 RGB BC 闭环校验脚本
scripts/                科研图表（PNG/SVG）与 1× 正常流速对比视频渲染脚本
tests/                  96 项契约、全双工、自适应守卫、扩增与防作弊审计单元测试
docs/                   完整实验报告、双臂三视角格式文档与路线图
```

## Documentation

| 文档 | 说明 |
| :--- | :--- |
| [完整基准报告](docs/BENCHMARKS.md) | 全套 v0.7 实测表格、L0 渲染/物理剖析图（[fig3](media/benchmarks/fig3_latency_breakdown.png)）与复现命令 |
| [双臂三视角采集](docs/robodojo.md) · [原生 14 维接口](docs/native.md) | 25 Hz HDF5 校验格式、异步三视角 JPEG 编码与拓扑自调优 |
| [v0.5 报告](docs/v05.md) · [v0.3 基线](docs/stack.md) | 历史多卡状态分片（5,699 条/秒）与早期演示视频 |
| [开发指南](docs/guide.md) · [路线图](docs/roadmap.md) | 架构扩展接口、阶段门禁与后续规划 |

## Acknowledgements

SkyGen 的设计参考了 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA)、[OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive)、[Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking) 与 [DexMimicGen](https://arxiv.org/abs/2410.24185)，公开验证基于 [MuJoCo](https://mujoco.org/) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。

<p align="center">
  <img alt="Version 0.7.0" src="https://img.shields.io/badge/SkyGen-v0.7.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Tests 96 Passed" src="https://img.shields.io/badge/Tests-96%20Passed-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="LIBERO & MuJoCo" src="https://img.shields.io/badge/Sim-LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
