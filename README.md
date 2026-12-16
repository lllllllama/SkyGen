<div align="center">

<img src="media/brand/banner.svg" alt="SkyGen" width="100%">

<h2 align="center">SkyGen: 面向机器人示教生成的可组合、物理校验高吞吐运行时</h2>

<h4 align="center">
  <b>简体中文</b> | <a href="README.en.md">English</a> | <a href="#benchmarks">实验对比</a> | <a href="#comparison">项目对比</a> | <a href="#quickstart">快速开始</a> | <a href="docs/BENCHMARKS.md">详细报告</a>
</h4>

</div>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen vs Baseline 1x real-time comparison on LIBERO-Spatial" width="100%">
  </a>
</p>

<p align="center"><em>1× 正常时间流速同屏对照（单卡 LIBERO-Spatial，160 局，真实 256×256 双视角 EGL 渲染，隔帧导出）。左侧基线 <code>B0</code>（N=4 冷启批 + 模拟 180ms/8步等待 + 合成视觉噪声）需 <b>169.99 s</b>（46 合格，974/时）；右侧 <code>SkyGen</code>（N=16 常驻池 + 特权教师→纯 RGB 剥离 + StepGuard 早停）仅 <b>14.77 s</b> 完成全部 160 局（124 合格，30,229/时，墙钟 11.5× / 有效合格 31.0×）。<a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">下载 1080p MP4</a></em></p>

## News

- **2026-12** — 发布 **SkyGen v0.6**：重构六契约通用仿真运行时，新增 `batch_coupled` 耦合求解器护栏、L0 硬件自选路、可审计 `StepGuard` 早停、采集端特权→入库端纯 RGB 剥离接口及单/双臂 $SE(3)$ 片段扩增模块，并补齐 MuJoCo 4.1 与 LIBERO 真机实测。
- **2026-11** — 发布 **SkyGen v0.5**：MuJoCo 常驻池、流式重放校验与异步三视角 RGB 导出。

## Highlights

- **六契约解耦内核** — 将仿真后端、策略/教师、早停守卫、原生裁判、媒体编码与原子存储解耦，一套引擎适配 MuJoCo、LIBERO 与双臂三视角环境。
- **常驻去长尾与 L0 自选路** — 常驻多进程池消除 30%–42% 冷启开销，结合动态工作窃取与 `StepGuard` 提前截断无效轨迹；L0 实测渲染/物理比自动选择在线渲染或两遍重放，避免负收益。
- **耦合求解器安全护栏** — 通过 `Capabilities.batch_coupled` 区分独立进程与耦合 GPU 物理批求解器，在耦合后端自动锁定完整原组同步执行，防止跨槽漂移。
- **特权采集、纯 RGB 入库** — 支持采集期使用解析教师提升效率，落盘前经 `strip_privileged_info()` 强制剥离特权键，保证下游训练数据零特权泄漏。
- **防作弊物理校验** — 全部入库数据均绑定原生 `check_success()` 判定、`action[t] == state[t+1]` 因果对齐与 HDF5 磁盘读回重放零漂移抽检。

<a id="benchmarks"></a>
## Benchmarks & Comparison

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen multi-simulator speedup bar chart and capability radar chart" width="100%">
</p>

<p align="center"><em>(a) 跨仿真器吞吐倍率柱状图：左侧为完全同演员、同种子的纯运行时 S/P/F 实测（0 丢单），右侧为单卡 LIBERO-Spatial 系统级流水线对照。(b) 六维系统能力雷达图：对比相关 VLM 加速与数据扩增框架的工程覆盖范围。</em></p>

### 1. 同硬件实测汇总（单次运行，全量原生校验）

| 场景与口径 | 基线 (`S` / `B0`) | 朴素并发 (`P_cold`) | 常驻池 (`P_res`) | **SkyGen** | 相对基线 | 相对常驻池 | 质量与审计 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MuJoCo 4.1**（1,024 局，50% 滑脱，等进程 8p×2s） | `58.82 s` (`S_warm 54.27s`) | `8.92 s` (`6.60×`) | *(同 `8p×2s`)* | **`6.57 s`** | **`8.95×`** (`8.26×` 热) | **`1.36×`** | `512/512`（0 丢单），省 `34.7%` 物理步 |
| **LIBERO-Spatial**（240 局，1-GPU EGL，N=16） | `314.07 s` (`S_warm 218.90s`) | `39.58 s` (`7.93×`) | `26.26 s` (`11.96×`) | **`24.55 s`** | **`12.79×`** (`8.92×` 热) | **`1.07×`** (`1.15×` 热) | `68/68`（0 丢单），`0/7` 假阴，`5/5` 重放 |
| **LIBERO-Object**（240 局，1-GPU EGL，N=16） | `339.28 s` (`S_warm 236.10s`) | `42.60 s` (`7.97×`) | `33.29 s` (`10.19×`) | `35.71 s`* | `9.50×` (`6.61×` 热) | `0.93×`* | `43/43`（0 丢单，0 早停），`5/5` 重放 |
| **LIBERO 流水线**（160 局，B1 vs B0†） | `169.99 s` (`974/hr`) | — | `B2: 26.62 s` (`17.2×`) | **`14.77 s` (`30,229/hr`)** | **`11.5×` 墙钟 / `31.0×` 合格** | — | `124/160` 合格，纯 RGB，`5/5` 重放 |

> <sub>*LIBERO-Object 早期实测中 `F` 耗时保守计入了约 2.5 s 事后 5 文件磁盘重放抽检（扣除后与 `P_res` 约 1.00× 持平）。†流水线对照 `B1 vs B0` 组合了进程数 `4→16`、消除模拟 `180 ms/8步` 停等与切换特权教师（通过率 `2.70×`），`B2` 因两阶段独立 spawn 低于 `B1`；同演员引擎净增益请以前三行为准。</sub>

<a id="comparison"></a>
### 2. 与相关开源项目的定位对比

| 项目 | 核心关注点 | 文献/实测代表口径 | 常驻并发池与早停 | 硬件自选路与耦合安全 | 零漂移重放与纯 RGB 剥离 | 与 SkyGen 关系 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **SpecRUA** (`arXiv:2612.14929v1`) | VLM 投机解码降延迟 | `1.18–1.23×`（解码时延） | — | — | — | 仅加速单局 VLM，可接入层① |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | 并行异步工具调用 | `2.13–5.60×`（工具调用） | — | — | — | 仅加速单局推理，可接入层① |
| **Robodive** (`Skydive-RUA v5.0`) | 三时钟流式控制 + OTG/CCG | `6.92–9.04×`（VLM 在环） | 仅单局守卫 | — | — | 流式控制层，互补底层并发引擎 |
| **DexMimicGen** (`arXiv:2410.24185`) | 物体中心 $SE(3)$ 片段扩增 | `60→21,000` 示教倍增 | 基础并行 | — | 原生成功判定 | 扩增层范式，已作为原型集成至层③ |
| **SkyGen (Ours)** | **通用校验型数据生成底座** | **等资源 `1.07–1.36×` / 端到端 `8.95–12.79×`** | **✓（真机核验）** | **✓（L0 + `batch_coupled`）** | **✓（0 漂移 + 纯 RGB）** | **统一底座，可插拔组合上述各层** |

<a id="quickstart"></a>
## Quickstart

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. 运行全量核心单元测试
python -m unittest discover -s tests -v

# 2. 复现 MuJoCo 4.1 等进程 S/P/F 三臂对照（无需 GPU）
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. 复现 LIBERO L0 自选路、S/P/F 及系统级流水线（需安装 LIBERO + EGL）
python examples/bench_libero_spf.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 240 --num-procs 16
python examples/bench_libero_flywheel.py --bddl <task.bddl> --demo-hdf5 <demo.hdf5> --episodes 160 --out-dir runs/flywheel
```

## Repository Structure

```text
skygen/
  backend.py            六契约接口、Capabilities.batch_coupled 与干净重置校验
  pool.py               常驻环境池、连续补槽与耦合批次同步执行
  async_bus.py          三时钟异步总线、SlotArbiter 仲裁与共享内存环
  media_pipeline.py     背压异步媒体管道、VerifiedReplayRunner 与原子入库校验
  cluster.py            多进程 SharedActorBroker 与并行池调度
  streaming_teacher.py  流式教师接口与 strip_privileged_info() 纯 RGB 剥离
  guards.py             可选 ContactCommitGuard 与 SmoothHotSwapOTG（默认关闭）
  expander.py           单/双臂物体中心 SE(3) 轨迹扩增原型
  spf_bench.py          同种子 S/P/F 三臂拆解与质量非劣门禁
  adapters/             MuJoCo 4.1 与 LIBERO 轻量适配器
examples/               MuJoCo 与 LIBERO 可复现基准脚本
scripts/                科研图表与 1x 对比视频生成脚本
tests/                  89 项契约、调度、扩增与防作弊审计单元测试
docs/                   详细实验报告、双臂接口文档与路线图
```

## Documentation

| 文档 | 说明 |
| :--- | :--- |
| [完整基准报告](docs/BENCHMARKS.md) | 全部实测表格、L0 渲染/物理剖析图（[fig3](media/benchmarks/fig3_latency_breakdown.png)）与复现命令 |
| [双臂三视角采集](docs/robodojo.md) · [原生 14 维接口](docs/native.md) | 25 Hz HDF5 校验格式、异步三视角 JPEG 编码与拓扑自调优 |
| [v0.5 报告](docs/v05.md) · [v0.3 基线](docs/stack.md) | 历史多卡状态分片（5,699 条/秒）与早期演示视频 |
| [开发指南](docs/guide.md) · [路线图](docs/roadmap.md) | 架构扩展接口、阶段门禁与后续规划 |

## Acknowledgements

SkyGen 的部分设计灵感参考了 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA)、[OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive) 与 [DexMimicGen](https://arxiv.org/abs/2410.24185)，并在 [MuJoCo](https://mujoco.org/) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 上完成公开验证。

<p align="center">
  <img alt="Version 0.6.0" src="https://img.shields.io/badge/SkyGen-v0.6.0-0f766e?style=flat-square&labelColor=475569" height="22"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="22"/>&nbsp;
  <img alt="MuJoCo 4.1" src="https://img.shields.io/badge/MuJoCo-4.1-475569?style=flat-square&labelColor=64748b" height="22"/>&nbsp;
  <img alt="LIBERO EGL" src="https://img.shields.io/badge/LIBERO-EGL-475569?style=flat-square&labelColor=64748b" height="22"/>
</p>
