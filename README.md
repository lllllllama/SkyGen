<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/brand/logo-dark.svg">
  <img alt="SkyGen" src="media/brand/logo-light.svg" width="310">
</picture>

<p><b>面向多布局具身示教生成的全双工多槽流水线与物理校验运行时</b></p>

<p>
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="#showcase">仿真矩阵</a> · <a href="#benchmarks">实测增益</a> · <a href="#bc-parity">逐位无损</a> · <a href="#comparison">项目对比</a> · <a href="#quickstart">快速开始</a> · <a href="docs/BENCHMARKS.md">详细报告</a>
</p>

</div>

---

**SkyGen** 是面向机器人示教数据生成的全双工多布局并行与物理校验运行时（当前 **v0.9.0**），原生支持 **LIBERO**、**MuJoCo 4.1** 与 **Isaac Sim** 类 GPU 物理仿真器。通过 **任务亲和调度**（冷重建 `58 → 8`，`-7.25×`）、**多槽全双工微批流水线**（180–300 ms 推理受限区间等进程实测 `1.40–1.76×` vs `Skydive N=8`、`2.17–2.53×` 整系统 vs `Base`）与 **独立校准守卫 + SHA-256 逐位审计**（`38/38` 无损、`0` 假阴），在严格保持 `100%` 唯一布局与物理真实性的前提下成倍提升有效示教吞吐。

<a id="showcase"></a>
## 仿真矩阵（Embodied Simulation Matrix）

<table width="100%">
  <tr>
    <td width="33.3%" valign="top">
      <a href="#benchmarks"><img src="media/showcase/card_libero_pool.png" alt="LIBERO 8-scene 64 unique layouts full-duplex pool" width="100%"></a>
      <br><b>LIBERO 多场景全双工池</b>
      <br><code>10,348/h</code>（<b>2.17×</b> Base / <b>1.40×</b> Skydive）· 64 唯一布局 · 8 次冷重建
      <br><sub><code>python examples/bench_multilayout_v08.py</code></sub>
    </td>
    <td width="33.3%" valign="top">
      <a href="media/skygen.mp4"><img src="media/showcase/card_mujoco_stack.png" alt="MuJoCo 4.1 physics verification and calibrated phase guard" width="100%"></a>
      <br><b>MuJoCo 4.1 物理与早停守卫</b>
      <br><code>6.57 s</code> 跑完 1,024 局（<b>8.95×</b> 总提速 / <b>1.36×</b> vs P）· <code>0</code> 丢单 · 省 <code>34.7%</code> 步
      <br><sub><code>python examples/bench_mujoco_spf.py</code></sub>
    </td>
    <td width="33.3%" valign="top">
      <a href="#bc-parity"><img src="media/showcase/card_dualcam_audit.png" alt="Dual-camera pure RGB and SHA-256 bit-exact dataset audit" width="100%"></a>
      <br><b>双视角纯 RGB 与逐位审计</b>
      <br><code>38/38</code> SHA-256 逐字节一致（<b>1.99×</b> 墙钟）· 2 种子 BC <code>96.7%</code> 持平无退化
      <br><sub><code>python -m unittest discover -s tests</code></sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">
    <img src="media/benchmarks/skygen_racing_preview.gif" alt="SkyGen 1x real-time equal-process N=8 multi-layout race on LIBERO EGL" width="100%">
  </a>
</p>

<p align="center"><sub>等进程 <code>N=8</code> 同屏竞速实录（单卡 LIBERO EGL，8 场景 × 8 独立保留布局 = 64 唯一布局，180 ms 策略延迟；冷启动 0–6.2 s 为 4× 速览，6.2–18.0 s 为严格 <b>1× 正常流速</b>）：<b>18.0 s</b> 时 <b>SkyGen (N=8×M=4 + Guard)</b> 已 <b>64/64 (100%) 全部完成</b>（<code>10,348/h</code>，18/18 合格布局一致，0/27 误杀），此时 <b>Skydive-style N=8</b> 仅 <b>41/64 (64%)</b>（还需 +13.2 s），<b>Base Stop-Wait</b> 仅 <b>22/64 (34%)</b>（还需 +30.3 s）。<a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/benchmarks/skygen_racing_demo_1080p.mp4">下载 1080p 30fps HD MP4 (2.9 MB)</a> · <a href="media/skygen.gif">查看 MuJoCo 实录 GIF</a></sub></p>

## 核心架构（v0.9 Runtime Stack）

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="media/brand/arch-dark.svg">
    <img alt="SkyGen v0.9 Runtime Architecture: Simulate, Pipeline, Elide and Capture, Verify" src="media/brand/arch-light.svg" width="100%">
  </picture>
</p>

- **01 · 多布局亲和与自适应显存装箱** — `LayoutUniquenessGuard` 强制 `unique_layout_ratio = 1.0`；`TaskAffinityLayoutScheduler` 将跨 8 场景冷重建从 `58` 次压至 `8` 次；`VramAutoscaler` + `AdaptiveWorkQueue` 基于实时 NVML / RAM / CPU 自动计算安全并发 `K*`，在保持耦合仿真器原装 cohort 零物理漂移的前提下渐进扩容并支持 OOM 自动降级窃取。
- **02 · 全双工多槽交错与零填充动态微批** — `FullDuplexSlotPool`、`FullDuplexController` 与 `RTCChunkSplicer` 融合三时钟流式与 `M` 槽异步 RPC 交错，在 `50–300 ms` 策略延迟下消除单槽排空；`PhaseStaggerPlan` + `CoalescingBatchBroker`（含超时与异常排空防挂死保护）+ `ZeroPaddingBucketer` + `DynamicPolicyBatcher` 实现壁钟相位错峰与零填充精确分桶合批。
- **03 · 零质量损耗 DAgger 计算消除与尾段截断** — `DaggerComputeElider` 在 `REPLAY / TAKEOVER` 控制态跳过被丢弃的动作扩散前向（独立 RNG + Fail-Closed 防执行护栏）；`VerificationWindowStopper` 在全部活跃目标走完接管交回与物理稳态校验窗口后立即止停冗余尾段，`ActiveTargetCohortGate` 与 `PrefixDriftHealer` 支持早退伴随局与前缀漂移单目标隔离自愈；`media_pipeline` 背压异步完成多视角编码与原子入库。
- **04 · 独立校准守卫与逐字节无损验真** — `MultiTaskGuardRegistry` 严格在独立校准拆分标定多检查点进度下界（`0/27` 误杀）；全链路执行 `strip_privileged_info()` 纯 RGB 剥离、原生 `check_success()` 验真与 `per_demo_sha256` 逐字节校验（`38/38` 一致）。

> **运行模式建议**：**低延迟 / 仿真受限场景**（离线重放 `0 ms` 或本地轻量策略）默认使用 **`M=1` 常驻池 + `TaskAffinityLayoutScheduler` + 扩展并发进程 `N`**，以最低显存消除冷重建；**高延迟 / 推理受限场景**（远程或大型 VLA / 扩散策略 `50–300 ms`）开启 **`M > 1` 全双工多槽流水 + 独立校准守卫** 隐藏推理等待。

<a id="benchmarks"></a>
## 实测增益（Benchmarks）

<p align="center">
  <img src="media/benchmarks/fig_paper_overview.png" alt="SkyGen equal-process N=8 multi-layout latency sweep and 6-axis radar" width="100%">
</p>

<p align="center"><sub>(a) 全员严格等进程（<code>N=8</code>）多布局延迟扫描（8 LIBERO-Spatial 场景 × 8 独立保留布局 = 64 唯一布局，校准集与评测集完全隔离；全组通过数一致为 18/64 = 28.12%，抽检 0/7 假阴）。(b) 六维工程能力雷达图。</sub></p>

### 1. 多布局全员等进程（`N=8`）策略延迟扫描（8 场景 × 64 严格唯一布局，1 GPU EGL）

| 策略延迟 | `Base Stop-Wait` (`N=8`) | `SpecRUA-style` (`N=8`) | `FlashRUA-style` (`N=8`) | `Base_MultiSlot` (`N=8×M=4`) | `Skydive-style` (**等进程 `N=8`**) | **SkyGen (`N=8×M=4`)** | vs Base | vs `Base+M=4` | vs `Skydive N=8` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0 ms`* | `9,523/h` | `9,600/h` | `8,741/h` | `9,543/h` | `11,338/h` | `10,080/h` | `1.06×` | `1.06×` | `0.89×`* |
| **`50 ms`** | `5,919/h` | `7,491/h` | `7,631/h` | `7,801/h` | `10,306/h` | **`11,019/h`** | **`1.86×`** | **`1.41×`** | **`1.07×`** |
| **`180 ms`** | `4,770/h` | `5,321/h` | `5,618/h` | `5,067/h` | `7,380/h` | **`10,348/h`** | **`2.17×`** | **`2.04×`** | **`1.40×`** |
| **`300 ms`** | `3,491/h` | `3,098/h` | `4,766/h` | `3,870/h` | `5,017/h` | **`8,819/h`** | **`2.53×`** | **`2.28×`** | **`1.76×`** |
| **冷重建数** | `58` | `58` | `58` | `58` | `8` | **`8`** (`-7.25×`) | — | — | — |

> <sub>*口径与边界说明（单次运行，无多轮 CI）：本表为**等进程（`N=8`）单卡**口径，非等在途并发（SkyGen `N=8×M=4 = 32` 槽 vs `Skydive-style N=8×M=1 = 8` 槽；等并发 `N=32` 留待后续补齐）。① 同用亲和调度器对 `Skydive-style N=8`：`180/300 ms` 净提速 `1.40× / 1.76×`（`0 ms` 为 `0.89×`，纯离线建议用 `M=1` 常驻池；单次计时噪声约 `9%`，`0/50 ms` 的 `1.06× / 1.07×` 落在噪声内）。② 对 `Base/Spec/Flash/Base+M=4` 的 `1.41–2.85×` 包含亲和调度避免的 `50` 次冷重建（`58 → 8`）。③ `180 ms` 下全部 4 臂的 `18` 个合格布局 ID 完全一致，SkyGen `27` 次早停与合格集交集为 **`0/27`**（省 `16.4%` 步）；物体两两均距 `2.81 cm`（最小 `0.70 cm`），均衡配比 `8 场景 / 8 进程`，倾斜配比留待后续测试。</sub>

<a id="bc-parity"></a>
### 2. 多套件 S/P/F 与独立布局逐位一致 / 2 种子 BC 盲视消融

<p align="center">
  <img src="media/benchmarks/fig_multisuite_and_bc.png" alt="Multi-suite CalibratedPhaseGuard speedup and bit-exact 2-seed BC ablation" width="100%">
</p>

| 场景与验证项 | 基线 | 对照 / 消融 | **SkyGen** | 关键结论 | 质量与审计 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **LIBERO-Spatial / Object / Goal** (`N=16`, 128 局) | `S: 1.0×` | `P_res: 8.8–11.2×` | **`F: 11.6–13.0×`** | **`F/P_res = 1.07–1.37×`** | 审计假阴 `0/13` & `0/19`；Object/Goal `0` 丢单，Spatial `Δ=-1` |
| **MuJoCo 4.1** (`8p×2s`, 1,024 局, 50% 滑脱) | `S: 58.82 s` | `P: 8.92 s` | **`F: 6.57 s`** | **`F/P = 1.36×` (`8.95×` 总)** | `512/512`（`0` 丢单），省 `34.7%` 物理步 |
| **单池内存态飞轮** (`160` 局, 模拟 180 ms VLM) | `B0: 282/h` | `B1: 15,183/h` | **`B2: 21,536/h`** | **`1.42× vs B1`**（VLM `-12.8×`） | `160/160` 唯一初态哈希，模拟单次 |
| **独立布局逐位一致 & 2 种子 BC** (`38` 唯一布局, 60 局完整性检查†) | `Base RGB: 91.7%` (`55/60`, `42.2 s`) | `Blind Proprio: 95.0%` (`57/60`) | **`SkyGen RGB: 96.7%`** (`58/60`, **`21.3 s`**) | **`38/38` `(actions, proprio)` 逐字节一致**（180 ms `1.99×`） | Fisher `p≈0.44`（持平无退化）；盲视对照如实披露† |

> <sub>†如实披露口径：SHA-256 哈希覆盖全部 38 条已测合格演示的 `(actions, proprio)` 数值数组（不含 RGB/元数据，单 180 ms 重放配置，`N=8×M=4` vs `N=4`，不代表生产 `qual/h`）。两臂数据逐字节一致故 BC 差值属训练随机性（`p≈0.44`）；单任务 LIBERO-Spatial 上将 RGB 置零的 `BC_ProprioOnly_Blind` 亦达 `57/60 (95.0%)`，说明单任务 BC 仅作完整性检查、不对视觉质量具区分力。</sub>

<a id="comparison"></a>
## 项目对比（Comparison）

| 框架 | 核心机制 | 全双工异步流水 | 多布局亲和调度 | 独立标定守卫 | 内存态飞轮 | 逐位一致与纯 RGB 审计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SpecRUA** (`arXiv:2612.14929v1`) | VLM 投机解码 | 部分（减等待） | — | — | — | — |
| **FlashRUA v3** (`arXiv:2612.13580v3`) | 异步并行工具调用 | 部分（批重叠） | — | — | — | — |
| **Robodive** (`Skydive-RUA v5.0`) | 三时钟流式 + OTG/CCG | **✓**（单槽） | — | 单局守卫 | — | — |
| **DexMimicGen** (`arXiv:2410.24185`) | 物体中心 SE(3) 扩增 | — | 基础并行 | — | **✓** | 原生成功判定 |
| **SkyGen v0.9 (Ours)** | **多布局全双工校验运行时** | **✓（单槽+多槽）** | **✓（100% 唯一布局）** | **✓（独立校准集）** | **✓（单池零重启）** | **✓（38/38 SHA-256 + 纯 RGB）** |

<a id="quickstart"></a>
## 快速开始（Quickstart）

```bash
git clone https://github.com/lllllllama/SkyGen.git && cd SkyGen
python -m pip install -r requirements-sim.txt

# 1. 运行全部核心单元测试（109 项：自适应显存、DAgger 消除与校验窗口止停、超时防挂死合批、多布局亲和、全双工与守卫）
python -m unittest discover -s tests -v

# 2. MuJoCo 4.1 等进程 S/P/F 基准（纯 CPU 即可运行）
python examples/bench_mujoco_spf.py --episodes 256 --procs 8 --slots 2 --slip-rate 0.5

# 3. LIBERO 多布局等进程（N=8）延迟扫描（8 场景 × 64 唯一布局）与 2 种子 BC 盲视消融（需 LIBERO + EGL）
python examples/bench_multilayout_v08.py \
  --bddl-dir <libero_spatial_bddl_dir> \
  --demo-dir <libero_spatial_demo_dir> \
  --out-dir runs/v08_multilayout
```

<details>
<summary><b>版本动态（v0.9 / v0.8 / v0.7）</b></summary>

- **2026-12 — SkyGen v0.9**：新增面向 GPU 物理仿真器（Isaac Sim 等）的自适应显存装箱与零损 DAgger 运行时原语——`VramAutoscaler` + `AdaptiveWorkQueue`、`CoalescingBatchBroker`（含超时与异常排空防挂死保护）+ `PhaseStaggerPlan` + `ZeroPaddingBucketer`、`DaggerComputeElider` + `VerificationWindowStopper` + `ActiveTargetCohortGate` + `PrefixDriftHealer` 及 `DynamicPolicyBatcher`（`109` 项核心单测通过）。
- **2026-12 — SkyGen v0.8**：新增多布局亲和调度层（`LayoutUniquenessGuard`、`TaskAffinityLayoutScheduler`、`MultiTaskGuardRegistry`），在 8 场景 × 64 唯一布局等进程（`N=8`）延迟扫描中领先全部 5 组对照，并完成 `38/38` SHA-256 逐位一致与 2 种子 BC 盲视消融。
- **2026-12 — SkyGen v0.7**：发布全双工多槽交错流水线（`FullDuplexSlotPool`、`FullDuplexController`、`RTCChunkSplicer`）、自适应多检查点守卫与单池内存态三层飞轮。

</details>

<details>
<summary><b>目录结构与文档导航（Repository Structure）</b></summary>

```text
skygen/
  vram_autoscale.py     VramAutoscaler 显存/RAM/CPU 并发装箱与 AdaptiveWorkQueue OOM 降级队列
  duplex_broker.py      PhaseStaggerPlan 壁钟错峰、ZeroPaddingBucketer 零填充合批与 CoalescingBatchBroker（超时防挂死）
  dagger_elision.py     DaggerComputeElider 消除、VerificationWindowStopper 校验窗口止停、早退伴随局与 PrefixDriftHealer
  policy_server.py      DynamicPolicyBatcher 与 MPPolicyClient 跨进程动态微批策略服务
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
tests/                  109 项契约、自适应显存、DAgger 消除/止停、多布局调度、全双工与防作弊审计单测
docs/                   详细实验报告 (BENCHMARKS.md)、双臂三视角规范 (robodojo.md) 与路线图 (roadmap.md)
```

- [详细实验报告 (`docs/BENCHMARKS.md`)](docs/BENCHMARKS.md) · [双臂三视角示教 (`docs/robodojo.md`)](docs/robodojo.md) · [路线图 (`docs/roadmap.md`)](docs/roadmap.md) · [标识规范 (`media/brand/README.md`)](media/brand/README.md)

</details>

## 致谢（Acknowledgements）

SkyGen 的设计参考了 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA)、[OpenDCAI/Robodive](https://github.com/OpenDCAI/Robodive)、[Real-Time Chunking (RTC)](https://www.physicalintelligence.company/research/real_time_chunking) 与 [DexMimicGen](https://arxiv.org/abs/2410.24185)，公开验证基于 [MuJoCo](https://mujoco.org/) 与 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)。

<p align="center">
  <img alt="Version 0.9.0" src="https://img.shields.io/badge/SkyGen-v0.9.0-0f766e?style=flat-square&labelColor=475569" height="20"/>&nbsp;
  <img alt="Tests 109 Passed" src="https://img.shields.io/badge/Tests-109%20Passed-0f766e?style=flat-square&labelColor=475569" height="20"/>&nbsp;
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11%2B-475569?style=flat-square&logo=python&logoColor=white&labelColor=64748b" height="20"/>&nbsp;
  <img alt="Isaac Sim | LIBERO | MuJoCo" src="https://img.shields.io/badge/Sim-Isaac%20Sim%20%7C%20LIBERO%20%7C%20MuJoCo%204.1-475569?style=flat-square&labelColor=64748b" height="20"/>
</p>
