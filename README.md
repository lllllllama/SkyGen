<p align="center">
  <a href="https://github.com/lllllllama/SkyGen"><img src="media/brand/banner.svg" alt="SkyGen：物理校验的机器人示教生成" width="100%"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.5.0-52f2c1?labelColor=08101d" alt="version 0.5.0">
  <img src="https://img.shields.io/badge/python-3.12-2f6bff?labelColor=08101d" alt="Python 3.12">
  <img src="https://img.shields.io/badge/RoboDojo-dual--arm%20HDF5-ff5a1f?labelColor=08101d" alt="RoboDojo dual-arm HDF5">
  <img src="https://img.shields.io/badge/MuJoCo-4.1.0-8fa3bf?labelColor=08101d" alt="MuJoCo 4.1.0">
</p>

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="docs/robodojo.md">RoboDojo 采集</a> · <a href="#quickstart">MuJoCo 示例</a> · <a href="docs/roadmap.md">路线图</a> · <a href="docs/guide.md">开发指南</a>
</p>

**用已有专家并行生成双臂示教。** SkyGen 把多个仿真布局合为一次调用，按控制步同步头部与双腕相机，在后台编码图像。任务成功后，逐帧检查三路 RGB 和 14 维动作标签。

<table>
  <tr>
    <td align="center"><h3>3 路 RGB</h3>头部与双腕<br><sub>每个控制步同步一次</sub></td>
    <td align="center"><h3>14 维</h3>动作标签<br><sub>双臂各 6 关节和夹爪</sub></td>
    <td align="center"><h3>25 Hz</h3>控制频率<br><sub>相机与状态逐步对齐</sub></td>
    <td align="center"><h3>逐帧</h3>入库前校验<br><sub>解码、标定和状态对齐</sub></td>
  </tr>
</table>

## 工作方式

| 01 / 仿真 SIMULATE | 02 / 采集 CAPTURE | 03 / 校验 VERIFY |
|---|---|---|
| 多个布局合为一次仿真调用。主线程执行批量动作和取图，各布局的专家在独立线程决策，提前结束的布局退出下一轮 | 每个控制步只取一次同步观测。三路相机交给后台线程编码 JPEG，同时保存标定、专家命令和实测状态 | 逐张解码图像，检查 25 Hz 标记、标定形状、数值和状态动作对齐，拒绝全程不变的相机序列。仿真器判定成功后才发布文件 |

<a id="robodojo"></a>
## 双臂三视角采集

接入你已有的 Stack Blocks、Build Tower 或 Organize Table 专家，或直接读取三视角 HDF5。仿真环境、任务资产和专家需单独提供。

~~~bash
python -m pip install -r requirements-robodojo.txt
python -m skygen.episodes /path/to/episode_0000000.hdf5
~~~

状态和动作按左臂 6 关节、左夹爪、右臂 6 关节、右夹爪排列，第 t 帧的动作标签取第 t+1 帧的实测状态。校验器无法从文件内容推断任务是否完成，入库前还要检查仿真器给出的成功信号。[接入专家与读取示例](docs/robodojo.md)

<a id="quickstart"></a>
## 快速体验 MuJoCo 示例

没有双臂环境也能先跑通整条流程。示例用笛卡尔夹爪叠放两个方块，无需 GPU、API 密钥或模型权重。

[![SkyGen 实时录制。左侧回放夹爪叠块，右侧显示通过校验的轨迹数和串并行对照曲线](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><sub>v0.3 CPU 演示：24 线程边生成边录制，9.35 秒 2,304 条合格轨迹。左侧按仿真时间回放样本，右侧按墙钟统计。<a href="docs/bench/recording.json">每批完成时间</a> · <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">下载 MP4</a></sub></p>

准备 Python 3.12。示例使用[已保存的技能参数](examples/stack.json)。

~~~bash
git clone https://github.com/lllllllama/SkyGen.git
cd SkyGen
python -m pip install -r requirements-sim.txt
python -m skygen.generate --episodes 96 --workers 8 --compare --out runs/first
~~~

终端实时显示合格数和吞吐。`--compare` 用同一组种子再跑一次串行对照，核对内容哈希后才报告加速比。每次运行换一个输出目录。

| 输出 | 内容 |
|---|---|
| `runs/first/parallel/*.npz` | 每条轨迹的时间戳、状态、速度、控制指令和动作标签 |
| `runs/first/serial/*.npz` | 相同布局下的串行对照 |
| `runs/first/report.json` | 拒收原因、耗时、内容哈希和加速比 |

**连续生成、抽查和批量导出（v0.5）**　复用环境池生成 4 批，用保存的指令独立重放抽样轨迹，再导出 8 条 RGB 示教。最后一条命令需要 OpenGL。单卡和多卡分片见[复现说明](docs/v05.md#复现)。

~~~bash
python -m skygen.stream --workers 4 --batch 48 --batches 4 --out runs/pool
python -m skygen.replay runs/pool
python -m skygen.frames runs/pool --limit 8 --workers 4 --out runs/images
~~~

<details>
<summary><strong>导出单条轨迹的 RGB、语言指令和动作标签</strong></summary>

需要可用的 OpenGL 环境，在仓库根目录执行。

~~~bash
python -m skygen.render runs/first/parallel/part-0010000.npz --out runs/first/rgb.npz
~~~

导出文件含 215 帧 320 × 240 RGB 图像。`rgb[t]` 是执行指令前的画面，`command[t]` 是发送给夹爪的控制目标，`action[t]` 取自下一帧实测状态。[数据格式](docs/stack.md#质检与数据格式)

</details>

<a id="modes"></a>
<details>
<summary><strong>接入第三方 API，预览抓放技能请求</strong></summary>

~~~bash
python -m skygen plan --task stack_blocks
~~~

默认只打印请求。按[网关配置](docs/guide.md#modes)设置服务地址和模型，显式添加 `--live` 才会发起可能计费的调用。模型只提议受限参数，本地控制器根据仿真状态生成动作。

</details>

## MuJoCo 示例性能

| 实验 | v0.3 | v0.5 | 提升 |
|---|---:|---:|---:|
| [同卡，8,192 条状态轨迹](docs/bench/v05/paired.json) | 1,253–1,284 条/秒 | 2,148–2,190 条/秒 | **1.67–1.75×** |
| [同机，8 条含 RGB 示教](docs/bench/v05/rgb.json) | 7.76 秒 | 1.34 秒 | **5.79×** |

**四卡分片**　GPU 首过 125,665 条，其余 5,407 条由 CPU 重算并通过，共 131,072 个互不重复的初始布局。作业级约 23 秒，约 5,699 条/秒。相对早期笔记本 CPU 单线程约 100×，相对 24 线程约 19×，属于跨硬件的状态产量对比，不含全量 RGB 渲染。

**质量与代价**　[分层抽样重放](docs/bench/v05/replay.json)的 320 条全部再次通过，物块位置偏差不超过 0.262 mm。RGB 对照中非图像数据完全一致，像素通道最大差 2/255，压缩级别降低后文件增大约 36%。[完整口径](docs/v05.md) · [v0.3 基线](docs/stack.md)

> **验证边界**　本节数字只适用于 MuJoCo 笛卡尔夹爪示例。双臂三视角采集应按[相同任务和硬件的测量方法](docs/robodojo.md#速度怎么比)重新计时。同资源端到端 100 倍提速和下游 VLA 训练效果尚未验证。

## 路线图

| 版本 | 重点 | 进入下一版的条件 |
|---|---|---|
| **v0.5** 已完成 | MuJoCo 常驻环境池、流式质检、多卡分片、抽样重放 | 已完成 |
| **v0.6** 进行中 | 双臂三视角采集组件已公开，下一步在相同任务和硬件上对照原生采集 | 原生回放 ≥ 99%，提速上限有实测依据 |
| **v0.7** | 视频编码、LeRobot v3 导出、训练读取器 | 真实训练读取器能逐步对齐图像、动作和语言 |
| **v0.8** | 持续判定：异步视觉复核先旁路、后干预 | 相同起点下比无干预有净收益 |
| **v0.9** | 技能生成与复用：第二个任务验证跨任务复用 | 生成技能在未见布局上不弱于手写技能 |
| **v1.0** | 等预算 VLA 训练对照与插件接口 | 同预算学生在未见场景成功率提升 |

每一版的交付、止损条件和工程清单见[完整路线图](docs/roadmap.md)。

## 文档

| 你想做什么 | 从这里开始 |
|---|---|
| <a id="sim"></a><a id="data"></a>接入双臂环境和训练数据 | [RoboDojo 三视角采集](docs/robodojo.md) · [原生采集接口](docs/native.md) · [Isaac Lab 方案](docs/guide.md#sim) · [VLA 数据](docs/guide.md#data) |
| 复现实验或录制自己的视频 | [v0.5 复现](docs/v05.md#复现) · [录制演示](docs/stack.md#重现视频) · [录制程序](skygen/movie.py) |
| <a id="expert"></a><a id="stream"></a>生成技能、处理滑落和过期回复 | [技能参数](docs/guide.md#expert) · [持续感知和动作判定](docs/guide.md#stream) |
| <a id="scale"></a><a id="check"></a>核算成本和检查时序 | [容量估算](docs/guide.md#scale) · [时序自检](docs/guide.md#check) · [HTTP 并发测试](docs/throughput.md) |
| <a id="ecosystem"></a><a id="roadmap"></a><a id="sources"></a>了解项目方向 | [路线图](docs/roadmap.md) · [扩展接口](docs/guide.md#ecosystem) · [参考项目](docs/guide.md#sources) |

<sub>灵感来自 <a href="https://openai.com/index/meet-skydive/">OpenAI Skydive</a>、<a href="https://github.com/Roboparty/skydive-RUA">skydive-RUA</a> 和 <a href="https://github.com/walidboulanouar/freefall">Freefall</a>。SkyGen 独立开发，演示没有调用 Skydive。</sub>
