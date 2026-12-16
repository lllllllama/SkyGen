<h1 align="center">SkyGen</h1>

<p align="center"><strong>Skydive-inspired robot demonstration generation</strong></p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="#quickstart">快速开始</a> ·
  <a href="docs/v05.md">性能实测</a> ·
  <a href="docs/guide.md">开发指南</a> ·
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">下载 MP4</a>
</p>

**用已有专家并行生成双臂示教。** SkyGen 协调多个仿真布局，按控制步同步头部与双腕相机，在后台编码图像。任务成功后，逐帧检查三路 RGB 和 14 维动作标签。

**[RoboDojo 采集与读取](docs/robodojo.md)**　接入你已有的 Stack Blocks、Build Tower 或 Organize Table 专家，或直接读取三视角 HDF5。仿真环境、任务资产和专家需单独提供。

~~~bash
python -m pip install -r requirements-robodojo.txt
python -m skygen.episodes /path/to/episode_0000000.hdf5
~~~

<details>
<summary>查看旧版 MuJoCo 实时演示与独立性能基准</summary>

[![SkyGen 实时录制。左侧回放夹爪叠块，右侧显示通过校验的轨迹数和串并行对照曲线](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><strong>v0.3 CPU 演示　·　9.35 秒　·　2,304 条合格轨迹　·　495,360 个控制步</strong></p>

演示使用 24 个 CPU 线程，边生成边录制。右侧按真实时间统计通过检查、去重并写盘读回的轨迹，左侧按仿真时间回放样本。[查看每批完成时间](docs/bench/recording.json)

</details>

<a id="quickstart"></a>
## 快速体验 MuJoCo 示例

准备 Python 3.12。示例使用[已保存的技能参数](examples/stack.json)，无需 GPU、API 密钥或模型权重。

~~~bash
git clone https://github.com/lllllllama/SkyGen.git
cd SkyGen
python -m pip install -r requirements-sim.txt
python -m skygen.generate --episodes 96 --workers 8 --compare --out runs/first
~~~

终端会实时显示合格数和吞吐。`--compare` 用同一组随机种子再跑一次串行对照，核对内容哈希后计算加速比。再次运行时换一个输出目录。

| 输出 | 用途 |
|---|---|
| `runs/first/parallel/*.npz` | 读取每条轨迹的时间戳、状态、速度、控制指令和动作标签 |
| `runs/first/serial/*.npz` | 对照相同布局下的串行结果 |
| `runs/first/report.json` | 检查拒收原因、耗时、内容哈希和加速比 |

### 用 v0.5 连续生成、抽查和批量导出

下面的 CPU 示例复用环境池，先生成 4 批，再用保存的指令独立重放抽样轨迹。最后一条命令需要 OpenGL。单卡与多卡用法见[分片采集](docs/v05.md#复现)。

~~~bash
python -m skygen.stream --workers 4 --batch 48 --batches 4 --out runs/pool
python -m skygen.replay runs/pool
python -m skygen.frames runs/pool --limit 8 --workers 4 --out runs/images
~~~

<details>
<summary><strong>导出第一条轨迹的 RGB、语言指令和动作标签</strong></summary>

需要可用的 OpenGL 环境。在仓库根目录执行以下命令。

~~~bash
python -m skygen.render runs/first/parallel/part-0010000.npz --out runs/first/rgb.npz
~~~

导出文件含 215 帧 320 × 240 RGB 图像。`rgb[t]` 对应执行指令前的画面，`command[t]` 是发送给夹爪的控制目标，`action[t]` 取自下一帧实测状态。[查看数据格式](docs/stack.md#质检与数据格式)

</details>

<a id="modes"></a>
<details>
<summary><strong>接入第三方 API，预览抓放技能请求</strong></summary>

~~~bash
python -m skygen plan --task stack_blocks
~~~

默认只打印请求。按[网关配置](docs/guide.md#modes)设置服务地址和模型，显式添加 `--live` 才会发起可能计费的调用。模型提议受限参数，本地控制器根据仿真状态生成动作。同一份通过校验的参数可以跨布局复用。

</details>

## MuJoCo 示例性能

| 实验 | v0.3 | v0.5 | 提升 |
|---|---:|---:|---:|
| [同卡，8,192 条状态轨迹](docs/bench/v05/paired.json) | 1,253–1,284 条/秒 | 2,148–2,190 条/秒 | **1.67–1.75×** |
| [同机，8 条含 RGB 示教](docs/bench/v05/rgb.json) | 7.76 秒 | 1.34 秒 | **5.79×** |

**四卡并发**　GPU 首过 125,665 条，CPU 补跑通过 5,407 条。程序首启到末停为 17.85 秒，作业级约 23 秒。按作业时间算，每秒约 5,699 条，相对早期笔记本 CPU 单线程约 **100×**，相对 24 线程约 **19×**。这是跨硬件的状态产量对比，不含全量 RGB 渲染。

**质量与成本**　[分层抽样重放](docs/bench/v05/replay.json)的 320 条轨迹均再次通过。RGB 对照中非图像数据一致，图像通道最大绝对差为 2/255，文件增大约 36%。[完整口径与复现命令](docs/v05.md) · [旧版基线和录制方法](docs/stack.md)

> 本表使用 MuJoCo 笛卡尔夹爪。双臂三视角采集应按[相同任务和硬件的测量方法](docs/robodojo.md#速度怎么比)重新计时。同资源端到端 100 倍提速和下游 VLA 训练效果尚未验证。


## 开发指南

| 你想做什么 | 从这里开始 |
|---|---|
| 复现实验或录制自己的视频 | [完整命令](docs/stack.md#重现视频) · [录制程序](skygen/movie.py) |
| <a id="expert"></a><a id="stream"></a>生成技能、处理滑落和过期回复 | [技能参数](docs/guide.md#expert) · [持续感知和动作判定](docs/guide.md#stream) |
| <a id="sim"></a><a id="data"></a>接入双臂环境和训练数据 | [原生采集接口](docs/native.md) · [Isaac Lab 方案](docs/guide.md#sim) · [VLA 数据](docs/guide.md#data) |
| <a id="scale"></a><a id="check"></a>核算成本和检查时序 | [容量估算](docs/guide.md#scale) · [时序自检](docs/guide.md#check) · [HTTP 并发测试](docs/throughput.md) |
| <a id="ecosystem"></a><a id="roadmap"></a><a id="sources"></a>了解项目方向 | [扩展接口](docs/guide.md#ecosystem) · [路线图](docs/guide.md#roadmap) · [参考项目](docs/guide.md#sources) |

灵感来自 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA) 和 [Freefall](https://github.com/walidboulanouar/freefall)。SkyGen 独立开发，演示没有调用 Skydive。
