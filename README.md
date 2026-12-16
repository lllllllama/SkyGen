<h1 align="center">SkyGen</h1>

<p align="center"><strong>Skydive-inspired robot demonstration generation</strong></p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="#quickstart">快速开始</a> ·
  <a href="docs/stack.md">性能实测</a> ·
  <a href="docs/guide.md">开发指南</a> ·
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">下载 MP4</a>
</p>

**用一份抓放技能，在不同布局里并行生成机器人示教。** SkyGen 先用物理仿真验证抓取、搬运和释放，再为合格轨迹按需生成 RGB 图像和动作标签。

[![SkyGen 实时录制。左侧回放夹爪叠块，右侧显示通过校验的轨迹数和串并行对照曲线](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><strong>9.35 秒　·　2,304 条合格轨迹　·　495,360 个控制步</strong></p>

演示使用 24 个 CPU 线程，边生成边录制。右侧按真实时间统计通过检查、去重并写盘读回的轨迹，左侧按仿真时间回放样本。[查看每批完成时间](docs/bench/recording.json)

<a id="quickstart"></a>
## 生成第一批示教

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

## 实测速度

以下测试采用同一个 MuJoCo 叠块场景，每批实验包含 2,304 个布局。计时覆盖物理、质检、写盘和读回。全量 RGB 渲染单独执行。

| CPU 运行方式 | 合格轨迹 / 秒 | 对照结果 |
|---|---:|---|
| 单线程 | 56.7–56.9 | [串行基线](docs/bench/stack-a.json) |
| 24 线程，实时录制 | **246.5** | [单线程的 4.35 倍](docs/bench/recording.json) |
| 24 线程，关闭录制 | **289.6–303.3** | [先串行 5.35 倍](docs/bench/stack-a.json) · [先并行 5.09 倍](docs/bench/stack-b.json) |
| 24 个独立进程 | **327.1** | [本次最快的 CPU 配置](docs/bench/audit.json) |

**重放验证**　从初始状态连续执行保存的指令，2,304 条轨迹全部再次通过。物块最大位置偏差小于 0.253 mm，最大角度偏差小于 0.267°。

**单卡与 CPU 补跑**　在另一组新布局上，MJWarp 直接通过 2,209 条，4 个 CPU 工作线程重新仿真其余 95 条并全部通过。合计耗时 **13.91 秒**，其中初始化后的生成和补跑用时 **2.46 秒**。[查看失败记录和计时范围](docs/stack.md#单卡并行与失败恢复)

> 当前版本 v0.3 验证了笛卡尔夹爪在不同初始位置下的叠块任务。RoboDojo 双臂接口已用模拟回调测试。原生双臂吞吐、多视角 VLA 训练效果和端到端 100 倍提速仍待验证。

## 开发指南

| 你想做什么 | 从这里开始 |
|---|---|
| 复现实验或录制自己的视频 | [完整命令](docs/stack.md#重现视频) · [录制程序](skygen/movie.py) |
| <a id="expert"></a><a id="stream"></a>生成技能、处理滑落和过期回复 | [技能参数](docs/guide.md#expert) · [持续感知和动作判定](docs/guide.md#stream) |
| <a id="sim"></a><a id="data"></a>接入双臂环境和训练数据 | [原生采集接口](docs/native.md) · [Isaac Lab 方案](docs/guide.md#sim) · [VLA 数据](docs/guide.md#data) |
| <a id="scale"></a><a id="check"></a>核算成本和检查时序 | [容量估算](docs/guide.md#scale) · [时序自检](docs/guide.md#check) · [HTTP 并发测试](docs/throughput.md) |
| <a id="ecosystem"></a><a id="roadmap"></a><a id="sources"></a>了解项目方向 | [扩展接口](docs/guide.md#ecosystem) · [路线图](docs/guide.md#roadmap) · [参考项目](docs/guide.md#sources) |

灵感来自 [OpenAI Skydive](https://openai.com/index/meet-skydive/)、[skydive-RUA](https://github.com/Roboparty/skydive-RUA) 和 [Freefall](https://github.com/walidboulanouar/freefall)。SkyGen 独立开发，演示没有调用 Skydive。
