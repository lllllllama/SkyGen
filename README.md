# SkyGen · Skydive-inspired robot data generation

**一次生成技能，在不同布局里并行执行。** 夹爪抓起蓝块，放上橙块，撤离后检查是否稳定。每批轨迹通过物理检查、去重、写盘和读回，右侧计数才会增加。

[![SkyGen 实时生成 2,304 条叠块轨迹。点击播放 MP4](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

**[▶ 完整视频 · 1× 实时录制](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)**　·　[原始计时](docs/bench/recording.json)　·　[复现实验](docs/stack.md)　·　[双臂采集接口](docs/native.md)

**2,304 条轨迹 · 495,360 个控制步 · 9.35 秒**。视频边生成边录制，右侧为真实墙钟和累计合格数，左侧按仿真时间回放已通过的样本。录制期间平均 **246.5 条/秒**，是同一机器单线程的 **4.35 倍**。关闭录制后，24 线程两轮为 **5.09–5.35 倍**。朴素 24 进程也达到 327.1 条/秒，快于当前线程池。

**单卡 + 4 个 CPU 工作线程**　另一批新布局有 2,209 条直接通过 GPU 判定，95 条在 CPU 重新仿真后通过。合计 2,304 条，含初始化耗时 **13.91 秒**，初始化后 **2.46 秒**。[查看单卡实验和失败记录](docs/stack.md#单卡并行与失败恢复)

> **v0.3 · 实验版**　视频与单卡实验计量的是原创 MuJoCo 笛卡尔夹爪的状态轨迹，含物理和 NPZ 读回。RGB 按需另行导出。RoboDojo 原生吞吐、完整多视角 VLA 训练效果和端到端 100 倍目标仍待验证。

灵感来自 [OpenAI Skydive](https://openai.com/index/meet-skydive/) 的持续观察与行动，以及 [skydive-RUA](https://github.com/Roboparty/skydive-RUA) 和 [Freefall](https://github.com/walidboulanouar/freefall)。SkyGen 独立开发，演示使用第三方 API 预先给出的受限参数和本地控制器，没有调用 Skydive。

### 生成自己的第一批示教

在仓库根目录用 Python 3.12 运行。示例使用已保存的 [技能参数](examples/stack.json)，无需密钥或模型权重。每次运行请使用新目录。

~~~bash
python -m pip install -r requirements-sim.txt
python -m skygen.generate --episodes 96 --workers 8 --compare --out runs/first
python -m skygen.render runs/first/parallel/part-0010000.npz --out runs/first/rgb.npz
~~~

第一条生成命令会实时显示合格数和吞吐。第二条需要 OpenGL，会给一条轨迹补齐 215 帧 RGB 和语言指令。[单卡验证、指令重放、录制自己的视频](docs/stack.md)。

[快速运行](#modes) · [百倍目标和反例](docs/throughput.md) · [流式闭环](#stream) · [技能生成](#expert) · [仿真并行](#sim) · [训练数据](#data) · [容量估算](#scale) · [生态](#ecosystem) · [实施顺序](#roadmap) · [时序自检](#check) · [参考实现](#sources)

<a id="modes"></a>
## 1　先接第三方 API

**已测边界**　人为加入 200 ms 等待后，128 并发的合成 HTTP 吞吐为串行的 105.54～107.19 倍。去掉等待后为 0.86 倍。此测试只覆盖请求调度。[原始结果、控制时效和质量验收](docs/throughput.md)给出了为什么不能直接外推到 VLA 生产。

### 快速运行

需要 Python 3.11 或更新版本。建议在独立环境里安装依赖。以下命令中的模型请求均为预览或回环测试。第一条安装命令需要访问软件包索引。

~~~text
python -m pip install -r requirements.txt
python -m skygen plan --task place_block
python -m skygen review --cue slip --images
python -m unittest discover -s tests -v
python -m skygen.bench --n 96 --delay-ms 20 --widths 1 8 32
~~~

`plan` 给出抓放参数候选，`skygen.stack` 负责本场景的目标绑定与运动控制。`review` 在 `continue / replan / review` 中给出建议。文本模式用合成信号测试传输，图像模式只发两张合成传感器示意图。`--live` 缺省关闭，未启用时打印拟发送的请求内容，不读取凭证。

### 第三方服务配置

| 环境变量 | 约定 |
|---|---|
| `SKYGEN_BASE_URL` | 受信的 HTTPS 服务前缀，包含 API 版本，不含 `/chat/completions` |
| `SKYGEN_MODEL` | 供应商提供的模型 ID。图像请求需要模型支持多图输入 |
| `SKYGEN_API_KEY` | 运行环境的密钥管理器注入，不放在命令行、配置文件或仓库中 |

按供应商选择一个前缀。下面是根据官方文档整理的候选接入方式。另用一个兼容网关做过真实小测。下表中的服务商尚未逐家实测。

| 服务 | 前缀 | 适配检查 |
|---|---|---|
| [OpenRouter](https://openrouter.ai/docs/api_reference/overview) | `https://openrouter.ai/api/v1` | 选择明确的模型与数据处理策略，确认下游路由、图像和流式支持 |
| [阿里云百炼](https://help.aliyun.com/zh/model-studio/compatibility-of-openai-with-dashscope) | 使用控制台对应地域和工作空间的兼容前缀，通常以 `/compatible-mode/v1` 结尾 | 该地域模型权限、多图与输出参数 |
| [Gemini 的 OpenAI 兼容接口](https://ai.google.dev/gemini-api/docs/openai) | `https://generativelanguage.googleapis.com/v1beta/openai` | 目标模型的消息、图像、令牌上限与终止标记 |
| 其他兼容网关 | 供应商给出的 HTTPS 前缀 | Bearer 认证、Chat Completions、单个文本选择、完整 JSON 或受支持的 SSE |

仅在已有调用授权、预算和经核实的服务地址时启用。下列命令每条最多尝试一次外部请求，可能产生费用。先测试非流式，确认兼容后再测图像和流式。失败不会自动换供应商、改模型或重发。

~~~text
python -m skygen plan --task place_block --no-stream --live
python -m skygen review --cue slip --images --live
~~~

若目标模型要求 `max_completion_tokens`，可追加 `--token-parameter max_completion_tokens --output-cap 320`。在可用 Tk 的桌面系统加 `--ask-key` 可用一次性遮罩输入框替代密钥环境变量。只在明确启用 `--live` 时打开输入框。密钥不用经过命令行。客户端将供应商返回的用量输出到标准错误流，缺失时为 `null`。调用失败仍可能产生费用。

**真实兼容性检查。** 在一个第三方兼容网关，以 35 秒超时、320 输出令牌上限做了 7 次短调用，包括结构化技能、文本复核、SSE 以及不带类别提示的两帧合成图像。7 次都通过结构校验。三路并发的合成图像判定符合脚本预期，最慢一路 21.156 秒。一次技能候选通过结构校验不代表抓取成功。详见[测量口径](docs/throughput.md#external)。

[Gateway](skygen/gateway.py) 支持连接复用、并发上限、每分钟请求数、总尝试数、超时、拒绝重定向与 429 冷却。默认每个实例最多一次请求。限额仅在单个实例内共享，生产环境还需跨进程限额、令牌和金额预算。使用密钥前需独立核实目标域名，程序只检查 URL 结构，不替调用者认证供应商。禁止把第三方服务地址交给模型生成或从任务内容中读取。

客户端接受标准 JSON 或[单行数据事件的 SSE](https://openrouter.ai/docs/api_reference/streaming)。要求单个选择、`finish_reason=stop`，流式还需 `[DONE]`。截断、拒答、工具调用、重复 JSON 键、非法动作序列或过期结果均拒收。当前没有连接第三方实时视频专有协议，SSE 只承载输出增量。接收过程中不执行半条命令。

### 如何借鉴 Freefall

[全文已核] [Freefall](https://github.com/walidboulanouar/freefall/tree/49a36d7b450b8f146618f6f240d7ba27dfef876b) 的桌面交互实现给出了四个可迁移的机制。下表区分已完成的协议能力和后续仿真工作。

| 公开实现 | SkyGen 如何采用 | 当前边界 |
|---|---|---|
| [兼容服务适配](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/providers/openai_compatible.py)与[有类型的快速判定](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/decide/base.py) | 规划与复核共用一个接口，各自限制返回结构。可以分配不同模型和预算 | 已有协议和候选校验。模型不直接判定任务成功 |
| [变化帧和心跳](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/capture/gate.py#L36-L62) | 每槽保留一条在途请求和最新待发观测。事件改变、接触信号或心跳触发复核 | 已实现事件级合并。真实图像差分、腕部兴趣区域和接触检测需接入仿真 |
| [流片段检查](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/brain/stream_guard.py)与[过期规划监测](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/brain/loop.py#L1450-L1485) | 完整返回先验收，再按局、版本、请求序号、观测年龄和墙钟期限过滤 | 已拒收过期和结构异常回复。无序流不自动重组，不能保证取消供应商侧计费 |
| [动作计时](https://github.com/walidboulanouar/freefall/blob/49a36d7b450b8f146618f6f240d7ba27dfef876b/src/freefall/clock.py#L46-L98) | 分开记录采样、排队、传输、推理、执行和反馈 | 回环报告含墙钟和 P95。生产还需记录任务成功、失效率和落盘延迟 |

[ReviewLane](skygen/review.py) 应每个环境单独创建，跨槽共用有界的 Gateway。仿真循环调用 `observe` 后继续推进，读取 `latest()` 时若无新鲜回复得到 `unknown`。计划改变时调用 `invalidate()`，环境复位调用 `invalidate(new_episode=True)`。只允许在同一事件循环操作。模型回复仅供复核，不能直接给机器人放行动作。

原型的复核默认时限为 4 个控制步与 1 秒中先到者。小测中的外部多模态调用全部超过该时限。要验证在线干预，先旁路计时并确定各阶段的可用截止时间。无法赶上的请求转为事后复盘，不能通过放宽过期检查来追求更高采纳率。正式接入同步仿真时，应在独立事件循环托管网络工作，通过有界队列交换观测和回执，避免仿真主线程阻塞网络收发。

[全文已核] [Roboparty/skydive-RUA](https://github.com/Roboparty/skydive-RUA/blob/5e46a81c79d4e45299a443f65b309224b4fd960b/USAGE.md#backends) 提供第三方视觉网关和观测过期契约。[OpenDCAI Robodive](https://github.com/OpenDCAI/Robodive/blob/4bd9571e7d201598d05c8bbef480e88f0eeeeae8/src/async_clocks.py#L83-L169) 提供多时钟计量与 RGB-D 环形缓冲参考。SkyGen 需要额外维护逐环境版本、训练记录和全链路质量指标。公开项目的桌面交互或单任务耗时不能直接换算为可训练数据产量。

<a id="stream"></a>
## 2　持续感知与动作判定如何并行

以下是完整系统设计。当前 CPU 版本按运动阶段批量检查抬升和搬运期间的逐步状态。视觉复核队列单独运行，尚未接管物理控制。GPU 版本在整批执行完毕后判定。

以叠块为例。夹爪合拢时，视觉跟踪目标有没有离开手指区域。抬升时，检查物块与抓取点的相对位姿是否稳定。若滑落，立即废弃搬运和放置命令，在当前位置采取阶段允许的保持或退让动作，重新定位。几百毫秒后回来的旧视觉判断不能让它继续搬运。

~~~mermaid
flowchart LR
    S[仿真时钟] --> O[带时间戳的观测]
    O --> F[逐步物理检查]
    O --> V[持续视觉跟踪]
    V --> C[跨环境批量复核]
    V --> F
    O --> P[技能状态机和下一动作块]
    C --> A[按环境仲裁]
    P --> A
    F --> A
    A --> E[每槽提交一个控制目标]
    E --> S
    E --> W[独立记录队列]
    O --> W
    W --> Q[终局检查和质量过滤]
    Q --> D[训练数据分片]
    Q --> R[失败与恢复片段]
    R --> G[离线修订和验证]
    G --> P
~~~

### 五条并行工作流

| 工作流 | 首版调度建议 | 必须保证 |
|---|---|---|
| 物理与控制 | 参考 X5 的配置，物理 250 Hz、控制 25 Hz | 同一个仿真进程只有一处调用 `env.step`。频率是模拟时间 |
| 视觉 | 训练相机按采样规范记录，跟踪器消费新帧，接触附近提高腕部关注度 | 记录相机真实采样步、渲染延迟和帧号。重复旧图不可冒充新帧 |
| 逐步判定 | 每个控制步检查动作前置条件和上步效果，必要时在物理子步收集接触事件 | 仿真端判定可直接使动作块失效，不等待模型返回 |
| 异步语义复核和续规划 | 准备下一动作块时并行处理当前动作。合并不同环境的短片，按截止时间组成小批 | 输入只含当时及之前的证据。排队过久主动过期，不能堵塞整个仿真批次 |
| 记录和离线复核 | 按块拷贝、编码、质检，独立写盘 | 推理支路可合并过时的普通帧，正式记录支路不允许静默丢帧 |

**持续判断需要三个时刻。** 动作前检查工作空间、关节和速度限制、目标版本、夹爪状态与规划可达性。动作中检查跟踪误差、夹爪实测开度、物体相对运动、碰撞和阶段进度。动作后检查是否完成目标、物体是否稳定、是否正确释放及是否满足任务的顺序和回位要求。最终成功由独立的任务判据给出。模型置信度用于提出复查或恢复建议。

### 事件语义与仲裁

每个环境保留独立观测环形缓冲、动作队列、状态机、请求序号和计划版本。一个批次里的第 3 个环境重置时，其他槽不清空。控制目标只有仿真主循环能提交。推理工作进程只返回候选。

~~~text
Observation  run_id, env_id, episode_id, sim_tick, capture_tick[], wall_ns,
             state_ref, rgb_refs[], calibration_id, last_applied_action
Proposal     episode_id, env_id, revision, request_id, observed_tick,
             first_tick, expires_tick, prefix_hash, actions[H,D], expected_state
Verdict      episode_id, revision, observed_tick, phase, reason,
             confidence, evidence_refs[], recommended_response
Transition   obs_t, requested_action_t, applied_target_t, obs_t+1,
             phase, intervention, termination_reason, evaluator_version
~~~

1. **优先级**为终止或约束违反、局部异常恢复、有效新计划、队列中有效旧计划、阶段专用保持。活动槽缺动作时不能让主线程等 RPC。绝对关节控制下保持目标通常需要沿用最后一个有效目标，不能直接发全零向量。
2. **接收时**核对局编号、计划版本和请求序号，同时检查模拟步与墙钟上的时效、动作范围、实际执行前缀和当前状态。仅在候选已对齐已执行前缀时接续有效后缀。接触模式变化时重新求解。不能简单丢掉已过期的前几项，再把余下的相对动作直接应用。
3. **打断时**递增 `revision`、清掉未执行的后缀、记录触发证据并发起新请求。可以尝试取消在途推理，正确性由结果过滤保证。旧局、旧版本及重复包永远不能重新获得控制权。
4. **减少误报**。硬约束立即生效。视觉低置信度结合第二视角、近几步趋势和实测状态判断，必要时短暂停留。为每个阶段设置最大等待步数和恢复次数，超出预算将该槽标为失败。无有效新帧时显式标记未知。
5. **区分观察和干预**。初期让新判定器只写日志，比较误拦、漏检、发现延迟和可恢复比例。可靠后逐项启用有限动作。一个学习型评分器同时给出动作和自己的成功标签会引入自证偏差。

### 发生滑落时的五个时刻

下表是一段双环境的预期时序，展示一次干预怎样改变后续动作和训练标签。

| 控制步 | 环境 A | 环境 B | 记录器 |
|---|---|---|---|
| 70 | 抬升，向视觉工作进程发送版本 4 的图像窗口 | 正在接近目标 | 保存当前观测、两臂指令和采样时刻 |
| 71 | 上步执行后发现相对位置突变，切换到版本 5，取消未执行的搬运 | 合爪，正常推进 | A 记录滑落证据和实际保持目标 |
| 72 | 版本 4 的“抓取成功”回复晚到，拒收 | 执行小幅试抬 | 旧回复只进入诊断日志 |
| 73 | 根据新腕部画面重新定位，验证退让路径 | 搬运 | A 标明恢复段起点 |
| 74 | 在允许的重试预算内重新接近 | 放置 | 按局写入实际动作，A 的旧搬运命令从未成为训练标签 |

### 什么时候请求下一块动作

令 `r` 为每个环境实际每墙钟秒推进的控制步数，`L99` 为观测采集至新动作可用的端到端 P99 秒数，预留 `m` 步。队列剩余步数降到 `ceil(r × L99) + m` 前启动续规划。实际调度用近期高分位推进速度，并分别记录排队、拷贝、视觉及解码延迟。

例如控制 25 Hz、仿真推进速度为实时的 4 倍、端到端延迟 80 ms，则延迟跨过 8 个控制步。再留 2 步就要提前 10 步请求。若接触阶段只能信任未来 3 步，应改为仿真端短闭环或降低该组推进速度。这个例子说明了为什么更快的物理仿真反而更难依赖远程逐步控制。

<a id="expert"></a>
## 3　生成可复用专家

第一版选桌面方块抓放，第二个任务做双臂叠块，之后再增加有顺序要求的遮盖、开抽屉和双臂交接。先独立定义任务描述、可用观测、资产范围和成功条件。生成模型只能写技能，不能改评分函数或选择测试样本。

**生成循环**　从少量开发场景取得指令、标定、初始视图、可用技能说明和失败片段。生成候选，检查模式、单位、引用对象、可达范围、最大步数和重试次数。逐一在干净场景执行。对开发集失败按定位、不可达、抓空、滑落、错放、未回位和基础设施错误分类。只有前六类反馈给生成器。保留旧版本与反例，通过后把技能、控制器、标定和判题版本一起冻结。

**两种输入方式。** 交互开发允许用 SkyRUA 编写自包含的 `solve(robot, np, math)`。跨局验证时禁用交互残留变量、人工点选和布局编号。批量服务优先接收有界的技能描述，调用预先实现的运动原语。任意 Python 只在隔离的开发环境执行，不能通过 API 上传后直接在仿真进程里执行。

以下为后续完整技能格式的设计示例。当前 API 原型仅接受 steps、arm、approach_mm、max_retries 四个字段，校验规则见 [protocol.py](skygen/protocol.py)。示例中的目标绑定与恢复图仍需由执行器实现。它不假设已经存在从任意 Python 到 GPU 程序的自动编译器。

~~~json
{
  "schema": "skygen.skill.v1",
  "task": "place_block",
  "inputs": ["source", "destination"],
  "frame": "env_local",
  "pose": "xyz_wxyz",
  "units": "m_rad",
  "max_steps": 300,
  "max_retries": 2,
  "steps": [
    {"op": "locate", "object": "source"},
    {"op": "approach", "object": "source", "offset": [0, 0, 0.09]},
    {"op": "grasp", "object": "source", "verify": "lift_tracks_hand"},
    {"op": "transfer", "target": "destination", "guard": "still_held"},
    {"op": "release", "verify": "stable_at_destination"},
    {"op": "retreat"}
  ],
  "recover": {"lost_grasp": "relocalize", "no_path": "switch_arm"}
}
~~~

抓取时保存 `T_object_tcp = inverse(T_world_object) × T_world_tcp`。换布局后用 `T_world_object_new × T_object_tcp` 恢复目标，再重新做 IK 和碰撞检查。搬运和放置阶段改变参考物，分别绑定被抓物和支撑物。叠块任务还要跟踪塔顶、支撑关系和释放后的稳定性。

**控制器有两种信息权限。** 视觉教师从学生可用的图像和本体感知估计物体姿态。真值教师从场景读物体位姿、接触和速度，适合批量规划。两者在数据清单中分开标注。如果两种不同的正确动作在学生眼中无法区分，应补视角、历史或指令，也可以排除歧义样本。仅仅删除真值字段无法解决隐含的动作歧义。

<a id="sim"></a>
## 4　Isaac Lab 并行采集

[原生驱动](skygen/native.py) 已实现双臂回调契约、相机时序审计和六段计时，测试使用模拟回调。下文的真实双臂环境池仍在规划中。

### 首版保持任务可对照

[全文已核] [SkyRUA Bridge](https://github.com/HexaFuture/SkyRUA/blob/4c8f20d9cdb4d613744b767376524b624034990c/skyrua/xpl/bridge.py#L39-L104) 发动作后等下一帧，协议 WAIT 允许原版仿真暂停。把 `solve` 逐个塞进同一个 `get_action` 循环会出现首个环境等新观测、主线程等整个程序结束的相互等待。开发兼容层可让每槽独立执行程序，共享一个仿真主循环。若所有槽都等最慢程序准备好后再一起推进，仍会产生批次阻塞。兼容层只用来核对语义。

[全文已核] [RoboDojo 的 Isaac Lab Arena 分支](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/7689a6d41eff4997707436857cf727feb8834272) 提供 42 个基础任务和 12 个随机变体。[多环境执行器](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/7689a6d41eff4997707436857cf727feb8834272/source/manip_eval_tasks/manip_eval_tasks/utils/multi_env_eval.py) 已按背景光照分批、维护活跃掩码、锁存终局并导出每局 HDF5。当前会按批重建环境。并发参数给出上限，不能假设运行中自动补满已结束的槽。上游任务与评测布局只用于兼容性和独立评估，训练用自建或明确允许训练的资产及场景。

| 位置 | SkyGen 计划增加的代码 | 首个检查 |
|---|---|---|
| `policy/skygen/` | 实现 Arena 的 `create_policy`、`get_action`、`reset(env_ids)` | 同一批有提前完成、超时和较小的尾批 |
| `adapters/x5` | 观测、动作、坐标和时间映射 | 两个不同原点下，相同局部布局给出相同几何 |
| `runtime/skills` | 张量化阶段、目标、计时器、夹爪、重试和 IK | 每步输出 `[N,14]`，只修改活跃槽 |
| `runtime/judge` | 执行前检查、执行后验证、异常恢复和取消 | 注入滑落，旧搬运块不再执行 |
| `runtime/collector` | 批量复制、分块写入、完整性检查、断点续传 | 写到一半退出，重启不把半条轨迹当成功 |
| `adapters/lerobot` | 导出、读回与训练批检查 | 同局动作、图像、语言和掩码能逐步对应 |

**X5 适配细节。** [全文已核] 按 [双 X5 配置](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/7689a6d41eff4997707436857cf727feb8834272/source/manip_eval_tasks/manip_eval_tasks/embodiments/dual_x5/dual_x5.py)、[控制频率换算](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/7689a6d41eff4997707436857cf727feb8834272/source/manip_eval_tasks/manip_eval_tasks/utils/robodojo_eval.py)及[原版相机模型](https://github.com/HexaFuture/SkyRUA/blob/4c8f20d9cdb4d613744b767376524b624034990c/skyrua/vision/cameras.py)核对。动作顺序为左六关节、左夹爪、右六关节、右夹爪。绝对关节目标用弧度，夹爪 0 合 1 开。测量关节、测量夹爪和上次命令分别存储。`link6` 与抓取点之间的工具偏置只变换一次。头部相机 320×240，双腕各 640×480。图像放大不能替代标定，须用已知几何检查投影。该提交的双臂 Mimic 位姿与动作互转仍有占位实现，不能直接依赖它做轨迹扩增。

### 量产时分两条路径

| | A　在线视觉闭环 | B　先规划和判定，再渲染 |
|---|---|---|
| 适用任务 | 依赖遮挡、文字、外观及视觉反馈的行为，恢复策略 | 目标可由场景状态确定，渲染是主要成本 |
| 第一遍 | 相机、控制和判断同时运行，保存所有动作及必要观测 | 无相机或低成本预览，保存完整初态、逐步状态、控制、事件和判定 |
| 第二遍 | 复核、编码和导出 | 仅对入选轨迹重建画面，多视角渲染与动作对齐 |
| 主要风险 | 摄像头、推理和 GPU 到 CPU 拷贝占满带宽 | 接触漂移、遮挡与动作不一致、画面变化改变任务语义 |
| 入库条件 | 记录真实采样时刻，控制器没有读到未来帧 | 回放验证通过，物体身份、相机、关键事件和任务结果一致 |

路径 B 明确区分两种回放。**动作回放**从初态重新执行命令，复算接触事件和结果，偏移过大的样本拒收。**状态回放**逐步恢复已有姿态，主要服务渲染，只证明状态和画面可对应。不能据此宣称物理可重现。柔性材料、复杂接触和视觉依赖强的任务先走 A。颜色指令、物体身份及视角可见性与随机化必须一致。改变摩擦、质量或几何时重跑动力学。

### 从小批次扩展

1. 单 GPU 先用相同背景的两个槽、三个独立布局测试尾批。随后按 N=2、4、8 等逐步增加并行量，比较每小时合格数据、峰值内存、重建和写盘耗时。
2. 同类场景按资产、光照、相机、控制模式及预计时长分组。优先批量计算目标和 IK。将 `phase[N]`、`target[N,7]`、`last_q[N,2,6]`、`retry[N]` 留在设备。避免每个槽单独把全图复制到 Python。
3. 相同拓扑再做常驻环境。仅当已完成槽的末帧和状态被复制后，重新初始化它的计时器、动作历史、视觉跟踪器、评分器和随机化。相机刷新后才接受新局首帧。换资产拓扑仍按组重建。
4. 对同分辨率视角评估 [Isaac Lab TiledCamera](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sensors/camera/tiled_camera.py) 批量渲染，先核对原生渲染的一致性。头部、双腕可分开处理。[全文已核]
5. 多 GPU 用独立仿真进程消费互斥布局分片。分片 ID、模板、种子与版本由任务清单预先分配。租约过期可重试，同一内容只提交一次。规划、渲染、编码可按队列积压独立扩容。普通采集无需训练式梯度同步。

<a id="data"></a>
## 5　从轨迹到可训练的 VLA 数据

**推荐保留三份逻辑视图。** 物理原件用于追溯，训练视图只暴露部署可见输入，诊断视图保存真值、接触、进度和干预。三者通过固定局 ID 和步号关联，避免复制多份视频。

| 数据 | 约定 |
|---|---|
| 观测 | `obs[0:T+1]`，含首帧和末帧。每台相机有单独的采样步、标定 ID 与有效标志 |
| 动作 | `actions[0:T]`。主标签为最终送入 `env.step` 的目标。另存策略原始建议、约束处理后命令与可获取的执行器目标 |
| 任务 | 语言指令、来源、资产与布局 ID、技能哈希、随机参数、仿真器版本、控制频率 |
| 事件 | 抓取、释放、滑移、重规划、保持、接管、失败原因、阶段边界、终止和截断 |
| 质量 | 判题版本、任务成功、复核状态、回放误差、相机有效率、训练权限和数据划分 |

预测目标为 `obs[t] → actions[t]`。时间窗内的动作块不得跨局，尾部填充须有掩码。若下一步视觉延迟两帧，训练时应明确采用采集时实际可用的观测或单独发布已重对齐版本，不能把未来帧作为当前输入。不要把 `observations/policy/actions` 里的历史动作误当当前标签。

**采集提交顺序**　为每局分配唯一标识，写临时分块与校验和。检查帧号连续、时长、数值、关节和夹爪范围、视频解码、首末帧、终局及因果顺序，再提交不可变清单。文件存在不代表完成。写队列达到上限时减少新环境接入或在步边界暂停，禁止丢掉一帧后继续把其余标签按位置拼接。

**数据分流**　干净成功局进入基础行为克隆集。恢复成功局保留失败起点、介入角色与恢复边界，按目的挑选恢复动作。失败局进入诊断或奖励学习集，不默认模仿最后的错误动作。等待网络产生的长静止段单列，接触稳定所需的等待保留。统计每个难度、视角和左右手的产量，避免只剩最容易的局。

**划分与去重**　先按场景母模板、物体族、背景与任务组合划分训练、开发和封存评估，再对各自随机化。原轨迹和全部复渲染、改写指令及恢复分支归入同组。索引同时保留文件哈希和源轨迹族 ID，相同状态路径换十种纹理只计一次独立运动。归一化统计只从训练集拟合。

**训练导出**　先用 HDF5 或列式轨迹保留原件，再经适配器输出 [LeRobotDataset v3](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)。低维状态、动作和时间戳写入 Parquet，多视角画面按相机写视频，元数据保存分片偏移与任务引用。编码完成后调用 `finalize()`，用真实训练读取器随机读首尾、跨分片与短局并组一个 batch。〔官方文档已核〕

下游先验证小型行为克隆训练能拟合一个小子集，再对接 VLA。使用相同学生、相同训练预算和同一组未见场景，对照基础数据、增加独立运动、增加外观变体、增加恢复片段四种输入。分别报告任务成功、恢复成功、动作平滑性和单位数据成本。训练损失下降本身不足以证明示教更好。

<a id="scale"></a>
## 6　如何估算产量和成本

主指标为 **去重后合格的独立轨迹数 ÷ 从建场到完成编码与检查的墙钟小时数**。另列独立运动数、画面变体数、合格控制步数、GPU 小时、模型调用费用、冷启动时间、失败原因和每阶段 P50/P95/P99。模型开发成本单列并按复用次数摊销。

假设每局 550 步、25 Hz，三路 uint8 RGB。以下是容量算例，未在 GPU 上实测。

| 问题 | 算法 | 结果 |
|---|---|---|
| 一局模拟时长 | 550 ÷ 25 | 22 s |
| 单时刻三路原始画面 | (320×240 + 2×640×480) × 3 | 2,073,600 B |
| 每局含末帧的未压缩画面 | 551 × 2,073,600 | 约 1.06 GiB |
| 32 槽按实时速度的原始图像流量 | 32 × 25 × 2,073,600 | 约 1.66 GB/s |
| 目标每天 1 万条，平均 550 步 | 10,000 × 550 ÷ 86,400 | 约 63.66 个合格控制步/s |
| 若全部有效步中仅 60% 入库 | 63.66 ÷ 0.60 | 约 106.1 个总控制步/s |

最后一行的 60% 是按控制步统计的端到端有效比例。失败局和成功局时长不同时，不能用局成功率直接替代。1 万局原生图像约 11.43 TB，需在实际素材上测编码速度、压缩率和训练解码开销。若并行数提高后每小时入库量下降，先检查重建、慢槽、渲染、拷贝、写盘和失败率。

**是否值得二遍渲染**　同一组尝试下，设在线方案平均成本为 `A`，只跑物理的平均成本为 `B`，进入二遍的比例为 `p`，重建、渲染与复验平均成本为 `R`，两种方法的最终入库比例分别为 `qA` 和 `qB`。按相同计费单位比较 `A/qA` 与 `(B + pR)/qB`，分母需为正。只有后者更低且下游质量不降，才优先采用二遍渲染。并行流水线还要单独查最慢阶段的吞吐。

<a id="ecosystem"></a>
## 7　未来任务服务 API 和生态怎样设计

### 用户入口与内部数据流

本节是后续要提供的任务服务。当前已实现的是向第三方发出请求的客户端。

**对外优先提供任务接口。** 客户端提交数据需求，服务端返回作业 ID、可复现清单和进度。推理 API 只负责生成或复核。实时控制走进程内张量、共享内存或同机 GPU 缓冲，不把每张原始 RGB 编成 JSON 发给模型。

| 拟议接口 | 输入与结果 |
|---|---|
| `POST /v1/skills/propose` | 任务、能力清单、经允许的开发视图和失败证据，返回未验证的技能候选 |
| `POST /v1/skills/validate` | 冻结候选哈希与预先确定的用例清单，返回逐局结果、覆盖和错误分类 |
| `POST /v1/runs` | 已验收技能、场景分片、总尝试或成本上限、目标合格条数、导出格式，返回 `run_id` |
| `GET /v1/runs/{id}/events` | 通过 SSE 读取进度、瓶颈、失败分类、已提交分片及恢复游标 |
| `POST /v1/runs/{id}/cancel` | 停止接纳新局，收尾已写分块并标明未完成局 |
| `GET /v1/datasets/{id}/manifest` | 返回不可变版本、相机与动作约定、校验和、分组和许可来源 |

建议的请求示例，下面的名称是示意值。正式服务解析成固定版本和哈希后再启动。

~~~json
{
  "task": "place_block.v1",
  "embodiment": "dual_x5.v1",
  "skill": "pick_place.v3",
  "layout_split": "owned_train_A",
  "teacher": "state",
  "render_mode": "verified_replay",
  "judge": ["local_step", "task_terminal", "async_review"],
  "limits": {"accepted_episodes": 1000, "max_attempts": 1800},
  "export": ["trajectory", "lerobot_v3"],
  "seed": 42
}
~~~

服务端校验身份、允许的数据范围和资源配额。提交使用幂等键，重复请求返回原作业。网络重试不能重复执行已消费动作。外部复核只接收许可范围内的裁剪片段，默认关闭外发。拒答、格式不合格、限流或请求失败均记为未知，超过预算停止新请求。模型输出只作为候选，完整解析并通过业务校验后才使用。

### 插件和贡献方式

| 组件 | 实现者提交 | 合入检查 |
|---|---|---|
| Task | 任务卡、语言模板、场景生成、独立判题和失败样例 | 正反例、重置稳定性、目标可见性、顺序条件 |
| Embodiment | 机器人模型引用、坐标、动作空间、夹爪、相机、IK | 同姿态往返误差、左右手、单位和工作空间 |
| Skill | 受限技能、观测依赖、版本、恢复条件 | 新布局、超时、重置、跨任务污染和特权状态声明 |
| Observer / Judge | 流式视觉、阶段检查、置信度及校准集 | 过期、乱序、未来帧泄漏、误拦和漏检 |
| Simulator | 环境创建、批步进、局部重置、状态快照和回放 | 同步语义、尾批、终局和帧对齐 |
| Writer / Trainer | 数据写入与加载、训练特征映射 | 部分写入恢复、读回、遮蔽、解码和最小训练批 |

首版用 Git 中的版本清单和内容哈希管理任务、技能、数据和评测结果。先统一契约测试和故障回放样例，再做可检索目录和可视化工作台。工作台同步显示多视角、阶段、动作队列、判定证据与恢复点，支持从失败前一个快照分支重跑。排行榜同时列独立运动数、成功率、端到端速度、机器配置和学生表现，按是否使用特权状态分组。

每个扩展应说明代码、模型、资产和数据的来源、版本和许可范围，分别核实训练和再分发条件。代码仓库的许可不能自动代替模型或资产的许可。默认发布接口、合成样例和复核方法，未获许可的素材不打包。

<a id="roadmap"></a>
## 8　实施顺序与退出条件

| 阶段 | 最小交付 | 进入下一阶段前要回答的问题 |
|---|---|---|
| M0　调度契约 | 确定性调度、HTTP 自检与受限第三方 API 小测，已完成 | 迟到请求能否覆盖新局，慢回复会不会拦住快槽 |
| M1　单任务 | 已完成原创接触堆叠、轨迹读回、重放审计和单视角导出 | 扩展到原生双臂前，核对相机、动作和终局是否一致 |
| M2　生成与复用 | 一份由第三方 API 提议并通过校验的技能，和手写技能在同组未见布局比较 | 是否脱离点选和旧变量，失败类型能否复现，跨布局表现如何 |
| M3　连续判断 | 异步视觉、逐步检查、滑落与过期回包注入，先旁路后干预 | 在相同起点比较无干预、仅仿真端规则判定、加入视觉复核的净收益 |
| M4　量产与读回 | 双 X5 叠块，分片采集、两类渲染、LeRobot 导出，真实加载训练批 | 每小时合格独立轨迹是否增加，回放是否改变结果，相机是否漂移 |
| M5　扩展生态 | 第二种机器人或第二个仿真器、插件测试、数据卡与固定评估 | 换平台要重写多少技能，增加相同成本的数据能否提高学生未见任务成功率 |

最先应测的反例是抓空后保持错误姿态、腕部画面冻结、目标被遮挡、状态正确但画面不匹配、成功后立刻重置、写盘中断、模型回复跨局和同源轨迹误入测试。未测量前不承诺并发数或加速倍数。若语义复核没有带来净改进，就将它移到离线质检支路。若回放经常改变关键接触，就保留在线采集。

<a id="check"></a>
## 9　两个不依赖第三方包的时序检查

以下示例只需 Python 3.10 以上的标准库，无需模型、GPU 或外部网络。保存为同一目录下的两个文件，在普通 Python 模式运行，不要关闭断言。第一个测试用单轴整数增量模拟动作，第二个只监听本机随机端口。两者均不包含物理、视觉模型或训练数据生成。

~~~text
python stream_check.py
python http_check.py
~~~

第一项预期 4 个槽共 24 次状态转移，接纳 4 条回复，拒收 2 条过期版本、1 条重复、1 条越界、1 条超龄回复。第二项让一个 HTTP 请求先阻塞，确认另一路可推进，再解除阻塞并拒绝已失效的旧结果。

<details>
<summary>stream_check.py · 版本、乱序、终局和时间对齐</summary>

~~~python
"""SkyGen scheduling fixture. Python 3.10+, deterministic, no external packages."""
from collections import Counter
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Reply:
    env: int
    episode: int
    rev: int
    request: int
    observed: int
    moves: tuple[int, ...]

@dataclass
class Slot:
    episode: int = 0
    rev: int = 0
    wanted: int = 0
    chunk: dict = field(default_factory=dict)
    states: list = field(default_factory=lambda: [0])
    actions: list = field(default_factory=list)
    seen: set = field(default_factory=set)

    def invalidate(self):
        self.rev += 1
        self.chunk.clear()

    def admit(self, t, r):
        if (r.episode, r.rev) != (self.episode, self.rev):
            return "obsolete"
        if r.request != self.wanted or (r.rev, r.request) in self.seen:
            return "superseded"
        age = t - r.observed
        if not 0 <= age <= 2 or age >= len(r.moves):
            return "expired"
        if any(type(a) is not int or abs(a) > 1 for a in r.moves):
            return "invalid"
        # The fixture models independent increments. Real chunks also need a
        # state/prefix match before their remaining suffix can be accepted.
        self.chunk = dict(enumerate(r.moves[age:], start=t))
        self.seen.add((r.rev, r.request))
        return "accepted"

    def step(self, t):
        # Integer motion in a toy world. Zero is a hold ONLY in this fixture.
        a = self.chunk.pop(t, 0)
        self.actions.append(a)
        self.states.append(self.states[-1] + a)

def run():
    slots = [Slot() for _ in range(4)]
    base = (1, 1, 1, 1, 1, 1)
    arrivals = {
        1: [Reply(i, 0, 0, 0, 0, base) for i in (0, 1, 3)],
        2: [Reply(0, 0, 0, 0, 0, base), Reply(2, 0, 0, 0, 2, (9,))],
        3: [Reply(1, 0, 0, 1, 2, base), Reply(3, 0, 0, 1, 2, base)],
        4: [Reply(1, 0, 1, 2, 3, (1, -1, -1)), Reply(2, 0, 0, 0, 0, base)]
    }
    verdicts = Counter()
    ended = []
    for t in range(6):
        if t == 2:
            slots[1].wanted = slots[3].wanted = 1
        if t == 3:
            slots[1].invalidate()        # New local event cancels the queued suffix.
            slots[1].wanted = 2
            ended.append(slots[3])
            slots[3] = Slot(episode=1)   # Reuse the slot, never the episode identity.
        for r in arrivals.get(t, ()):
            verdicts[slots[r.env].admit(t, r)] += 1
        for s in slots:
            s.step(t)
    records = ended + slots
    assert all(len(s.states) == len(s.actions) + 1 for s in records)
    assert slots[0].actions == [0, 1, 1, 1, 1, 1]
    assert slots[1].actions == [0, 1, 1, 0, -1, -1]
    assert slots[2].actions == [0] * 6 and slots[3].actions == [0] * 3
    assert verdicts == Counter(accepted=4, obsolete=2, invalid=1, superseded=1, expired=1)
    print(dict(verdicts), "transitions", sum(len(s.actions) for s in records))

if __name__ == "__main__":
    run()
~~~

</details>

<details>
<summary>http_check.py · 两个本机 HTTP 请求并发，慢请求失效</summary>

~~~python
"""Deterministic local transport check. Save next to stream_check.py."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, build_opener, ProxyHandler
from stream_check import Slot, Reply

started = threading.Event()
release = threading.Event()

class Mock(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if self.path != "/mock":
            return self.send_error(404)
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if data["env"] == 1:
            started.set()
            if not release.wait(5):
                return self.send_error(504)
        body = json.dumps(dict(data, moves=[1, 1, 1])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

def request(url, env):
    q = dict(env=env, episode=0, rev=0, request=0, observed=0)
    req = Request(url, json.dumps(q).encode(), {"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(req, timeout=7) as response:
        return Reply(**json.load(response))

def check_http():
    slots = [Slot(), Slot()]
    with ThreadingHTTPServer(("127.0.0.1", 0), Mock) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/mock"
            with ThreadPoolExecutor(2) as pool:
                slow = pool.submit(request, url, 1)
                try:
                    assert started.wait(3)
                    quick = pool.submit(request, url, 0).result(timeout=3)
                    assert not slow.done()
                    assert slots[0].admit(1, quick) == "accepted"
                    slots[0].step(1)
                    slots[1].invalidate()
                finally:
                    release.set()
                assert slots[1].admit(2, slow.result(timeout=3)) == "obsolete"
                assert slots[0].actions == [1] and slots[1].chunk == {}
        finally:
            server.shutdown()
            worker.join(timeout=2)
    print("HTTP mock passed. Fast slot advanced. Late response discarded.")

if __name__ == "__main__":
    check_http()
~~~

</details>

<a id="sources"></a>
## 10　值得直接借鉴的开源实现

下面的 [全文已核] 指实际核对所链接的上游源码及对应接口，不代表整套仓库运行复现，也不包含论文性能背书。

| 实现 | 可直接学习的机制 | 迁移边界 |
|---|---|---|
| [全文已核] [SkyRUA](https://github.com/HexaFuture/SkyRUA/blob/4c8f20d9cdb4d613744b767376524b624034990c/skyrua/board/worker.py#L172-L309) | 保留交互上下文、分单元执行并接收环境终局 | 终局能中断最后单元。采集器要在动作提交边界记录，不能只解析页面日志 |
| [全文已核] [RoboTwin 专家生成](https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/code_gen/task_generation.py#L27-L181)与[采集](https://github.com/RoboTwin-Platform/RoboTwin/blob/bf44be51cf5717a5595ce59447f2cf5263d2aa95/script/collect_data.py#L104-L209) | 根据错误修订 `play_once`，先存成功种子和路径再采集 | 保留独立判题，在回放复核通过后再提交数据 |
| [全文已核] [双 X5 批执行](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/7689a6d41eff4997707436857cf727feb8834272/source/manip_eval_tasks/manip_eval_tasks/utils/multi_env_eval.py#L69-L155) | 活跃槽、终局锁存、每局 HDF5 | 评测路径按批缓存，扩展时需解决重建、慢槽与写盘 |
| [全文已核] [ManiSkill 回放](https://github.com/mani-skill/ManiSkill/blob/a4a4f9272ad64b1564035874b605ceb687b63ed8/mani_skill/trajectory/replay_trajectory.py#L120-L226) | GPU 批量回放及成功筛选 | 控制模式、重置选项和数值漂移会影响重现 |
| [全文已核] [openpi 动作块缓存](https://github.com/Physical-Intelligence/openpi/blob/215abfb2/packages/openpi-client/src/openpi_client/action_chunk_broker.py#L17-L48) | 在一个窗口内依次取已算出的动作 | 这一个缓存类没有提供块内视觉纠错，可作为简单基线 |
| [全文已核] [LeRobot RTC](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/inference/rtc.py#L529-L623) 与[结果验收](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/inference/execution.py#L405-L456) | 上下文、执行前缀、延迟估计、代次和任务版本检查 | 续接功能依赖策略能力。普通动作拼接仍需验证连续性 |
| [全文已核] [LeRobot ROBOMETER](https://github.com/huggingface/lerobot/blob/v0.7.1/src/lerobot/rewards/robometer/modeling_robometer.py#L210-L280) | 根据指令和视频估计帧级进展与成功概率 | 离线可用完整轨迹，在线只给已发生的窗口并验证延迟和误报。概率不能替代物理判题 |

**项目的第一条验收链**是一个新场景、一次可复用抓取、一条能回放的轨迹、一个训练读取器和一份可解释的失败记录。先让这条链完整工作，再扩大速度、任务和模型的范围。
