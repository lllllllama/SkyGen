# SkyGen 原生采集适配模块（`skygen/native.py`）

使用三路 RGB、并行专家和 HDF5 时，请看 [RoboDojo 三视角示教](robodojo.md)。本页介绍独立的低维 JSON 驱动。

**边界声明：本模块仅提供面向 RoboDojo 风格双臂 `stack_blocks` 采集的最小可调用标准库驱动、对齐审计与分段计时。所有环境与专家行为均通过外部已授权回调注入，不依赖或复制非公开工程，不宣称任何原生仿真器、GPU 或真机实测结果。**

## 1　回调契约与 14 维语义

默认配置对应双臂 14 维布局（`DOF = 14`，左 6 关节 + 左夹爪 + 右 6 关节 + 右夹爪；默认夹爪边界 `[0, 1]`，可按硬件/仿真口径配置），控制频率 25 Hz、物理频率 250 Hz（`expected_substeps = 10`），三路相机 `("head", "left_wrist", "right_wrist")`。

| 回调 | 签名与最小返回 | 计入阶段 |
|---|---|---|
| `reset` | `(episode_id, seed) -> {state, physics_step, info?}` | `reset` |
| `plan` | `(Observation) -> 14D 向量 \| {command, abort?, reason?} \| None`（可选 `plan_reset(obs0)`） | `plan` |
| `step` | `(command_14d) -> {state, physics_step, terminated?, truncated?, success?, applied_command?, info?}` | `step` |
| `render` | `() -> {cam: CameraSample/dict} \| [CameraSample/dict, ...]` | `render` |
| `store` | 默认 `JsonFileStore(output_dir)` 或 `MemoryEpisodeStore()`；支持外部自定义 `write/readback/commit/discard` | `write` / `readback` |

每局严格区分三组 14 维序列并写入 `skygen.native.episode.v1`：
- `states`（长度 `T + 1`）：每步执行前/后的实测 14 维状态 `state[0..T]`；
- `commands`（长度 `T`）：实际施加到 `env.step` 的 14 维命令（若 `step` 返回 `applied_command`，记录其实际值并计入 `command_overrides`）；
- `actions`（长度 `T`）：严格定义为下一时刻状态标签 `action[t] = state[t + 1]`，并在写出前后和读回校验中强制核对 `actions[t] == states[t + 1]`，禁止与 `commands[t]` 混用。

## 2　物理步与相机采样对齐审计

`AlignmentTracker`（在线逐步早停）与 `audit_alignment` / `verify_episode_payload`（离线与读回全量复核）共同审计：
1. **物理步**：每控制步增量严格为正，且匹配 `expected_substeps`（设为 `None` 时仅检查单调递增）。
2. **相机采样**：必选相机完整无多余、`valid is True`、严禁未来帧（`capture_physics_step <= physics_step`）、滞后不超过 `max_camera_lag_substeps`（默认 `0`）、跨相机偏差不超过 `max_camera_skew_substeps`（默认 `0`）、开启 `require_fresh_frames` 时拒绝重复 `frame_id` 或停滞 `capture_physics_step`、同局 `calibration_id` 不漂移，并核对写入的 `lag_substeps` 字段。

## 3　六段计时与失败语义

- 六个固定阶段：`reset`、`plan`、`step`、`render`、`write`、`readback`（`commit` 原子改名耗时折叠计入同局单次 `write`，保持 `write.calls == 1`）。
- 失败局的已执行阶段耗时与墙钟全部保留在单局和批次统计中，不从分母剔除。
- **失败不计成功**：任务失败（`success=False`）、超步截断、规划中止、向量非法/越界、对齐失败、任意阶段异常、重复局 ID、写出或读回校验失败（含 SHA-256 校验和及 `action[t] == state[t+1]` 语义复核）均返回 `succeeded=False`，丢弃 `.tmp` 暂存文件，绝不提交最终 `.json` 也不计入 `BatchReport["succeeded"]`。

## 4　已知限制与反例边界

- 仅覆盖单进程串行调度与 JSON 元数据/低维轨迹落盘；不实现视频编码、GPU 并行张量步进、多进程锁或异步远端推理。
- 默认 `JsonFileStore` 按 `episode_id` 防覆盖，但在多进程并发写同一目录时需由外部分片调度保证 ID 互斥。
- 若外部仿真器重置时既不推进 `physics_step` 又复用上一局相机帧号，需由外层适配器在 `reset` 后刷新相机缓冲或注入单调 `frame_id`。
- 若 `truncated=True` 与 `success=True` 同时返回，当前按 `terminal_reason="truncated_success"` 记录；如任务要求必须 `terminated=True` 才算成功，调用方需在适配器中将超时局的 `success` 置为 `False`。
