# SkyGen 路线图（Roadmap）

[中文首页](../README.md) · [English README](../README.en.md) · [详细实验报告](BENCHMARKS.md) · [双臂三视角采集](robodojo.md) · [标识规范](../media/brand/README.md)

每一版只回答一个明确的系统问题。所有吞吐与质量指标均来自仓库内可复现脚本，明确区分**同进程对比**与**等并发/跨硬件对比**，并如实披露运行边界与负结果。

## 当前位置：v0.9.0 已发布，v1.0 进行中

| 版本 | 核心交付 | 公开验证状态 |
| :--- | :--- | :--- |
| **v0.5** | 常驻 CPU/GPU 池、分片重放与异步 RGB 导出 | MuJoCo 4.1 基准与三视角采集组件已入库（见 [v05.md](v05.md)） |
| **v0.6** | 六契约可组合运行时（`backend` / `pool` / `async_bus` / `media_pipeline` / `guards` / `expander`） | MuJoCo 4.1 & LIBERO S/P/F 实测通过 |
| **v0.7** | 全双工多槽交错流水线（`FullDuplexSlotPool`、`FullDuplexController`、`RTCChunkSplicer`）、自适应多检查点守卫与单池内存态飞轮 | LIBERO 三套件 `F/P_res = 1.07–1.37×`，MuJoCo 4.1 `8.95×` E2E（`0` 丢单） |
| **v0.8** | 多布局亲和调度层（`LayoutUniquenessGuard`、`TaskAffinityLayoutScheduler`、`MultiTaskGuardRegistry`） | 8 场景 × 64 唯一布局等进程（`N=8`）延迟扫描 `180–300 ms` 下 `1.40–1.76×` vs `Skydive N=8`、`2.17–2.53×` vs `Base`；`58 → 8` 冷重建；`38/38` SHA-256 逐位一致 |
| **v0.9.0** | GPU 物理仿真自适应显存装箱与零损 DAgger 原语（`VramAutoscaler`、`AdaptiveWorkQueue`、`CoalescingBatchBroker` 含超时与异常排空保护、`PhaseStaggerPlan`、`ZeroPaddingBucketer`、`DynamicPolicyBatcher`、`DaggerComputeElider`、`VerificationWindowStopper`、`ActiveTargetCohortGate`、`PrefixDriftHealer`） | **`109` 项核心单元测试全部通过**；明确低延迟仿真受限推荐 `M=1 + TaskAffinity`，高延迟推理受限开启 `M > 1` 全双工 |

## 已知边界与待补实验（向 v1.0 推进）

1. **等在途并发与倾斜任务配比对照**：现有 `N=8` 公开扫描为等进程口径（`N=8×M=4 = 32` 槽 vs `Skydive N=8×M=1 = 8` 槽），均衡 `8 场景 / 8 进程`；`v1.0` 计划补齐 `N=32` 等并发对照、多轮置信区间及倾斜任务分布测试。
2. **闭环真实 VLA 高延迟稳态扫描**：在真机级大型 VLA / 扩散策略（`L = 50–300 ms`）闭环驱动动作条件下，完成多波次稳态与同核/同显存预算对照。
3. **跨视觉敏感任务的训练收益验证**：在多任务、依赖视觉反馈的下游策略上对比等预算训练收益（而非仅单任务完整性检查）。

## 工程基础项

| 事项 | 现状 | 下一步 |
| :--- | :--- | :--- |
| 许可证 | 尚未添加 `LICENSE` | 由维护者选定（如 Apache-2.0 / MIT） |
| 打包安装 | 依赖 `requirements-*.txt` | 补充 `pyproject.toml`，支持 `pip install -e .` |
| 持续集成 | 暂未接入 CI | 增加 GitHub Actions 跑核心 CPU 单测与文档链接/脱敏核验 |
| 社交预览图 | 已更新 `L1` 版 `media/brand/social-preview.png` | 在仓库 Settings → General → Social preview 上传 |

## 主指标口径

**去重且通过原生 `check_success()` 与逐字节审计的独立轨迹数 ÷ 端到端墙钟小时数**；同步报告冷/热态拆分、冷重建次数、早停假阴率与显存/CPU 占用。
