<h1 align="center">SkyGen</h1>

<p align="center"><strong>Skydive-inspired robot demonstration generation</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">Download MP4</a>
</p>

**Run one pick-and-place skill across randomized layouts.** SkyGen simulates contact, checks that the gripper releases a stable stack, and saves verified trajectories. Render RGB frames only for the episodes you want.

[![A gripper stacks a blue cube on an orange cube while a live chart tracks verified trajectories](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><strong>2,304 verified episodes · 495,360 control steps · 9.35 seconds</strong></p>

The left panel replays selected samples in simulation time. The chart on the right counts episodes in wall-clock time after validation, deduplication, writing and readback. [See the recording log](docs/bench/recording.json).

## Quickstart

Use Python 3.12. The [saved skill](examples/stack.json) runs on CPU without API keys or model weights.

~~~bash
git clone https://github.com/lllllllama/SkyGen.git
cd SkyGen
python -m pip install -r requirements-sim.txt
python -m skygen.generate --episodes 96 --workers 8 --compare --out runs/first
~~~

Watch the accepted count and throughput in your terminal. The `--compare` flag runs the same seeds serially and checks the output hashes before reporting a speedup. Use a new output directory for each run.

| Output | Contents |
|---|---|
| `runs/first/parallel/*.npz` | Timestamps, state, velocity, commands and action labels |
| `runs/first/serial/*.npz` | Matched reference trajectories |
| `runs/first/report.json` | Rejections, timings, hashes and speedup |

### Export one RGB episode

With OpenGL available, run the following command from the repository root.

~~~bash
python -m skygen.render runs/first/parallel/part-0010000.npz --out runs/first/rgb.npz
~~~

The file includes a language instruction and 215 RGB frames at 320 × 240. Each `rgb[t]` precedes the control target `command[t]`. The training label `action[t]` is the measured gripper state at the next step.

### Preview an API request

~~~bash
python -m skygen plan --task stack_blocks
~~~

This prints the request locally. Only `--live` sends a potentially billable call. A third-party model proposes bounded skill parameters. The local controller turns them into commands for each layout. See the [API guide in Chinese](docs/guide.md#modes).

## Benchmarks

Each CPU run covers the same 2,304 layouts and includes physics, verification, NPZ writes and cached readback. The measurements exclude full RGB export.

| CPU configuration | Verified episodes/s | Evidence |
|---|---:|---|
| One thread | 56.7–56.9 | [Reference](docs/bench/stack-a.json) |
| 24 threads with live recording | **246.5** | [4.35× serial throughput](docs/bench/recording.json) |
| 24 threads without recording | **289.6–303.3** | [Serial first, 5.35×](docs/bench/stack-a.json) · [Parallel first, 5.09×](docs/bench/stack-b.json) |
| 24 independent processes | **327.1** | [Fastest CPU configuration tested](docs/bench/audit.json) |

**Replay.** All 2,304 episodes passed again when replayed continuously from the initial state using only saved commands. Maximum block pose deviations stayed below 0.253 mm and 0.267°.

**Single GPU with CPU recovery.** On a fresh set of layouts, MJWarp accepted 2,209 episodes. Four CPU workers re-simulated the remaining 95 and all passed. The batch took **13.91 seconds** including initialization and **2.46 seconds** after initialization. [GPU measurements and failed runs](docs/stack.md#单卡并行与失败恢复).

Version 0.3 benchmarks a Cartesian gripper stacking two cubes in MuJoCo. The [dual-arm adapter](skygen/native.py) has been tested with simulated callbacks. Native RoboDojo throughput, downstream VLA performance and the 100× end-to-end target remain unverified.

[Reproduce the demo](docs/stack.md#重现视频) · [Controller](skygen/stack.py) · [GPU runner](skygen/warp_batch.py) · [Replay audit](skygen/audit.py) · [Architecture guide in Chinese](docs/guide.md)

Inspired by [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA) and [Freefall](https://github.com/walidboulanouar/freefall). SkyGen is independent. The demo runs without Skydive.
