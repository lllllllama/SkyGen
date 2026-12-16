<p align="center">
  <a href="https://github.com/lllllllama/SkyGen"><img src="media/brand/banner.svg" alt="SkyGen: physics-verified robot demonstrations" width="100%"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/version-0.5.0-52f2c1?labelColor=08101d" alt="version 0.5.0">
  <img src="https://img.shields.io/badge/python-3.12-2f6bff?labelColor=08101d" alt="Python 3.12">
  <img src="https://img.shields.io/badge/RoboDojo-dual--arm%20HDF5-ff5a1f?labelColor=08101d" alt="RoboDojo dual-arm HDF5">
  <img src="https://img.shields.io/badge/MuJoCo-4.1.0-8fa3bf?labelColor=08101d" alt="MuJoCo 4.1.0">
</p>

<p align="center">
  <a href="README.md">简体中文</a> · <b>English</b> · <a href="#robodojo">Dual-arm capture</a> · <a href="#quickstart">MuJoCo quickstart</a> · <a href="#benchmarks">Benchmarks</a> · <a href="docs/roadmap.md">Roadmap (Chinese)</a>
</p>

**Collect dual-arm demonstrations from existing experts.** SkyGen batches simulator steps across layouts, synchronizes head and wrist views, and encodes RGB in background threads. Check every JPEG and the 14-dimensional next-state labels before training.

<table>
  <tr>
    <td align="center"><h3>3 views</h3>head and both wrists<br><sub>synced once per control step</sub></td>
    <td align="center"><h3>14-D</h3>action labels<br><sub>6 joints and a gripper per arm</sub></td>
    <td align="center"><h3>25 Hz</h3>control rate<br><sub>cameras aligned with state</sub></td>
    <td align="center"><h3>Every frame</h3>checked before saving<br><sub>decode, calibration, alignment</sub></td>
  </tr>
</table>

## How it works

| 01 / Simulate | 02 / Capture | 03 / Verify |
|---|---|---|
| Several layouts share one simulator call. The main thread steps batched actions and grabs frames. Each layout's expert decides in its own thread, and finished layouts drop out of the next round | One synchronized observation per control step. Background threads JPEG-encode the three cameras, and calibration, expert commands and measured state are saved alongside | Every JPEG is decoded. The checker verifies 25 Hz marks, calibration shapes, finite values and state-action alignment, and rejects camera streams that never change. Files are published only after the simulator reports success |

<a id="robodojo"></a>
## Dual-arm three-view capture

Bring your own simulator, task assets and expert for Stack Blocks, Build Tower or Organize Table. You can also validate existing three-view HDF5 files.

~~~bash
python -m pip install -r requirements-robodojo.txt
python -m skygen.episodes /path/to/episode_0000000.hdf5
~~~

State and action vectors list the left arm's 6 joints, the left gripper, the right arm's 6 joints and the right gripper. The label for frame t is the measured state at frame t+1. The checker cannot tell from the file whether the task succeeded, so also check the simulator's success signal before you keep an episode. [Integration guide in Chinese](docs/robodojo.md)

<a id="quickstart"></a>
## MuJoCo quickstart

You can run the full pipeline without a dual-arm setup. The example stacks two cubes with a Cartesian gripper and needs no GPU, API key or model weights.

[![A gripper stacks a blue cube on an orange cube while a live chart tracks verified trajectories](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><sub>v0.3 CPU demo, recorded live on 24 threads: 2,304 verified episodes in 9.35 s. Samples replay in simulation time on the left, and the chart on the right runs on wall-clock time. <a href="docs/bench/recording.json">Recording log</a> · <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">Download MP4</a></sub></p>

Use Python 3.12. The example runs a [saved skill](examples/stack.json).

~~~bash
git clone https://github.com/lllllllama/SkyGen.git
cd SkyGen
python -m pip install -r requirements-sim.txt
python -m skygen.generate --episodes 96 --workers 8 --compare --out runs/first
~~~

Your terminal shows accepted episodes and throughput as they come in. `--compare` reruns the same seeds serially and checks output hashes before it reports a speedup. Use a new output directory for each run.

| Output | Contents |
|---|---|
| `runs/first/parallel/*.npz` | Timestamps, state, velocity, commands and action labels |
| `runs/first/serial/*.npz` | Matched serial reference |
| `runs/first/report.json` | Rejections, timings, hashes and speedup |

**Stream, audit and export (v0.5).** Keep one pool alive across four batches, replay a sample from saved commands, then export eight RGB episodes. The last command needs OpenGL. For GPU and multi-GPU sharding, see the [reproduction notes](docs/v05.md#复现).

~~~bash
python -m skygen.stream --workers 4 --batch 48 --batches 4 --out runs/pool
python -m skygen.replay runs/pool
python -m skygen.frames runs/pool --limit 8 --workers 4 --out runs/images
~~~

<details>
<summary><strong>Export one RGB episode</strong></summary>

With OpenGL available, run from the repository root.

~~~bash
python -m skygen.render runs/first/parallel/part-0010000.npz --out runs/first/rgb.npz
~~~

The file holds a language instruction and 215 RGB frames at 320 × 240. `rgb[t]` precedes the gripper target `command[t]`. The training label `action[t]` is the measured state at the next step.

</details>

<details>
<summary><strong>Preview a third-party API request</strong></summary>

~~~bash
python -m skygen plan --task stack_blocks
~~~

By default this only prints the request. Add `--live` to send a call, which may be billed. The model proposes bounded skill parameters, and the local controller turns them into commands for each layout. See the [API guide in Chinese](docs/guide.md#modes).

</details>

<a id="benchmarks"></a>
## MuJoCo benchmarks

| Workload | v0.3 | v0.5 | Speedup |
|---|---:|---:|---:|
| [Same GPU, 8,192 state episodes](docs/bench/v05/paired.json) | 1,253–1,284/s | 2,148–2,190/s | **1.67–1.75×** |
| [Same machine, eight RGB episodes](docs/bench/v05/rgb.json) | 7.76 s | 1.34 s | **5.79×** |

**Four GPU shards.** MJWarp accepted 125,665 episodes on its first pass. The remaining 5,407 were re-simulated on CPU, and all passed. That makes 131,072 distinct initial layouts in about 23 s of job time, roughly 5,699 episodes/s. Against the old single-thread laptop baseline that is about 100×, and about 19× against its 24-thread rate. Those are cross-hardware comparisons that exclude full RGB export.

**Quality and cost.** All 320 [sampled command replays](docs/bench/v05/replay.json) passed, with block drift of at most 0.262 mm. In the RGB comparison, every non-image field matched. The largest channel difference was 2/255, and storage grew about 36% at the faster compression level. [Full methodology in Chinese](docs/v05.md) · [v0.3 baseline](docs/stack.md)

> **Scope.** These numbers apply only to the MuJoCo example with a Cartesian gripper and two cubes. Time dual-arm capture separately, on the same task and hardware ([method in Chinese](docs/robodojo.md#速度怎么比)). VLA training quality and a 100× end-to-end speedup on equal hardware remain unverified.

## Roadmap

| Version | Focus | Gate to the next version |
|---|---|---|
| **v0.5** done | MuJoCo resident pools, streamed checks, multi-GPU shards, sampled replay | Done |
| **v0.6** in progress | Dual-arm three-view capture is public. Next: compare against native capture on the same task and hardware | ≥ 99% native replay, measured speedup ceiling |
| **v0.7** | Video encoding, LeRobot v3 export and a training loader | A real training loader aligns frames, actions and language |
| **v0.8** | Continuous judging: async visual review in shadow mode, then intervention | Net gain over no intervention from the same start states |
| **v0.9** | Skill generation and reuse, validated on a second task | Generated skills match hand-written ones on unseen layouts |
| **v1.0** | Equal-budget VLA training comparison and plugin interfaces | Higher student success on unseen scenes at the same budget |

[RoboDojo guide in Chinese](docs/robodojo.md) · [Three-view capture](skygen/triview.py) · [HDF5 checker](skygen/episodes.py) · [Stream pipeline](skygen/stream.py) · [Replay audit](skygen/replay.py) · [Architecture guide in Chinese](docs/guide.md)

<sub>Inspired by <a href="https://openai.com/index/meet-skydive/">OpenAI Skydive</a>, <a href="https://github.com/Roboparty/skydive-RUA">skydive-RUA</a> and <a href="https://github.com/walidboulanouar/freefall">Freefall</a>. SkyGen is independent, and the demo runs without Skydive.</sub>
