<h1 align="center">SkyGen</h1>

<p align="center"><strong>Skydive-inspired robot demonstration generation</strong></p>

<p align="center">
  <a href="README.md">简体中文</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4">Download MP4</a>
</p>

**Collect dual-arm demonstrations from existing experts.** SkyGen batches simulator steps across layouts, synchronizes head and wrist views, and encodes RGB in background threads. Check every JPEG and the 14-dimensional next-state labels before training.

**[RoboDojo integration guide](docs/robodojo.md)** · Bring your own simulator, assets and expert for Stack Blocks, Build Tower or Organize Table. To check an existing three-view demonstration, run the following commands.

~~~bash
python -m pip install -r requirements-robodojo.txt
python -m skygen.episodes /path/to/episode_0000000.hdf5
~~~

<details>
<summary>Earlier MuJoCo demo and benchmark</summary>

[![A gripper stacks a blue cube on an orange cube while a live chart tracks verified trajectories](media/skygen.gif)](https://raw.githubusercontent.com/lllllllama/SkyGen/main/media/skygen.mp4)

<p align="center"><strong>v0.3 CPU demo · 2,304 verified episodes · 495,360 control steps · 9.35 seconds</strong></p>

The left panel replays selected samples in simulation time. The chart on the right counts episodes in wall-clock time after validation, deduplication, writing and readback. [See the recording log](docs/bench/recording.json).

</details>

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

### Keep a pool alive across four batches

Generate on CPU, replay a sample of commands, then export eight verified episodes with a persistent camera. The last command requires OpenGL. See the [GPU and sharding instructions](docs/v05.md#复现).

~~~bash
python -m skygen.stream --workers 4 --batch 48 --batches 4 --out runs/pool
python -m skygen.replay runs/pool
python -m skygen.frames runs/pool --limit 8 --workers 4 --out runs/images
~~~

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

| Workload | v0.3 | v0.5 | Speedup |
|---|---:|---:|---:|
| [Same GPU, 8,192 state episodes](docs/bench/v05/paired.json) | 1,253–1,284/s | 2,148–2,190/s | **1.67–1.75×** |
| [Same machine, eight RGB episodes](docs/bench/v05/rgb.json) | 7.76 s | 1.34 s | **5.79×** |

**Four independent GPU shards.** MJWarp passed 125,665 episodes on the first attempt. CPU workers recovered the other 5,407. The producer span was 17.85 seconds, with about 23 seconds from job start to exit. The latter works out to about 5,699 episodes/s, roughly **100×** the old single-thread laptop reference or **19×** its 24-thread rate. Hardware and workload size differ. These rates exclude full RGB export.

**Quality and trade-offs.** All 320 [sampled command replays](docs/bench/v05/replay.json) passed. In the RGB comparison all non-image data matched. The largest channel difference was 2/255 and storage grew by about 36%. [Reproduction details in Chinese](docs/v05.md) · [Earlier benchmarks](docs/stack.md)

These rates apply to the MuJoCo fixture with a Cartesian gripper and two cubes. Evaluate dual-arm capture independently. VLA training quality and 100× end-to-end speedup on equal hardware remain unverified.


[Reproduce the demo](docs/stack.md#重现视频) · [Controller](skygen/stack.py) · [GPU runner](skygen/warp_batch.py) · [Replay audit](skygen/audit.py) · [Architecture guide in Chinese](docs/guide.md)

Inspired by [OpenAI Skydive](https://openai.com/index/meet-skydive/), [skydive-RUA](https://github.com/Roboparty/skydive-RUA) and [Freefall](https://github.com/walidboulanouar/freefall). SkyGen is independent. The demo runs without Skydive.
