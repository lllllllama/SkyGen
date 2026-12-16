# RoboDojo 三视角示教

SkyGen 可以接收已有专家给出的连续动作，将多个布局合为一次仿真调用，并把三路彩色图像交给后台线程编码。启动仿真和创建场景需要自己的 RoboDojo 环境、任务资产和专家。公开仓库包含采集组件、校验器和读取接口。仿真器、任务资产、预生成轨迹和专用专家需单独准备。

## 读取已有示教

在兼容的 Python 环境中安装依赖。使用已有的 HDF5 作为输入。

~~~bash
python -m pip install -r requirements-robodojo.txt
python -m skygen.episodes /path/to/episode_0000000.hdf5
~~~

校验器逐张解码 JPEG，检查 25 Hz 标记、三路相机、标定矩阵形状、有限数值、状态与动作对齐，拒绝全程字节完全相同的相机序列。它无法从文件内容推断任务是否完成。数据入库前还要检查仿真器给出的终止与成功信号。

~~~python
import h5py
from skygen.episodes import sample

with h5py.File("episode_0000000.hdf5", "r") as f:
    count = len(f["state/left_arm_joint_states"]) - 1
    for i in range(count):
        item = sample(f, i)
        assert item["state"].shape == item["action"].shape == (14,)
        assert item["images"]["cam_head"].shape == (480, 640, 3)
~~~

状态和动作按左臂 6 关节、左夹爪、右臂 6 关节、右夹爪排列。图像包含 `cam_head`、`cam_left_wrist` 和 `cam_right_wrist`。第 t 帧的动作标签取第 t+1 帧的实测状态。最后一帧只有终止观测，文件内动作重复最终状态，读取器排除这一对。末端执行器目标由专家另存，不能从该标签精确还原。

## 接入现有专家

以下函数需要已重置的环境。调用方提供 `observe(ids)`、`step(actions, ids)`、`read(slot, query)` 和 `make_expert(slot)`。每次观测须含三路 vision、任务完成状态以及专家需要的状态。检查环境返回的槽位编号，避免部分布局提前结束后出现错配。

~~~python
from skygen.batched import rollout
from skygen.triview import ThreeView, tune

def collect(ids, observe, step, read, make_expert, save_frame):
    initial = observe(ids)  # dict keyed by simulator slot
    w, b, evidence = tune([obs["vision"] for obs in initial.values()] * 4)

    def advance(actions):
        active = list(actions)
        step([actions[i] for i in active], active)
        return observe(active)

    def run(i, channel):
        policy = make_expert(i)
        obs = channel.observation
        with ThreeView(lambda row: save_frame(i, row), workers=w, batch=b) as pipe:
            pipe.submit(0, obs["vision"])
            while not obs["done"]:
                command = policy(obs, channel.read)
                obs = channel.step(command)
                pipe.submit(pipe.submitted, obs["vision"])
        return bool(obs["success"])

    return rollout(initial, run, advance, read), evidence
~~~

- 仿真主线程执行批量动作、批量取图和状态查询。布局完成后退出下一轮动作集合。专家线程只处理各自的决策。
- 每个控制步只取一次同步观测。采集前后核对物理步编号。若仿真器返回旧图像，须先在渲染端处理相机延迟。编码器无法校正旧帧。
- `save_frame` 接收已经编码的三个 JPEG 及标定信息。不同槽位可同时回调，建议按槽位独立暂存。保存专家命令与实测状态，完整检查后仅发布成功文件。
- 校准时轮换比较线程数和批大小，以相同帧数和编码结果为前提。用 `BackoffController` 记录同一类工作负载的吞吐下降，下一批应用其返回配置。编码吞吐和仿真吞吐应分开统计。
- `HoldCache` 可在仿真中复用静止手臂的逆运动学结果。仅当同一手臂、坐标系、目标位姿均未变，实测关节与缓存解的最大差不超过 0.002 弧度时才复用，最多持续八次。每次重置、约束或场景改变后清空缓存。默认示例关闭此选项。

## 速度怎么比

用相同任务、布局、成功条件、相机分辨率、物理步频、GPU 和 CPU 预算。记录冷启动、重置、轨迹生成、写盘和完整读回。失败耗时保留在分母中，只统计通过官方成功条件的不同布局。分开报告热态轨迹耗时与含启动的完整产量。保留失败布局供回归验证。

旧版 [MuJoCo 性能数据](v05.md) 只适用于该基准。VLA 效果还需要在相同训练预算下比较留出布局的成功率。
