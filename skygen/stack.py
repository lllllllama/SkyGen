"""Parallel contact-driven pick, lift and stack with a Cartesian gripper."""
from pathlib import Path

import mujoco as mj
from mujoco import rollout
import numpy as np

SCENE = Path(__file__).with_name("stack.xml")
SUBSTEPS = 8
HZ = 50
OPEN, CLOSED = .052, .023
PHASES = dict(approach=25, descend=25, grasp=15, lift=30, carry=40,
              lower=22, release=14, retreat=22, settle=22)
STEPS = sum(PHASES.values())
ENDS = dict(zip(PHASES, np.cumsum(list(PHASES.values())).tolist()))


def layout(seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform([.075, -.097], [.164, .097], (2, 2))
    xy[:, 0] *= [-1, 1] if seed % 2 else [1, -1]
    return xy


def commands(xy, height):
    """Bind a reusable skill to a batch of observed block positions."""
    a, b = xy.transpose(1, 0, 2)
    zeros = np.zeros_like(a)

    def goal(points, z, width):
        return np.column_stack([points, np.broadcast_to([z, width, width], (len(a), 3))])

    prev = goal(zeros, .17, OPEN)
    targets = [goal(a, height, OPEN), goal(a, .025, OPEN), goal(a, .025, CLOSED),
               goal(a, height, CLOSED), goal(b, height, CLOSED), goal(b, .076, CLOSED),
               goal(b, .076, OPEN), goal(b, .17, OPEN), goal(b, .17, OPEN)]
    for (phase, steps), target in zip(PHASES.items(), targets):
        u = np.minimum(1., np.arange(1, steps + 1) / (steps - 4))
        s = (u**3 * (10 - 15*u + 6*u*u))[None, :, None]
        yield phase, prev[:, None] + s * (target - prev)[:, None]
        prev = target


def judge(q, v):
    """State-only acceptance, independent of the command generator. SI units."""
    lift = q[ENDS["lift"]:ENDS["carry"] + 1]
    if (lift[:, 7] < .082).any() or (np.abs(lift[:, 5:8] - lift[:, :3]) > .006).any():
        return "lost_grasp"
    tail = q[-PHASES["settle"]:]
    if np.max(np.linalg.norm(tail[:, 5:7] - tail[:, 12:14], axis=1)) > .003:
        return "offset"
    if np.max(np.abs(tail[:, [7, 14]] - [.075, .025])) > .001:
        return "height"
    if np.max(np.abs(tail[:, 12:14] - q[0, 12:14])) > .002:
        return "base_moved"
    if (np.abs(tail[:, [8, 15]]) < .999).any():
        return "orientation"
    if (tail[:, 2] < .15).any() or (tail[:, 3:5] < .048).any():
        return "not_released"
    if np.max(np.abs(v[-len(tail):, 5:])) > .01:
        return "unstable"
    return "ok"


class Pool:
    def __init__(self, workers):
        self.model = m = mj.MjModel.from_xml_path(str(SCENE))
        self.data = [mj.MjData(m) for _ in range(workers)]
        self.engine = rollout.Rollout(nthread=workers)
        self.size = mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS)
        if self.size != 1 + m.nq + m.nv or abs(SUBSTEPS * m.opt.timestep * HZ - 1) > 1e-9:
            raise ValueError("Unexpected MuJoCo state or timestep")

    def close(self):
        self.engine.close()

    def simulate(self, seeds, approach_mm=110):
        if not 80 <= approach_mm <= 140:
            raise ValueError("Unsafe clearance for the stack fixture")
        xy = np.stack([layout(s) for s in seeds])
        m = self.model
        trajectory = np.empty((len(seeds), STEPS + 1, self.size))
        first = trajectory[:, 0]
        first[:] = 0
        first[:, 1:m.nq+1] = m.qpos0
        first[:, 1:6] = [0, 0, .17, OPEN, OPEN]
        first[:, 6:8], first[:, 13:15] = xy[:, 0], xy[:, 1]
        controls = np.empty((len(seeds), STEPS, m.nu))
        failures = {}
        start = 0
        live = np.arange(len(seeds))
        for phase, cmd in commands(xy, .025 + approach_mm/1000):
            stop = start + cmd.shape[1]
            controls[:, start:stop] = cmd
            states, _ = self.engine.rollout(
                m, self.data, trajectory[live, start],
                control=cmd[live].repeat(SUBSTEPS, axis=1), chunk_size=1)
            chunk = states[:, SUBSTEPS-1::SUBSTEPS]
            trajectory[live, start+1:stop+1] = chunk
            bad = ~np.isfinite(chunk).all(axis=(1, 2))
            if phase in ("lift", "carry"):
                # An empty or slipping gripper must never advance to placement.
                bad |= (np.abs(chunk[:, :, 6:9] - chunk[:, :, 1:4]) > .006).any(axis=(1, 2))
            for i in live[bad]:
                failures[i] = f"guard_{phase}"
            live = live[~bad]
            if not len(live):
                break
            start = stop
        for i, seed in enumerate(seeds):
            t = trajectory[i]
            q, v = t[:, 1:1+m.nq], t[:, 1+m.nq:]
            if i in failures:
                yield seed, failures[i], None
                continue
            yield seed, judge(q, v), dict(t=t[:, 0], state=q, velocity=v, command=controls[i],
                                          action=q[1:, :5], seed=np.array(seed))
