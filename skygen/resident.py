"""Reusable physics pools. Each returned batch owns its host arrays."""
import numpy as np
import mujoco as mj

from .stack import SCENE, STEPS, HZ, SUBSTEPS, Pool, OPEN, commands, layout


class CPU:
    def __init__(self, workers):
        self.pool = Pool(workers)

    def simulate(self, seeds, height):
        ok, failed = [], {}
        for seed, verdict, row in self.pool.simulate(seeds, height):
            if verdict == "ok":
                ok.append(row)
            else:
                failed[seed] = verdict
        return ({k: np.stack([r[k] for r in ok]) for k in ok[0]} if ok else None), failed

    def close(self):
        self.pool.close()


class Warp:
    """Keep the compiled model, mutable world slots, CUDA graph and buffers alive."""
    def __init__(self, batch):
        import warp as wp
        import mujoco_warp as mjw
        self.wp, self.mjw = wp, mjw
        wp.init()
        wp.set_device("cuda:0")
        self.m = m = mj.MjModel.from_xml_path(str(SCENE))
        self.model = mjw.put_model(m)
        self.d = d = mjw.put_data(m, mj.MjData(m), nworld=batch, nconmax=32, njmax=192)
        self.batch = batch
        self.q = wp.empty((STEPS+1, batch, m.nq), dtype=wp.float32)
        self.v = wp.empty((STEPS+1, batch, m.nv), dtype=wp.float32)
        self.time = wp.empty((STEPS+1, batch), dtype=d.time.dtype)
        self.u = wp.empty((STEPS, batch, m.nu), dtype=wp.float32)
        for _ in range(2):
            mjw.step(self.model, d)
        wp.synchronize()
        if not np.isfinite(d.qpos.numpy()).all():
            raise RuntimeError("Invalid warm-up")
        mjw.reset_data(self.model, d)
        with wp.ScopedCapture() as capture:
            for _ in range(SUBSTEPS):
                mjw.step(self.model, d)
        self.graph = capture.graph
        wp.synchronize()

    def simulate(self, seeds, height):
        wp, d = self.wp, self.d
        n = len(seeds)
        if n != self.batch:
            raise ValueError("Each graph launch requires a complete batch")
        xy = np.stack([layout(int(seed)) for seed in seeds])
        cmd = np.empty((STEPS, n, self.m.nu), dtype=np.float32)
        pos = 0
        for _, u in commands(xy, .025+height/1000):
            stop = pos+u.shape[1]
            cmd[pos:stop] = u.transpose(1, 0, 2)
            pos = stop
        initial = np.tile(self.m.qpos0.astype(np.float32), (n, 1))
        initial[:, :5] = [0, 0, .17, OPEN, OPEN]
        initial[:, 5:7], initial[:, 12:14] = xy[:, 0], xy[:, 1]
        self.mjw.reset_data(self.model, d)
        d.qpos.assign(initial)
        self.u.assign(cmd)
        for k in range(STEPS+1):
            if k:
                wp.copy(d.ctrl, self.u[k-1])
                wp.capture_launch(self.graph)
            wp.copy(self.q[k], d.qpos)
            wp.copy(self.v[k], d.qvel)
            wp.copy(self.time[k], d.time)
        wp.synchronize()
        # Device-to-host copies detach this batch before the next reset.
        q = self.q.numpy().transpose(1, 0, 2)
        v = self.v.numpy().transpose(1, 0, 2)
        t = self.time.numpy().T
        if not np.array_equal(q[:, 0], initial) or v[:, 0].any() or t[:, 0].any():
            raise RuntimeError("State leaked between batches")
        return dict(state=q, velocity=v, t=t, seed=np.asarray(seeds, dtype=np.int64),
                    command=cmd.transpose(1, 0, 2), action=q[:, 1:, :5]), {}

    def close(self):
        self.wp.synchronize()
