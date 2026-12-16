"""Single-GPU MJWarp batch. Same XML, control targets and judge as the CPU fixture."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import warp as wp

from .generate import read_skill, run
from .stack import commands, judge, layout, PHASES, SCENE, STEPS, SUBSTEPS, HZ, OPEN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--worlds", type=int, default=48)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--substeps", type=int, choices=(SUBSTEPS, 2*SUBSTEPS), default=SUBSTEPS)
    p.add_argument("--recover-workers", type=int, default=0,
                   help="Re-simulate rejects on this many CPU workers in a separate directory")
    p.add_argument("--skill", type=Path, default=Path("examples/stack.json"))
    a = p.parse_args()
    n = a.worlds
    if not 1 <= n <= 4096 or a.seed < 0 or not 0 <= a.recover_workers <= 64:
        p.error("Use 1..4096 worlds and a non-negative seed")
    start = perf_counter()
    wp.init()
    wp.set_device("cuda:0")
    m = mj.MjModel.from_xml_path(str(SCENE))
    m.opt.timestep = 1.0/(HZ*a.substeps)
    model = mjw.put_model(m)

    def fresh():
        return mjw.put_data(m, mj.MjData(m), nworld=n, nconmax=32, njmax=192)

    # Warm up JIT and exercise the exact kernels before graph capture.
    test = fresh()
    for _ in range(2):
        mjw.step(model, test)
    wp.synchronize()
    if not np.isfinite(test.qpos.numpy()).all():
        raise RuntimeError("Warmup diverged")
    print("GPU_SMOKE_OK", n, flush=True)
    del test
    d = fresh()
    with wp.ScopedCapture() as capture:
        for _ in range(a.substeps):
            mjw.step(model, d)
    wp.synchronize()
    ready = perf_counter()
    seeds = np.arange(a.seed, a.seed+n)
    xy = np.stack([layout(int(seed)) for seed in seeds])
    skill = read_skill(a.skill)
    if a.recover_workers and not skill["max_retries"]:
        p.error("The skill does not permit a recovery attempt")
    cmd = np.concatenate([c for _, c in commands(xy, .025 + skill["approach_mm"]/1000)], axis=1)
    inputs = wp.array(np.ascontiguousarray(cmd.transpose(1, 0, 2)), dtype=wp.float32)
    initial = np.tile(m.qpos0, (n, 1))
    initial[:, :5] = [0, 0, .17, OPEN, OPEN]
    initial[:, 5:7], initial[:, 12:14] = xy[:, 0], xy[:, 1]
    d.qpos.assign(initial.astype("float32"))
    q = wp.empty((STEPS+1, n, m.nq), dtype=wp.float32)
    v = wp.empty((STEPS+1, n, m.nv), dtype=wp.float32)
    clock = wp.empty((STEPS+1, n), dtype=d.time.dtype)
    for i in range(STEPS+1):
        if i:
            wp.copy(d.ctrl, inputs[i-1])
            wp.capture_launch(capture.graph)
        wp.copy(q[i], d.qpos)
        wp.copy(v[i], d.qvel)
        wp.copy(clock[i], d.time)
    wp.synchronize()
    stepped = perf_counter()
    state, velocity = q.numpy().transpose(1, 0, 2), v.numpy().transpose(1, 0, 2)
    time = clock.numpy().T
    if not np.isfinite(state).all() or not np.isfinite(velocity).all():
        raise RuntimeError("Nonfinite state")
    if not np.allclose(time, np.arange(STEPS+1)/HZ, atol=.0002, rtol=0):
        raise RuntimeError("Clock drift")
    verdicts = np.array([judge(s, vel) for s, vel in zip(state, velocity)])
    keys = state[:, 0, [5, 6, 12, 13]]
    if len(np.unique(keys, axis=0)) != n or not np.array_equal(keys, xy.reshape(n, 4).astype("float32")):
        raise ValueError("Duplicate or incorrect initial layout")
    good = verdicts == "ok"
    payload = dict(state=state[good], velocity=velocity[good], command=cmd[good].astype("float32"),
                   action=state[good, 1:, :5], t=time[good], seed=seeds[good])
    path = a.out.with_suffix(".npz")
    temp = path.with_suffix(".partial.npz")
    if path.exists():
        raise FileExistsError(path)
    with temp.open("xb") as f:
        np.savez(f, **payload)
    with np.load(temp, allow_pickle=False) as check:
        loaded = dict(check)
        if not all(np.array_equal(loaded[k], val) for k, val in payload.items()):
            raise ValueError("Readback mismatch")
        if not np.array_equal(loaded["state"][:, 1:, :5], loaded["action"]):
            raise ValueError("Invalid action labels")
        if any(judge(s, vel) != "ok" for s, vel in zip(loaded["state"], loaded["velocity"])):
            raise ValueError("Invalid accepted trajectory")
    temp.replace(path)
    elapsed = perf_counter()
    speeds = np.max(np.abs(velocity[:, -PHASES["settle"]:, 5:]), axis=(1, 2))
    report = dict(worlds=n, accepted=int(good.sum()), seed=a.seed, hz=HZ, substeps=a.substeps,
                  max_abs_tail_rate_p99=float(np.quantile(speeds, .99)),
                  max_abs_tail_rate=float(speeds.max()),
                  verdicts={str(r): int((verdicts == r).sum()) for r in np.unique(verdicts)},
                  startup_s=ready-start, plan_and_step_s=stepped-ready, total_s=elapsed-start,
                  warm_eps=good.sum().item()/(elapsed-ready), cold_eps=good.sum().item()/(elapsed-start))
    if a.recover_workers:
        missing = seeds[~good].tolist()
        recovered = 0
        if missing:
            fresh_cpu = run(a.out.with_suffix(".cpu"), a.recover_workers, a.seed, len(missing),
                            48, skill, False, seed_list=missing)
            recovered = fresh_cpu["accepted"]
            report["cpu_seconds"] = fresh_cpu["seconds"]
        complete = perf_counter()
        report.update(cpu_recovered=recovered, combined_accepted=report["accepted"]+recovered,
                      combined_seconds=complete-start, combined_warm_seconds=complete-ready,
                      combined_eps=(report["accepted"]+recovered)/(complete-start),
                      combined_warm_eps=(report["accepted"]+recovered)/(complete-ready))
    print("GPU_RESULT", json.dumps(report), flush=True)
    a.out.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n")
    if report.get("combined_accepted", report["accepted"]) != n:
        raise SystemExit("Unsuccessful worlds, inspect verdicts before scaling")


if __name__ == "__main__":
    main()
