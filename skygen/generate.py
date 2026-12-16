"""Generate checked state trajectories, optionally paired with a serial run."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import mujoco as mj

from .protocol import validate
from .stack import Pool, SCENE, HZ, STEPS, judge, layout


def read_skill(path):
    skill = validate("plan", path.read_text(encoding="utf-8-sig"))
    if skill["arm"] != "auto" or skill["approach_mm"] < 80:
        raise ValueError("The Cartesian compiler needs auto and 80..140 mm clearance")
    return skill


def verify(row, seed):
    q, v, u = row["state"], row["velocity"], row["command"]
    shapes = {"state": (STEPS+1, 19), "velocity": (STEPS+1, 17), "seed": (),
              "command": (STEPS, 5), "action": (STEPS, 5), "t": (STEPS+1,)}
    if set(row) != set(shapes) or any(np.shape(row[k]) != shape or
            not np.isfinite(row[k]).all() for k, shape in shapes.items()):
        raise ValueError("Malformed or nonfinite trajectory")
    if q.dtype not in (np.float32, np.float64):
        raise ValueError("Unsupported physics precision")
    expected = layout(seed).astype(q.dtype).ravel()
    if seed != row["seed"] or not np.array_equal(q[0, [5, 6, 12, 13]], expected):
        raise ValueError("Layout mismatch")
    # Warp accumulates simulation time in float32 across 1,720 substeps.
    clock_atol = .0002 if q.dtype == np.float32 else 1e-9
    if not np.allclose(row["t"], np.arange(STEPS+1)/HZ, atol=clock_atol, rtol=0):
        raise ValueError("Physics clock mismatch")
    if not np.array_equal(row["action"], q[1:, :5]) or judge(q, v) != "ok":
        raise ValueError("Invalid action alignment or physical outcome")
    if (np.abs(u[:, :2]) > .2).any() or (u[:, 2:] < .02).any() or (u[:, 2:] > .18).any():
        raise ValueError("Out-of-range command")
    return q[0, [5, 6, 12, 13]].tobytes()


def shard(path, accepted, digest):
    arrays = {k: np.stack([row[k] for _, row in accepted]) for k in accepted[0][1]}
    tmp = path.with_suffix(".partial.npz")
    np.savez(tmp, **arrays)
    with np.load(tmp, allow_pickle=False) as data:
        actual = dict(data)
    if actual.keys() != arrays.keys() or any(not np.array_equal(a, actual[k]) for k, a in arrays.items()):
        raise ValueError("Readback mismatch")
    for i, (seed, _) in enumerate(accepted):
        verify({k: a[i] for k, a in actual.items()}, seed)
    for k in sorted(actual):
        digest.update(actual[k].tobytes())
    tmp.replace(path)


def run(out, workers, first, count, batch, skill, progress=True, on_batch=None, seed_list=None):
    start = perf_counter()
    if seed_list is not None and (len(seed_list) != count or len(set(seed_list)) != count):
        raise ValueError("Expected one distinct recovery seed per failed layout")
    out.mkdir(parents=True, exist_ok=False)
    pool = Pool(workers)
    marks, seen, digest = [], set(), hashlib.sha256()
    rejects = Counter()
    try:
        for idx in range(first, first+count, batch):
            stop = min(idx+batch, first+count)
            seeds = range(idx, stop) if seed_list is None else seed_list[idx-first:stop-first]
            accepted = []
            for seed, verdict, row in pool.simulate(seeds, skill["approach_mm"]):
                digest.update(f"{seed}/{verdict}\n".encode())
                if verdict != "ok":
                    rejects[verdict] += 1
                    continue
                key = row["state"][0, [5, 6, 12, 13]].tobytes()
                if key in seen:
                    rejects["duplicate"] += 1
                    continue
                seen.add(key)
                accepted.append((seed, row))
            if accepted:
                shard(out / f"part-{seeds[0]:07d}.npz", accepted, digest)
            elapsed = perf_counter() - start
            marks.append([round(elapsed, 6), len(seen), stop-first])
            if on_batch is not None:
                on_batch(marks[-1], accepted)
            if progress:
                print(f"{workers:2d} threads | {elapsed:7.3f}s | {len(seen)}/{stop-first}"
                      f" verified | {len(seen)/elapsed:.1f} eps/s", flush=True)
    finally:
        pool.close()
    elapsed = perf_counter() - start
    return dict(threads=workers, seconds=elapsed, accepted=len(seen), rejects=dict(rejects),
                eps=len(seen)/elapsed, sha256=digest.hexdigest(), events=marks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--episodes", type=int, default=64)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--skill", type=Path, default=Path("examples/stack.json"))
    p.add_argument("--compare", action="store_true", help="Also run identical seeds serially")
    p.add_argument("--serial-first", action="store_true")
    args = p.parse_args()
    if not (1 <= args.workers <= 128 and 1 <= args.batch <= 256 and
            args.episodes > 0 and 0 <= args.seed < 2**63 - args.episodes):
        p.error("Invalid thread, seed, batch size or episode count")
    skill = read_skill(args.skill)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(task="stack_blocks", instruction="Stack the blue block on the orange block.",
                  skill=skill, retry_limit=0, hz=HZ, steps=STEPS, first_seed=args.seed,
                  attempts=args.episodes, batch=args.batch, mujoco=mj.__version__,
                  scene_sha256=hashlib.sha256(SCENE.read_bytes()).hexdigest(),
                  numpy=np.__version__, python=platform.python_version(), os=platform.system(),
                  scope="CPU state trajectories incl. NPZ write + cached readback, no RGB or API",
                  runs={})
    runs = report["runs"]
    jobs = [("parallel", args.workers)]
    if args.compare:
        jobs.append(("serial", 1))
        if args.serial_first:
            jobs.reverse()
    for name, n in jobs:
        runs[name] = run(args.out/name, n, args.seed, args.episodes, args.batch, skill)
    if args.compare:
        a, b = runs["parallel"], runs["serial"]
        report["identical"] = a["sha256"] == b["sha256"]
        if report["identical"] and b["eps"]:
            report["speedup"] = a["eps"]/b["eps"]
    (args.out/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    if args.compare:
        if "speedup" not in report:
            raise SystemExit("No comparable accepted data. Inspect report.json.")
        print(f"Matched serial run: {report['speedup']:.2f}x")
    if not runs["parallel"]["accepted"]:
        raise SystemExit("No accepted episodes.")


if __name__ == "__main__":
    main()
