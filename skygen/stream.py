"""Resident, bounded producer/consumer pipeline for verified stack trajectories."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter, time_ns

import numpy as np

from .generate import read_skill
from .resident import CPU, Warp
from .stack import ENDS, PHASES, STEPS, HZ, SCENE, layout


def judge_batch(q, v):
    """Vectorized equivalent of stack.judge, preserving first failure precedence."""
    lift = q[:, ENDS["lift"]:ENDS["carry"]+1]
    tail = q[:, -PHASES["settle"]:]
    flags = [
        ((lift[:, :, 7] < .082).any(1) |
         (np.abs(lift[:, :, 5:8] - lift[:, :, :3]) > .006).any((1, 2))),
        (np.linalg.norm(tail[:, :, 5:7] - tail[:, :, 12:14], axis=2) > .003).any(1),
        (np.abs(tail[:, :, [7, 14]] - [.075, .025]) > .001).any((1, 2)),
        (np.abs(tail[:, :, 12:14] - q[:, :1, 12:14]) > .002).any((1, 2)),
        (np.abs(tail[:, :, [8, 15]]) < .999).any((1, 2)),
        (tail[:, :, 2] < .15).any(1) | (tail[:, :, 3:5] < .048).any((1, 2)),
        (np.abs(v[:, -PHASES["settle"]:, 5:]) > .01).any((1, 2)),
    ]
    return np.select(flags, ["lost_grasp", "offset", "height", "base_moved",
                             "orientation", "not_released", "unstable"], default="ok")


def validate(batch):
    q, v, u, t = (batch[k] for k in ("state", "velocity", "command", "t"))
    n = len(q)
    shapes = dict(state=(n, STEPS+1, 19), velocity=(n, STEPS+1, 17), t=(n, STEPS+1),
                  command=(n, STEPS, 5), action=(n, STEPS, 5), seed=(n,))
    if set(shapes) != set(batch) or any(batch[k].shape != shape or not np.isfinite(batch[k]).all()
                                       for k, shape in shapes.items()):
        raise ValueError("Invalid shape or nonfinite batch")
    if q.dtype not in (np.float32, np.float64) or not np.issubdtype(batch["seed"].dtype, np.integer):
        raise ValueError("Invalid precision or seed")
    if not np.allclose(t, np.arange(STEPS+1)/HZ, atol=.0002 if q.dtype == np.float32 else 1e-9, rtol=0):
        raise ValueError("Physics clock mismatch")
    if not np.array_equal(batch["action"], q[:, 1:, :5]):
        raise ValueError("Action alignment")
    if (np.abs(u[:, :, :2]) > .2).any() or (u[:, :, 2:] < .02).any() or (u[:, :, 2:] > .18).any():
        raise ValueError("Command bounds")
    verdicts = judge_batch(q, v)
    # The CPU controller also checks every lift/carry tick before placement.
    moving = q[:, ENDS["grasp"]+1:ENDS["carry"]+1]
    slipped = (np.abs(moving[:, :, 5:8]-moving[:, :, :3]) > .006).any((1, 2))
    verdicts[slipped] = "guard_slip"
    return verdicts


def checked_write(path, batch):
    tmp = path.with_suffix(".partial.npz")
    with tmp.open("xb") as f:
        np.savez(f, **batch)
    with np.load(tmp, allow_pickle=False) as file:
        data = dict(file)
    if data.keys() != batch.keys() or any(not np.array_equal(data[k], v) for k, v in batch.items()):
        raise ValueError("Incomplete readback")
    if not (validate(data) == "ok").all():
        raise ValueError("Unstable trajectory on readback")
    tmp.replace(path)


def finish_batch(out, index, raw, seeds, seen, recovery, height):
    begin = perf_counter()
    initial, failed = raw
    failed = dict(failed)
    files, counts = [], []
    expected = set(seeds)
    if initial is not None:
        verdicts = validate(initial)
        good = verdicts == "ok"
        failed.update(zip(initial["seed"][~good].tolist(), verdicts[~good].tolist()))
        if not good.all():
            initial = {k: a[good] for k, a in initial.items()} if good.any() else None
    assessed = perf_counter()
    if failed and recovery is not None:
        retry, remains = recovery.simulate(sorted(failed), height)
    else:
        retry, remains = None, failed
    recovered = perf_counter()
    ids = set()
    for origin, batch in (("primary", initial), ("recovery", retry)):
        counts.append(0 if batch is None else len(batch["seed"]))
        if batch is None:
            continue
        q = batch["state"]
        xy = q[:, 0, [5, 6, 12, 13]]
        reference = np.stack([layout(int(s)).ravel() for s in batch["seed"]]).astype(q.dtype)
        if not np.array_equal(xy, reference):
            raise ValueError("Seed/layout mismatch")
        for seed, coords in zip(batch["seed"].tolist(), xy.astype(np.float32)):
            key = coords.tobytes()
            if (seed not in expected or seed in ids or key in seen or
                    (seed in failed) != (origin == "recovery")):
                raise ValueError("Unexpected or duplicate record")
            ids.add(seed)
            seen.add(key)
        path = out/f"{origin}-{index:05d}.npz"
        checked_write(path, batch)
        files.append(path.name)
    if expected != ids | set(remains) or ids.intersection(remains):
        raise ValueError("Seed coverage mismatch")
    return dict(batch=index, first=seeds[0], primary=counts[0], recovered=counts[1],
                failures=dict(Counter(failed.values())), rejected=len(remains), files=files,
                judge_s=assessed-begin, recovery_s=recovered-assessed,
                io_check_s=perf_counter()-recovered)


def produce(out, backend, workers, first, batch, batches, skill, overlap=True, progress=True,
            rank=0, shards=1):
    if (backend not in ("cpu", "warp") or not 1 <= workers <= 64 or batches < 1 or
            not 1 <= batch <= (8192 if backend == "warp" else 256)
            or not 0 <= rank < shards <= 1024 or not 0 <= first < 2**63 - batches*batch*shards):
        raise ValueError("Invalid generation settings")
    first += rank*batch*batches
    started_ns = time_ns()
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    engine = Warp(batch) if backend == "warp" else CPU(workers)
    recovery = None
    seen, marks, pending = set(), [], deque()

    def collect():
        future, sim_s = pending.popleft()
        row = future.result()
        row["simulation_s"] = sim_s
        marks.append(row)
        if progress:
            print(f"batch {row['batch']} primary={row['primary']} recovered={row['recovered']} "
                  f"rejected={row['rejected']} elapsed={perf_counter()-start:.3f}s", flush=True)
    try:
        if backend == "warp" and skill["max_retries"]:
            recovery = CPU(workers)
        ready = perf_counter()
        # One producer owns the simulator. One consumer owns dedup, recovery and commit.
        with ThreadPoolExecutor(max_workers=1) as sink:
            for i in range(batches):
                lo = first + i*batch
                seeds = range(lo, lo+batch)
                tick = perf_counter()
                data = engine.simulate(seeds, skill["approach_mm"])
                elapsed = perf_counter()-tick
                pending.append((sink.submit(finish_batch, out, i, data, seeds, seen,
                                             recovery, skill["approach_mm"]), elapsed))
                del data
                if len(pending) >= (2 if overlap else 1):
                    collect()
            while pending:
                collect()
    finally:
        if recovery is not None:
            recovery.close()
        engine.close()
    end = perf_counter()
    ended_ns = time_ns()
    count = sum(m["primary"]+m["recovered"] for m in marks)
    if count != len(seen) or count + sum(m["rejected"] for m in marks) != batch*batches:
        raise ValueError("Incomplete pipeline")
    report = dict(backend=backend, first=first, workers=workers, batch=batch, batches=batches,
                  rank=rank, shards=shards, started_ns=started_ns, ended_ns=ended_ns,
                  layout_digest=hashlib.sha256(b"".join(sorted(seen))).hexdigest(),
                  skill=skill, hz=HZ, steps=STEPS, overlap=overlap,
                  scene_sha256=hashlib.sha256(SCENE.read_bytes()).hexdigest(),
                  attempts=batch*batches, accepted=count, primary=sum(m["primary"] for m in marks),
                  startup_s=ready-start, total_s=end-start, active_s=end-ready,
                  eps=count/(end-start), active_eps=count/(end-ready), events=marks)
    tmp = out/"report.partial"
    tmp.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    tmp.replace(out/"report.json")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skill", type=Path, default=Path("examples/stack.json"))
    p.add_argument("--blocking", action="store_true")
    a = p.parse_args()
    stats = produce(a.out, a.backend, a.workers, a.seed, a.batch, a.batches,
                    read_skill(a.skill), not a.blocking, rank=a.rank, shards=a.shards)
    print(json.dumps({k: v for k, v in stats.items() if k != "events"}))
    if stats["accepted"] != stats["attempts"]:
        raise SystemExit("Not all layouts passed. Inspect report.json.")
