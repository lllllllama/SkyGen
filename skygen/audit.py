"""Naive process baseline and independent, uninterrupted command replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .generate import run, verify
from .stack import Pool, SUBSTEPS, judge


def baseline(root, ref, workers):
    if ref["attempts"] % (ref["batch"] * workers):
        raise ValueError("Need a whole number of batches per process")
    count = ref["attempts"] // workers
    start = perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        jobs = [pool.submit(run, root/f"worker-{i:03d}", 1, ref["first_seed"]+i*count,
                            count, ref["batch"], ref["skill"], False) for i in range(workers)]
        results = [job.result() for job in jobs]
    seconds = perf_counter()-start
    accepted = sum(row["accepted"] for row in results)
    return dict(processes=workers, seconds=seconds, accepted=accepted, eps=accepted/seconds)


def replay(root, source, workers):
    pool = Pool(workers)
    n, solved, matches, mm, deg = 0, 0, 0, 0., 0.
    verified = set()
    try:
        for path in sorted(source.glob("part-*.npz")):
            with np.load(path, allow_pickle=False) as data:
                batch = dict(data)
            if root is not None:
                refs = list(root.glob("worker-*/"+path.name))
                if len(refs) != 1:
                    raise ValueError("Unpaired shard")
                with np.load(refs[0], allow_pickle=False) as other:
                    if any(not np.array_equal(other[k], a) for k, a in batch.items()):
                        raise ValueError("Baseline produced different samples")
            q = batch["state"]
            initial = np.zeros((len(q), pool.size))
            initial[:, 1:1+pool.model.nq] = q[:, 0]
            # No state injection between phases and no calls to the expert.
            states, _ = pool.engine.rollout(pool.model, pool.data, initial,
                                           control=batch["command"].repeat(SUBSTEPS, axis=1))
            full = np.concatenate([initial[:, None], states[:, SUBSTEPS-1::SUBSTEPS]], axis=1)
            actual = full[:, :, 1:1+pool.model.nq]
            for i, seed in enumerate(batch["seed"]):
                key = verify({k: val[i] for k, val in batch.items()}, int(seed))
                if key in verified:
                    raise ValueError("Duplicate layout")
                verified.add(key)
                n += 1
                solved += judge(actual[i], full[i, :, 1+pool.model.nq:]) == "ok"
                err_pos, err_ang = 0., 0.
                for k in (5, 12):
                    err_pos = max(err_pos, np.linalg.norm(q[i, :, k:k+3] -
                                  actual[i, :, k:k+3], axis=1).max()*1000)
                    a = q[i, :, k+3:k+7]
                    b = actual[i, :, k+3:k+7]
                    cos = np.abs((a*b).sum(axis=1))/(np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
                    err_ang = max(err_ang, np.degrees(2*np.arccos(cos.clip(0, 1))).max())
                mm, deg = max(mm, err_pos), max(deg, err_ang)
                matches += int(err_pos <= 1 and err_ang <= 1)
    finally:
        pool.close()
    return dict(samples=n, success=solved, within_1mm_1deg=matches,
                max_block_error_mm=float(mm), max_block_error_degrees=float(deg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    ref = json.loads((args.run/"report.json").read_text())
    workers = ref["runs"]["parallel"]["threads"]
    args.out.mkdir(parents=True, exist_ok=False)
    report = {}
    if not args.replay_only:
        report["naive"] = baseline(args.out, ref, workers)
    report["replay"] = replay(None if args.replay_only else args.out, args.run/"parallel", workers)
    print(json.dumps(report))
    (args.out/"audit.json").write_text(json.dumps(report, indent=2)+"\n")
    checks = report["replay"]
    if not (checks["samples"] == checks["success"] == checks["within_1mm_1deg"]
            == ref["runs"]["parallel"]["accepted"] > 0):
        raise SystemExit("Incomplete or inconsistent replay")
