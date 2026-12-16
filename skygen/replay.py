"""Sample primary and CPU recovery shards and independently replay their commands."""
import argparse
import json
from pathlib import Path

import numpy as np

from .generate import verify
from .stack import SUBSTEPS, Pool, judge


def compare(pool, data):
    """Continuous integration from the recorded initial state, without phase resets."""
    original = data["state"].astype(np.float64)
    count = len(original)
    for i, seed in enumerate(data["seed"]):
        verify({k: v[i] for k, v in data.items()}, int(seed))
    initial = np.zeros((count, pool.size))
    initial[:, 1:20] = original[:, 0]
    commands = data["command"].astype(np.float64).repeat(SUBSTEPS, axis=1)
    states, _ = pool.engine.rollout(pool.model, pool.data, initial, control=commands)
    full = np.concatenate([initial[:, None], states[:, SUBSTEPS-1::SUBSTEPS]], axis=1)
    if not np.isfinite(full).all():
        raise ValueError("Nonfinite replay")
    q, v = full[:, :, 1:20], full[:, :, 20:]
    mm, deg = np.zeros(count), np.zeros(count)
    for k in (5, 12):
        delta = q[:, :, k:k+3]-original[:, :, k:k+3]
        mm = np.maximum(mm, np.linalg.norm(delta, axis=2).max(1)*1000)
        a, b = q[:, :, k+3:k+7], original[:, :, k+3:k+7]
        cos = np.abs((a*b).sum(2))/(np.linalg.norm(a, axis=2)*np.linalg.norm(b, axis=2))
        deg = np.maximum(deg, np.degrees(2*np.arccos(cos.clip(0, 1))).max(1))
    return [dict(seed=int(s), success=judge(q[i], v[i]) == "ok",
                 max_mm=float(mm[i]), max_deg=float(deg[i]))
            for i, s in enumerate(data["seed"])]


def sample(roots, workers=4, seed=120516):
    rng = np.random.default_rng(seed)
    results = []
    pool = Pool(workers)
    try:
        for root in roots:
            report = json.loads((root/"report.json").read_text(encoding="utf-8"))
            for event in report["events"]:
                for name in event["files"]:
                    if name not in {f"{key}-{event['batch']:05d}.npz" for key in ("primary", "recovery")}:
                        raise ValueError("Unknown source shard")
                    backend = name.split("-")[0]
                    with np.load(root/name, allow_pickle=False) as f:
                        n = len(f["seed"])
                        count = min(8 if backend == "primary" else 2, n)
                        idx = rng.choice(n, size=count, replace=False)
                        data = {k: f[k][idx] for k in f.files}
                    for row in compare(pool, data):
                        results.append(dict(row, backend=backend))
    finally:
        pool.close()
    if not results or len({r["seed"] for r in results}) != len(results):
        raise ValueError("Empty or duplicate sample")
    return dict(samples=len(results), replay_ok=sum(r["success"] for r in results),
                within=sum(r["max_mm"] <= 1 and r["max_deg"] <= 1 for r in results),
                max_mm=max(r["max_mm"] for r in results), max_deg=max(r["max_deg"] for r in results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=120516)
    args = p.parse_args()
    stats = sample(args.roots, args.workers, args.seed)
    print(json.dumps(stats, indent=2))
    if stats["samples"] != stats["replay_ok"] or stats["samples"] != stats["within"]:
        raise SystemExit("Replay mismatch")
