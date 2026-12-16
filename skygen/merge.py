"""Summarize completed independent shard reports using actual elapsed wall time."""
import argparse
from pathlib import Path
import json
import hashlib

import numpy as np
from .stack import layout


def summarize(reports):
    rows = sorted(reports, key=lambda r: r["rank"])
    if not rows or [r["rank"] for r in rows] != list(range(rows[0]["shards"])):
        raise ValueError("Missing or duplicate shard")
    common = ("shards", "batch", "batches", "workers", "backend", "skill", "hz", "steps",
              "scene_sha256", "overlap")
    first = rows[0]["first"]
    size = rows[0]["batch"]*rows[0]["batches"]
    seen = set()
    for i, r in enumerate(rows):
        if any(r[k] != rows[0][k] for k in common):
            raise ValueError("Different run settings")
        if (r["first"] != first+i*size or r["attempts"] != size or r["accepted"] != size
                or len(r["events"]) != r["batches"] or
                abs((r["ended_ns"]-r["started_ns"])/1e9 - r["total_s"]) > .05):
            raise ValueError("Incomplete shard, clock jump or unexpected seed range")
        primary = 0
        for j, e in enumerate(r["events"]):
            if (e["batch"] != j or e["first"] != r["first"]+j*r["batch"] or e["rejected"]
                    or e["primary"]+e["recovered"] != r["batch"] or not e["files"]):
                raise ValueError("Incomplete batch")
            primary += e["primary"]
        if primary != r["primary"]:
            raise ValueError("Incorrect primary count")
        keys = {layout(seed).astype(np.float32).tobytes()
                for seed in range(r["first"], r["first"]+size)}
        if len(keys) != size or not keys.isdisjoint(seen) or (
                hashlib.sha256(b"".join(sorted(keys))).hexdigest() != r["layout_digest"]):
            raise ValueError("Layout coverage mismatch")
        seen.update(keys)
    start = min(r["started_ns"] for r in rows)
    duration = (max(r["ended_ns"] for r in rows)-start)/1e9
    return dict(shards=len(rows), first=first, attempts=size*len(rows), accepted=len(seen),
                primary=sum(r["primary"] for r in rows), seconds=duration, eps=len(seen)/duration,
                start_spread_s=(max(r["started_ns"] for r in rows)-start)/1e9,
                worker_seconds=sum(r["total_s"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize([json.loads(p.read_text()) for p in args.reports]), indent=2))
