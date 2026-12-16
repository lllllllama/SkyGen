"""Replay validated states with a persistent camera and bounded, lossless NPZ writers."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import perf_counter
import zipfile

import mujoco as mj
import numpy as np

from .generate import verify
from .render import Camera
from .stack import STEPS


def write_episode(path, arrays, level):
    """Use NumPy-compatible ZIP members, with a tunable lossless deflate level."""
    start = perf_counter()
    temp = path.with_suffix(".partial.npz")
    if path.exists():
        raise FileExistsError(path)
    method = zipfile.ZIP_DEFLATED if level else zipfile.ZIP_STORED
    with zipfile.ZipFile(temp, "x", compression=method, compresslevel=level) as archive:
        for name, arr in arrays.items():
            with archive.open(name+".npy", "w") as member:
                np.lib.format.write_array(member, np.asarray(arr), allow_pickle=False)
    encoded = perf_counter()
    with np.load(temp, allow_pickle=False) as loaded:
        if set(loaded.files) != set(arrays) or any(
                not np.array_equal(loaded[k], value) for k, value in arrays.items()):
            raise ValueError("RGB or label readback mismatch")
    temp.replace(path)
    return dict(seed=int(arrays["seed"]), file=path.name, bytes=path.stat().st_size,
                encode_write_s=encoded-start, readback_s=perf_counter()-encoded)


def episodes(source, limit):
    if source.is_file():
        parts = [source]
    else:
        report = json.loads((source/"report.json").read_text(encoding="utf-8"))
        if report["accepted"] != report["attempts"]:
            raise ValueError("Incomplete source")
        parts = []
        for event in report["events"]:
            for name in event["files"]:
                if Path(name).name != name or not name.endswith(".npz"):
                    raise ValueError("Invalid shard name")
                parts.append(source/name)
    seen = set()
    for path in parts:
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        for i, seed in enumerate(data["seed"]):
            row = {k: val[i] for k, val in data.items()}
            verify(row, int(seed))
            key = row["state"][0, [5, 6, 12, 13]].astype(np.float32).tobytes()
            if key in seen:
                raise ValueError("Duplicate episode")
            seen.add(key)
            # A writer waiting on disk must not retain the entire state shard.
            yield {k: v.copy() for k, v in row.items()}
            if limit and len(seen) == limit:
                return
    if not seen or (limit and len(seen) < limit) or (
            source.is_dir() and not limit and len(seen) != report["accepted"]):
        raise ValueError("Missing episodes")


def export_batch(source, out, workers=3, limit=0, level=1):
    if not 1 <= workers <= 8 or not 0 <= level <= 9 or limit < 0:
        raise ValueError("Invalid worker count, level or limit")
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    cam = Camera(320, 240)
    initialized = perf_counter()
    pending, events = deque(), []
    render_s, wait_s = 0., 0.

    def drain():
        nonlocal wait_s
        tick = perf_counter()
        events.append(pending.popleft().result())
        wait_s += perf_counter()-tick

    try:
        with ThreadPoolExecutor(workers) as writers:
            for row in episodes(source, limit):
                if len(pending) == workers:
                    drain()
                tick = perf_counter()
                rgb = np.empty((STEPS, 240, 320, 3), dtype=np.uint8)
                for j, q in enumerate(row["state"][:-1]):
                    cam.data.qpos[:] = q
                    mj.mj_forward(cam.model, cam.data)
                    cam.renderer.update_scene(cam.data, camera="overview")
                    cam.renderer.render(out=rgb[j])
                render_s += perf_counter()-tick
                episode = dict(row, rgb=rgb, frame_index=np.arange(STEPS),
                               instruction="Stack the blue block on the orange block.")
                path = out/f"episode-{int(row['seed']):07d}.npz"
                pending.append(writers.submit(write_episode, path, episode, level))
                del episode, rgb
            while pending:
                drain()
    finally:
        cam.close()
    duration = perf_counter()-start
    result = dict(episodes=len(events), frames=STEPS*len(events), seconds=duration,
                  eps=len(events)/duration, startup_s=initialized-start, render_s=render_s,
                  writer_wait_s=wait_s, workers=workers, compression=level,
                  bytes=sum(e["bytes"] for e in events), events=events)
    (out/"report.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="One state shard or a completed skygen.stream run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--limit", type=int, default=0, help="Zero exports every verified episode")
    p.add_argument("--level", type=int, default=1, help="0 stores raw arrays, 1..9 lossless deflate")
    a = p.parse_args()
    result = export_batch(a.source, a.out, a.workers, a.limit, a.level)
    print(json.dumps({k: v for k, v in result.items() if k != "events"}))
