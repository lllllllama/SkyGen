"""Bounded asynchronous JPEG capture for an existing synchronous three-camera rig."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import perf_counter

import numpy as np
from PIL import Image

VIEWS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def jpeg(rgb, quality=95):
    stream = BytesIO()
    Image.fromarray(rgb).save(stream, "JPEG", quality=quality)
    return stream.getvalue()


def snapshot(frame):
    """Detach reused simulator buffers before the next physics step."""
    if set(frame) != set(VIEWS):
        raise ValueError("A synchronized set of three cameras is required")
    result = {}
    for name in VIEWS:
        item = frame[name]
        rgb = np.asarray(item["color"])
        if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4) or rgb.dtype != np.uint8:
            raise ValueError("Expected uint8 RGB or RGBA")
        k = np.array(item["intrinsic_matrix"], dtype=np.float64, copy=True)
        e = np.array(item["extrinsic_matrix"], dtype=np.float64, copy=True)
        if k.size != 9 or e.size not in (12, 16) or not np.isfinite(k).all() or not np.isfinite(e).all():
            raise ValueError("Invalid calibration")
        result[name] = (rgb[:, :, :3].copy(order="C"), k, e)
    return result


def _encode_view(batch, name, quality, encode):
    result = []
    for frame in batch:
        image, k, e = frame[name]
        result.append(dict(colors=encode(image, quality), intrinsic_matrix=k,
                           extrinsic_matrix=e, shape=np.asarray(image.shape, dtype=np.int64)))
    return result


class ThreeView:
    """Group ticks, fan out by camera, then commit ticks in submission order."""
    def __init__(self, sink, workers=3, batch=2, depth=2, quality=95, encode=jpeg):
        if not (1 <= workers <= 16 and 1 <= batch <= 16 and 1 <= depth <= 4 and 1 <= quality <= 100):
            raise ValueError("Invalid encoder settings")
        self.sink, self.quality, self.encode = sink, quality, encode
        self.batch, self.depth = batch, depth
        self.pool = ThreadPoolExecutor(workers)
        self.pending, self.staging = deque(), []
        self.submitted = self.committed = 0
        self.wait_s = 0.
        self.closed = False
        self.last_tick = None

    def submit(self, tick, views):
        if self.closed or (self.last_tick is not None and tick != self.last_tick + 1):
            raise ValueError("Encoder closed or nonconsecutive control tick")
        self.staging.append(snapshot(views))
        self.last_tick = tick
        self.submitted += 1
        if len(self.staging) == self.batch:
            try:
                self._send()
            except BaseException:
                self.abort()
                raise

    def _send(self):
        if len(self.pending) == self.depth:
            self._drain()
        items, self.staging = self.staging, []
        self.pending.append({name: self.pool.submit(_encode_view, items, name, self.quality, self.encode)
                             for name in VIEWS})

    def _drain(self):
        start = perf_counter()
        batch = {k: f.result() for k, f in self.pending.popleft().items()}
        self.wait_s += perf_counter()-start
        for j in range(len(batch[VIEWS[0]])):
            self.sink({name: batch[name][j] for name in VIEWS})
            self.committed += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            if self.staging:
                self._send()
            while self.pending:
                self._drain()
            if self.submitted != self.committed:
                raise RuntimeError("Incomplete capture")
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def abort(self):
        self.closed = True
        self.staging.clear()
        self.pending.clear()
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __exit__(self, *exc):
        if exc[0] is None:
            self.close()
        else:
            self.abort()


def tune(frames, *, repeats=3, quality=95):
    """Calibrate on a small sample of synchronized simulator observations."""
    from .tuning import choose

    sample = list(frames)
    if not sample:
        raise ValueError("Need at least one capture")
    reference = [{k: jpeg(v[0], quality) for k, v in snapshot(frame).items()}
                 for frame in sample]

    def measure(workers, batch):
        rows = []
        start = perf_counter()
        with ThreeView(rows.append, workers=workers, batch=batch, quality=quality) as pipe:
            for i, frame in enumerate(sample):
                pipe.submit(i, frame)
        elapsed = perf_counter() - start
        actual = [{k: v["colors"] for k, v in row.items()} for row in rows]
        return elapsed, len(rows), actual == reference

    return choose(measure, repeats=repeats, expected_frames=len(sample))
