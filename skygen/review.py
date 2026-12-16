"""Per-slot asynchronous evidence review. It never authorizes a robot action."""
import asyncio
import math
import time

from .protocol import Event, Rejected


class ReviewLane:
    """Instantiate per environment on a running asyncio loop. Share a Gateway."""

    def __init__(self, api, *, max_age=4, heartbeat=10, seconds=1.0, images=False):
        if not (max_age >= 0 and heartbeat > 0 and math.isfinite(seconds) and seconds > 0):
            raise ValueError("Invalid review limits")
        self.api, self.max_age, self.heartbeat = api, max_age, heartbeat
        self.seconds, self.images = seconds, images
        self.rev, self.tick, self.seq = 0, -1, 0
        self.last = self.pending = self.worker = self.result = None
        self.dropped = 0

    def invalidate(self, *, new_episode=False):
        """Call on a local guard, changed plan or reset, even if the HTTP task survives."""
        self.rev += 1
        self.last = self.pending = self.result = None
        if new_episode:
            self.tick = -1

    def observe(self, tick, event, *, changed=False, contact=False):
        if type(tick) is not int or tick <= self.tick or type(event) is not Event:
            raise ValueError("Need a new observation for this slot")
        self.tick = tick
        if (self.last and self.last[1] == event and not changed and not contact
                and tick - self.last[0] < self.heartbeat):
            return False
        self.seq += 1
        self.last, self.result = (tick, event), None
        # Replace at most one waiting observation. The recorder is independent.
        if self.pending is not None:
            self.dropped += 1
        self.pending = (self.rev, self.seq, tick, time.monotonic() + self.seconds, event)
        if self.worker is None or self.worker.done():
            self.worker = asyncio.create_task(self._drain())
        return True

    def _valid(self, rev, seq, t, deadline):
        return (rev == self.rev and seq == self.seq and self.tick - t <= self.max_age
                and time.monotonic() < deadline)

    async def _drain(self):
        while self.pending is not None:
            rev, seq, t, end, event = self.pending
            self.pending = None
            tag = (rev, seq, t, end)
            if not self._valid(*tag):
                self.dropped += 1
                continue
            try:
                data = await self.api.ask("review", event, images=self.images, deadline=end)
            except Rejected:
                self.dropped += 1
                continue
            if self._valid(*tag):
                self.result = (tag, data["decision"])
            else:
                self.dropped += 1

    def latest(self):
        if self.result and self._valid(*self.result[0]):
            return self.result[1]
        return "unknown"

    async def close(self):
        self.invalidate()
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.gather(self.worker, return_exceptions=True)
