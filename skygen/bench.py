"""Loopback scheduling only. No external URL, credentials, model, robot or GPU."""
import argparse
import asyncio
from contextlib import asynccontextmanager
import hashlib
import json
import math
from pathlib import Path
import time

from aiohttp import web

from .gateway import Gateway
from .protocol import Event, CUES, PHASES, TASKS, Rejected


@asynccontextmanager
async def loopback(handler):
    app = web.Application(client_max_size=16384)
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0, backlog=512)
        await site.start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
    finally:
        await runner.cleanup()


def sse(text):
    body = ": keepalive\n\n"
    for piece, end in [(text[:7], None), (text[7:], "stop")]:
        c = {"index": 0, "delta": {"content": piece}, "finish_reason": end}
        body += "data: " + json.dumps({"choices": [c]}) + "\n\n"
    return web.Response(text=body + "data: [DONE]\n\n", content_type="text/event-stream")


def event(i):
    return Event(TASKS[(i // 12) % 2], PHASES[(i // 3) % 4], CUES[i % 3])


async def measure(base, n, width):
    ids = iter(range(n))
    samples, durations = [None] * n, []
    async with Gateway(base, "mock", mock=True, concurrency=width, max_calls=n, rpm=n,
                       timeout=10) as api:
        async def consume():
            for i in ids:
                t0 = time.perf_counter()
                try:
                    samples[i] = (await api.ask("review", event(i)))["decision"]
                except Rejected:
                    samples[i] = "rejected"
                durations.append((time.perf_counter() - t0) * 1000)

        start = time.perf_counter()
        await asyncio.gather(*(consume() for _ in range(width)))
        wall = time.perf_counter() - start
    durations.sort()
    correct = sum(x == ("continue", "replan", "review")[i % 3] for i, x in enumerate(samples))
    return dict(concurrency=width, sent=api.sent, correct=correct, wall_s=round(wall, 4),
                valid_per_s=round(correct / wall, 3),
                call_p95_ms=round(durations[math.ceil(.95 * n) - 1], 2),
                decision_hash=hashlib.sha256(json.dumps(samples).encode()).hexdigest())


async def run(n, delay_ms, widths):
    async def scripted(req):
        if "Authorization" in req.headers:
            raise web.HTTPBadRequest()
        data = await req.json()
        cue = json.loads(data["messages"][1]["content"])["cue"]
        await asyncio.sleep(delay_ms / 1000)
        d = dict(stable="continue", slip="replan", occluded="review")[cue]
        return sse(json.dumps({"decision": d}))

    rows = []
    async with loopback(scripted) as base:
        for width in widths:
            row = await measure(base, n, width)
            rows.append(row)
            baseline = rows[0]["valid_per_s"]
            row["ratio"] = round(row["valid_per_s"] / baseline, 2) if baseline else None
            print(json.dumps(row), flush=True)
    passed = all(r["correct"] == n == r["sent"] and r["decision_hash"] == rows[0]["decision_hash"]
                 for r in rows)
    return dict(scope="loopback scripted HTTP, not VLA throughput", requests_per_level=n,
                imposed_delay_ms=delay_ms, all_match=passed, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=96)
    p.add_argument("--delay-ms", type=int, default=20)
    p.add_argument("--widths", nargs="+", type=int, default=[1, 8, 32])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if (a.widths[0] != 1 or min(a.widths) < 1 or max(a.widths) > min(256, a.n)
            or not 0 <= a.delay_ms <= 2000 or a.n > 100000):
        p.error("Use a serial baseline first, bounded delay, and concurrency up to min(n, 256)")
    report = asyncio.run(run(a.n, a.delay_ms, a.widths))
    if a.out:
        with a.out.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    if not report["all_match"]:
        raise SystemExit(1)
