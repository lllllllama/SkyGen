import asyncio
import base64
import json
import time
import unittest
from aiohttp import web
from skygen.bench import loopback, run, sse
from skygen.gateway import Gateway
from skygen.protocol import Event, Rejected, STEPS, messages, validate
from skygen.review import ReviewLane

OBS = Event("place_block", "lift", "slip")
DEC = '{"decision":"replan"}'
PLAN = dict(steps=list(STEPS), arm="auto", max_retries=1, approach_mm=90)


class Structure(unittest.TestCase):
    def test_incomplete_or_excess(self):
        for text in [DEC[:-1], DEC + DEC, '{"decision":"continue","decision":"replan"}',
                     '{"decision":"review","call":"run"}', '{"decision":"success"}', '[]']:
            with self.assertRaises(Rejected):
                validate("review", text)

    def test_plan(self):
        self.assertEqual(PLAN, validate("plan", json.dumps(PLAN)))
        for change in [dict(steps=STEPS[:-1]), dict(approach_mm=-10), dict(max_retries=True),
                       dict(max_retries=5), dict(arm="other"), dict(code="skip")]:
            with self.assertRaises(Rejected):
                validate("plan", json.dumps(PLAN | change))

    def test_egress(self):
        with self.assertRaises(Rejected):
            Event("arbitrary text", "carry", "slip")
        content = messages("review", OBS, True)[1]["content"]
        self.assertNotIn("slip", content[0]["text"])
        self.assertNotEqual(content[1], content[2])
        for p in content[1:]:
            data = base64.b64decode(p["image_url"]["url"].split(",")[1])
            self.assertTrue(data.startswith(b"\x89PNG"))

    def test_boundaries(self):
        bad = ["http://example.org/v1", "https://a@host/v1", "https://host/v1?token=test"]
        for s in bad:
            with self.assertRaises(Rejected):
                Gateway(s, "mock", key="unit")
        with self.assertRaises(Rejected):
            Gateway("http://127.0.0.1:5000", "mock", key="unit", mock=True)
        with self.assertRaises(Rejected):
            Gateway("https://example.org/v1", "mock", mock=True)
        for kwargs in [dict(output_cap=1025), dict(output_cap=True), dict(token_parameter="extra")]:
            with self.assertRaises(Rejected):
                Gateway("http://127.0.0.1:4000", "mock", mock=True, **kwargs)


class Api(unittest.IsolatedAsyncioTestCase):
    async def test_http_payload(self):
        received = []
        async def handler(req):
            received.append((req.headers.get("Authorization"), await req.json()))
            c = dict(finish_reason="stop", message={"content": json.dumps(PLAN)})
            return web.json_response({"choices": [c]})
        async with loopback(handler) as base:
            async with Gateway(base, "test", mock=True, stream=False) as api:
                self.assertEqual(await api.ask("plan", OBS), PLAN)
                with self.assertRaises(Rejected):
                    await api.ask("plan", OBS)
        self.assertEqual(len(received), 1)
        auth, body = received[0]
        self.assertIsNone(auth)
        self.assertFalse(body["stream"])

    async def test_limited(self):
        for status in [429, 401, 503, 302]:
            async def handler(req):
                return web.Response(status=status, text="opaque detail",
                                    headers={"Retry-After": "10", "Location": "/wrong"})
            async with loopback(handler) as base:
                async with Gateway(base, "test", mock=True, max_calls=5) as api:
                    with self.assertRaisesRegex(Rejected, f"^Provider HTTP {status}$"):
                        await api.ask("review", OBS)
                    if status == 429:
                        with self.assertRaisesRegex(Rejected, "cooldown"):
                            await api.ask("review", OBS)
                    self.assertEqual(api.sent, 1)

    async def test_bad_stream(self):
        data = sse(DEC).text
        for wire in [data.split("data: [DONE]")[0], data.replace('"stop"', 'null'),
                     data.replace('"stop"', '"length"'), 'data: {"error":{}}\n\n', data.replace("data: [DONE]", 'data: {"error":{}}')]:
            async def handler(req):
                return web.Response(text=wire, content_type="text/event-stream")
            async with loopback(handler) as base:
                async with Gateway(base, "mock", mock=True) as api:
                    with self.assertRaises(Rejected):
                        await api.ask("review", OBS)

    async def test_realistic_stream(self):
        seen = []
        async def handler(req):
            seen.append(await req.json())
            usage = {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14}
            msg = json.dumps({"choices": [], "usage": usage})
            body = sse(DEC).text.replace("data: [DONE]", f"data: {msg}\n\ndata: [DONE]").encode()
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            for i in range(0, len(body), 7):
                await resp.write(body[i:i+7])
                await asyncio.sleep(0)
            await resp.write_eof()
            return resp
        async with loopback(handler) as base:
            async with Gateway(base, "mock", mock=True, output_cap=320,
                               token_parameter="max_completion_tokens") as api:
                self.assertEqual(await api.ask("review", OBS, images=True), {"decision":"replan"})
                self.assertEqual(api.reported_tokens["total_tokens"], 14)
                self.assertEqual(api.with_usage, 1)
        self.assertEqual(seen[0]["max_completion_tokens"], 320)
        self.assertNotIn("max_tokens", seen[0])
        self.assertNotIn("slip", str(seen[0]["messages"][1]["content"][0]))

    async def test_timeout(self):
        async def handler(req):
            await asyncio.sleep(.1)
            return sse(DEC)
        async with loopback(handler) as base:
            async with Gateway(base, "mock", mock=True, timeout=.03) as api:
                with self.assertRaises(Rejected):
                    await api.ask("review", OBS, deadline=time.monotonic() - 1)
                self.assertEqual(api.sent, 0)
                with self.assertRaises(Rejected):
                    await api.ask("review", OBS)
                self.assertEqual(api.sent, 1)

    async def test_heartbeat_and_expiry(self):
        async def handler(req):
            return sse(DEC)
        async with loopback(handler) as base:
            async with Gateway(base, "mock", mock=True, max_calls=4, rpm=2) as api:
                lane = ReviewLane(api, max_age=2, heartbeat=5)
                lane.observe(0, OBS)
                await lane.worker
                self.assertEqual(lane.latest(), "replan")
                self.assertFalse(lane.observe(3, OBS))
                self.assertEqual(lane.latest(), "unknown")
                self.assertTrue(lane.observe(5, OBS))
                await lane.worker
                self.assertTrue(lane.observe(6, OBS, contact=True))
                await lane.worker
                self.assertEqual(lane.latest(), "unknown")
                self.assertEqual(api.sent, 2)
                await lane.close()

    async def test_two_slots_and_reset(self):
        blocked, release = asyncio.Event(), asyncio.Event()
        async def handler(req):
            if not blocked.is_set():
                blocked.set()
                await release.wait()
            return sse(DEC)
        async with loopback(handler) as base:
            async with Gateway(base, "mock", mock=True, max_calls=4, concurrency=2) as api:
                a, b = ReviewLane(api, seconds=3), ReviewLane(api, seconds=3)
                try:
                    a.observe(6, OBS)
                    await asyncio.wait_for(blocked.wait(), 1)
                    b.observe(2, OBS)
                    await asyncio.wait_for(b.worker, 1)
                    self.assertEqual(b.latest(), "replan")
                    self.assertEqual(a.latest(), "unknown")
                    a.invalidate(new_episode=True)
                    release.set()
                    await a.worker
                    self.assertEqual(a.latest(), "unknown")
                    self.assertEqual(a.dropped, 1)
                    a.observe(0, OBS)
                    a.observe(1, OBS, changed=True)
                    await a.worker
                    self.assertEqual(a.latest(), "replan")
                    self.assertEqual(a.dropped, 2)
                    self.assertEqual(api.sent, 3)
                finally:
                    release.set()
                    await a.close()
                    await b.close()

    async def test_bench(self):
        self.assertTrue((await run(8, 1, [1, 4]))["all_match"])
