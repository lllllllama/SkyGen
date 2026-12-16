"""Bounded Chat Completions transport. A complete reply is advisory only."""
import asyncio
from collections import deque
import math
import re
import time
from urllib.parse import urlsplit

import aiohttp

from .protocol import Rejected, messages, decode, validate

LIMIT = 128 * 1024


def endpoint(base, mock):
    u = urlsplit(base)
    if u.username is not None or u.password is not None or u.query or u.fragment or not u.hostname:
        raise Rejected("Invalid base URL")
    if mock:
        if u.scheme != "http" or u.hostname != "127.0.0.1" or not u.port:
            raise Rejected("Mock must be loopback")
    elif u.scheme != "https":
        raise Rejected("Use HTTPS for provider calls")
    return base.rstrip("/") + "/chat/completions"


def choice(obj):
    if not isinstance(obj, dict) or "error" in obj:
        raise Rejected("Provider reported an error")
    choices = obj.get("choices")
    if choices == [] and "usage" in obj:
        return None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise Rejected("Expected a single choice")
    c = choices[0]
    if c.get("index", 0) != 0 or c.get("finish_reason") not in (None, "stop"):
        raise Rejected("Unusable finish reason")
    return c


def part(d):
    if not isinstance(d, dict) or d.get("refusal") or d.get("tool_calls") or d.get("function_call"):
        raise Rejected("Unexpected tool call or refusal")
    v = d.get("content")
    if v is not None and not isinstance(v, str):
        raise Rejected("Expected text")
    return v or ""


def note_usage(obj, usage):
    if not isinstance(obj, dict) or not isinstance(obj.get("usage"), dict):
        return
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        n = obj["usage"].get(k)
        if type(n) is int and n >= 0:
            usage[k] = n


async def read_response(resp, usage):
    if resp.content_type == "application/json":
        raw = bytearray()
        async for buf in resp.content.iter_chunked(8192):
            raw.extend(buf)
            if len(raw) > LIMIT:
                raise Rejected("Oversized JSON")
        obj = decode(raw)
        note_usage(obj, usage)
        c = choice(obj)
        if not c or c.get("finish_reason") != "stop":
            raise Rejected("Incomplete answer")
        return part(c.get("message"))
    if resp.content_type != "text/event-stream":
        raise Rejected("Bad content type")
    parts, stopped, size = [], False, 0
    async for line in resp.content:
        size += len(line)
        if size > LIMIT:
            raise Rejected("Oversized stream")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise Rejected("Expected a single data line per chunk")
        data = line[5:].strip()
        if data == b"[DONE]":
            if not stopped:
                raise Rejected("Missing finish reason")
            return "".join(parts)
        obj = decode(data)
        note_usage(obj, usage)
        c = choice(obj)
        if c is None:
            continue
        if stopped:
            raise Rejected("Unexpected content after finish")
        parts.append(part(c.get("delta", {})))
        stopped = c.get("finish_reason") == "stop"
    raise Rejected("Stream closed before DONE")


class Gateway:
    """One event loop per instance. Limits apply across all consumers of this instance."""

    def __init__(self, base, model, *, key=None, concurrency=4, max_calls=1, rpm=30,
                 timeout=15.0, stream=True, mock=False, token_parameter="max_tokens", output_cap=None):
        self.url = endpoint(base, mock)
        if not re.fullmatch(r"[A-Za-z0-9_.:/@-]{1,160}", model):
            raise Rejected("Invalid model identifier")
        if (mock and key is not None) or (not mock and (not key or not key.isprintable())):
            raise Rejected("Credential configuration rejected")
        if not (1 <= concurrency <= 256 and max_calls >= 1 and rpm >= 1
                and math.isfinite(timeout) and timeout > 0):
            raise Rejected("Invalid limits")
        self.model, self.stream, self.timeout = model, stream, timeout
        if token_parameter not in ("max_tokens", "max_completion_tokens"):
            raise Rejected("Invalid token parameter")
        if output_cap is not None and (type(output_cap) is not int or not 1 <= output_cap <= 1024):
            raise Rejected("Invalid token ceiling")
        self.token_parameter, self.output_cap = token_parameter, output_cap
        self.reported_tokens = {}
        self.with_usage = 0
        self.key = key
        self.limit = concurrency
        self.sem = asyncio.Semaphore(concurrency)
        self.max_calls, self.rpm = max_calls, rpm
        self.sent, self.starts, self.blocked_until = 0, deque(), 0.0

    async def __aenter__(self):
        self.http = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=self.limit),
                                          trust_env=False, cookie_jar=aiohttp.DummyCookieJar())
        return self

    async def __aexit__(self, *args):
        await self.http.close()

    def reserve(self):
        now = time.monotonic()
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        if self.sent >= self.max_calls or len(self.starts) >= self.rpm or now < self.blocked_until:
            raise Rejected("Budget, rate limit or cooldown reached")
        self.starts.append(now)
        self.sent += 1

    async def ask(self, kind, event, *, images=False, deadline=None):
        end = time.monotonic() + self.timeout
        if deadline is not None:
            if not math.isfinite(deadline):
                raise Rejected("Invalid deadline")
            end = min(end, deadline)
        if end <= time.monotonic():
            raise Rejected("Expired before queue")
        try:
            async with asyncio.timeout(end - time.monotonic()), self.sem:
                payload = dict(model=self.model, messages=messages(kind, event, images),
                               stream=self.stream)
                payload[self.token_parameter] = self.output_cap or (256 if kind == "plan" else 64)
                headers = {"Authorization": "Bearer " + self.key} if self.key else {}
                if time.monotonic() >= end:
                    raise Rejected("Expired before dispatch")
                self.reserve()
                async with self.http.post(self.url, json=payload, headers=headers,
                                          allow_redirects=False) as resp:
                    if resp.status == 429:
                        seconds = resp.headers.get("Retry-After", "")
                        wait = int(seconds) if re.fullmatch("[0-9]{1,9}", seconds) else 60
                        self.blocked_until = max(self.blocked_until, time.monotonic() + max(1, wait))
                    if resp.status != 200:
                        raise Rejected(f"Provider HTTP {resp.status}")
                    usage = {}
                    try:
                        answer = await read_response(resp, usage)
                    finally:
                        if usage:
                            self.with_usage += 1
                            for name, value in usage.items():
                                self.reported_tokens[name] = self.reported_tokens.get(name, 0) + value
                    result = validate(kind, answer)
                    if time.monotonic() >= end:
                        raise Rejected("Expired reply")
                    return result
        except Rejected:
            raise
        except (TimeoutError, aiohttp.ClientError, OSError, ValueError):
            raise Rejected("Transport failed or deadline exceeded") from None
