"""Only finite public task templates and synthetic fixtures enter this prototype."""
from dataclasses import dataclass
import base64
import json
import struct
import zlib


class Rejected(ValueError):
    """The caller must treat the result as unavailable."""


CUES = ("stable", "slip", "occluded")
PHASES = ("approach", "lift", "carry", "release")
TASKS = ("place_block", "stack_blocks")
DECISIONS = ("continue", "replan", "review")
STEPS = ("locate", "approach", "grasp", "verify_grasp", "transfer", "release", "verify_release")


@dataclass(frozen=True)
class Event:
    task: str
    phase: str
    cue: str

    def __post_init__(self):
        for item, allowed in zip((self.task, self.phase, self.cue), (TASKS, PHASES, CUES)):
            if type(item) is not str or item not in allowed:
                raise Rejected("Unknown event field")


def _png(cue, frame):
    """64x48 synthetic sensor fixture. Never reads a camera, file or URL."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = bytearray()
    h = 21 + (frame * 10 if cue == "slip" else 0)
    for y in range(48):
        raw.append(0)
        for x in range(64):
            color = (235, 235, 235)
            if (18 <= x < 22 or 42 <= x < 46) and 6 <= y < 26:
                color = (30, 60, 120)
            if 24 <= x < 40 and h - 7 <= y < h + 7:
                color = (197, 54, 38)
            if frame and cue == "occluded" and 12 <= x < 51 and y > 8:
                color = (65, 65, 65)
            raw.extend(color)
    header = struct.pack(">IIBBBBB", 64, 48, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def messages(kind, event, images=False):
    if type(event) is not Event:
        raise Rejected("Expected an Event")
    event.__post_init__()
    fields = {"task": event.task}
    if kind == "review":
        prompt = ('Return only one JSON object with one key "decision". '
                  'For stable motion use "continue", for a slipped block use "replan", '
                  'for uncertainty or occlusion use "review". No code. No terminal verdict.')
        fields["phase"] = event.phase
        if not images:
            fields["cue"] = event.cue
    elif kind == "plan" and not images:
        prompt = ('Choose a bounded pick-and-place subskill for the task. Return only JSON '
                  'with keys "steps", "approach_mm", "max_retries" and "arm". Use steps '
                  + json.dumps(STEPS) + ' in that order. arm is "left", "right" or "auto". '
                  'Use an integer approach_mm from 60 to 140 and integer max_retries from 0 to 2. '
                  'Do not provide code or object coordinates.')
    else:
        raise Rejected("Unsupported operation")
    content = json.dumps(fields, sort_keys=True)
    if images:
        content = [{"type": "text", "text": content}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
                base64.b64encode(_png(event.cue, i)).decode("ascii")}} for i in (0, 1)]
    return [{"role": "system", "content": prompt}, {"role": "user", "content": content}]


def decode(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise Rejected("Duplicate JSON keys")
        return obj

    try:
        return json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        raise Rejected("Malformed JSON") from None


def validate(kind, text):
    obj = decode(text)
    if isinstance(obj, dict):
        if kind == "review" and set(obj) == {"decision"} and obj["decision"] in DECISIONS:
            return obj
        if kind == "plan" and set(obj) == {"arm", "approach_mm", "max_retries", "steps"}:
            h, n = obj["approach_mm"], obj["max_retries"]
            if (obj["arm"] in ("left", "right", "auto") and obj["steps"] == list(STEPS)
                    and type(h) is int and 60 <= h <= 140 and type(n) is int and 0 <= n <= 2):
                return obj
    raise Rejected("Rejected candidate schema")
