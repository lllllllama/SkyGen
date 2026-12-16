"""Explicitly opt in to a single paid request with a synthetic example."""
import argparse
import asyncio
import json
import os
import sys

from .gateway import Gateway
from .protocol import Event, Rejected, CUES, TASKS, messages


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["plan", "review"])
    p.add_argument("--task", choices=TASKS, default=TASKS[0])
    p.add_argument("--cue", choices=CUES, default="slip")
    p.add_argument("--images", action="store_true", help="Two synthetic frames for review")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--token-parameter", choices=["max_tokens", "max_completion_tokens"],
                   default="max_tokens")
    p.add_argument("--output-cap", type=int, choices=range(1, 1025), metavar="1..1024")
    p.add_argument("--ask-key", action="store_true", help="Use a one-time masked desktop dialog")
    p.add_argument("--live", action="store_true", help="Allow one potentially billable external request")
    a = p.parse_args()
    event = Event(a.task, "lift", a.cue)
    if not a.live:
        print(json.dumps({"sent": False, "messages": messages(a.kind, event, a.images)}, indent=2))
        return
    base, model = os.environ["SKYGEN_BASE_URL"], os.environ["SKYGEN_MODEL"]
    if a.ask_key:
        from tkinter import Tk, simpledialog
        from urllib.parse import urlsplit
        root = Tk()
        root.withdraw()
        try:
            host = urlsplit(base).hostname
            key = simpledialog.askstring("SkyGen", f"One API call to {host} with {model}\nAPI key",
                                         show="*", parent=root)
        finally:
            root.destroy()
        if not key:
            raise SystemExit("Cancelled.")
        key = key.strip()
    else:
        key = os.environ["SKYGEN_API_KEY"]
    async with Gateway(base, model, key=key, stream=not a.no_stream, timeout=35,
                       output_cap=a.output_cap, token_parameter=a.token_parameter) as api:
        print(json.dumps(await api.ask(a.kind, event, images=a.images), sort_keys=True))
        print(json.dumps({"reported_tokens": api.reported_tokens or None}), file=sys.stderr)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (Rejected, KeyError, ValueError):
        raise SystemExit("Request rejected. Check configuration, provider capability and budget.") from None
