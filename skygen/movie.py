"""Capture a fresh run as it writes data. Charts use completed readbacks only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
from time import perf_counter, sleep

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from .generate import read_skill, run
from .render import Camera
from .stack import ENDS, HZ, STEPS

W, H, FPS = 1440, 810, 24
BG, PANEL, EDGE = "#08101d", "#111e31", "#25374d"
MINT, BLUE, WHITE, MUTED = "#52f2c1", "#82aaff", "#f1f6ff", "#99adc7"


@lru_cache(None)
def font(size, bold=False):
    for pair in [("segoeui.ttf", "segoeuib.ttf"), ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
                 ("Arial.ttf", "Arial Bold.ttf")]:
        try:
            return ImageFont.truetype(pair[int(bold)], size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


class Board:
    def __init__(self, baseline):
        self.big, self.small = Camera(864, 486), Camera(288, 162)
        self.baseline = baseline
        self.total = baseline["attempts"]
        self.history = [(0, 0, 0)]
        self.tracks = []
        self.anchor = 0

    def close(self):
        self.big.close()
        self.small.close()

    def update(self, event, samples):
        self.history.append(event)
        if samples and (not self.tracks or event[0] - self.tracks[-1][0] >= STEPS/HZ):
            self.tracks.append((event[0], samples))
            self.anchor = event[0]

    def draw(self, t, done=False):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)

        def label(x, y, s, size=20, color=WHITE, bold=False, anchor="lm"):
            d.text((x, y), str(s), fill=color, font=font(size, bold), anchor=anchor)

        def pill(x, y, w, h, fill, radius=12):
            d.rounded_rectangle([x, y, x+w, y+h], radius, fill)

        # L1 parallel-chevron + verified node mark, 4x supersampled so the clip needs no external artwork.
        mark = Image.new("RGB", (192, 192), BG)
        md = ImageDraw.Draw(mark)
        for pts, col in [
            ([(24, 134), (96, 62), (168, 134)], "#475569"),
            ([(24, 92), (96, 20), (168, 92)], WHITE),
        ]:
            md.line(pts, col, width=22, joint="curve")
            for px, py in pts:
                md.ellipse([px - 11, py - 11, px + 11, py + 11], fill=col)
        md.ellipse([75, 134, 117, 176], fill=MINT)
        im.paste(mark.resize((48, 48), Image.Resampling.LANCZOS), (36, 21))
        wf = font(39, True)
        d.text((94, 45), "Sky", fill="#8fa3bf", font=wf, anchor="lm")
        sky_w = int(round(d.textlength("Sky", font=wf)))
        d.text((94 + sky_w, 45), "Gen", fill=WHITE, font=wf, anchor="lm")
        label(260, 49, "Skydive-inspired  /  Robot data generation", 23, MUTED)
        label(1404, 45, "STACK BLOCKS     /     MuJoCo    +    CPU", 20, WHITE, True, "rm")

        # One hero and three independent episodes from the latest selected shard.
        for i, (x, y, w, h) in enumerate([(36, 96, 864, 486), (36, 600, 280, 158),
                                           (328, 600, 280, 158), (620, 600, 280, 158)]):
            pill(x, y, w, h, PANEL)
            if not self.tracks:
                label(x+w//2, y+h//2, "Starting physics", 20, MUTED, False, "mm")
                continue
            anchor, samples = self.tracks[-1]
            seed, q = samples[i % len(samples)]
            k = min(STEPS, int((t-anchor)*HZ + i*45) % (STEPS+1))
            cam = self.small if i else self.big
            rgb = Image.fromarray(cam.frame(q[k]))
            if i:
                rgb = rgb.resize((w, h))
            mask = Image.new("L", (w, h))
            ImageDraw.Draw(mask).rounded_rectangle((0, 0, w-1, h-1), 14, 255)
            im.paste(rgb, (x, y), mask)
            pill(x+12, y+12, 107 if i else 180, 30 if i else 38, BG, 8)
            label(x+22, y+(26 if i else 30), f"#{seed}" if i else f"SEED   {seed}", 16 if i else 20, WHITE, True)
            if not i:
                phase = next((s for s, end in ENDS.items() if k < end), "done")
                pill(x+15, y+h-61, 371, 44, BG, 9)
                label(x+30, y+h-41, f"SIM   {k/HZ:04.2f} s    /    {phase.upper()}", 21, MINT, True)
                d.rectangle([x+17, y+h-12, x+w-17, y+h-9], EDGE)
                d.rectangle([x+17, y+h-12, x+17+(w-34)*k/STEPS, y+h-9], MINT)

        pill(922, 96, 482, 662, PANEL, 16)
        _, n, attempted = self.history[-1]
        rate = n/max(.001, t)
        serial = self.baseline["runs"]["serial"]
        d.ellipse([952, 126, 966, 140], MINT)
        label(980, 132, "COMPLETE" if done else "GENERATING", 20, MINT, True)
        label(1372, 132, f"{t:05.2f} s  WALL", 20, WHITE, True, "rm")
        label(951, 179, "Verified episodes", 23, MUTED)
        label(946, 244, f"{n:,}", 84, WHITE, True)
        label(1373, 261, f"/ {self.total:,}", 29, MUTED, True, "rm")
        pill(952, 305, 420, 10, EDGE, 5)
        if n:
            pill(952, 305, max(10, 420*n/self.total), 10, MINT, 5)
        label(952, 356, f"{rate:.1f}", 43, MINT, True)
        label(1194, 356, f"{rate/serial['eps']:.2f}×", 43, WHITE, True)
        label(952, 401, "episodes / sec", 19, MUTED)
        label(1194, 401, "vs. 1 thread", 19, MUTED)

        def chart(events, color):
            points = [(954, 584)]
            for at, count, _ in events:
                if at > t:
                    break
                px = 954 + 414*at/max(t, 1)
                points.extend([(px, points[-1][1]), (px, 584-141*count/self.total)])
            points.append((1368, points[-1][1]))
            d.line(points, color, width=4)
            px, py = points[-1]
            d.ellipse([px-5, py-5, px+5, py+5], color)
        for y in [443, 490, 537, 584]:
            d.line([954, y, 1368, y], EDGE, 2)
        chart(serial["events"], BLUE)
        chart(self.history, MINT)
        label(953, 615, f"{self.baseline['runs']['parallel']['threads']} threads", 20, MINT, True)
        label(1194, 615, "1 thread", 20, BLUE, True)
        d.line([952, 648, 1372, 648], EDGE, 2)
        label(952, 682, "Action labels", 21, MUTED)
        label(1372, 682, f"{n*STEPS:,}", 23, WHITE, True, "rm")
        label(952, 722, "Rejected", 21, MUTED)
        label(1372, 722, f"{attempted-n:,}", 23, WHITE, True, "rm")
        label(36, 783, "SAMPLE REPLAY    /    Simulation time", 17, MUTED, True)
        label(1404, 783, "1× WALL CLOCK    /    Physics + state I/O    /    RGB export excluded", 17, MUTED, True, "rm")
        return im


def capture(baseline, out, skill):
    ref = baseline["runs"]
    if not baseline.get("identical") or not ref["serial"]["eps"] or baseline["skill"] != skill:
        raise ValueError("Expected a matching verified baseline")
    out.mkdir(parents=True, exist_ok=False)
    board = Board(baseline)
    queue = SimpleQueue()

    def emit(mark, rows):
        queue.put((mark, [(s, r["state"].copy()) for s, r in rows[:4]]))

    ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-f", "rawvideo",
          "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
          "-an", "-c:v", "libx264", "-threads", "3", "-preset", "veryfast",
          "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out/"live.mp4")]
    try:
        with subprocess.Popen(ff, stdin=subprocess.PIPE) as proc, ThreadPoolExecutor(1) as jobs:
            start = perf_counter()
            task = jobs.submit(run, out/"parallel", ref["parallel"]["threads"], baseline["first_seed"],
                               baseline["attempts"], baseline["batch"], skill, False, emit)
            frame, previous = 0, None
            while True:
                done = task.done()
                try:
                    while True:
                        board.update(*queue.get_nowait())
                except Empty:
                    pass
                t = task.result()["seconds"] if done else perf_counter()-start
                if not done and t*FPS < frame:
                    sleep(.002)
                    continue
                image = board.draw(t, done)
                if done:
                    image.save(out/"last.png")
                raw = image.tobytes()
                # Fill gaps with the previous frame, never a future count.
                target = int(t*FPS + .999999)
                while frame < target:
                    proc.stdin.write(previous or raw)
                    frame += 1
                previous = raw
                if done:
                    for _ in range(FPS):
                        proc.stdin.write(raw)
                    break
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Video encoder failed")
    finally:
        board.close()
    result = task.result()
    if result["sha256"] != ref["serial"]["sha256"]:
        raise ValueError("Capture and serial trajectory content differ")
    result["relative_to_serial"] = result["eps"]/ref["serial"]["eps"]
    (out/"capture.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(f"Recorded {result['accepted']} episodes in {result['seconds']:.3f}s, "
          f"{result['relative_to_serial']:.2f}x including capture contention")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skill", type=Path, default=Path("examples/stack.json"))
    a = p.parse_args()
    capture(json.loads(a.baseline.read_text(encoding="utf-8")), a.out, read_skill(a.skill))
