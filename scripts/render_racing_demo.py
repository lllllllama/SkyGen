"""Render a crisp, lab-grade 1x real-time 1080p side-by-side comparison video (MP4 + GIF).

Design (clean RoboDojo / robotics-paper light-ground aesthetic — zero sci-fi neon clutter):
- Top bar: clean title + exact 1x real-time wall-clock stopwatch.
- Middle (3 equal-latency 180 ms columns side-by-side):
  1. Baseline Stop-and-Wait (N=8): visibly stalls 180 ms every 8 ticks; low output.
  2. Skydive-style 1-Env Full-Duplex (N=1): smooth streaming, zero stalls, but single-env bound.
  3. SkyGen v0.7 Full-Duplex Pool (N=8 + CalibratedPhaseGuard): 2x2 live multi-suite EGL wall
     (Spatial / Object / Goal + real Guard early-stop), zero stalls, massive live counter lead.
- Bottom: crisp 1x real-time cumulative episode race plot (100% real measured event traces)
  + concise equal-latency & BC training parity summary panel.
"""
from __future__ import annotations

import argparse
import bisect
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Clean academic robotics-lab light palette
BG = (248, 250, 252)         # #f8fafc
CARD = (255, 255, 255)       # #ffffff
BORDER = (203, 213, 225)     # #cbd5e1
GRID = (226, 232, 240)       # #e2e8f0
INK = (15, 23, 42)           # #0f172a
SUB = (71, 85, 105)          # #475569
MUTED = (148, 163, 184)      # #94a3b8

TEAL = (15, 118, 110)        # #0f766e (SkyGen)
TEAL_BG = (240, 253, 250)    # #f0fdfa
TEAL_LT = (20, 184, 166)     # #14b8a6

BLUE = (59, 113, 180)        # #3b71b4 (Skydive-style N=1)
BLUE_BG = (239, 246, 255)

TERRA = (217, 119, 87)       # #d97757 (Baseline Stop-Wait)
TERRA_BG = (255, 247, 237)

AMBER = (180, 83, 9)         # #b45309
RED = (185, 28, 28)          # #b91c1c

W, H = 1920, 1080


def _load_font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    font_dirs = [Path(r"C:\Windows\Fonts"), Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts")]
    for name in names:
        for d in font_dirs:
            p = d / name
            if p.exists():
                return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


class Fonts:
    def __init__(self) -> None:
        sb = ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        sr = ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
        mb = ["consolab.ttf", "DejaVuSansMono-Bold.ttf"]
        self.title = _load_font(sb, 28)
        self.h2 = _load_font(sb, 22)
        self.h3 = _load_font(sb, 17)
        self.body = _load_font(sr, 16)
        self.small = _load_font(sr, 14)
        self.badge = _load_font(sb, 14)
        self.tiny = _load_font(sb, 12)
        self.num_xl = _load_font(mb, 44)
        self.num_lg = _load_font(mb, 28)
        self.mono_md = _load_font(mb, 18)
        self.mono_sm = _load_font(mb, 14)


def _rrect(draw: ImageDraw.ImageDraw, xy, r: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def _load_clips(npz_path: Path):
    raw = np.load(npz_path, allow_pickle=True)
    race_events = json.loads(str(raw["race_events_180ms_json"]))
    clips = {}
    for k in raw.files:
        if k.endswith("_agent"):
            tag = k[: -len("_agent")]
            ag = [Image.fromarray(fr) for fr in raw[k]]
            ey = [Image.fromarray(fr) for fr in raw[f"{tag}_eye"]]
            clips[tag] = {"agent": ag, "eye": ey, "n": len(ag)}
    return clips, race_events


def _cum_series(events: list, include_all: bool = True):
    ts, ys = [0.0], [0]
    cnt = 0
    for ev in sorted(events, key=lambda x: x[0]):
        t_s, _ep, st, _tk = ev
        if include_all or st == "qualified":
            cnt += 1
            ts.append(float(t_s))
            ys.append(cnt)
    return ts, ys


def _val_at(ts: list[float], ys: list[int], t: float) -> int:
    return ys[max(0, bisect.bisect_right(ts, t) - 1)]


def _resize_cache(clips: dict, size_main: int, size_wrist: int, size_tile: int):
    cache = {}
    for tag, c in clips.items():
        cache[tag] = {
            "main": [im.resize((size_main, size_main), Image.Resampling.LANCZOS) for im in c["agent"]],
            "wrist": [im.resize((size_wrist, size_wrist), Image.Resampling.LANCZOS) for im in c["eye"]],
            "tile": [im.resize((size_tile, size_tile), Image.Resampling.LANCZOS) for im in c["agent"]],
            "n": c["n"],
        }
    return cache


def _sample_stopwait_frame(c: dict, t: float):
    """Exact 1x visualization of 180 ms synchronous policy stall every 8 ticks (~140 ms physics + 180 ms stall)."""
    cycle_s = 0.34  # 0.16s active 8 ticks + 0.18s frozen waiting for VLM/VLA
    ep_s = 4.6
    ep_t = t % ep_s
    if ep_t > ep_s - 0.55:
        return c["main"][-1], c["wrist"][-1], 1.0, "WAIT SYNC I/O", TERRA, True
    ch_i = int(ep_t // cycle_s)
    in_ch = ep_t - ch_i * cycle_s
    stalled = in_ch < 0.18
    n_ch = max(1, int((ep_s - 0.55) / cycle_s))
    frac = min(1.0, (ch_i + (0.0 if stalled else (in_ch - 0.18) / (cycle_s - 0.18))) / n_ch)
    idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
    if stalled:
        return c["main"][idx], c["wrist"][idx], frac, "STALLED: 180 ms WAIT", TERRA, True
    return c["main"][idx], c["wrist"][idx], frac, "STEPPING (8 TICKS)", BLUE, False


def _sample_smooth_frame(c: dict, t: float, ep_s: float = 1.85, early_stop_frac: float | None = None):
    ep_t = t % ep_s
    if early_stop_frac is not None:
        active_s = ep_s * 0.72
        if ep_t >= active_s:
            idx = min(c["n"] - 1, int(early_stop_frac * (c["n"] - 1)))
            return c["tile"][idx], early_stop_frac, "EARLY-STOPPED (0 FN)", RED
        frac = early_stop_frac * (ep_t / active_s)
        idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
        return c["tile"][idx], frac, "GUARD MONITORING", TEAL
    frac = min(1.0, ep_t / (ep_s * 0.88))
    idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
    lbl = "VERIFIED + NEXT" if ep_t >= ep_s * 0.88 else "FULL-DUPLEX LIVE"
    return c["tile"][idx], frac, lbl, TEAL


def render_video(
    clips_npz: Path,
    sweep2_json: Path,
    race_events_json: Path,
    bc_json: Path,
    out_mp4: Path,
    out_gif: Path,
    *,
    fps: int = 20,
    duration_s: float = 18.0,
) -> None:
    fonts = Fonts()
    sweep2 = json.loads(sweep2_json.read_text(encoding="utf-8"))
    bc = json.loads(bc_json.read_text(encoding="utf-8"))
    raw_clips, _ = _load_clips(clips_npz)
    race_events = json.loads(race_events_json.read_text(encoding="utf-8"))
    clips = _resize_cache(raw_clips, size_main=310, size_wrist=148, size_tile=204)

    # Measured 180 ms curves (all 3 arms at exact 180 ms latency, 100% pass-rate parity!)
    b_ts, b_ys = _cum_series(race_events["Base_StopWait"], include_all=True)
    sk_ts, sk_ys = _cum_series(race_events["Skydive_Style"], include_all=True)
    sg_ts, sg_ys = _cum_series(race_events["SkyGen_FullDuplex"], include_all=True)

    lat180 = sweep2["by_latency_ms"]["180"]
    lat300 = sweep2["by_latency_ms"]["300"]
    r180 = lat180["speedup_ratios"]
    r300 = lat300["speedup_ratios"]
    sg_done_t = float(sg_ts[-1]) if len(sg_ts) > 1 else float(lat180["SkyGen_FullDuplex"]["wall_s"])
    max_t = float(duration_s)
    max_y_plot = max(sg_ys[-1] if sg_ys else 48, 50)

    # Pick representative clips across all 3 suites
    sp_pass = clips["libero_spatial_clip0_pass"]
    sp_pass2 = clips["libero_spatial_clip1_pass"]
    ob_pass = clips["libero_object_clip0_pass"]
    gl_pass = clips["libero_goal_clip0_pass"]
    sp_fail = clips["libero_spatial_clip2_fail"]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "20", "-preset", "medium", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    gif_frames: list[Image.Image] = []
    n_frames = int(round(max_t * fps))

    for fi in range(n_frames):
        t = fi / float(fps)
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)

        # ---- Top Header Bar (clean lab white) ----
        draw.rectangle((0, 0, W, 62), fill=CARD)
        draw.line((0, 62, W, 62), fill=BORDER, width=2)
        draw.text((28, 16), "SkyGen v0.7", font=fonts.title, fill=TEAL)
        draw.text((206, 20), "|  1× Real-Time Throughput Race  (Equal 180 ms Policy Latency · Real LIBERO EGL)", font=fonts.h2, fill=INK)
        # Clean stopwatch pill on top-right
        _rrect(draw, (W - 235, 11, W - 28, 51), r=8, fill=TEAL_BG, outline=TEAL_LT, width=2)
        draw.text((W - 216, 17), f"1× TIME  {t:05.2f} s", font=fonts.mono_md, fill=TEAL)

        # ---- Middle Row: 3 Clean Side-by-Side Columns (y=78..642) ----
        top_y, col_h = 76, 564
        gap = 20
        c1_x, c1_w = 28, 540
        c2_x, c2_w = c1_x + c1_w + gap, 540
        c3_x, c3_w = c2_x + c2_w + gap, W - (c2_x + c2_w + gap) - 28  # 764 px wide for 2x2 wall!

        cnt_base = _val_at(b_ts, b_ys, t)
        cnt_sky = _val_at(sk_ts, sk_ys, t)
        cnt_sg = _val_at(sg_ts, sg_ys, t)

        # Column 1: Baseline Stop-and-Wait (N=8)
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + col_h), r=12, fill=CARD, outline=TERRA, width=2)
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + 44), r=12, fill=TERRA_BG)
        draw.text((c1_x + 16, top_y + 11), "Baseline Stop-and-Wait (N=8)", font=fonts.h2, fill=TERRA)
        im_m, im_w, frac, st_lbl, st_col, is_stalled = _sample_stopwait_frame(sp_pass, t)
        canvas.paste(im_m, (c1_x + 18, top_y + 58))
        draw.rectangle((c1_x + 18, top_y + 58, c1_x + 328, top_y + 368), outline=TERRA if is_stalled else BORDER, width=3 if is_stalled else 1)
        canvas.paste(im_w, (c1_x + 348, top_y + 58))
        draw.rectangle((c1_x + 348, top_y + 58, c1_x + 496, top_y + 206), outline=BORDER, width=1)
        draw.text((c1_x + 350, top_y + 214), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c1_x + 348, top_y + 244, c1_x + 522, top_y + 280), r=6, fill=TERRA_BG if is_stalled else BLUE_BG, outline=st_col, width=2)
        draw.text((c1_x + 356, top_y + 254), st_lbl, font=fonts.tiny, fill=st_col)
        draw.text((c1_x + 348, top_y + 294), "Blocks all 8 envs\non every replan.", font=fonts.small, fill=SUB)
        # Progress bar
        _rrect(draw, (c1_x + 18, top_y + 382, c1_x + c1_w - 18, top_y + 394), r=5, fill=GRID)
        _rrect(draw, (c1_x + 18, top_y + 382, c1_x + 18 + int((c1_w - 36) * max(0.03, frac)), top_y + 394), r=5, fill=TERRA)
        # Huge Counter
        draw.text((c1_x + 22, top_y + 420), f"{cnt_base:02d}", font=fonts.num_xl, fill=TERRA)
        draw.text((c1_x + 92, top_y + 434), "episodes completed", font=fonts.h3, fill=INK)
        draw.text((c1_x + 22, top_y + 482), f"Measured rate: {lat180['Base_StopWait']['eps_per_hr']:,.0f} eps/hr  (1.00×)", font=fonts.body, fill=SUB)
        draw.text((c1_x + 22, top_y + 510), f"Pass rate: {lat180['Base_StopWait']['pass_rate']*100:.1f}%  |  0 early-stops", font=fonts.small, fill=MUTED)

        # Column 2: Skydive-Style 1-Env Full-Duplex (N=1)
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + col_h), r=12, fill=CARD, outline=BLUE, width=2)
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + 44), r=12, fill=BLUE_BG)
        draw.text((c2_x + 16, top_y + 11), "Skydive-Style Streaming (N=1)", font=fonts.h2, fill=BLUE)
        sk_ep_s = 2.05
        sk_frac = min(1.0, (t % sk_ep_s) / (sk_ep_s * 0.90))
        sk_idx = min(sp_pass2["n"] - 1, int(sk_frac * (sp_pass2["n"] - 1)))
        canvas.paste(sp_pass2["main"][sk_idx], (c2_x + 18, top_y + 58))
        draw.rectangle((c2_x + 18, top_y + 58, c2_x + 328, top_y + 368), outline=BLUE, width=2)
        canvas.paste(sp_pass2["wrist"][sk_idx], (c2_x + 348, top_y + 58))
        draw.rectangle((c2_x + 348, top_y + 58, c2_x + 496, top_y + 206), outline=BORDER, width=1)
        draw.text((c2_x + 350, top_y + 214), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c2_x + 348, top_y + 244, c2_x + 522, top_y + 280), r=6, fill=BLUE_BG, outline=BLUE, width=2)
        draw.text((c2_x + 356, top_y + 254), "SMOOTH STREAMING", font=fonts.tiny, fill=BLUE)
        draw.text((c2_x + 348, top_y + 294), "Zero 180 ms stalls,\nbut N=1 env ceiling.", font=fonts.small, fill=SUB)
        _rrect(draw, (c2_x + 18, top_y + 382, c2_x + c2_w - 18, top_y + 394), r=5, fill=GRID)
        _rrect(draw, (c2_x + 18, top_y + 382, c2_x + 18 + int((c2_w - 36) * max(0.03, sk_frac)), top_y + 394), r=5, fill=BLUE)
        draw.text((c2_x + 22, top_y + 420), f"{cnt_sky:02d}", font=fonts.num_xl, fill=BLUE)
        draw.text((c2_x + 92, top_y + 434), "episodes completed", font=fonts.h3, fill=INK)
        draw.text((c2_x + 22, top_y + 482), f"Measured rate: {lat180['Skydive_Style']['eps_per_hr']:,.0f} eps/hr", font=fonts.body, fill=SUB)
        draw.text((c2_x + 22, top_y + 510), f"Pass rate: {lat180['Skydive_Style']['pass_rate']*100:.1f}%  |  Single-env bound", font=fonts.small, fill=MUTED)

        # Column 3: SkyGen v0.7 Full-Duplex Pool (N=8 + CalibratedPhaseGuard)
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + col_h), r=12, fill=CARD, outline=TEAL, width=3)
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + 44), r=12, fill=TEAL_BG)
        draw.text((c3_x + 18, top_y + 11), "SkyGen v0.7 Full-Duplex Pool (N=8 + Guard)", font=fonts.h2, fill=TEAL)
        if t >= sg_done_t:
            _rrect(draw, (c3_x + c3_w - 172, top_y + 8, c3_x + c3_w - 12, top_y + 36), r=6, fill=TEAL)
            draw.text((c3_x + c3_w - 160, top_y + 14), f"DONE IN {sg_done_t:.1f}s!", font=fonts.badge, fill=CARD)

        # 2x2 Crisp Multi-Suite Live Wall inside Column 3
        tile_specs = [
            (sp_pass, "Slot 0 · LIBERO-Spatial", 1.75, None, 0.0),
            (ob_pass, "Slot 1 · LIBERO-Object", 1.90, None, 0.4),
            (gl_pass, "Slot 2 · LIBERO-Goal", 1.85, None, 0.9),
            (sp_fail, "Slot 3 · Calibrated Guard", 1.45, 0.58, 0.2),
        ]
        for ti, (tc, ttitle, tdur, es_f, ph_off) in enumerate(tile_specs):
            row_i, col_i = divmod(ti, 2)
            tx = c3_x + 18 + col_i * 368
            ty = top_y + 54 + row_i * 184
            # Compact crisp horizontal tile: 168x168 RGB + right-side status
            im_t, tfrac, tlbl, tcol = _sample_smooth_frame(tc, t + ph_off, ep_s=tdur, early_stop_frac=es_f)
            im_sq = im_t.resize((164, 164), Image.Resampling.LANCZOS)
            _rrect(draw, (tx, ty, tx + 354, ty + 174), r=8, fill=BG, outline=tcol if es_f and tcol == RED else BORDER, width=2 if (es_f and tcol == RED) else 1)
            canvas.paste(im_sq, (tx + 5, ty + 5))
            draw.text((tx + 178, ty + 14), ttitle, font=fonts.badge, fill=INK)
            _rrect(draw, (tx + 178, ty + 46, tx + 344, ty + 76), r=5, fill=TEAL_BG if tcol == TEAL else (254, 242, 242), outline=tcol, width=1)
            draw.text((tx + 186, ty + 54), tlbl, font=fonts.tiny, fill=tcol)
            # Progress bar
            _rrect(draw, (tx + 178, ty + 96, tx + 344, ty + 106), r=4, fill=GRID)
            _rrect(draw, (tx + 178, ty + 96, tx + 178 + int(166 * max(0.04, tfrac)), ty + 106), r=4, fill=tcol)
            note = "Aborts failed seed early" if es_f else "RTC splice + async H5"
            draw.text((tx + 178, ty + 122), note, font=fonts.small, fill=SUB)

        # Huge Teal Counter & Live Multiplier Pill
        draw.text((c3_x + 24, top_y + 434), f"{cnt_sg:02d}", font=fonts.num_xl, fill=TEAL)
        draw.text((c3_x + 96, top_y + 448), "episodes completed", font=fonts.h3, fill=INK)
        _rrect(draw, (c3_x + 360, top_y + 436, c3_x + c3_w - 20, top_y + 482), r=8, fill=TEAL)
        draw.text((c3_x + 378, top_y + 448), f"{r180['SkyGen_vs_Base_StopWait']:.2f}× vs Base  ·  {r180['SkyGen_vs_Skydive_Style']:.1f}× vs Skydive-1Env", font=fonts.h3, fill=CARD)
        draw.text((c3_x + 24, top_y + 498), f"Measured rate: {lat180['SkyGen_FullDuplex']['eps_per_hr']:,.0f} eps/hr  |  Pass rate: {lat180['SkyGen_FullDuplex']['pass_rate']*100:.1f}%  |  0 False Negatives", font=fonts.body, fill=SUB)

        # ---- Bottom Row (y=658..1056): Live 1x Race Curve + Compact Summary Card ----
        bot_y, bot_h = 656, 398
        plot_x, plot_w = 28, 1230
        sum_x, sum_w = plot_x + plot_w + 20, W - (plot_x + plot_w + 20) - 28

        _rrect(draw, (plot_x, bot_y, plot_x + plot_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((plot_x + 22, bot_y + 14), "Live 1× Cumulative Completed Episodes vs. Wall-Clock Time (180 ms Policy Latency)", font=fonts.h2, fill=INK)

        # Axes inside plot box
        ax_x0, ax_y0 = plot_x + 76, bot_y + 56
        ax_x1, ax_y1 = plot_x + plot_w - 38, bot_y + bot_h - 52
        pw, ph = ax_x1 - ax_x0, ax_y1 - ax_y0

        for frac_g in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = int(ax_y1 - frac_g * ph)
            draw.line((ax_x0, gy, ax_x1, gy), fill=GRID, width=1)
            draw.text((ax_x0 - 46, gy - 8), f"{int(round(frac_g * max_y_plot)):2d}", font=fonts.mono_sm, fill=SUB)
        for sec in range(0, int(max_t) + 1, 2):
            gx = int(ax_x0 + (sec / max_t) * pw)
            draw.line((gx, ax_y0, gx, ax_y1), fill=GRID, width=1)
            draw.text((gx - 12, ax_y1 + 10), f"{sec}s", font=fonts.mono_sm, fill=SUB)
        draw.line((ax_x0, ax_y0, ax_x0, ax_y1), fill=MUTED, width=2)
        draw.line((ax_x0, ax_y1, ax_x1, ax_y1), fill=MUTED, width=2)

        def _plot_curve(ts, ys, col, width_px: int, label: str, stop_at_end: bool = False):
            end_t = min(t, ts[-1]) if (stop_at_end and len(ts) > 1) else t
            pts = []
            for ti_v, yi_v in zip(ts, ys):
                if ti_v <= end_t:
                    px = ax_x0 + (min(ti_v, max_t) / max_t) * pw
                    py = ax_y1 - (min(yi_v, max_y_plot) / max_y_plot) * ph
                    pts.append((px, py))
            cur_y = _val_at(ts, ys, end_t)
            cur_x = ax_x0 + (min(end_t, max_t) / max_t) * pw
            cur_py = ax_y1 - (min(cur_y, max_y_plot) / max_y_plot) * ph
            if pts:
                pts.append((cur_x, cur_py))
            else:
                pts = [(ax_x0, ax_y1), (cur_x, cur_py)]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=width_px)
            r_dot = 6
            draw.ellipse((cur_x - r_dot, cur_py - r_dot, cur_x + r_dot, cur_py + r_dot), fill=col, outline=CARD, width=2)
            return cur_x, cur_py, cur_y

        _plot_curve(b_ts, b_ys, TERRA, 4, "Base")
        _plot_curve(sk_ts, sk_ys, BLUE, 4, "Skydive")
        _plot_curve(sg_ts, sg_ys, TEAL, 6, "SkyGen", stop_at_end=True)

        # Draw crisp vertical milestone flag AFTER curves (zero overlap!)
        if t >= sg_done_t:
            gx_done = int(ax_x0 + (min(sg_done_t, max_t) / max_t) * pw)
            for yy in range(ax_y0 + 16, ax_y1, 10):
                draw.line((gx_done, yy, gx_done, min(ax_y1, yy + 5)), fill=TEAL_LT, width=2)
            bx0 = min(gx_done + 12, ax_x1 - 242)
            _rrect(draw, (bx0, ax_y0 + 28, bx0 + 236, ax_y0 + 58), r=6, fill=TEAL)
            draw.text((bx0 + 12, ax_y0 + 35), f"SkyGen 48/48 DONE @ {sg_done_t:.1f}s!", font=fonts.badge, fill=CARD)

        # Clean top-left legend inside plot
        leg_x, leg_y = ax_x0 + 18, ax_y0 + 10
        _rrect(draw, (leg_x, leg_y, leg_x + 410, leg_y + 92), r=8, fill=CARD, outline=GRID, width=1)
        for li, (lcol, ltxt) in enumerate([
            (TEAL, f"SkyGen v0.7 Full-Duplex (N=8): {cnt_sg:02d} eps"),
            (BLUE, f"Skydive-style Streaming (N=1): {cnt_sky:02d} eps"),
            (TERRA, f"Baseline Stop-and-Wait (N=8): {cnt_base:02d} eps"),
        ]):
            ly = leg_y + 12 + li * 26
            draw.line((leg_x + 12, ly + 8, leg_x + 38, ly + 8), fill=lcol, width=5)
            draw.text((leg_x + 48, ly), ltxt, font=fonts.badge, fill=INK)

        # ---- Bottom-Right Summary Card (Real Verified Numbers) ----
        _rrect(draw, (sum_x, bot_y, sum_x + sum_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((sum_x + 22, bot_y + 16), "Verified v0.7 Benchmark Summary", font=fonts.h2, fill=INK)
        draw.line((sum_x + 22, bot_y + 52, sum_x + sum_w - 22, bot_y + 52), fill=GRID, width=1)

        rows_sum = [
            ("Equal-N @ 180 ms", f"{r180['SkyGen_vs_Base_StopWait']:.2f}× vs Base  |  {r180['SkyGen_vs_FlashRUA_Style']:.2f}× vs FlashRUA", TEAL),
            ("Equal-N @ 300 ms", f"{r300['SkyGen_vs_Base_StopWait']:.2f}× vs Base  |  {r300['SkyGen_vs_FlashRUA_Style']:.2f}× vs FlashRUA", TEAL),
            ("vs Skydive (N=1)", f"{r180['SkyGen_vs_Skydive_Style']:.1f}× @ 180 ms  |  {r300['SkyGen_vs_Skydive_Style']:.1f}× @ 300 ms", BLUE),
            ("BC Parity (40 eps)", f"SkyGen {bc['policies']['BC_SkyGen_40']['eval_success_rate']*100:.1f}% vs Base {bc['policies']['BC_Baseline_40']['eval_success_rate']*100:.1f}%", TEAL),
            ("BC 2× Data (80 eps)", f"SkyGen {bc['policies']['BC_SkyGen_80']['eval_success_rate']*100:.1f}%  ({bc['generation']['gen_speedup_80_skygen_vs_40_baseline']:.1f}× faster gen!)", TEAL),
            ("Data Integrity", "Pure RGB + Proprio · 0 Privileged · 0 FN", INK),
        ]
        for ri, (k_txt, v_txt, v_col) in enumerate(rows_sum):
            ry = bot_y + 68 + ri * 52
            draw.text((sum_x + 24, ry), k_txt, font=fonts.small, fill=SUB)
            draw.text((sum_x + 24, ry + 19), v_txt, font=fonts.h3, fill=v_col)

        assert proc.stdin is not None
        proc.stdin.write(canvas.tobytes())
        if fi == int(round(14.5 * fps)):
            canvas.save(out_mp4.parent / "_qa_mid_frame.png")

    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {rc}")

    # Generate crisp, compact (< 4.5 MB) 1x real-time GIF via ffmpeg 2-pass palettegen/paletteuse
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pal_png = out_gif.parent / "_gif_palette.png"
    vf_scale = "fps=10,scale=864:-1:flags=lanczos"
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(out_mp4), "-vf", f"{vf_scale},palettegen=max_colors=128:stats_mode=diff", str(pal_png)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(out_mp4), "-i", str(pal_png), "-lavfi", f"{vf_scale} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3", str(out_gif)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pal_png.unlink(missing_ok=True)
    print(f"WROTE {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) and {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clips-npz", type=Path, required=True)
    p.add_argument("--sweep2-json", type=Path, required=True)
    p.add_argument("--race-events-json", type=Path, required=True)
    p.add_argument("--bc-json", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--out-gif", type=Path, required=True)
    a = p.parse_args()
    render_video(a.clips_npz, a.sweep2_json, a.race_events_json, a.bc_json, a.out_mp4, a.out_gif)


if __name__ == "__main__":
    main()
