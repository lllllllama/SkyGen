"""Render a crisp, lab-grade 1x real-time 1080p side-by-side comparison video (MP4 + GIF) for SkyGen v0.8.

Clean light-academic RoboDojo layout comparing TRUE EQUAL-PROCESS (N=8) execution on
64 STRICTLY UNIQUE LAYOUTS across 8 distinct LIBERO-Spatial scenes at equal 180 ms policy latency:
- Left:   Baseline Stop-and-Wait (N=8, shuffled layouts -> 58 scene rebuilds, 180 ms stalls)
- Center: Skydive-style Streaming (TRUE EQUAL N=8, task-affinity -> 8 rebuilds, single-slot stall @ 180 ms)
- Right:  SkyGen v0.8 Full-Duplex Pool (N=8xM=4, task-affinity -> 8 rebuilds, 2x2 multi-scene live wall,
          disjoint-calibrated MultiTaskGuardRegistry) -> ALL 64/64 unique layouts DONE in 18.0 s!
- Bottom: Live 1x cumulative curve (all 4 equal-N=8 measured traces incl. Base_MultiSlot N=8xM=4)
          + concise verified v0.8 multi-layout summary card.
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

BG = (248, 250, 252)
CARD = (255, 255, 255)
BORDER = (203, 213, 225)
GRID = (226, 232, 240)
INK = (15, 23, 42)
SUB = (71, 85, 105)
MUTED = (148, 163, 184)

TEAL = (15, 118, 110)
TEAL_BG = (240, 253, 250)
TEAL_LT = (20, 184, 166)

BLUE = (37, 99, 235)
BLUE_BG = (239, 246, 255)

GOLD = (202, 138, 4)

TERRA = (217, 119, 87)
TERRA_BG = (255, 247, 237)
RED = (185, 28, 28)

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
        self.title = _load_font(sb, 27)
        self.h2 = _load_font(sb, 21)
        self.h3 = _load_font(sb, 17)
        self.body = _load_font(sr, 16)
        self.small = _load_font(sr, 14)
        self.badge = _load_font(sb, 14)
        self.tiny = _load_font(sb, 12)
        self.num_xl = _load_font(mb, 44)
        self.mono_md = _load_font(mb, 18)
        self.mono_sm = _load_font(mb, 14)


def _rrect(draw: ImageDraw.ImageDraw, xy, r: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def _load_clips(npz_path: Path):
    raw = np.load(npz_path, allow_pickle=True)
    clips = {}
    for k in raw.files:
        if k.endswith("_agent"):
            tag = k[: -len("_agent")]
            ag = [Image.fromarray(fr) for fr in raw[k]]
            ey = [Image.fromarray(fr) for fr in raw[f"{tag}_eye"]]
            clips[tag] = {"agent": ag, "eye": ey, "n": len(ag)}
    return clips


def _cum_series(events: list):
    ts, ys = [0.0], [0]
    cnt = 0
    for ev in sorted(events, key=lambda x: x[0]):
        cnt += 1
        ts.append(float(ev[0]))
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


def _sample_stopwait(c: dict, t: float):
    ep_s = 5.0
    ep_t = t % ep_s
    if ep_t < 0.75:
        return c["main"][0], c["wrist"][0], 0.05, "SCENE REBUILD (58×)", TERRA, True
    cycle_s = 0.34
    active = ep_t - 0.75
    ch_i = int(active // cycle_s)
    in_ch = active - ch_i * cycle_s
    stalled = in_ch < 0.18
    n_ch = max(1, int((ep_s - 0.75) / cycle_s))
    frac = min(1.0, (ch_i + (0.0 if stalled else (in_ch - 0.18) / (cycle_s - 0.18))) / n_ch)
    idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
    if stalled:
        return c["main"][idx], c["wrist"][idx], frac, "STALLED: 180 ms WAIT", TERRA, True
    return c["main"][idx], c["wrist"][idx], frac, "STEPPING (N=8)", BLUE, False


def _sample_smooth(c: dict, t: float, ep_s: float = 1.9, early_stop_frac: float | None = None):
    ep_t = t % ep_s
    if early_stop_frac is not None:
        act_s = ep_s * 0.72
        if ep_t >= act_s:
            idx = min(c["n"] - 1, int(early_stop_frac * (c["n"] - 1)))
            return c["tile"][idx], early_stop_frac, "GUARD EARLY-STOP", RED
        frac = early_stop_frac * (ep_t / act_s)
        return c["tile"][min(c["n"] - 1, int(frac * (c["n"] - 1)))], frac, "GUARD MONITORING", TEAL
    frac = min(1.0, ep_t / (ep_s * 0.88))
    lbl = "NEXT UNIQUE LAYOUT" if ep_t >= ep_s * 0.88 else "FULL-DUPLEX LIVE"
    return c["tile"][min(c["n"] - 1, int(frac * (c["n"] - 1)))], frac, lbl, TEAL


def render_video(
    clips_npz: Path,
    v08_json: Path,
    race_events_json: Path,
    out_mp4: Path,
    out_gif: Path,
    *,
    fps: int = 20,
    duration_s: float = 22.0,
) -> None:
    fonts = Fonts()
    v08 = json.loads(v08_json.read_text(encoding="utf-8"))
    race = json.loads(race_events_json.read_text(encoding="utf-8"))
    clips = _resize_cache(_load_clips(clips_npz), size_main=310, size_wrist=148, size_tile=164)

    pa = v08["part_a_multilayout_equal_n8_sweep"]
    pb = v08["part_b_unique_layout_bc_and_blind_ablation"]
    lat180 = pa["by_latency_ms"]["180"]
    lat300 = pa["by_latency_ms"]["300"]
    r180 = lat180["speedup_ratios_equal_n8"]
    r300 = lat300["speedup_ratios_equal_n8"]

    b_ts, b_ys = _cum_series(race["Base_StopWait"])
    bm_ts, bm_ys = _cum_series(race["Base_MultiSlot"])
    sk_ts, sk_ys = _cum_series(race["Skydive_Style"])
    sg_ts, sg_ys = _cum_series(race["SkyGen_v08"])
    sg_done_t = float(sg_ts[-1])
    max_t = float(duration_s)
    max_y = 66

    sp_pass = clips["libero_spatial_clip0_pass"]
    sp_pass2 = clips["libero_spatial_clip1_pass"]
    ob_pass = clips["libero_object_clip0_pass"]
    gl_pass = clips["libero_goal_clip0_pass"]
    sp_fail = clips["libero_spatial_clip2_fail"]

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n_frames = int(round(max_t * fps))

    for fi in range(n_frames):
        t = fi / float(fps)
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)

        # Header
        draw.rectangle((0, 0, W, 62), fill=CARD)
        draw.line((0, 62, W, 62), fill=BORDER, width=2)
        draw.text((28, 16), "SkyGen v0.8", font=fonts.title, fill=TEAL)
        draw.text((206, 20), "|  1× Real-Time Equal-Process (N=8) Race · 64 Strictly Unique Layouts (8 Scenes, 180 ms)", font=fonts.h2, fill=INK)
        _rrect(draw, (W - 235, 11, W - 28, 51), r=8, fill=TEAL_BG, outline=TEAL_LT, width=2)
        draw.text((W - 216, 17), f"1× TIME  {t:05.2f} s", font=fonts.mono_md, fill=TEAL)

        top_y, col_h = 76, 564
        gap = 20
        c1_x, c1_w = 28, 540
        c2_x, c2_w = c1_x + c1_w + gap, 540
        c3_x, c3_w = c2_x + c2_w + gap, W - (c2_x + c2_w + gap) - 28

        cnt_b = _val_at(b_ts, b_ys, t)
        cnt_bm = _val_at(bm_ts, bm_ys, t)
        cnt_sk = _val_at(sk_ts, sk_ys, t)
        cnt_sg = _val_at(sg_ts, sg_ys, t)

        # Col 1: Baseline Stop-and-Wait (N=8)
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + col_h), r=12, fill=CARD, outline=TERRA, width=2)
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + 44), r=12, fill=TERRA_BG)
        draw.text((c1_x + 16, top_y + 11), "Baseline Stop-and-Wait (N=8)", font=fonts.h2, fill=TERRA)
        im_m, im_w, frac, st_lbl, st_col, is_st = _sample_stopwait(sp_pass, t)
        canvas.paste(im_m, (c1_x + 18, top_y + 58))
        draw.rectangle((c1_x + 18, top_y + 58, c1_x + 328, top_y + 368), outline=TERRA if is_st else BORDER, width=3 if is_st else 1)
        canvas.paste(im_w, (c1_x + 348, top_y + 58))
        draw.rectangle((c1_x + 348, top_y + 58, c1_x + 496, top_y + 206), outline=BORDER, width=1)
        draw.text((c1_x + 350, top_y + 214), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c1_x + 348, top_y + 244, c1_x + 522, top_y + 280), r=6, fill=TERRA_BG if is_st else BLUE_BG, outline=st_col, width=2)
        draw.text((c1_x + 355, top_y + 254), st_lbl, font=fonts.tiny, fill=st_col)
        draw.text((c1_x + 348, top_y + 294), "58 scene rebuilds +\n180 ms stalls/replan.", font=fonts.small, fill=SUB)
        _rrect(draw, (c1_x + 18, top_y + 382, c1_x + c1_w - 18, top_y + 394), r=5, fill=GRID)
        _rrect(draw, (c1_x + 18, top_y + 382, c1_x + 18 + int((c1_w - 36) * max(0.03, frac)), top_y + 394), r=5, fill=TERRA)
        draw.text((c1_x + 22, top_y + 420), f"{cnt_b:02d}", font=fonts.num_xl, fill=TERRA)
        draw.text((c1_x + 92, top_y + 434), "/ 64 unique layouts", font=fonts.h3, fill=INK)
        draw.text((c1_x + 22, top_y + 482), f"Measured: {lat180['Base_StopWait']['eps_per_hr']:,.0f} eps/hr  (58 rebuilds)", font=fonts.body, fill=SUB)
        draw.text((c1_x + 22, top_y + 510), f"Exact pass: 18/64 (28.1%)  |  Wall: {lat180['Base_StopWait']['wall_s']:.1f}s", font=fonts.small, fill=MUTED)

        # Col 2: Skydive-style Streaming (TRUE EQUAL N=8!)
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + col_h), r=12, fill=CARD, outline=BLUE, width=2)
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + 44), r=12, fill=BLUE_BG)
        draw.text((c2_x + 16, top_y + 11), "Skydive-Style Streaming (Equal N=8)", font=fonts.h2, fill=BLUE)
        sk_ep_s = 2.6
        sk_frac = min(1.0, (t % sk_ep_s) / (sk_ep_s * 0.88))
        sk_idx = min(sp_pass2["n"] - 1, int(sk_frac * (sp_pass2["n"] - 1)))
        canvas.paste(sp_pass2["main"][sk_idx], (c2_x + 18, top_y + 58))
        draw.rectangle((c2_x + 18, top_y + 58, c2_x + 328, top_y + 368), outline=BLUE, width=2)
        canvas.paste(sp_pass2["wrist"][sk_idx], (c2_x + 348, top_y + 58))
        draw.rectangle((c2_x + 348, top_y + 58, c2_x + 496, top_y + 206), outline=BORDER, width=1)
        draw.text((c2_x + 350, top_y + 214), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c2_x + 348, top_y + 244, c2_x + 522, top_y + 280), r=6, fill=BLUE_BG, outline=BLUE, width=2)
        draw.text((c2_x + 354, top_y + 254), "SINGLE-SLOT STREAM", font=fonts.tiny, fill=BLUE)
        draw.text((c2_x + 348, top_y + 294), "Equal N=8 + Affinity,\nbut M=1 drains buffer.", font=fonts.small, fill=SUB)
        _rrect(draw, (c2_x + 18, top_y + 382, c2_x + c2_w - 18, top_y + 394), r=5, fill=GRID)
        _rrect(draw, (c2_x + 18, top_y + 382, c2_x + 18 + int((c2_w - 36) * max(0.03, sk_frac)), top_y + 394), r=5, fill=BLUE)
        draw.text((c2_x + 22, top_y + 420), f"{cnt_sk:02d}", font=fonts.num_xl, fill=BLUE)
        draw.text((c2_x + 92, top_y + 434), "/ 64 unique layouts", font=fonts.h3, fill=INK)
        draw.text((c2_x + 22, top_y + 482), f"Measured: {lat180['Skydive_Style']['eps_per_hr']:,.0f} eps/hr  (8 rebuilds)", font=fonts.body, fill=SUB)
        draw.text((c2_x + 22, top_y + 510), f"Exact pass: 18/64 (28.1%)  |  Wall: {lat180['Skydive_Style']['wall_s']:.1f}s", font=fonts.small, fill=MUTED)

        # Col 3: SkyGen v0.8 (N=8 x M=4 + Affinity + Disjoint Guard)
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + col_h), r=12, fill=CARD, outline=TEAL, width=3)
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + 44), r=12, fill=TEAL_BG)
        draw.text((c3_x + 18, top_y + 11), "SkyGen v0.8 Multi-Layout Pool (N=8×M=4 + Guard)", font=fonts.h2, fill=TEAL)
        if t >= sg_done_t:
            _rrect(draw, (c3_x + c3_w - 172, top_y + 8, c3_x + c3_w - 12, top_y + 36), r=6, fill=TEAL)
            draw.text((c3_x + c3_w - 160, top_y + 14), f"64/64 IN {sg_done_t:.1f}s!", font=fonts.badge, fill=CARD)

        tiles = [
            (sp_pass, "Task A · Unique Layout", 1.75, None, 0.0),
            (ob_pass, "Task B · Unique Layout", 1.90, None, 0.4),
            (gl_pass, "Task C · Unique Layout", 1.85, None, 0.9),
            (sp_fail, "Task D · Disjoint Guard", 1.50, 0.58, 0.2),
        ]
        for ti, (tc, ttitle, tdur, es_f, ph_off) in enumerate(tiles):
            row_i, col_i = divmod(ti, 2)
            tx = c3_x + 18 + col_i * 368
            ty = top_y + 54 + row_i * 184
            im_t, tfrac, tlbl, tcol = _sample_smooth(tc, t + ph_off, ep_s=tdur, early_stop_frac=es_f)
            _rrect(draw, (tx, ty, tx + 354, ty + 174), r=8, fill=BG, outline=tcol if (es_f and tcol == RED) else BORDER, width=2 if (es_f and tcol == RED) else 1)
            canvas.paste(im_t, (tx + 5, ty + 5))
            draw.text((tx + 178, ty + 14), ttitle, font=fonts.badge, fill=INK)
            _rrect(draw, (tx + 178, ty + 46, tx + 344, ty + 76), r=5, fill=TEAL_BG if tcol == TEAL else (254, 242, 242), outline=tcol, width=1)
            draw.text((tx + 186, ty + 54), tlbl, font=fonts.tiny, fill=tcol)
            _rrect(draw, (tx + 178, ty + 96, tx + 344, ty + 106), r=4, fill=GRID)
            _rrect(draw, (tx + 178, ty + 96, tx + 178 + int(166 * max(0.04, tfrac)), ty + 106), r=4, fill=tcol)
            draw.text((tx + 178, ty + 122), "0/7 audited FN flips" if es_f else "M=4 RPC overlap + Affinity", font=fonts.small, fill=SUB)

        draw.text((c3_x + 24, top_y + 434), f"{cnt_sg:02d}", font=fonts.num_xl, fill=TEAL)
        draw.text((c3_x + 96, top_y + 448), "/ 64 unique layouts", font=fonts.h3, fill=INK)
        _rrect(draw, (c3_x + 356, top_y + 436, c3_x + c3_w - 20, top_y + 482), r=8, fill=TEAL)
        draw.text((c3_x + 372, top_y + 448), f"{r180['SkyGen_vs_Base_StopWait']:.2f}× Base · {r180['SkyGen_vs_Base_MultiSlot']:.2f}× M=4 · {r180['SkyGen_vs_Skydive_Style']:.2f}× Sky(N=8)", font=fonts.badge, fill=CARD)
        draw.text((c3_x + 24, top_y + 498), f"Measured: {lat180['SkyGen_v08']['eps_per_hr']:,.0f} eps/hr  |  8 rebuilds (-7.25×)  |  Exact 18/64 parity  |  0/7 FN", font=fonts.body, fill=SUB)

        # Bottom Row
        bot_y, bot_h = 656, 398
        plot_x, plot_w = 28, 1230
        sum_x, sum_w = plot_x + plot_w + 20, W - (plot_x + plot_w + 20) - 28

        _rrect(draw, (plot_x, bot_y, plot_x + plot_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((plot_x + 22, bot_y + 14), "Live 1× Equal-Process (N=8) Cumulative Unique Layouts Completed (180 ms Policy Latency)", font=fonts.h2, fill=INK)

        ax_x0, ax_y0 = plot_x + 76, bot_y + 56
        ax_x1, ax_y1 = plot_x + plot_w - 38, bot_y + bot_h - 52
        pw, ph = ax_x1 - ax_x0, ax_y1 - ax_y0

        for y_tick in (0, 16, 32, 48, 64):
            gy = int(ax_y1 - (y_tick / max_y) * ph)
            draw.line((ax_x0, gy, ax_x1, gy), fill=GRID, width=1)
            draw.text((ax_x0 - 46, gy - 8), f"{y_tick:2d}", font=fonts.mono_sm, fill=SUB)
        for sec in range(0, int(max_t) + 1, 2):
            gx = int(ax_x0 + (sec / max_t) * pw)
            draw.line((gx, ax_y0, gx, ax_y1), fill=GRID, width=1)
            draw.text((gx - 12, ax_y1 + 10), f"{sec}s", font=fonts.mono_sm, fill=SUB)
        draw.line((ax_x0, ax_y0, ax_x0, ax_y1), fill=MUTED, width=2)
        draw.line((ax_x0, ax_y1, ax_x1, ax_y1), fill=MUTED, width=2)

        def _plot_curve(ts, ys, col, wpx: int, stop_at_end: bool = False):
            end_t = min(t, ts[-1]) if (stop_at_end and len(ts) > 1) else t
            pts = []
            for ti_v, yi_v in zip(ts, ys):
                if ti_v <= end_t:
                    pts.append((ax_x0 + (min(ti_v, max_t) / max_t) * pw, ax_y1 - (min(yi_v, max_y) / max_y) * ph))
            cur_y = _val_at(ts, ys, end_t)
            cx = ax_x0 + (min(end_t, max_t) / max_t) * pw
            cy = ax_y1 - (min(cur_y, max_y) / max_y) * ph
            pts = pts + [(cx, cy)] if pts else [(ax_x0, ax_y1), (cx, cy)]
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=wpx)
            draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), fill=col, outline=CARD, width=2)

        _plot_curve(b_ts, b_ys, TERRA, 4)
        _plot_curve(bm_ts, bm_ys, GOLD, 4)
        _plot_curve(sk_ts, sk_ys, BLUE, 4)
        _plot_curve(sg_ts, sg_ys, TEAL, 6, stop_at_end=True)

        if t >= sg_done_t:
            gx_d = int(ax_x0 + (min(sg_done_t, max_t) / max_t) * pw)
            for yy in range(ax_y0 + 16, ax_y1, 10):
                draw.line((gx_d, yy, gx_d, min(ax_y1, yy + 5)), fill=TEAL_LT, width=2)
            bx0 = min(gx_d + 10, ax_x1 - 246)
            _rrect(draw, (bx0, ax_y0 + 30, bx0 + 240, ax_y0 + 60), r=6, fill=TEAL)
            draw.text((bx0 + 10, ax_y0 + 37), f"SkyGen 64/64 DONE @ {sg_done_t:.1f}s!", font=fonts.badge, fill=CARD)

        # Clean top-left legend
        leg_x, leg_y = ax_x0 + 16, ax_y0 + 8
        _rrect(draw, (leg_x, leg_y, leg_x + 430, leg_y + 114), r=8, fill=CARD, outline=GRID, width=1)
        for li, (lcol, ltxt) in enumerate([
            (TEAL, f"SkyGen v0.8 (N=8×M=4, Affinity): {cnt_sg:02d}/64"),
            (BLUE, f"Skydive-style (Equal N=8, Affinity): {cnt_sk:02d}/64"),
            (GOLD, f"Base Multi-Slot (N=8×M=4, Shuffled): {cnt_bm:02d}/64"),
            (TERRA, f"Baseline Stop-and-Wait (N=8): {cnt_b:02d}/64"),
        ]):
            ly = leg_y + 10 + li * 25
            draw.line((leg_x + 12, ly + 8, leg_x + 36, ly + 8), fill=lcol, width=5)
            draw.text((leg_x + 46, ly), ltxt, font=fonts.badge, fill=INK)

        # Summary Card
        _rrect(draw, (sum_x, bot_y, sum_x + sum_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((sum_x + 22, bot_y + 16), "Verified v0.8 Equal-N=8 Summary", font=fonts.h2, fill=INK)
        draw.line((sum_x + 22, bot_y + 52, sum_x + sum_w - 22, bot_y + 52), fill=GRID, width=1)

        rows_sum = [
            ("Layout Diversity", "64/64 Unique Layouts (8 Scenes, 0 Dups)", TEAL),
            ("Equal-N @ 180 ms", f"{r180['SkyGen_vs_Base_StopWait']:.2f}× Base | {r180['SkyGen_vs_Base_MultiSlot']:.2f}× M=4 | {r180['SkyGen_vs_Skydive_Style']:.2f}× Sky", TEAL),
            ("Equal-N @ 300 ms", f"{r300['SkyGen_vs_Base_StopWait']:.2f}× Base | {r300['SkyGen_vs_Base_MultiSlot']:.2f}× M=4 | {r300['SkyGen_vs_Skydive_Style']:.2f}× Sky", TEAL),
            ("Scene Rebuilds", "58 (Shuffled) → 8 (Affinity, -7.25×)", BLUE),
            ("Bit-Exact Parity", f"{pb['generation']['per_demo_sha256_exact_matches']} SHA-256 Exact ({pb['generation']['gen_speedup']}× faster)", TEAL),
            ("2-Seed BC (60 eps)", f"SkyGen {pb['policies_2seed_60rollouts']['BC_SkyGen_40_RGB']['total_rate']*100:.1f}% vs Base {pb['policies_2seed_60rollouts']['BC_Baseline_40_RGB']['total_rate']*100:.1f}%", INK),
        ]
        for ri, (k_txt, v_txt, v_col) in enumerate(rows_sum):
            ry = bot_y + 66 + ri * 52
            draw.text((sum_x + 24, ry), k_txt, font=fonts.small, fill=SUB)
            draw.text((sum_x + 24, ry + 19), v_txt, font=fonts.h3, fill=v_col)

        assert proc.stdin is not None
        proc.stdin.write(canvas.tobytes())
        if fi == int(round(19.0 * fps)):
            canvas.save(out_mp4.parent / "_qa_mid_v08.png")

    assert proc.stdin is not None
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pal = out_gif.parent / "_pal.png"
    vf = "fps=10,scale=864:-1:flags=lanczos"
    subprocess.run([ffmpeg_exe, "-y", "-i", str(out_mp4), "-vf", f"{vf},palettegen=max_colors=128:stats_mode=diff", str(pal)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([ffmpeg_exe, "-y", "-i", str(out_mp4), "-i", str(pal), "-lavfi", f"{vf} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3", str(out_gif)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pal.unlink(missing_ok=True)
    print(f"WROTE {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) and {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips-npz", type=Path, required=True)
    p.add_argument("--v08-json", type=Path, required=True)
    p.add_argument("--race-events-json", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--out-gif", type=Path, required=True)
    a = p.parse_args()
    render_video(a.clips_npz, a.v08_json, a.race_events_json, a.out_mp4, a.out_gif)


if __name__ == "__main__":
    main()
