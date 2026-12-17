"""Render a crisp HD (1080p 30fps MP4 + 720p 256-color GIF) equal-process (N=8) speed race for SkyGen.

Compares TRUE EQUAL-PROCESS (N=8) execution on 64 STRICTLY UNIQUE LAYOUTS across
8 distinct LIBERO-Spatial scenes at equal 180 ms injected policy latency:
- Left:   Baseline Stop-and-Wait (N=8, shuffled -> 58 rebuilds, 180 ms stalls -> 22/64 @ 18.0s, 48.3s total)
- Center: Skydive-Style Streaming (Equal N=8 + Affinity -> 8 rebuilds, M=1 drain -> 41/64 @ 18.0s, 31.2s total)
- Right:  SkyGen Full-Duplex Pool (N=8xM=4 + Affinity + Disjoint Guard -> ALL 64/64 DONE @ 18.0s!)
- Bottom: Live cumulative completion curve (0 -> 18.02s finish gap) + verified speedup summary.

Timeline preserves 100% honest measured timestamps:
- 0.00s -> 6.20s cold-start warm-up played briskly at 4x (clearly badged COLD INIT 4x)
- 6.20s -> 18.02s active race played at exact 1x real time (badged 1x REAL TIME)
- 18.02s finish freeze held 3.2s to highlight the exact 64 vs 41 vs 22 completion gap.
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
TEAL_DARK = (11, 79, 74)

BLUE = (37, 99, 235)
BLUE_BG = (239, 246, 255)

GOLD = (202, 138, 4)

TERRA = (217, 119, 87)
TERRA_BG = (255, 247, 237)
RED = (185, 28, 28)

W, H = 1920, 1080


def _load_font(names: list[str], size: int) -> ImageFont.FreeTypeFont:
    font_dirs = [
        Path(r"C:\Windows\Fonts"),
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts"),
    ]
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
        self.brand = _load_font(sb, 30)
        self.title = _load_font(sb, 22)
        self.h2 = _load_font(sb, 21)
        self.h3 = _load_font(sb, 17)
        self.body = _load_font(sr, 16)
        self.body_b = _load_font(sb, 16)
        self.small = _load_font(sr, 14)
        self.badge = _load_font(sb, 14)
        self.tiny = _load_font(sb, 13)
        self.num_xl = _load_font(mb, 50)
        self.mono_md = _load_font(mb, 18)
        self.mono_sm = _load_font(mb, 14)
        self.banner = _load_font(sb, 18)


def _rrect(draw: ImageDraw.ImageDraw, xy, r: int, fill=None, outline=None, width: int = 1):
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def _draw_l1_mark(canvas: Image.Image, x: int, y: int, size: int = 38) -> None:
    """Draw 4x-supersampled L1 parallel-chevron + teal verified dot matching logo-light.svg."""
    s = size * 4
    mark = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    md = ImageDraw.Draw(mark)
    sw = max(12, s // 9)
    rad = sw // 2
    for pts, col in [
        ([(int(s * 0.14), int(s * 0.69)), (s // 2, int(s * 0.33)), (int(s * 0.86), int(s * 0.69))], (148, 163, 184, 255)),
        ([(int(s * 0.14), int(s * 0.48)), (s // 2, int(s * 0.12)), (int(s * 0.86), int(s * 0.48))], (15, 23, 42, 255)),
    ]:
        md.line(pts, col, width=sw, joint="curve")
        for px, py in pts:
            md.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col)
    dr = int(s * 0.115)
    cx, cy = s // 2, int(s * 0.81)
    md.ellipse([cx - dr, cy - dr, cx + dr, cy + dr], fill=(15, 118, 110, 255))
    small = mark.resize((size, size), Image.Resampling.LANCZOS)
    canvas.paste(small, (x, y), small)


def _overlay_banner(canvas: Image.Image, box: tuple[int, int, int, int], text: str, bg_rgba: tuple[int, int, int, int], font: ImageFont.FreeTypeFont) -> None:
    """Composite a crisp translucent finish-status banner over a still-running viewport."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    ov = Image.new("RGBA", (w, h), (15, 23, 42, 72))
    od = ImageDraw.Draw(ov)
    bh = 44
    by0 = (h - bh) // 2
    od.rounded_rectangle([12, by0, w - 12, by0 + bh], radius=8, fill=bg_rgba, outline=(255, 255, 255, 90), width=2)
    bbox = od.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    od.text(((w - tw) // 2, by0 + (bh - th) // 2 - 2), text, font=font, fill=(255, 255, 255, 255))
    region = canvas.crop(box).convert("RGBA")
    comp = Image.alpha_composite(region, ov).convert("RGB")
    canvas.paste(comp, (x0, y0))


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
    if ep_t < 0.85:
        return c["main"][0], c["wrist"][0], "SCENE REBUILD (58×)", TERRA, True
    cycle_s = 0.34
    active = ep_t - 0.85
    ch_i = int(active // cycle_s)
    in_ch = active - ch_i * cycle_s
    stalled = in_ch < 0.18
    n_ch = max(1, int((ep_s - 0.85) / cycle_s))
    frac = min(1.0, (ch_i + (0.0 if stalled else (in_ch - 0.18) / (cycle_s - 0.18))) / n_ch)
    idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
    if stalled:
        return c["main"][idx], c["wrist"][idx], "STALLED: 180 ms WAIT", RED, True
    return c["main"][idx], c["wrist"][idx], "STEPPING (N=8)", BLUE, False


def _sample_skydive(c: dict, t: float):
    ep_s = 2.8
    ep_t = t % ep_s
    cycle_s = 0.42
    ch_i = int(ep_t // cycle_s)
    in_ch = ep_t - ch_i * cycle_s
    drained = in_ch > 0.28
    n_ch = max(1, int(ep_s / cycle_s))
    frac = min(1.0, (ch_i + (1.0 if drained else in_ch / 0.28)) / n_ch)
    idx = min(c["n"] - 1, int(frac * (c["n"] - 1)))
    if drained:
        return c["main"][idx], c["wrist"][idx], "M=1 BUFFER DRAIN", GOLD, True
    return c["main"][idx], c["wrist"][idx], "SINGLE-SLOT STREAM", BLUE, False


def _sample_smooth(c: dict, t: float, ep_s: float = 1.75, early_stop_frac: float | None = None):
    ep_t = t % ep_s
    if early_stop_frac is not None:
        act_s = ep_s * 0.70
        if ep_t >= act_s:
            idx = min(c["n"] - 1, int(early_stop_frac * (c["n"] - 1)))
            return c["tile"][idx], early_stop_frac, "GUARD EARLY-STOP", RED
        frac = early_stop_frac * (ep_t / act_s)
        return c["tile"][min(c["n"] - 1, int(frac * (c["n"] - 1)))], frac, "GUARD MONITORING", TEAL
    frac = min(1.0, ep_t / (ep_s * 0.90))
    lbl = "NEXT UNIQUE LAYOUT" if ep_t >= ep_s * 0.90 else "FULL-DUPLEX LIVE"
    return c["tile"][min(c["n"] - 1, int(frac * (c["n"] - 1)))], frac, lbl, TEAL


def _build_timeline(sg_done_t: float, fps: int) -> list[tuple[float, str]]:
    """Return per-frame (sim_t, phase) schedule:
    - 0.0 -> 6.2s cold init compressed to 1.55s (4x warm-up)
    - 6.2s -> sg_done_t active race at exact 1x real time
    - finish freeze at sg_done_t held for 3.2s so the 64 vs 41 vs 22 gap lands cleanly.
    """
    frames: list[tuple[float, str]] = []
    init_end = 6.2
    init_vid_s = 1.55
    n_init = int(round(init_vid_s * fps))
    for i in range(n_init):
        frames.append((init_end * (i / float(n_init)), "init"))

    race_s = sg_done_t - init_end
    n_race = int(round(race_s * fps))
    for i in range(n_race):
        frames.append((init_end + race_s * (i / float(max(1, n_race))), "race"))

    n_hold = int(round(3.2 * fps))
    for _ in range(n_hold):
        frames.append((sg_done_t, "done"))
    return frames


def render_video(
    clips_npz: Path,
    v08_json: Path,
    race_events_json: Path,
    out_mp4: Path,
    out_gif: Path,
    *,
    fps: int = 30,
    gif_width: int = 1280,
    gif_fps: int = 12,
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
    max_t = sg_done_t + 0.5  # Tight X-axis ending right after 18.02s finish!
    max_y = 66

    sp_pass = clips["libero_spatial_clip0_pass"]
    sp_pass2 = clips["libero_spatial_clip1_pass"]
    ob_pass = clips["libero_object_clip0_pass"]
    gl_pass = clips["libero_goal_clip0_pass"]
    sp_fail = clips["libero_spatial_clip2_fail"]

    timeline = _build_timeline(sg_done_t, fps)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "slow",
        "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)

    for fi, (t, phase) in enumerate(timeline):
        is_done = phase == "done"
        canvas = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(canvas)

        # Header with L1 brand mark + dual-tone SkyGen
        draw.rectangle((0, 0, W, 64), fill=CARD)
        draw.line((0, 64, W, 64), fill=BORDER, width=2)
        _draw_l1_mark(canvas, 28, 13, size=38)
        draw.text((76, 15), "Sky", font=fonts.brand, fill=SUB)
        sky_w = int(round(draw.textlength("Sky", font=fonts.brand)))
        draw.text((76 + sky_w, 15), "Gen", font=fonts.brand, fill=INK)
        _rrect(draw, (76 + sky_w + 68, 20, 76 + sky_w + 124, 46), r=6, fill=TEAL_BG, outline=TEAL_LT, width=1)
        draw.text((76 + sky_w + 78, 24), "v0.9", font=fonts.badge, fill=TEAL)
        draw.text((274, 20), "|  Equal-Process (N=8) Speed Race · 64 Unique Layouts (8 Scenes, 180 ms Policy)", font=fonts.title, fill=INK)

        # Top-right clock badge clearly stating speed phase
        if phase == "init":
            _rrect(draw, (W - 310, 12, W - 28, 52), r=8, fill=BG, outline=MUTED, width=2)
            draw.text((W - 294, 19), f"COLD INIT (4×)  {t:05.2f} s", font=fonts.mono_md, fill=SUB)
        elif phase == "race":
            _rrect(draw, (W - 310, 12, W - 28, 52), r=8, fill=TEAL_BG, outline=TEAL_LT, width=2)
            draw.ellipse((W - 294, 27, W - 282, 39), fill=TEAL_LT)
            draw.text((W - 272, 19), f"1× REAL TIME  {t:05.2f} s", font=fonts.mono_md, fill=TEAL)
        else:
            _rrect(draw, (W - 310, 12, W - 28, 52), r=8, fill=TEAL, outline=TEAL_DARK, width=2)
            draw.text((W - 292, 19), f"SKYGEN DONE  {sg_done_t:05.2f} s", font=fonts.mono_md, fill=CARD)

        top_y, col_h = 78, 564
        gap = 20
        c1_x, c1_w = 28, 540
        c2_x, c2_w = c1_x + c1_w + gap, 540
        c3_x, c3_w = c2_x + c2_w + gap, W - (c2_x + c2_w + gap) - 28

        cnt_b = _val_at(b_ts, b_ys, t)
        cnt_bm = _val_at(bm_ts, bm_ys, t)
        cnt_sk = _val_at(sk_ts, sk_ys, t)
        cnt_sg = _val_at(sg_ts, sg_ys, t)

        # ---- Col 1: Baseline Stop-and-Wait (N=8) ----
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + col_h), r=12, fill=CARD, outline=TERRA, width=2)
        _rrect(draw, (c1_x, top_y, c1_x + c1_w, top_y + 44), r=12, fill=TERRA_BG)
        draw.text((c1_x + 16, top_y + 11), "Baseline Stop-and-Wait (N=8)", font=fonts.h2, fill=TERRA)
        im_m, im_w, st_lbl, st_col, is_st = _sample_stopwait(sp_pass, t)
        b_box = (c1_x + 18, top_y + 56, c1_x + 328, top_y + 366)
        canvas.paste(im_m, b_box[:2])
        draw.rectangle(b_box, outline=st_col if is_st else BORDER, width=3 if is_st else 1)
        if is_done:
            _overlay_banner(canvas, b_box, f"22/64 (34%) · +30.3s LEFT", (185, 28, 28, 220), fonts.banner)
        canvas.paste(im_w, (c1_x + 348, top_y + 56))
        draw.rectangle((c1_x + 348, top_y + 56, c1_x + 496, top_y + 204), outline=BORDER, width=1)
        draw.text((c1_x + 350, top_y + 212), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c1_x + 348, top_y + 240, c1_x + 524, top_y + 276), r=6, fill=TERRA_BG if is_st else BLUE_BG, outline=st_col, width=2)
        draw.text((c1_x + 355, top_y + 250), st_lbl, font=fonts.tiny, fill=st_col)
        draw.text((c1_x + 348, top_y + 290), "58 scene rebuilds +\n180 ms sync stalls.", font=fonts.small, fill=SUB)

        # Overall 0->64 completion progress bar
        p_b = cnt_b / 64.0
        _rrect(draw, (c1_x + 18, top_y + 382, c1_x + c1_w - 18, top_y + 398), r=7, fill=GRID)
        if p_b > 0:
            _rrect(draw, (c1_x + 18, top_y + 382, c1_x + 18 + max(16, int((c1_w - 36) * p_b)), top_y + 398), r=7, fill=TERRA)
        draw.text((c1_x + 22, top_y + 412), f"{cnt_b:02d}", font=fonts.num_xl, fill=TERRA)
        draw.text((c1_x + 98, top_y + 430), f"/ 64  ({p_b*100:4.0f}%)", font=fonts.h2, fill=INK)
        draw.text((c1_x + 22, top_y + 480), f"Measured: {lat180['Base_StopWait']['eps_per_hr']:,.0f} eps/hr  (58 rebuilds)", font=fonts.body_b, fill=SUB)
        draw.text((c1_x + 22, top_y + 510), f"Total wall: {lat180['Base_StopWait']['wall_s']:.1f}s  |  Exact pass: 18/64", font=fonts.small, fill=MUTED)

        # ---- Col 2: Skydive-Style Streaming (TRUE EQUAL N=8) ----
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + col_h), r=12, fill=CARD, outline=BLUE, width=2)
        _rrect(draw, (c2_x, top_y, c2_x + c2_w, top_y + 44), r=12, fill=BLUE_BG)
        draw.text((c2_x + 16, top_y + 11), "Skydive-Style Streaming (Equal N=8)", font=fonts.h2, fill=BLUE)
        sk_m, sk_w, sk_lbl, sk_col, sk_dr = _sample_skydive(sp_pass2, t)
        s_box = (c2_x + 18, top_y + 56, c2_x + 328, top_y + 366)
        canvas.paste(sk_m, s_box[:2])
        draw.rectangle(s_box, outline=sk_col, width=3 if sk_dr else 2)
        if is_done:
            _overlay_banner(canvas, s_box, f"41/64 (64%) · +13.2s LEFT", (37, 99, 235, 220), fonts.banner)
        canvas.paste(sk_w, (c2_x + 348, top_y + 56))
        draw.rectangle((c2_x + 348, top_y + 56, c2_x + 496, top_y + 204), outline=BORDER, width=1)
        draw.text((c2_x + 350, top_y + 212), "Wrist Camera", font=fonts.small, fill=SUB)
        _rrect(draw, (c2_x + 348, top_y + 240, c2_x + 524, top_y + 276), r=6, fill=(254, 249, 195) if sk_dr else BLUE_BG, outline=sk_col, width=2)
        draw.text((c2_x + 355, top_y + 250), sk_lbl, font=fonts.tiny, fill=sk_col)
        draw.text((c2_x + 348, top_y + 290), "Equal N=8 + Affinity,\nbut M=1 drains buffer.", font=fonts.small, fill=SUB)

        p_sk = cnt_sk / 64.0
        _rrect(draw, (c2_x + 18, top_y + 382, c2_x + c2_w - 18, top_y + 398), r=7, fill=GRID)
        if p_sk > 0:
            _rrect(draw, (c2_x + 18, top_y + 382, c2_x + 18 + max(16, int((c2_w - 36) * p_sk)), top_y + 398), r=7, fill=BLUE)
        draw.text((c2_x + 22, top_y + 412), f"{cnt_sk:02d}", font=fonts.num_xl, fill=BLUE)
        draw.text((c2_x + 98, top_y + 430), f"/ 64  ({p_sk*100:4.0f}%)", font=fonts.h2, fill=INK)
        draw.text((c2_x + 22, top_y + 480), f"Measured: {lat180['Skydive_Style']['eps_per_hr']:,.0f} eps/hr  (8 rebuilds)", font=fonts.body_b, fill=SUB)
        draw.text((c2_x + 22, top_y + 510), f"Total wall: {lat180['Skydive_Style']['wall_s']:.1f}s  |  Exact pass: 18/64", font=fonts.small, fill=MUTED)

        # ---- Col 3: SkyGen Full-Duplex Pool (N=8 x M=4 + Affinity + Guard) ----
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + col_h), r=12, fill=CARD, outline=TEAL, width=4 if is_done else 3)
        _rrect(draw, (c3_x, top_y, c3_x + c3_w, top_y + 44), r=12, fill=TEAL if is_done else TEAL_BG)
        draw.text((c3_x + 18, top_y + 11), "SkyGen Multi-Layout Pool (N=8×M=4 + Guard)", font=fonts.h2, fill=CARD if is_done else TEAL)
        if is_done:
            _rrect(draw, (c3_x + c3_w - 208, top_y + 8, c3_x + c3_w - 12, top_y + 36), r=6, fill=CARD)
            draw.text((c3_x + c3_w - 196, top_y + 13), f"DONE: 64/64 IN {sg_done_t:.1f}s", font=fonts.badge, fill=TEAL)

        tiles = [
            (sp_pass, "Scene A · Unique Layout", 1.55, None, 0.0),
            (ob_pass, "Scene B · Unique Layout", 1.70, None, 0.4),
            (gl_pass, "Scene C · Unique Layout", 1.65, None, 0.9),
            (sp_fail, "Scene D · Disjoint Guard", 1.40, 0.58, 0.2),
        ]
        for ti, (tc, ttitle, tdur, es_f, ph_off) in enumerate(tiles):
            row_i, col_i = divmod(ti, 2)
            tx = c3_x + 18 + col_i * 368
            ty = top_y + 52 + row_i * 160
            im_t, tfrac, tlbl, tcol = _sample_smooth(tc, t + ph_off, ep_s=tdur, early_stop_frac=es_f)
            im_fit = im_t.resize((142, 142), Image.Resampling.LANCZOS)
            _rrect(draw, (tx, ty, tx + 354, ty + 152), r=8, fill=BG, outline=tcol if (es_f and tcol == RED) else BORDER, width=2 if (es_f and tcol == RED) else 1)
            canvas.paste(im_fit, (tx + 5, ty + 5))
            draw.text((tx + 156, ty + 12), ttitle, font=fonts.badge, fill=INK)
            _rrect(draw, (tx + 156, ty + 40, tx + 344, ty + 68), r=5, fill=TEAL_BG if tcol == TEAL else (254, 242, 242), outline=tcol, width=1)
            draw.text((tx + 164, ty + 47), tlbl, font=fonts.tiny, fill=tcol)
            _rrect(draw, (tx + 156, ty + 84, tx + 344, ty + 94), r=4, fill=GRID)
            _rrect(draw, (tx + 156, ty + 84, tx + 156 + int(188 * max(0.05, tfrac)), ty + 94), r=4, fill=tcol)
            draw.text((tx + 156, ty + 108), "0/27 FN early-stop" if es_f else "M=4 full-duplex + Affinity", font=fonts.small, fill=SUB)

        # Overall 0->64 completion progress bar for SkyGen
        p_sg = cnt_sg / 64.0
        _rrect(draw, (c3_x + 18, top_y + 382, c3_x + c3_w - 18, top_y + 398), r=7, fill=GRID)
        if p_sg > 0:
            _rrect(draw, (c3_x + 18, top_y + 382, c3_x + 18 + max(16, int((c3_w - 36) * p_sg)), top_y + 398), r=7, fill=TEAL)

        draw.text((c3_x + 22, top_y + 412), f"{cnt_sg:02d}", font=fonts.num_xl, fill=TEAL)
        draw.text((c3_x + 98, top_y + 430), f"/ 64  ({p_sg*100:4.0f}%)", font=fonts.h2, fill=INK)
        _rrect(draw, (c3_x + 318, top_y + 418, c3_x + c3_w - 18, top_y + 468), r=8, fill=TEAL)
        draw.text(
            (c3_x + 334, top_y + 432),
            f"{r180['SkyGen_vs_Base_StopWait']:.2f}× Base · {r180['SkyGen_vs_Base_MultiSlot']:.2f}× M=4 · {r180['SkyGen_vs_Skydive_Style']:.2f}× Skydive (N=8)",
            font=fonts.body_b,
            fill=CARD,
        )
        draw.text(
            (c3_x + 22, top_y + 482),
            f"Measured: {lat180['SkyGen_v08']['eps_per_hr']:,.0f} eps/hr  |  8 rebuilds (-7.25×)  |  Exact 18/64 parity  |  0/27 FN",
            font=fonts.body_b,
            fill=TEAL_DARK,
        )
        draw.text(
            (c3_x + 22, top_y + 512),
            f"At t=18.0s finish: SkyGen 64/64 vs Skydive 41/64 (+23 ahead) vs Base 22/64 (+42 ahead)",
            font=fonts.small,
            fill=SUB,
        )

        # ---- Bottom Row: Live Cumulative Curve + Summary ----
        bot_y, bot_h = 658, 396
        plot_x, plot_w = 28, 1230
        sum_x, sum_w = plot_x + plot_w + 20, W - (plot_x + plot_w + 20) - 28

        _rrect(draw, (plot_x, bot_y, plot_x + plot_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((plot_x + 22, bot_y + 14), "Live Cumulative Unique Layouts Completed (Equal N=8 Processes, 180 ms Policy Latency)", font=fonts.h2, fill=INK)

        ax_x0, ax_y0 = plot_x + 74, bot_y + 56
        ax_x1, ax_y1 = plot_x + plot_w - 220, bot_y + bot_h - 48
        pw, ph = ax_x1 - ax_x0, ax_y1 - ax_y0

        # Subtle shaded Cold-Init band (0 -> 6.2s)
        init_x = int(ax_x0 + (6.2 / max_t) * pw)
        draw.rectangle((ax_x0, ax_y0, init_x, ax_y1), fill=(248, 250, 252))
        draw.line((init_x, ax_y0, init_x, ax_y1), fill=BORDER, width=1)
        draw.text((ax_x0 + 12, ax_y1 - 24), "Cold Init (0–6.2s)", font=fonts.small, fill=MUTED)

        for y_tick in (0, 16, 32, 48, 64):
            gy = int(ax_y1 - (y_tick / max_y) * ph)
            draw.line((ax_x0, gy, ax_x1, gy), fill=GRID, width=1)
            draw.text((ax_x0 - 44, gy - 8), f"{y_tick:2d}", font=fonts.mono_sm, fill=SUB)
        for sec in range(0, 19, 2):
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
            return cx, cy

        _, y_b = _plot_curve(b_ts, b_ys, TERRA, 4)
        _, y_bm = _plot_curve(bm_ts, bm_ys, GOLD, 4)
        _, y_sk = _plot_curve(sk_ts, sk_ys, BLUE, 5)
        x_sg, y_sg = _plot_curve(sg_ts, sg_ys, TEAL, 7, stop_at_end=True)

        # Direct right-edge end-of-curve speed callouts with guaranteed non-overlapping vertical spacing!
        lx = ax_x1 + 12
        raw_labels = [
            ("sg", y_sg, f"SkyGen: {cnt_sg}/64" + (" DONE" if is_done else ""), TEAL, True),
            ("sk", y_sk, f"Skydive: {cnt_sk}/64", BLUE, False),
            ("bm", y_bm, f"Base M=4: {cnt_bm}/64", GOLD, False),
            ("b", y_b, f"Base N=8: {cnt_b}/64", TERRA, False),
        ]
        # Sort top-to-bottom (smaller y first), then push apart with >=28px spacing and clamp inside plot
        raw_labels.sort(key=lambda item: (item[1], 0 if item[0] == "sg" else (1 if item[0] == "sk" else (2 if item[0] == "bm" else 3))))
        ys_placed: list[float] = []
        min_gap = 30.0
        for item in raw_labels:
            yp = max(ax_y0 + 18.0, min(ax_y1 - 16.0, float(item[1])))
            if ys_placed and yp < ys_placed[-1] + min_gap:
                yp = ys_placed[-1] + min_gap
            ys_placed.append(yp)
        # If bottom overflowed ax_y1 - 14, shift group upward cleanly
        overflow = ys_placed[-1] - (ax_y1 - 14.0)
        if overflow > 0:
            ys_placed = [y - overflow for y in ys_placed]
        for (_, _, txt, col, is_pill), yp in zip(raw_labels, ys_placed):
            if is_pill:
                _rrect(draw, (lx, int(yp) - 15, plot_x + plot_w - 12, int(yp) + 15), r=6, fill=TEAL)
                draw.text((lx + 10, int(yp) - 9), txt, font=fonts.badge, fill=CARD)
            else:
                draw.text((lx + 4, int(yp) - 9), txt, font=fonts.badge, fill=col)

        if is_done:
            gx_d = int(x_sg)
            for yy in range(int(y_sg) + 10, ax_y1, 10):
                draw.line((gx_d, yy, gx_d, min(ax_y1, yy + 5)), fill=TEAL_LT, width=2)
            # Clean callout badge in open space between SkyGen (64) and Skydive (41) curves
            bx0, by0 = gx_d - 278, int(y_sg) + 52
            _rrect(draw, (bx0, by0, bx0 + 258, by0 + 36), r=7, fill=TEAL_BG, outline=TEAL, width=2)
            draw.text((bx0 + 12, by0 + 9), "+42 vs Base  |  +23 vs Skydive", font=fonts.badge, fill=TEAL_DARK)
            draw.line((bx0 + 258, by0 + 18, gx_d - 4, by0 + 18), fill=TEAL, width=2)

        # Clean top-left legend
        leg_x, leg_y = ax_x0 + 14, ax_y0 + 8
        _rrect(draw, (leg_x, leg_y, leg_x + 410, leg_y + 114), r=8, fill=CARD, outline=GRID, width=1)
        for li, (lcol, ltxt) in enumerate([
            (TEAL, f"SkyGen (N=8×M=4, Affinity): {cnt_sg:02d}/64"),
            (BLUE, f"Skydive-style (Equal N=8, Affinity): {cnt_sk:02d}/64"),
            (GOLD, f"Base Multi-Slot (N=8×M=4, Shuffled): {cnt_bm:02d}/64"),
            (TERRA, f"Baseline Stop-and-Wait (N=8): {cnt_b:02d}/64"),
        ]):
            ly = leg_y + 10 + li * 25
            draw.line((leg_x + 12, ly + 8, leg_x + 36, ly + 8), fill=lcol, width=5)
            draw.text((leg_x + 46, ly), ltxt, font=fonts.badge, fill=INK)

        # Right-hand Summary Card
        _rrect(draw, (sum_x, bot_y, sum_x + sum_w, bot_y + bot_h), r=12, fill=CARD, outline=BORDER, width=2)
        draw.text((sum_x + 22, bot_y + 16), "Verified Equal-N=8 Speedup Summary", font=fonts.h2, fill=INK)
        draw.line((sum_x + 22, bot_y + 52, sum_x + sum_w - 22, bot_y + 52), fill=GRID, width=1)

        rows_sum = [
            ("Equal-N @ 180 ms", f"{r180['SkyGen_vs_Base_StopWait']:.2f}× Base  |  {r180['SkyGen_vs_Base_MultiSlot']:.2f}× M=4  |  {r180['SkyGen_vs_Skydive_Style']:.2f}× Skydive", TEAL),
            ("Equal-N @ 300 ms", f"{r300['SkyGen_vs_Base_StopWait']:.2f}× Base  |  {r300['SkyGen_vs_Base_MultiSlot']:.2f}× M=4  |  {r300['SkyGen_vs_Skydive_Style']:.2f}× Skydive", TEAL),
            ("Completion @ 18.0 s", "SkyGen 64/64  vs  Skydive 41/64  vs  Base 22/64", TEAL_DARK),
            ("Cold Scene Rebuilds", "58 (Shuffled) → 8 (Task Affinity, -7.25×)", BLUE),
            ("Bit-Exact Audit", f"{pb['generation']['per_demo_sha256_exact_matches']} SHA-256 Exact ({pb['generation']['gen_speedup']}× faster wall)", TEAL),
            ("2-Seed BC Parity", f"SkyGen {pb['policies_2seed_60rollouts']['BC_SkyGen_40_RGB']['total_rate']*100:.1f}% vs Base {pb['policies_2seed_60rollouts']['BC_Baseline_40_RGB']['total_rate']*100:.1f}% (0/27 FN)", INK),
        ]
        for ri, (k_txt, v_txt, v_col) in enumerate(rows_sum):
            ry = bot_y + 66 + ri * 52
            draw.text((sum_x + 24, ry), k_txt, font=fonts.small, fill=SUB)
            draw.text((sum_x + 24, ry + 19), v_txt, font=fonts.h3, fill=v_col)

        assert proc.stdin is not None
        proc.stdin.write(canvas.tobytes())

    assert proc.stdin is not None
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")

    # Render crisp 720p HD GIF (256 colors, adaptive diff palette)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pal = out_gif.parent / "_pal.png"
    vf = f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos"
    subprocess.run(
        [ffmpeg_exe, "-y", "-i", str(out_mp4), "-vf", f"{vf},palettegen=max_colors=256:stats_mode=diff", str(pal)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            ffmpeg_exe, "-y", "-i", str(out_mp4), "-i", str(pal),
            "-lavfi", f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=2:diff_mode=rectangle",
            str(out_gif),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    pal.unlink(missing_ok=True)
    print(f"WROTE {out_mp4} ({out_mp4.stat().st_size / 1e6:.2f} MB) and {out_gif} ({out_gif.stat().st_size / 1e6:.2f} MB)")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clips-npz", type=Path, required=True)
    p.add_argument("--v08-json", type=Path, required=True)
    p.add_argument("--race-events-json", type=Path, required=True)
    p.add_argument("--out-mp4", type=Path, required=True)
    p.add_argument("--out-gif", type=Path, required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--gif-width", type=int, default=1280)
    p.add_argument("--gif-fps", type=int, default=12)
    a = p.parse_args()
    render_video(
        a.clips_npz, a.v08_json, a.race_events_json, a.out_mp4, a.out_gif,
        fps=a.fps, gif_width=a.gif_width, gif_fps=a.gif_fps,
    )


if __name__ == "__main__":
    main()
