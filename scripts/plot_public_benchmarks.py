"""Generate publication-grade public benchmark charts (300-DPI PNG + Vector SVG) for SkyGen.

Strictly public benchmarks ONLY (MuJoCo 4.1, LIBERO-Spatial, LIBERO-Object, and open-source
baselines with explicit protocol annotations). Zero private identifiers.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# Consistent SkyGen light-paper editorial theme (crisp on white docs/papers & GitHub README)
C_NAVY = "#0f1c30"
C_MINT = "#0fa97a"
C_MINT_LIGHT = "#52f2c1"
C_BLUE = "#2563eb"
C_BLUE_LIGHT = "#60a5fa"
C_ORANGE = "#ea580c"
C_AMBER = "#d97706"
C_SLATE = "#64748b"
C_LIGHT_BG = "#f8fafc"
C_GRID = "#e2e8f0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "svg.fonttype": "none",
})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig1_throughput_speedup(
    mujoco_json: dict,
    libero_sp_json: dict,
    libero_obj_json: dict,
    flywheel_json: dict,
    out_dir: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(wspace=0.42)

    # --- Panel A: Comparison A — Pure-Engine Controlled S/P/F (Same Actor & Seeds, 0 Lost) ---
    mj_sp = mujoco_json["speedup"]
    lsp_cold = libero_sp_json["spf_vs_P_cold"]["speedup"]
    lsp_res = libero_sp_json["spf_vs_P_resident_online"]["speedup"]
    lobj_cold = libero_obj_json["spf_vs_P_cold"]["speedup"]
    lobj_res = libero_obj_json["spf_vs_P_resident_online"]["speedup"]

    groups = [
        f"MuJoCo 4.1\n(Eq 8p×2s, {mujoco_json['attempted']} eps)",
        "LIBERO-Spatial\n(1-GPU EGL, N=16)",
        "LIBERO-Object\n(1-GPU EGL, N=16)",
    ]
    x = np.arange(len(groups))
    w = 0.20

    s_vals = [1.0, 1.0, 1.0]
    p_cold_vals = [mj_sp["parallel_gain_P_over_S"], lsp_cold["parallel_gain_P_over_S"], lobj_cold["parallel_gain_P_over_S"]]
    p_res_vals = [0.0, lsp_res["parallel_gain_P_over_S"], lobj_res["parallel_gain_P_over_S"]]
    f_vals = [mj_sp["total_gain_F_over_S"], lsp_cold["total_gain_F_over_S"], lobj_cold["total_gain_F_over_S"]]

    # Plot MuJoCo as 3 centered bars (S, P_static, F) and LIBERO as 4 bars (S, P_cold, P_res, F)
    ax1.bar([0 - w, 1 - 1.5 * w, 2 - 1.5 * w], s_vals, w, label="S: Serial Cold Baseline", color="#94a3b8", edgecolor="white")
    b_pc = ax1.bar([0, 1 - 0.5 * w, 2 - 0.5 * w], p_cold_vals, w, label="P_cold / P_static (Naive Batch)", color=C_ORANGE, edgecolor="white")
    b_pr = ax1.bar([1 + 0.5 * w, 2 + 0.5 * w], p_res_vals[1:], w, label="P_res (Resident Static Pool)", color=C_BLUE, edgecolor="white")
    b_f = ax1.bar([0 + w, 1 + 1.5 * w, 2 + 1.5 * w], f_vals, w, label="SkyGen Full (Resident + Guard + Async)", color=C_MINT, edgecolor="white")

    for bars, col in [(b_pc, C_ORANGE), (b_pr, C_BLUE), (b_f, C_MINT)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.2f}×", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=col)

    notes = [
        (0.0, 9.8, f"Eq-Proc F/P = {mj_sp['skygen_arch_gain_F_over_P']:.2f}×\nvs S_warm = 8.26× | 0 lost"),
        (1.0 + 0.4 * w, 13.8, f"F/P_res = {lsp_res['skygen_arch_gain_F_over_P']:.2f}× | F/P_cold = {lsp_cold['skygen_arch_gain_F_over_P']:.2f}×\nvs S_warm = 8.92× | 0/7 FN"),
        (2.0 + 0.4 * w, 11.4, f"F/P_res = {lobj_res['skygen_arch_gain_F_over_P']:.2f}×* | F/P_cold = {lobj_cold['skygen_arch_gain_F_over_P']:.2f}×*\nvs S_warm = 6.61× | 0 lost"),
    ]
    for nx, ny, note in notes:
        ax1.text(
            nx, ny, note, ha="center", va="bottom", fontsize=7.9,
            color=C_NAVY, bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=C_MINT, lw=0.9),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.0)
    ax1.set_ylabel("Qualified Throughput Speedup (vs Serial Cold S = 1.0×)")
    ax1.set_ylim(0, 18.2)
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Pure Runtime Engine S/P/F (Identical Actor & Seeds)", pad=12)
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", edgecolor=C_GRID, fontsize=8.1)

    # --- Panel B: Comparison B — System-Level Pipeline Contrast (Explicitly Decomposed) ---
    b0 = flywheel_json["B0_stop_and_wait"]
    b1 = flywheel_json["B1_streaming"]
    b2 = flywheel_json["B2_full_flywheel"]

    labels_b = [
        "B0: Stop-and-Wait Baseline\n(N=4, sim 180ms/8-step wait,\nnoisy visual model, 28.8% pass)",
        "B2: 3-Layer Prototype\n(N=16, 2-phase spawn incl. 7.2s\noverhead, 77.5% pass)",
        "B1: L1+L2 Streaming Teacher\n(N=16, 0 VLM wait, privileged\nteacher->pure RGB, 77.5% pass)",
    ]
    qph_vals = [b0["qualified_per_hour"], b2["qualified_per_hour"], b1["qualified_per_hour"]]
    mult_vals = [v / b0["qualified_per_hour"] for v in qph_vals]
    wall_vals = [b0["wall_s"] / b0["wall_s"], b0["wall_s"] / b2["wall_s"], b0["wall_s"] / b1["wall_s"]]
    colors_b = [C_ORANGE, C_BLUE, C_MINT]

    yb = np.arange(len(labels_b))
    bars_b = ax2.barh(yb, qph_vals, height=0.50, color=colors_b, edgecolor="white")
    for bar, qph, mult, wm, col in zip(bars_b, qph_vals, mult_vals, wall_vals, colors_b):
        txt = f"{qph:,.0f} / hr  ({mult:.1f}× qual | {wm:.1f}× wall)" if mult > 1.05 else f"{qph:,.0f} / hr  (1.0× ref)"
        ax2.text(
            qph + 650, bar.get_y() + bar.get_height() / 2,
            txt,
            va="center", ha="left", fontsize=8.8, fontweight="bold", color=C_NAVY if col != C_ORANGE else C_ORANGE,
        )

    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Verified Pure-RGB Demos / Hour (Single GPU, Single Run)")
    ax2.set_xlim(0, 49000)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. System-Level Pipeline Contrast (LIBERO-Spatial 160 eps)", pad=12)

    fig.text(
        0.5, -0.04,
        "Scientific Scope (Single Run Each): Panel A uses identical actor & seeds (S=per-episode cold init; F/P_res = 1.07× Spatial, 0.93× Object*; MuJoCo 1.36× equal 8p×2s). "
        "Panel B combines N=4→16 procs + removing simulated 180ms/8-step VLM wait + privileged teacher pass rate (2.70×) = 11.5× wall × 2.70× pass = 31.0×; B2 < B1 due to 2-phase spawn.",
        ha="center", va="top", fontsize=7.9, color=C_SLATE,
    )
    fig.suptitle("SkyGen Real-Hardware Speedup Decomposition & Verified Pipeline Throughput", fontsize=14.0, fontweight="bold", color=C_NAVY, y=1.03)
    _save(fig, out_dir, "fig1_throughput_speedup")


def plot_fig2_cross_framework_matrix(libero_sp_json: dict, flywheel_json: dict, out_dir: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 5.9), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(wspace=0.50)

    # --- Panel A: Capability Matrix (Full-Text Verified Literature Comparison) ---
    frameworks = [
        "SpecRUA\n(arXiv:2612.14929v1)",
        "FlashRUA v3\n(arXiv:2612.13580v3)",
        "Robodive\n(Skydive-RUA v5.0)",
        "DexMimicGen\n(arXiv:2410.24185)",
        "SkyGen (Ours)\n3-Layer Unified",
    ]
    dims = [
        "Streaming\nControl",
        "Priv→RGB\nDecouple",
        "Resident\nPool",
        "StepGuard\nEarly-Stop",
        "Zero-VLM\nSE(3) Exp.",
        "Multi-Sim\nContract",
        "Batch-Safe\nInvariant",
        "0-Drift\nAudit",
    ]
    # 0 = Not Addressed, 1 = Prototype / Simulated / Partial, 2 = Hardware-Verified Implementation
    mat = np.array([
        [1, 0, 0, 0, 0, 0, 0, 0],  # SpecRUA: speculative VLM decode
        [1, 0, 0, 0, 0, 0, 0, 0],  # FlashRUA v3: parallel VLM calls
        [2, 0, 0, 1, 0, 1, 0, 0],  # Robodive: live VLM streaming + OTG/CCG
        [0, 0, 1, 0, 2, 1, 0, 1],  # DexMimicGen: object-centric SE(3) expansion
        [1, 2, 2, 2, 1, 2, 2, 2],  # SkyGen: L2 verified (6 ✓); L1 streaming & L3 expander prototype (2 ◐)
    ])

    cmap_colors = {0: "#f1f5f9", 1: "#fef3c7", 2: "#d1fae5"}
    sym_map = {0: "—", 1: "◐", 2: "✓"}
    txt_colors = {0: "#94a3b8", 1: "#b45309", 2: "#047857"}

    nrows, ncols = mat.shape
    for r in range(nrows):
        for c in range(ncols):
            v = mat[r, c]
            if r == nrows - 1 and v == 2:
                fc, tc = "#0fa97a", "white"
            elif r == nrows - 1 and v == 1:
                fc, tc = "#fde68a", "#92400e"
            else:
                fc, tc = cmap_colors[v], txt_colors[v]
            rect = patches.FancyBboxPatch(
                (c + 0.07, r + 0.09), 0.86, 0.82,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=fc, edgecolor="#cbd5e1" if r < nrows - 1 else C_NAVY, linewidth=0.9 if r < nrows - 1 else 1.4,
            )
            ax1.add_patch(rect)
            ax1.text(c + 0.5, r + 0.5, sym_map[v], ha="center", va="center", fontsize=13, fontweight="bold", color=tc)

    ax1.set_xlim(0, ncols)
    ax1.set_ylim(0, nrows)
    ax1.invert_yaxis()
    ax1.set_xticks(np.arange(ncols) + 0.5)
    ax1.set_xticklabels(dims, fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax1.xaxis.tick_top()
    ax1.set_yticks(np.arange(nrows) + 0.5)
    ax1.set_yticklabels(frameworks, fontsize=8.8, fontweight="bold", color=C_NAVY)
    for sp in ax1.spines.values():
        sp.set_visible(False)
    ax1.tick_params(length=0)
    ax1.set_title("A. Composable Engineering Scope (Evidence-Tiered)", pad=36)

    ax1.text(
        0.0, -0.07,
        "✓ Hardware-Verified Implementation    ◐ Implemented / Simulated or Prototype Scope    — Outside Scope",
        transform=ax1.transAxes, fontsize=8.1, color=C_SLATE,
    )

    # --- Panel B: Strict Same-Actor Runtime Decomposition (NO Cross-Protocol VLM Mixing!) ---
    entries = [
        ("LIBERO-Object\nF vs P_res (N=16)*", 0.93, C_ORANGE, "0.93× (0 early-stops, incl. ~2.5s check)"),
        ("LIBERO-Spatial\nF vs P_res (N=16)", libero_sp_json["spf_vs_P_resident_online"]["speedup"]["skygen_arch_gain_F_over_P"], C_BLUE_LIGHT, "1.07× total (1.15× warm, 0/7 FN)"),
        ("MuJoCo 4.1 Stack\nF vs P_static (Eq 8p×2s)", 1.36, C_BLUE, "1.36× eq-proc (-34.7% ticks, 0 lost)"),
        ("LIBERO-Spatial\nF vs P_cold (N=16)", libero_sp_json["spf_vs_P_cold"]["speedup"]["skygen_arch_gain_F_over_P"], C_BLUE, "1.61× vs cold naive batch (0 lost)"),
        ("LIBERO-Spatial\nF vs S_warm (1-proc res)", 8.92, C_MINT, "8.92× vs warm serial (Object: 6.61×)"),
        ("LIBERO-Spatial\nF vs S_cold (1-proc cold)", libero_sp_json["spf_vs_P_cold"]["speedup"]["total_gain_F_over_S"], "#047857", "12.79× vs cold serial (Object: 9.50×)"),
    ]
    y2 = np.arange(len(entries))
    vals2 = [e[1] for e in entries]
    cols2 = [e[2] for e in entries]
    bars2 = ax2.barh(y2, vals2, height=0.56, color=cols2, edgecolor="white")
    for bar, (_, val, col, txt) in zip(bars2, entries):
        ax2.text(val + 0.35, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_NAVY)

    ax2.axvline(1.0, color=C_SLATE, linestyle=":", linewidth=1.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([e[0] for e in entries], fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Same-Actor Verified Speedup Multiplier (No VLM-Loop Conflation)")
    ax2.set_xlim(0, 22.5)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. SkyGen Equal-Actor Speedup Decomposition (All Denominators)", pad=14)

    fig.text(
        0.5, -0.04,
        "Strict Protocol Separation: External papers measure live VLM-in-the-loop latency (SpecRUA 1.18–1.23×, FlashRUA 2.13–5.60×, Robodive 6.92–9.04×) or demo multiplication "
        "(DexMimicGen 60→21k) and are NOT placed on SkyGen's offline simulator-runtime axis. SkyGen's 6 ✓ core components compose cleanly with any Layer-1 VLM/agent.",
        ha="center", va="top", fontsize=8.0, color=C_SLATE,
    )
    fig.suptitle("Composable Architecture Scope & Honest Same-Actor Speedup Decomposition", fontsize=14.0, fontweight="bold", color=C_NAVY, y=1.08)
    _save(fig, out_dir, "fig2_cross_framework_matrix")


def plot_fig3_latency_breakdown(
    libero_sp_json: dict,
    libero_obj_json: dict,
    libero_n8_pass12_sp: dict,
    mujoco_50: dict,
    mujoco_70: dict,
    out_dir: Path,
) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.subplots_adjust(wspace=0.30)

    # --- Panel A: Cold-Boot Elimination on LIBERO-Spatial (240 eps, 1 GPU) ---
    a_cold = libero_sp_json["spf_vs_P_cold"]["arms"]
    a_res = libero_sp_json["spf_vs_P_resident_online"]["arms"]
    arms_lbl = ["S\n(Serial Cold)", "P_cold\n(N=16)", "P_res\n(N=16)", "SkyGen F\n(Auto+Guard)"]
    boot_s = [a_cold["S"]["cold_boot_s"], a_cold["P"]["cold_boot_s"], a_res["P"]["cold_boot_s"], a_cold["F"]["cold_boot_s"]]
    warm_s = [a_cold["S"]["warm_s"], a_cold["P"]["warm_s"], a_res["P"]["warm_s"], a_cold["F"]["warm_s"]]
    xa = np.arange(len(arms_lbl))

    ax1.bar(xa, boot_s, 0.50, label="Cold Boot / Init Overhead", color=C_ORANGE, edgecolor="white")
    ax1.bar(xa, warm_s, 0.50, bottom=boot_s, label="Active Physics + EGL + HDF5", color=C_BLUE, edgecolor="white")
    for xi, (bs, ws) in enumerate(zip(boot_s, warm_s)):
        tot = bs + ws
        pct = 100.0 * bs / tot
        ax1.text(xi, tot + 6, f"{tot:.1f}s\n({pct:.0f}% boot)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=C_NAVY)

    ax1.set_xticks(xa)
    ax1.set_xticklabels(arms_lbl, fontsize=8.6)
    ax1.set_ylabel("Wall-Clock Time for 240 Episodes (seconds)")
    ax1.set_ylim(0, 390)
    ax1.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_title("A. Cold-Boot Elimination (LIBERO-Spatial)", pad=10)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    # --- Panel B: L0 Hardware Profiling (c_p vs c_r) Explaining Auto-Online Gate ---
    p_sp128 = libero_sp_json["l0_profile_128"]
    p_sp256 = libero_sp_json["l0_profile_256"]
    p_ob128 = libero_obj_json["l0_profile_128"]
    p_ob256 = libero_obj_json["l0_profile_256"]

    prof_lbl = ["Spatial\n128²", "Spatial\n256²", "Object\n128²", "Object\n256²"]
    cp_ms = [p_sp128["c_p_ms_per_step"], p_sp256["c_p_ms_per_step"], p_ob128["c_p_ms_per_step"], p_ob256["c_p_ms_per_step"]]
    cr_ms = [p_sp128["c_r_ms_per_step"], p_sp256["c_r_ms_per_step"], p_ob128["c_r_ms_per_step"], p_ob256["c_r_ms_per_step"]]
    ub = [p_sp128["pass12_theoretical_upper_bound"], p_sp256["pass12_theoretical_upper_bound"], p_ob128["pass12_theoretical_upper_bound"], p_ob256["pass12_theoretical_upper_bound"]]
    xb = np.arange(len(prof_lbl))

    ax2.bar(xb, cp_ms, 0.48, label="Physics Step c_p (CPU MuJoCo)", color=C_NAVY, edgecolor="white")
    ax2.bar(xb, cr_ms, 0.48, bottom=cp_ms, label="EGL Render c_r (GPU)", color=C_MINT, edgecolor="white")
    for xi, (cp, cr, u) in enumerate(zip(cp_ms, cr_ms, ub)):
        ax2.text(xi, cp + cr + 0.25, f"c_r={cr:.2f}ms\nUB={u:.2f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#047857")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(prof_lbl, fontsize=8.8)
    ax2.set_ylabel("Per-Step Latency (ms / step)")
    ax2.set_ylim(0, 12.6)
    ax2.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_title("B. L0 Roofline (Auto-Online Gate)", pad=10)
    ax2.legend(loc="lower right", fontsize=7.9, frameon=True, facecolor="white")
    ax2.text(
        0.5, 0.95,
        "Empirical Check (N=8): Forced Pass1→2 (5.21×) < Online (7.34×)\nL0 Auto-Gate prevents Pass1→2 regression when c_r/c_p < 0.5",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.6, color="#065f46",
        bbox=dict(boxstyle="round,pad=0.3", fc="#ecfdf5", ec=C_MINT, lw=0.8),
    )

    # --- Panel C: StepGuard Physics Tick Savings (Equal-Process MuJoCo 4.1) ---
    cats = ["50% Slip\n(Equal 8p×2s)", "70% Slip\n(Equal 8p×2s)"]
    p_ticks = [mujoco_50["arms"]["P"]["ticks_executed"] / 1000.0, mujoco_70["arms"]["P"]["ticks_executed"] / 1000.0]
    f_ticks = [mujoco_50["arms"]["F"]["ticks_executed"] / 1000.0, mujoco_70["arms"]["F"]["ticks_executed"] / 1000.0]
    saved_ticks = [mujoco_50["arms"]["F"]["ticks_saved"] / 1000.0, mujoco_70["arms"]["F"]["ticks_saved"] / 1000.0]
    xc = np.arange(len(cats))
    wc = 0.34

    ax3.bar(xc - wc / 2, p_ticks, wc, label="Arm P: Full Horizon (No Guard)", color=C_ORANGE, edgecolor="white")
    ax3.bar(xc + wc / 2, f_ticks, wc, label="Arm F: Executed Ticks", color=C_MINT, edgecolor="white")
    ax3.bar(xc + wc / 2, saved_ticks, wc, bottom=f_ticks, label="Arm F: Saved by StepGuard", color="#e2e8f0", edgecolor=C_MINT, hatch="//", linewidth=0.9)

    for xi, (pt, ft, sv) in enumerate(zip(p_ticks, f_ticks, saved_ticks)):
        pct = 100.0 * sv / pt
        ax3.text(xi + wc / 2, ft + sv + 1.8, f"-{pct:.1f}% ticks\n(0 lost)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#047857")
        ax3.text(xi - wc / 2, pt + 1.8, f"{pt:.1f}k", ha="center", va="bottom", fontsize=8.2, color=C_ORANGE)

    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats, fontsize=8.8)
    ax3.set_ylabel("Total Simulated Physics Ticks (thousands)")
    ax3.set_ylim(0, max(p_ticks) * 1.32)
    ax3.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.set_title("C. StepGuard Tick Savings (MuJoCo)", pad=10)
    ax3.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")

    fig.suptitle("Latency Profiling, L0 Auto-Gating & Early-Stop Efficiency Analysis (Real Measured JSONs)", fontsize=14.0, fontweight="bold", color=C_NAVY, y=1.03)
    _save(fig, out_dir, "fig3_latency_breakdown")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mujoco-1024", required=True)
    parser.add_argument("--mujoco-50", required=True)
    parser.add_argument("--mujoco-70", required=True)
    parser.add_argument("--libero-spatial", required=True)
    parser.add_argument("--libero-object", required=True)
    parser.add_argument("--libero-n8-pass12", required=True)
    parser.add_argument("--flywheel", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    mj_1024 = json.loads(Path(args.mujoco_1024).read_text(encoding="utf-8"))
    mj_50 = json.loads(Path(args.mujoco_50).read_text(encoding="utf-8"))
    mj_70 = json.loads(Path(args.mujoco_70).read_text(encoding="utf-8"))
    lsp = json.loads(Path(args.libero_spatial).read_text(encoding="utf-8"))
    lob = json.loads(Path(args.libero_object).read_text(encoding="utf-8"))
    ln8 = json.loads(Path(args.libero_n8_pass12).read_text(encoding="utf-8"))
    fw = json.loads(Path(args.flywheel).read_text(encoding="utf-8"))

    plot_fig1_throughput_speedup(mj_1024, lsp, lob, fw, out_dir)
    plot_fig2_cross_framework_matrix(lsp, fw, out_dir)
    plot_fig3_latency_breakdown(lsp, lob, ln8, mj_50, mj_70, out_dir)
    print(f"CHARTS_WRITTEN -> {out_dir}")


if __name__ == "__main__":
    main()
