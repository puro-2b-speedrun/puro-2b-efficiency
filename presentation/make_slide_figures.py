#!/usr/bin/env python3
"""Minimalist Keynote / main-hoa-v2 Fig 3 & Fig 4 style figures for Puro-2B slides.

Design system modeled directly on main-hoa-v2.pdf Fig 3 & Fig 4:
- Colors: Deep Ocean Teal-Blue (#0B4F78), Fresh Lime-Green (#67B32E),
          Soft Slate (#94A3B8), Focal Crimson (#C62828).
- Zero text boxes inside plots, zero hatching clutter, zero multi-line annotations.
- Clean top-centered borderless legends, minimal light gridlines on value axis only,
  all unnecessary spines removed, large regular-weight sans-serif labels (11-13 pt).
"""
import json
import pathlib
import shutil
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.5,
    "font.weight": "normal",
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.labelweight": "normal",
    "xtick.labelsize": 10.8,
    "ytick.labelsize": 11.0,
    "legend.fontsize": 10.8,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E5E7EB",
    "grid.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Exact main-hoa-v2.pdf Fig 3 & Fig 4 palette
TEAL = "#0B4F78"
GREEN = "#67B32E"
RED = "#C62828"
SLATE = "#94A3B8"
DARK = "#1F2937"
MUTED = "#6B7280"
SOFT_GREEN = "#E9F5DF"

HERE = pathlib.Path(__file__).resolve().parent
OUT_DIR = HERE / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPO_RESULTS = pathlib.Path("/mnt/e/puro/puro-2b-efficiency/results")
LIVE_PNG = pathlib.Path("/mnt/e/puro/loss_vs_gpu_hours_5090.png")
ART_DIR = pathlib.Path("/home/zzy/.gemini/antigravity-cli/brain/538333dc-f7ca-40e7-a733-0b49ba0f1b4f")


def style_hbar(ax):
    """Exact Fig 3 axis treatment: no top/right/bottom spines, thin x=0 spine, light vertical grid."""
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["left"].set_linewidth(0.8)
    ax.tick_params(axis="x", length=0, colors=MUTED, pad=6)
    ax.tick_params(axis="y", length=0, colors=DARK, pad=8)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)


def style_line(ax):
    """Exact Fig 4 axis treatment: bottom axis only, light horizontal grid, crisp ticks."""
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", length=0, colors=MUTED, pad=6)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.7)
    ax.set_axisbelow(True)


def bar_val(ax, x_val, y_val, text, inside_thresh, color_out=DARK, fontsize=10.8):
    """Place number cleanly inside bar (white) if wide enough, else right outside (Fig 3 rule)."""
    if x_val >= inside_thresh:
        ax.text(x_val - inside_thresh * 0.08, y_val, text, va="center", ha="right",
                color="white", fontsize=fontsize, fontweight="bold")
    else:
        ax.text(x_val + inside_thresh * 0.06, y_val, text, va="center", ha="left",
                color=color_out, fontsize=fontsize, fontweight="bold")


def save_fig(fig, stem):
    tmp = OUT_DIR / f".{stem}.tmp.pdf"
    fig.savefig(tmp, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    tmp.replace(OUT_DIR / f"{stem}.pdf")


def prepare_hero():
    hero_src = ART_DIR / "hero_banner_1798426423793.jpg"
    if hero_src.exists():
        img = Image.open(hero_src)
        w, h = img.size
        img.crop((0, int(h * 0.08), w, int(h * 0.92))).save(OUT_DIR / "hero_banner.jpg", quality=95)


# ---------------------------------------------------------------------------
# FIG 00 (Slide 2): Cumulative Stacked H100 Compute (Phase 1 + Phase 2!)
# Exact Fig 3 minimalist style: every row stacks cleanly onto the previous row,
# with Phase 1 (Teal) + Phase 2 (Green) explicitly visible inside each bar.
# ---------------------------------------------------------------------------
def make_fig00_all_speedups():
    fig, ax = plt.subplots(figsize=(10.4, 3.95))

    labels = [
        "1. Official Dense (1.40T)",
        "2. + FastGroupedMoE (k=3)",
        "3. + Phase-1 RegMix",
        "4. + Phase-2 Tail-55%",
    ]
    # Exact H100 1.40T split: P1=439B (31.37%), P2=960B (68.63%)
    # Step 2: x0.8935 (9.65/10.80 s/it on 4xH100) to BOTH phases
    # Step 3: x0.85 to P1 only (439B -> 373B)
    # Step 4: x0.55 to P2 only (960B -> 528B), combined with Steps 2 & 3
    p1 = np.array([31.37, 28.03, 23.83, 23.83])
    p2 = np.array([68.63, 61.32, 61.32, 33.73])
    tot = p1 + p2

    y = np.arange(len(labels))
    h = 0.48
    ax.barh(y, p1, height=h, color=TEAL, label="Phase 1 (439B → 373B)", zorder=3)
    ax.barh(y, p2, left=p1, height=h, color=GREEN, label="Phase 2 (960B → 528B)", zorder=3)
    ax.invert_yaxis()

    # Crisp segment percentages inside each bar (white bold)
    for i in range(len(labels)):
        ax.text(p1[i] / 2.0, i, f"{p1[i]:.0f}%", va="center", ha="center",
                color="white", fontsize=11.0, fontweight="bold", zorder=5)
        ax.text(p1[i] + p2[i] / 2.0, i, f"{p2[i]:.0f}%", va="center", ha="center",
                color="white", fontsize=11.0, fontweight="bold", zorder=5)

    # Total values cleanly outside bar ends (row 3 stays left of the 70% dashed line)
    ax.text(tot[0] + 1.5, 0, "100%", va="center", ha="left", color=DARK, fontsize=11.2, fontweight="bold")
    ax.text(tot[1] + 1.5, 1, "89% (-11%)", va="center", ha="left", color=DARK, fontsize=11.2, fontweight="bold")
    ax.text(tot[2] + 1.5, 2, "85% (-15%)", va="center", ha="left", color=DARK, fontsize=11.2, fontweight="bold")
    ax.text(tot[3] + 1.4, 3, "58%", va="center", ha="left", color=GREEN, fontsize=11.5, fontweight="bold")

    # Target line (behind bars so it never slices through white text)
    ax.axvline(70.0, color=RED, ls="--", lw=1.6, zorder=2)
    ax.text(71.6, 3.50, "Target: 70% (-30%)", ha="left", va="center",
            color=RED, fontsize=11.0, fontweight="bold")

    # Single focal green callout cleanly in open right whitespace
    ax.annotate(
        "-42% combined\n(35.64% vs 35.28%)",
        xy=(65.5, 3.0), xytext=(95.5, 2.72),
        ha="center", va="center", fontsize=11.0, fontweight="bold", color=GREEN,
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.2, connectionstyle="arc3,rad=-0.16"),
    )

    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.04),
              frameon=False, ncol=2, handlelength=1.1, handleheight=1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.5)
    ax.set_ylim(3.78, -0.52)
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Cumulative H100 Compute (% of 1.40T Baseline)", labelpad=8)
    style_hbar(ax)

    save_fig(fig, "fig00_all_speedups")


# ---------------------------------------------------------------------------
# FIG 01 (Slide 3): Baseline FLOPs & Stage GPU-Hours (Fig 3 Style)
# ---------------------------------------------------------------------------
def make_fig01():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.42)

    # Panel (a)
    l1 = ["Dense MLP", "Attention", "LM Head"]
    v1 = [54.1, 30.0, 15.9]
    y1 = np.arange(3)
    ax1.barh(y1, v1, height=0.46, color=[TEAL, SLATE, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, v in enumerate(v1):
        bar_val(ax1, v, i, f"{v:.1f}%", 20.0)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=11.5)
    ax1.set_xlim(0, 62)
    ax1.set_xticks([0, 20, 40, 60])
    ax1.set_xticklabels(["0%", "20%", "40%", "60%"])
    ax1.set_title("Per-Token FLOPs (2B, S=4096)", pad=12)
    style_hbar(ax1)

    # Panel (b)
    l2 = ["Phase 2 (960B)", "Phase 1 (439B)"]
    v2 = [16.51, 6.01]
    y2 = np.arange(2)
    ax2.barh(y2, v2, height=0.42, color=[TEAL, SLATE], zorder=3)
    ax2.invert_yaxis()
    for i, (v, t) in enumerate(zip(v2, ["16.5k (73%)", "6.0k (27%)"])):
        bar_val(ax2, v, i, t, 8.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=11.5)
    ax2.set_ylim(1.65, -0.65)
    ax2.set_xlim(0, 20.5)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_xticklabels(["0", "5k", "10k", "15k", "20k"])
    ax2.set_title("Official 22.5k GPU-Hours Split", pad=12)
    style_hbar(ax2)

    save_fig(fig, "fig01_bottleneck_audit")


# ---------------------------------------------------------------------------
# FIG 02 (Slide 4): H100 Single-Layer MLP Wall-Clock (Fig 3 Style)
# ---------------------------------------------------------------------------
def make_fig02():
    fig, ax = plt.subplots(figsize=(6.0, 3.45))
    labels = ["TEGrouped FP8", "TEGrouped BF16", "Dense FP8", "FastMoE v3"]
    vals = [6.87, 5.26, 3.08, 1.36]
    cols = [RED, SLATE, TEAL, GREEN]
    y = np.arange(4)
    ax.barh(y, vals, height=0.48, color=cols, zorder=3)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        bar_val(ax, v, i, f"{v:.2f} ms", 3.0)

    ax.annotate("-56%", xy=(2.90, 2.95), xytext=(4.35, 2.35),
                va="center", ha="left", fontsize=12.0, fontweight="bold", color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.2, connectionstyle="arc3,rad=0.22"))

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.2)
    ax.set_xlim(0, 7.6)
    ax.set_xticks([0, 2, 4, 6])
    ax.set_xlabel("Single-Layer Time (ms, H100)", labelpad=6)
    ax.set_title("True-2B MLP Layer (MBS=2)", pad=10)
    style_hbar(ax)

    save_fig(fig, "fig02_h100_moe_kernel")


# ---------------------------------------------------------------------------
# FIG 03 (Slide 5): Router Scale=2.5 & True-2B Transfer (Exact Fig 4 Style!)
# ---------------------------------------------------------------------------
def make_fig03():
    s4way = json.loads((REPO_RESULTS / "router_scale_ablation_41134/summary_4way.json").read_text())
    s4_2b = json.loads((REPO_RESULTS / "s4_2b_10b_val_curves.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.35))
    fig.subplots_adjust(wspace=0.28)

    steps = [50, 100, 150, 200, 250, 300]
    curves = s4way["curves_val_loss"]
    ax1.plot(steps, [curves["moe_k2_s1p0"][str(s)] for s in steps], color=RED, lw=2.2, label="scale=1.0")
    ax1.plot(steps, [curves["moe_k2_s2p5"][str(s)] for s in steps], color=GREEN, lw=2.4, label="scale=2.5")
    ax1.plot(steps, [curves["dense"][str(s)] for s in steps], color=TEAL, ls="--", lw=2.0, label="Dense")
    ax1.text(304, curves["moe_k2_s1p0"]["300"] + 0.10, "3.41", color=RED, fontsize=10.2, fontweight="bold", va="bottom")
    ax1.text(304, curves["moe_k2_s2p5"]["300"] - 0.06, "3.33", color=GREEN, fontsize=10.2, fontweight="bold", va="top")
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=3, handlelength=1.4)
    ax1.set_xlim(45, 330)
    ax1.set_ylim(2.82, 7.5)
    ax1.set_xticks([50, 150, 250, 300])
    ax1.set_yticks([3.0, 5.0, 7.0])
    ax1.set_xlabel("0.35B Step (LR → 1e-5)", labelpad=6)
    ax1.set_ylabel("Val Loss (nats)")
    style_line(ax1)

    runs = s4_2b["runs"]
    for key, lbl, col, ls in [
        ("s4_2b_10b_dense_nat", "Dense (34.5%)", TEAL, "--"),
        ("s4_2b_10b_moe_k3_4in1", "MoE k=3 (35.1%)", GREEN, "-"),
    ]:
        pts = sorted((int(k), v) for k, v in runs[key]["in_run_val_loss"].items() if int(k) >= 500)
        xs = [p[0] * 2.097 / 1000.0 for p in pts]
        ys = [p[1] for p in pts]
        ax2.plot(xs, ys, color=col, ls=ls, lw=2.4, label=lbl)
    ax2.text(10.6, 2.18, "2.15", color=TEAL, fontsize=10.2, fontweight="bold")
    ax2.text(10.6, 2.10, "2.14", color=GREEN, fontsize=10.2, fontweight="bold")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2, handlelength=1.4)
    ax2.set_xlim(1.0, 11.4)
    ax2.set_ylim(2.05, 2.95)
    ax2.set_xticks([2, 5, 8, 10])
    ax2.set_xticklabels(["2B", "5B", "8B", "10B"])
    ax2.set_yticks([2.1, 2.5, 2.9])
    ax2.set_xlabel("True-2B Tokens (19/19 wins)", labelpad=6)
    style_line(ax2)

    save_fig(fig, "fig03_variance_and_true2b")


# ---------------------------------------------------------------------------
# FIG 04 (Slide 6): Architecture Extensions & 25% Mix-MTP (Fig 3 Style)
# ---------------------------------------------------------------------------
def make_fig04():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.08, 1.02]})
    fig.subplots_adjust(wspace=0.45)

    # Panel (a): 0.6B Avg-15 horizontal bars
    l1 = ["Base k=3", "+ AttnRes", "+ Engram", "+ Shared+k2", "+ MTP-1"]
    v1 = [28.28, 28.50, 28.78, 28.98, 29.13]
    y1 = np.arange(5)
    ax1.barh(y1, v1, height=0.50, color=[SLATE, TEAL, TEAL, GREEN, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, v in enumerate(v1):
        ax1.text(v + 0.04, i, f"{v:.2f}%", va="center", ha="left", fontsize=10.6,
                 fontweight="bold", color=DARK)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=11.0)
    ax1.set_xlim(27.8, 29.65)
    ax1.set_xticks([28.0, 28.5, 29.0, 29.5])
    ax1.set_xlabel("0.6B Official Puro-15 (%)")
    ax1.set_title("0.6B Frontier Sweep", pad=10)
    style_hbar(ax1)

    # Panel (b): 100% MTP vs 25% Mix-MTP (paired clean metrics)
    l2 = ["100% MTP", "25% Mix-MTP"]
    y2 = np.arange(2)
    ax2.barh(y2, [3.62, 3.01], height=0.42, color=[RED, GREEN], zorder=3)
    ax2.invert_yaxis()
    ax2.text(3.52, 0, "3.62 s  (32.8 GB)", va="center", ha="right", color="white", fontsize=10.8, fontweight="bold")
    ax2.text(2.91, 1, "3.01 s  (31.2 GB)", va="center", ha="right", color="white", fontsize=10.8, fontweight="bold")
    ax2.annotate("-49% MTP tax\n6/6 vs random", xy=(3.05, 1.0), xytext=(3.85, 0.55),
                 va="center", ha="left", fontsize=10.5, fontweight="bold", color=GREEN,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0, connectionstyle="arc3,rad=0.2"))
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=11.2)
    ax2.set_xlim(0, 5.2)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("Cross-Node 2B Step Time (s)")
    ax2.set_title("25% Loss-Guided Mix-MTP", pad=10)
    style_hbar(ax2)

    save_fig(fig, "fig04_puronext_mtp")


# ---------------------------------------------------------------------------
# FIG 05 (Slide 7): 5 Macro-Domain Paired RegMix + 439B Epochs (EXACT Fig 3!)
# ---------------------------------------------------------------------------
def make_fig05():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.55), gridspec_kw={"width_ratios": [1.18, 0.92]})
    fig.subplots_adjust(wspace=0.40)

    # Panel (a): 5 clean macro-domains paired (Natural vs RegMix) — EXACT Fig 3 paired bars!
    doms = ["Nemotron Web+Synth", "Math + Code", "Public EN + Synth", "Public ZH Web", "ArXiv"]
    nat = [49.2, 14.1, 19.5, 10.7, 6.4]
    opt = [24.9, 34.7, 22.8, 15.6, 2.0]
    y = np.arange(len(doms))
    h = 0.34
    ax1.barh(y - h / 2, nat, height=h, color=TEAL, label="Baseline (Natural)", zorder=3)
    ax1.barh(y + h / 2, opt, height=h, color=GREEN, label="Ours (RegMix-Puro15)", zorder=3)
    ax1.invert_yaxis()
    for i, (n, o) in enumerate(zip(nat, opt)):
        bar_val(ax1, n, i - h / 2, f"{n:.0f}%", 14.0, TEAL, 9.8)
        bar_val(ax1, o, i + h / 2, f"{o:.0f}%", 14.0, GREEN, 9.8)

    ax1.legend(loc="lower center", bbox_to_anchor=(0.45, 1.02), frameon=False, ncol=2, handlelength=1.1)
    ax1.set_yticks(y)
    ax1.set_yticklabels(doms, fontsize=10.6)
    ax1.set_xlim(0, 56)
    ax1.set_xticks([0, 20, 40])
    ax1.set_xticklabels(["0%", "20%", "40%"])
    ax1.set_xlabel("Phase-1 Token Share (%)")
    style_hbar(ax1)

    # Panel (b): Full 439B Epochs
    m_lbl = ["Code", "Math", "ZH Web", "EN Web", "ArXiv"]
    ep = [2.44, 1.19, 0.87, 0.84, 0.31]
    y2 = np.arange(5)
    ax2.barh(y2, ep, height=0.48, color=[GREEN if e < 2.0 else TEAL for e in ep], zorder=3)
    ax2.invert_yaxis()
    ax2.axvline(4.0, color=RED, ls="--", lw=1.6, zorder=4)
    ax2.text(3.85, 4.2, "4.0× limit", ha="right", va="center", color=RED, fontsize=10.5, fontweight="bold")
    for i, v in enumerate(ep):
        bar_val(ax2, v, i, f"{v:.2f}×", 1.5)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(m_lbl, fontsize=11.0)
    ax2.set_xlim(0, 4.5)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xlabel("439B Epochs (×)")
    ax2.set_title("Repetition Audit", pad=12)
    style_hbar(ax2)

    save_fig(fig, "fig05_regmix_audit")


# ---------------------------------------------------------------------------
# FIG 06 (Slide 8): Phase-2 Ramp & Clean Horizontal Bar Comparison (Fig 3!)
# ---------------------------------------------------------------------------
def make_fig06():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.44)

    # Panel (a): Clean 10-decile ramp
    math_ramp = [19.9, 20.6, 21.3, 22.1, 23.0, 24.0, 25.0, 26.0, 27.0, 27.9]
    x = np.arange(10)
    cols = [SLATE] * 4 + [TEAL] * 6
    ax1.bar(x, math_ramp, width=0.68, color=cols, alpha=0.88, zorder=3)
    ax1.axvline(3.5, color=RED, ls="--", lw=1.6, zorder=4)
    ax1.text(1.5, 30.2, "Skipped", ha="center", fontsize=10.8, color=MUTED, fontweight="bold")
    ax1.text(6.7, 30.2, "Tail-55%", ha="center", fontsize=10.8, color=TEAL, fontweight="bold")
    ax1.set_xticks([0, 3.5, 9])
    ax1.set_xticklabels(["0%", "45%", "100%"])
    ax1.set_ylim(15, 32.5)
    ax1.set_yticks([15, 20, 25, 30])
    ax1.set_yticklabels(["15%", "20%", "25%", "30%"])
    ax1.set_xlabel("Phase-2 Stream (960B)")
    ax1.set_ylabel("Math Share")
    ax1.set_title("Phase-2 Quality Ramp", pad=10)
    style_line(ax1)

    # Panel (b): Clean 4-bar horizontal comparison (Fig 3 style)
    l2 = ["Dense Tail-55%", "Dense 100%", "MoE Unif-65%", "MoE Tail-55%"]
    v2 = [34.97, 35.28, 35.57, 35.64]
    y2 = np.arange(4)
    ax2.barh(y2, v2, height=0.48, color=[SLATE, TEAL, GREEN, GREEN], zorder=3)
    ax2.invert_yaxis()
    for i, v in enumerate(v2):
        ax2.text(v + 0.03, i, f"{v:.2f}%", va="center", ha="left", fontsize=10.8, fontweight="bold",
                 color=GREEN if i == 3 else DARK)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=11.0)
    ax2.set_xlim(34.6, 36.1)
    ax2.set_xticks([34.8, 35.2, 35.6, 36.0])
    ax2.set_xlabel("True-2B Official Puro-15 (%)")
    ax2.set_title("Two-Stage Proxy (14–17B tok)", pad=10)
    style_hbar(ax2)

    save_fig(fig, "fig06_phase2_pareto")


# ---------------------------------------------------------------------------
# FIG 07 (Slide 10): Will 17B Results Hold at 1.4T?
# Panel (a): Overtraining Dividend (Fig 3)  |  Panel (b): Blind 2B Fit (Fig 4)
# ---------------------------------------------------------------------------
def make_fig07():
    d = json.loads((REPO_RESULTS / "sprint2_scaling_law_p1.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.50), gridspec_kw={"width_ratios": [1.02, 1.08]})
    fig.subplots_adjust(wspace=0.34)

    # Panel (a): Overtraining dividend horizontal bars (put FIRST for instant intuition!)
    l1 = ["2B (7 TPP, proxy)", "0.6B (17 TPP)", "0.6B (56 TPP)", "0.17B (220 TPP)"]
    v1 = [0.56, 0.40, 1.19, 1.45]
    y1 = np.arange(4)
    ax1.barh(y1, v1, height=0.48, color=[SLATE, SLATE, TEAL, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, v in enumerate(v1):
        bar_val(ax1, v, i, f"+{v:.2f} pp", 0.85)
    ax1.annotate(
        "Lead widens with\novertraining",
        xy=(1.26, 1.92), xytext=(1.36, 0.72),
        ha="center", va="center", fontsize=10.0, fontweight="bold", color=GREEN,
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.0, connectionstyle="arc3,rad=-0.18"),
    )
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.5)
    ax1.set_xlim(0, 1.75)
    ax1.set_xticks([0, 0.5, 1.0, 1.5])
    ax1.set_xlabel("MoE Gain Over Dense (+pp)")
    ax1.set_title("1. Heavy Overtraining Helps MoE", pad=12)
    style_hbar(ax1)

    # Panel (b): 4-Scale Iso-Annealed Fit with explicit clean legend (MoE / Dense / Blind Pred)
    f = d["full_fit"]
    scales = {
        "0b17": (0.0954, SLATE, (3.0, 9.0)),
        "0b35": (0.1982, "#64748B", (2.2, 14.5)),
        "0b6":  (0.3524, GREEN, (6.0, 35.0)),
        "2b":   (1.4094, TEAL, (3.3, 13.0)),
    }
    def pred(N, D, is_moe):
        eta = f["eta"] if is_moe else 1.0
        return f["E"] + f["A"] / ((eta * N) ** f["alpha"]) + f["B"] / (D ** f["beta"])

    for sk, (N, col, (d0, d1)) in scales.items():
        ds = np.geomspace(d0, d1, 40)
        ax2.plot(ds, pred(N, ds, False), color=col, ls="--", lw=1.8)
        if sk != "2b":
            ax2.plot(ds, pred(N, ds, True), color=col, ls="-", lw=2.0)

    for p in d["points"]:
        col = scales[p["scale"]][1]
        ax2.scatter([p["tokens_B"]], [p["valid_phase1"]],
                    color=col, marker="o" if p["kind"] == "dense" else "s", s=46, edgecolors="white", lw=0.8, zorder=4)

    for idx, b in enumerate(d["leave_2b_out_blind"]["predictions"]):
        ax2.scatter([b["tokens_B"]], [b["predicted"]], facecolors="white", edgecolors=RED, marker="D", s=68, lw=2.0, zorder=6)
        if idx == 0:
            ax2.annotate("0.27% blind error", xy=(b["tokens_B"], b["predicted"]), xytext=(2.1, 2.13),
                         fontsize=10.2, fontweight="bold", color=RED,
                         arrowprops=dict(arrowstyle="->", color=RED, lw=1.8, connectionstyle="arc3,rad=-0.18"))

    # Legend proxies (solid = MoE, dashed = Dense, red diamond = Blind 2B Pred)
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=DARK, ls="-", lw=2.0, label="MoE"),
        Line2D([0], [0], color=DARK, ls="--", lw=1.8, label="Dense"),
        Line2D([0], [0], color="white", marker="D", markeredgecolor=RED, markerfacecolor="white",
               markersize=6.5, markeredgewidth=1.8, label="Blind 2B pred"),
    ]
    ax2.legend(handles=handles, loc="upper right", frameon=False, fontsize=9.6, handlelength=1.4, labelspacing=0.35)

    ax2.text(2.35, 2.75, "0.17B", fontsize=10.0, color=MUTED)
    ax2.text(2.10, 2.57, "0.35B", fontsize=10.0, color=DARK)
    ax2.text(12.2, 2.22, "0.6B", fontsize=10.2, color=GREEN, fontweight="bold")
    ax2.text(3.30, 2.35, "2B", fontsize=10.4, color=TEAL, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(2.0, 40.0)
    ax2.set_ylim(2.06, 2.84)
    ax2.set_xticks([2, 4, 8, 16, 32])
    ax2.set_xticklabels(["2B", "4B", "8B", "16B", "32B"])
    ax2.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_yticks([2.1, 2.4, 2.7])
    ax2.set_xlabel("Tokens (Annealed to LR 1e-5)")
    ax2.set_ylabel("Valid Phase-1 Loss")
    ax2.set_title("2. Small Scales Predict True-2B", pad=12)
    style_line(ax2)

    save_fig(fig, "fig07_scaling_law")


# ---------------------------------------------------------------------------
# FIG 08A (Slide 10): Cross-Node 2N×2G H100 32 GB Co-Design (Exact Fig 3!)
# ---------------------------------------------------------------------------
def make_fig08_crossnode():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.10, 1.00]})
    fig.subplots_adjust(wspace=0.44)

    # Panel (a): Cross-Node 2N×2G Step Time (GBS=64, mbs=2, BF16 LM Head)
    l1 = ["PP=2 14|14 (k=3)", "PP=4 7|8|8|5 (k=3)", "PP=4 9|9|9|1 (Dense)", "PP=4 8|8|8|4 (k=2)"]
    v1 = [2664, 2183, 2177, 1970]
    t1 = ["2,664 (+22%)", "2,183 (+0.3%)", "2,177 (base)", "1,970 (-9.5%)"]
    y1 = np.arange(4)
    ax1.barh(y1, v1, height=0.48, color=[RED, TEAL, SLATE, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, (v, t) in enumerate(zip(v1, t1)):
        ax1.text(v - 45, i, t, va="center", ha="right", color="white", fontsize=10.4, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.6)
    ax1.set_xlim(0, 2900)
    ax1.set_xticks([0, 1000, 2000])
    ax1.set_xticklabels(["0", "1k", "2k"])
    ax1.set_xlabel("Cross-Node Step Time (ms)")
    ax1.set_title("2N×2G Multi-Node Latency", pad=10)
    style_hbar(ax1)

    # Panel (b): Worst-Case DP=1 Peak Allocated VRAM (GB)
    l2 = ["MoE 9|9|9|1 (OOM)", "Dense 9|9|9|1", "MoE k=2 8|8|8|4", "MoE k=3 7|8|8|5"]
    v2 = [36.8, 30.5, 29.2, 29.0]
    y2 = np.arange(4)
    ax2.barh(y2, v2, height=0.48, color=[RED, SLATE, TEAL, GREEN], zorder=3)
    ax2.invert_yaxis()
    ax2.axvline(32.0, color=RED, ls="--", lw=1.6, zorder=2)
    ax2.text(32.6, 3.25, "32 GB limit", ha="left", va="center", color=RED, fontsize=10.2, fontweight="bold")
    for i, v in enumerate(v2):
        ax2.text(v - 0.8, i, f"{v:.1f} GB", va="center", ha="right", color="white", fontsize=10.6, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.6)
    ax2.set_xlim(0, 41.5)
    ax2.set_xticks([0, 16, 32])
    ax2.set_xlabel("Peak Alloc VRAM at DP=1 (GB)")
    ax2.set_title("32 GB VRAM Fit (~26 GB at DP=24)", pad=10)
    style_hbar(ax2)

    save_fig(fig, "fig08_h100_crossnode")


# ---------------------------------------------------------------------------
# FIG 08 (Slide 11): H100 Controlled Negative Results (Clean 2-Panel Fig 3/4!)
# ---------------------------------------------------------------------------
def make_fig08():
    d5 = json.loads((REPO_RESULTS / "s5_all_val_curves.json").read_text())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.22, 0.90]})
    fig.subplots_adjust(wspace=0.34)

    for key, lbl, col in [
        ("s5_2b_k3_5in1_bf16lm", "BF16 LM Head", GREEN),
        ("s5_2b_k2_6in1_fp8lm", "TE FP8 LM Head (-1.39 pp)", RED),
    ]:
        pts = sorted((int(k), v) for k, v in d5[key]["grad_norm"].items() if int(k) >= 300)
        ax1.plot([p[0] for p in pts], [p[1] for p in pts], color=col, lw=2.2, label=lbl)
    ax1.axvline(1250, color=MUTED, ls=":", lw=1.4)
    ax1.text(1320, 2.35, "it 1,250", ha="left", va="center", color=MUTED, fontsize=10.2)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2, handlelength=1.4)
    ax1.set_xlim(250, 5100)
    ax1.set_ylim(0.1, 2.7)
    ax1.set_xticks([1000, 2000, 3000, 4000, 5000])
    ax1.set_xticklabels(["1k", "2k", "3k", "4k", "5k"])
    ax1.set_yticks([0.5, 1.5, 2.5])
    ax1.set_xlabel("True-2B Training Step")
    ax1.set_ylabel("Grad Norm")
    style_line(ax1)

    dv = [0.30, 0.33, -0.44]
    x2 = np.arange(3)
    ax2.bar(x2, dv, width=0.48, color=[GREEN, GREEN, RED], zorder=3)
    ax2.axhline(0, color=DARK, lw=0.9)
    for i, v in enumerate(dv):
        ax2.text(i, v + (0.04 if v > 0 else -0.05), f"{v:+.2f} pp", ha="center",
                 va="bottom" if v > 0 else "top", fontsize=10.8, fontweight="bold",
                 color=GREEN if v > 0 else RED)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["0.17B", "0.6B", "True-2B"], fontsize=11.0)
    ax2.set_ylim(-0.65, 0.52)
    ax2.set_yticks([-0.5, 0, 0.5])
    ax2.set_ylabel("Δ Official Puro-15 (pp)")
    ax2.set_title("3:1 SWA + GQA 16:4 Reversal", pad=12)
    style_line(ax2)

    save_fig(fig, "fig08_negative_results")


# ---------------------------------------------------------------------------
# FIG 09D (Slide 13): Lightweight 16x5090 Opt Dense vs Paper (Single Fig 3!)
# ---------------------------------------------------------------------------
def make_fig09_dense_5090():
    fig, ax = plt.subplots(figsize=(9.6, 3.65))

    l1 = [
        "Paper Avg (24–96 GPUs)",
        "Paper P1 (24 GPUs)",
        "PP=2 + FA2 + BF16 Comm",
        "Opt Dense (18|10, 3L recomp)",
    ]
    v1 = [17.28, 20.31, 21.54, 22.64]
    tags = ["17.3k", "20.3k", "21.5k (+25%)", "22.6k (+31%)"]
    y1 = np.arange(len(l1))
    ax.barh(y1, v1, height=0.48, color=[SLATE, SLATE, TEAL, GREEN], zorder=3)
    ax.invert_yaxis()
    for i, (v, t) in enumerate(zip(v1, tags)):
        ax.text(v - 0.35, i, t, va="center", ha="right", color="white", fontsize=11.0, fontweight="bold")
    ax.set_yticks(y1)
    ax.set_yticklabels(l1, fontsize=11.4)
    ax.set_ylim(3.65, -0.55)
    ax.set_xlim(0, 25.0)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k"])
    ax.set_xlabel("Throughput (tok/s/GPU)", labelpad=8)
    ax.set_title("16× RTX 5090 Opt Dense vs Paper Baseline", pad=12)
    style_hbar(ax)

    save_fig(fig, "fig09_dense_5090_steps")


# ---------------------------------------------------------------------------
# FIG 09 (Slide 12): SM120 Roofline + CPU-Dispatch Wall (Exact Fig 3 Style!)
# ---------------------------------------------------------------------------
def make_fig09():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.08, 1.02]})
    fig.subplots_adjust(wspace=0.40)

    l1 = ["Dense TE FP8", "Triton FP8 GMM", "Dense TE BF16", "TE Grouped FP8", "vecFP8 Bug"]
    v1 = [554, 411, 227, 162, 75]
    y1 = np.arange(5)
    ax1.barh(y1, v1, height=0.50, color=[TEAL, GREEN, SLATE, RED, RED], zorder=3)
    ax1.invert_yaxis()
    for i, v in enumerate(v1):
        bar_val(ax1, v, i, f"{v}", 180)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.8)
    ax1.set_xlim(0, 620)
    ax1.set_xticks([0, 200, 400, 600])
    ax1.set_xlabel("TFLOP/s (SM120)")
    ax1.set_title("RTX 5090 GEMM Roofline", pad=10)
    style_hbar(ax1)

    # Panel (b): Exact Fig 3 paired horizontal bars (CPU vs GPU per layer!)
    l2 = ["Dense FP8", "MoE k=2", "MoE k=3"]
    cpu = [2.24, 2.76, 2.79]
    gpu = [2.43, 1.69, 1.90]
    y2 = np.arange(3)
    h = 0.34
    ax2.barh(y2 - h / 2, cpu, height=h, color=RED, label="CPU Dispatch", zorder=3)
    ax2.barh(y2 + h / 2, gpu, height=h, color=TEAL, label="GPU Compute", zorder=3)
    ax2.invert_yaxis()
    for i, (c, g) in enumerate(zip(cpu, gpu)):
        bar_val(ax2, c, i - h / 2, f"{c:.2f}", 1.2, RED, 10.2)
        bar_val(ax2, g, i + h / 2, f"{g:.2f}", 1.2, TEAL, 10.2)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), frameon=False, ncol=2, handlelength=1.1)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=11.0)
    ax2.set_xlim(0, 3.25)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xlabel("Per-Layer Time (ms, mbs=2)")
    style_hbar(ax2)

    save_fig(fig, "fig09_5090_root_cause")


# ---------------------------------------------------------------------------
# FIG 10 (Slide 13): Real RTX 5090 MoE — CPU Wall & Step-by-Step Fixes (Fig 3!)
# ---------------------------------------------------------------------------
def make_fig10():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [0.96, 1.14]})
    fig.subplots_adjust(wspace=0.44)

    # Panel (a): mbs=2 CPU-Dispatch Wall on RTX 5090 (paired horizontal bars)
    l1 = ["Dense FP8", "MoE k=2", "MoE k=3"]
    cpu = [2.24, 2.76, 2.79]
    gpu = [2.43, 1.69, 1.90]
    y1 = np.arange(3)
    h = 0.34
    ax1.barh(y1 - h / 2, cpu, height=h, color=RED, label="CPU Dispatch", zorder=3)
    ax1.barh(y1 + h / 2, gpu, height=h, color=TEAL, label="GPU Compute", zorder=3)
    ax1.invert_yaxis()
    for i, (c, g) in enumerate(zip(cpu, gpu)):
        bar_val(ax1, c, i - h / 2, f"{c:.2f}", 1.2, RED, 10.2)
        bar_val(ax1, g, i + h / 2, f"{g:.2f}", 1.2, TEAL, 10.2)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), frameon=False, ncol=2, handlelength=1.1)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=11.0)
    ax1.set_xlim(0, 3.25)
    ax1.set_xticks([0, 1, 2, 3])
    ax1.set_xlabel("Per-Layer Time (ms, mbs=2)")
    style_hbar(ax1)

    # Panel (b): 8×5090 Step-by-Step MoE Fixes (7.02s -> 3.73s)
    l2 = ["Dec-18 MoE", "+ Fix vecFP8/cache", "+ FA2 & PP=2", "+ Fused & DropFC2", "+ Static CG (FP8)"]
    v2 = [7.02, 6.26, 5.16, 4.86, 3.73]
    y2 = np.arange(5)
    ax2.barh(y2, v2, height=0.50, color=[RED, SLATE, TEAL, TEAL, GREEN], zorder=3)
    ax2.invert_yaxis()
    ax2.axvline(4.57, color=MUTED, ls="--", lw=1.4, zorder=2)
    ax2.text(4.70, 4.18, "Dense 4.57s", ha="left", va="center", color=MUTED, fontsize=9.8, fontweight="bold")
    for i, v in enumerate(v2):
        ax2.text(v - 0.15, i, f"{v:.2f} s", va="center", ha="right", color="white", fontsize=10.6, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.6)
    ax2.set_xlim(0, 7.6)
    ax2.set_xticks([0, 2, 4, 6])
    ax2.set_xlabel("8×5090 Step Time (s)")
    ax2.set_title("5090 MoE Fixes (7.02s → 3.73s)", pad=10)
    style_hbar(ax2)

    save_fig(fig, "fig10_5090_moe_fixes")


# ---------------------------------------------------------------------------
# FIG 12 (Slide 15): Budget Gap & C+ Breakdown (Pure Fig 3 Style!)
# ---------------------------------------------------------------------------
def make_fig12():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.45), gridspec_kw={"width_ratios": [1.18, 0.92]})
    fig.subplots_adjust(wspace=0.40)

    l1 = ["Paper (1.40T)", "Opt Dense (1.40T)", "Safe MoE (1.40T)", "Dense B (927B*)", "Dense C+ (860B*)"]
    v1 = [22.51, 18.04, 17.50, 11.94, 11.08]
    y1 = np.arange(5)
    ax1.barh(y1, v1, height=0.50, color=[SLATE, TEAL, TEAL, GREEN, GREEN], zorder=3)
    ax1.invert_yaxis()
    ax1.axvline(15.76, color=RED, ls="--", lw=1.6, zorder=2)
    ax1.text(16.1, 4.3, "Target: 15.8k", ha="left", va="center", color=RED, fontsize=10.5, fontweight="bold")
    for i, v in enumerate(v1):
        ax1.text(v - 0.35, i, f"{v:.1f}k", va="center", ha="right", color="white", fontsize=10.6, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.8)
    ax1.set_xlim(0, 25.0)
    ax1.set_xticks([0, 5, 10, 15, 20, 25])
    ax1.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k"])
    ax1.set_xlabel("RTX 5090 GPU-Hours (*projected)")
    ax1.set_title("1.4T Measured vs Short-Token Path", pad=10)
    style_hbar(ax1)

    # Panel (b): Where C+'s -11.4k H savings come from (3 clean horizontal bars!)
    l2 = ["Cut Tokens*", "Assume P2=P1*", "G4_3 (+5% buf)"]
    v2 = [8.83, 1.93, 0.68]
    y2 = np.arange(3)
    ax2.barh(y2, v2, height=0.46, color=[GREEN, TEAL, SLATE], zorder=3)
    ax2.invert_yaxis()
    for i, (v, p) in enumerate(zip(v2, ["-39.2 pp", "-8.6 pp", "-3.0 pp"])):
        bar_val(ax2, v, i, f"{v:.1f}k ({p})", 5.0)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.8)
    ax2.set_xlim(0, 10.2)
    ax2.set_xticks([0, 4, 8])
    ax2.set_xticklabels(["0", "4k", "8k"])
    ax2.set_xlabel("GPU-Hours Saved")
    ax2.set_title("C+ Savings Source", pad=10)
    style_hbar(ax2)

    save_fig(fig, "fig12_audited_budget")


def make_fig11_live():
    """Crop authentic Panel A from live Dec-27 16x5090 plot + clean Fig 3 summary bars."""
    if LIVE_PNG.exists():
        shutil.copy2(LIVE_PNG, OUT_DIR / "fig11_live_5090_run.png")
        img = Image.open(LIVE_PNG)
        w, h = img.size
        # Crop Panel A cleanly (left half, excluding suptitle strip at very top)
        crop = img.crop((0, int(h * 0.042), int(w * 0.515), h))
        crop.save(OUT_DIR / "fig11_live_panelA.png")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.2, 4.35), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(hspace=0.58)

    # Top panel: P1 Iso-Loss GPU-Hours vs Paper (exact verified percentages from live plot)
    l1 = ["Paper Rate", "MoE v2 (Safe)", "Opt Dense"]
    v1 = [100.0, 78.1, 76.4]
    y1 = np.arange(3)
    ax1.barh(y1, v1, height=0.52, color=[SLATE, TEAL, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, (v, t) in enumerate(zip(v1, ["100%", "78.1% (-21.9%)", "76.4% (-23.6%)"])):
        ax1.text(v - 2.0, i, t, va="center", ha="right", color="white", fontsize=10.5, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.8)
    ax1.set_xlim(0, 112)
    ax1.set_xticks([0, 50, 100])
    ax1.set_xticklabels(["0%", "50%", "100%"])
    ax1.set_title("P1 Iso-Loss Compute (Lower Better)", pad=8)
    style_hbar(ax1)

    # Bottom panel: Matched Stability (Pre-Clip Grad Norm)
    l2 = ["MoE v1 (FP8)", "MoE v2 (BF16)", "Opt Dense"]
    v2 = [1.50, 0.58, 0.56]
    y2 = np.arange(3)
    ax2.barh(y2, v2, height=0.52, color=[RED, TEAL, GREEN], zorder=3)
    ax2.invert_yaxis()
    bar_val(ax2, 1.50, 0, ">1.50 (div.)", 0.90)
    bar_val(ax2, 0.58, 1, "0.58 (0 NaN)", 0.90, TEAL)
    bar_val(ax2, 0.56, 2, "0.56 (0 NaN)", 0.90, GREEN)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.8)
    ax2.set_xlim(0, 1.75)
    ax2.set_xticks([0, 0.5, 1.0, 1.5])
    ax2.set_title("Pre-Clip Grad Norm (it 12.5k)", pad=8)
    style_hbar(ax2)

    save_fig(fig, "fig11_live_summary")


# ---------------------------------------------------------------------------
# FIG 07E (Slide 9): True-2B Official Puro-15 Evaluation Breakdown (Fig 3!)
# ---------------------------------------------------------------------------
def make_fig07_puro15_eval():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.65), gridspec_kw={"width_ratios": [1.08, 1.02]})
    fig.subplots_adjust(wspace=0.44)

    # Panel (a): True-2B Official Puro-15 Avg (64,464 Qs)
    l1 = [
        "Dense P1 (10.5B)",
        "MoE k=3 P1 (10.5B)",
        "Dense 100% (16.8B)",
        "MoE Unif-65% (14.6B)",
        "MoE Tail-55% (14.0B)",
    ]
    v1 = [34.53, 35.10, 35.28, 35.57, 35.64]
    y1 = np.arange(len(l1))
    ax1.barh(y1, v1, height=0.52, color=[SLATE, TEAL, SLATE, GREEN, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, v in enumerate(v1):
        ax1.text(v + 0.04, i, f"{v:.2f}%", va="center", ha="left",
                 fontsize=10.8, fontweight="bold", color=GREEN if i >= 3 else DARK)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.6)
    ax1.set_xlim(33.8, 36.25)
    ax1.set_xticks([34.0, 34.8, 35.6])
    ax1.set_xticklabels(["34.0%", "34.8%", "35.6%"])
    ax1.set_xlabel("Official Puro-15 Avg (64,464 Qs)")
    ax1.set_title("True-2B Overall Score", pad=10)
    style_hbar(ax1)

    # Panel (b): Per-Task Delta (MoE Tail-55% vs Dense 100%, Appendix Table 2)
    l2 = ["BoolQ", "ARC-Easy", "ARC-Chall.", "SocialIQA", "HumanEval", "RK-11 Avg", "MATH-500", "GSM8K"]
    v2 = [8.90, 3.45, 2.05, 1.43, 1.22, 0.96, -2.20, -3.03]
    cols2 = [GREEN, GREEN, GREEN, GREEN, GREEN, TEAL, RED, RED]
    y2 = np.arange(len(l2))
    ax2.barh(y2, v2, height=0.56, color=cols2, zorder=3)
    ax2.invert_yaxis()
    ax2.axvline(0.0, color=DARK, lw=0.9, zorder=4)
    for i, v in enumerate(v2):
        if v >= 0:
            ax2.text(v + 0.25, i, f"+{v:.2f}", va="center", ha="left",
                     fontsize=10.2, fontweight="bold", color=TEAL if i == 5 else GREEN)
        else:
            ax2.text(v - 0.25, i, f"{v:.2f}", va="center", ha="right",
                     fontsize=10.2, fontweight="bold", color=RED)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.4)
    ax2.set_xlim(-5.5, 11.4)
    ax2.set_xticks([-4, 0, 4, 8])
    ax2.set_xticklabels(["-4", "0", "+4", "+8"])
    ax2.set_xlabel("Δ vs Dense 100% (pp)")
    ax2.set_title("Key Task Breakdown (Tail-55%)", pad=10)
    for sp in ("top", "right", "bottom", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.tick_params(axis="x", length=0, colors=MUTED, pad=6)
    ax2.tick_params(axis="y", length=0, colors=DARK, pad=8)
    ax2.grid(axis="x", color="#E5E7EB", linewidth=0.7)
    ax2.set_axisbelow(True)

    save_fig(fig, "fig07_puro15_eval")


# ---------------------------------------------------------------------------
# FIG 12S (Slide 15 right panel): 16x5090 Opt Dense & MoE vs Paper (Fig 3!)
# ---------------------------------------------------------------------------
def make_fig12_5090_outlook():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.5, 4.35), gridspec_kw={"height_ratios": [1.18, 0.92]})
    fig.subplots_adjust(hspace=0.58)

    # Top: Throughput vs Paper (tok/s/GPU)
    l1 = ["Paper Avg", "Paper P1", "Opt Dense", "Safe MoE v2"]
    v1 = [17.28, 20.31, 22.64, 23.34]
    t1 = ["17.3k", "20.3k", "22.6k (+31%)", "23.3k (+35%)"]
    y1 = np.arange(len(l1))
    ax1.barh(y1, v1, height=0.54, color=[SLATE, SLATE, TEAL, GREEN], zorder=3)
    ax1.invert_yaxis()
    for i, (v, t) in enumerate(zip(v1, t1)):
        ax1.text(v - 0.4, i, t, va="center", ha="right", color="white", fontsize=10.2, fontweight="bold")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(l1, fontsize=10.6)
    ax1.set_xlim(0, 25.5)
    ax1.set_xticks([0, 10, 20])
    ax1.set_xticklabels(["0", "10k", "20k"])
    ax1.set_title("16×5090 Throughput vs Paper (tok/s/GPU)", pad=8)
    style_hbar(ax1)

    # Bottom: Measured P1 Iso-Loss Compute vs Paper
    l2 = ["Paper Rate", "Safe MoE v2", "Opt Dense"]
    v2 = [100.0, 78.1, 76.4]
    t2 = ["100%", "78.1% (-21.9%)", "76.4% (-23.6%)"]
    y2 = np.arange(len(l2))
    ax2.barh(y2, v2, height=0.54, color=[SLATE, TEAL, GREEN], zorder=3)
    ax2.invert_yaxis()
    for i, (v, t) in enumerate(zip(v2, t2)):
        ax2.text(v - 2.0, i, t, va="center", ha="right", color="white", fontsize=10.2, fontweight="bold")
    ax2.set_yticks(y2)
    ax2.set_yticklabels(l2, fontsize=10.6)
    ax2.set_xlim(0, 110)
    ax2.set_xticks([0, 50, 100])
    ax2.set_xticklabels(["0%", "50%", "100%"])
    ax2.set_title("Live P1 Iso-Loss Compute vs Paper", pad=8)
    style_hbar(ax2)

    save_fig(fig, "fig12_5090_outlook")


# ---------------------------------------------------------------------------
# FIG 13L (Slide 13 left panel): Clean Vector Redraw of Live 16x5090 Loss
# Extracted directly from authentic /mnt/e/puro/loss_vs_gpu_hours_5090.png
# pixels (zero text-box clutter, exact main-hoa-v2.pdf Fig 4 minimalist style)
# ---------------------------------------------------------------------------
def make_fig13_5090_loss_clean():
    img = np.array(Image.open(LIVE_PNG).convert("RGB"))
    x_zero, x_step = 160.5, 209.2 / 500.0   # exact calibrated px per GPU-h
    y_30, y_step = 198.5, 269.0 / 0.20      # exact calibrated px per nat

    x0, x1, y0, y1 = 164, 1404, 136, 1486
    roi = img[y0:y1, x0:x1].astype(float)
    H, W, _ = roi.shape
    yy, xx = np.mgrid[y0:y1, x0:x1]

    # Mask out the 5 diagnostic callout boxes + arrow shafts from the raw screenshot
    mask_excl = np.zeros((H, W), dtype=bool)
    boxes = [
        (460, 1270, 136, 295),   # top legend
        (335, 930, 540, 745),    # red v1 box + arrow shaft
        (560, 1295, 880, 1135),  # green v2 box + arrow shaft
        (975, 1360, 1100, 1335), # blue Opt vs Paper box + arrow shaft
        (215, 735, 1320, 1486),  # bottom-left Opt Dense summary box
        (720, 1330, 1392, 1486), # bottom-left summary box horizontal arrow shaft
    ]
    for bx0, bx1, by0, by1 in boxes:
        mask_excl |= (xx >= bx0) & (xx <= bx1) & (yy >= by0) & (yy <= by1)

    def extract_curve(rgb_target, tol, h_min, h_max, bin_h=24.0):
        dist = np.sqrt(((roi - np.array(rgb_target)) ** 2).sum(axis=2))
        m = (dist < tol) & (~mask_excl)
        pts_y, pts_x = np.where(m)
        hs = (pts_x + x0 - x_zero) / x_step
        ls = 3.0 - (pts_y + y0 - y_30) / y_step
        keep = (hs >= h_min) & (hs <= h_max)
        hs, ls = hs[keep], ls[keep]
        edges = np.arange(h_min, h_max + bin_h, bin_h)
        out_h, out_l = [], []
        for i in range(len(edges) - 1):
            b = (hs >= edges[i]) & (hs < edges[i + 1])
            if b.sum() >= 3:
                out_h.append(float(np.median(hs[b])))
                out_l.append(float(np.median(ls[b])))
        return np.array(out_h), np.array(out_l)

    dh, dl = extract_curve((31, 90, 166), 45, 45, 2850, bin_h=34.0)
    gh, gl = extract_curve((11, 138, 90), 45, 165, 945, bin_h=24.0)
    rh, rl = extract_curve((217, 86, 87), 55, 45, 360, bin_h=14.0)

    fig, ax = plt.subplots(figsize=(5.6, 4.25))

    # Plot ONLY real measured 16x5090 runs (no artificially stretched Paper curve!)
    ax.plot(dh, dl, color=TEAL, lw=2.3, label="Opt Dense (BF16-LM, 231B)", zorder=3)
    ax.plot(gh, gl, color=GREEN, lw=2.5, label="Safe MoE v2 (BF16-LM, 79B)", zorder=4)
    ax.plot(rh, rl, color=RED, lw=2.1, ls="-", label="MoE v1 (FP8-LM)", zorder=5)
    ax.scatter([rh[-1]], [rl[-1]], color=RED, marker="x", s=55, lw=2.0, zorder=6)

    ax.annotate(
        "FP8 diverged\n(step 5,200)",
        xy=(rh[-1] + 25, rl[-1] + 0.01), xytext=(1180, 2.70),
        ha="center", va="center", fontsize=10.2, fontweight="bold", color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.9, connectionstyle="arc3,rad=0.18"),
    )

    ax.legend(loc="upper right", frameon=False, ncol=1, fontsize=9.6, handlelength=1.5, labelspacing=0.45)
    ax.set_xlim(0, 2950)
    ax.set_ylim(2.05, 3.04)
    ax.set_xticks([0, 1000, 2000])
    ax.set_xticklabels(["0", "1,000", "2,000"])
    ax.set_yticks([2.2, 2.4, 2.6, 2.8, 3.0])
    ax.set_xlabel("RTX 5090 GPU-Hours (Same 16×5090 Cluster)")
    ax.set_ylabel("Validation Loss (nats)")
    ax.set_title("Live 16×5090 Validation Loss", pad=10)
    style_line(ax)

    save_fig(fig, "fig13_5090_loss_clean")


# ---------------------------------------------------------------------------
# FIG 13 (Slide 13 right panel): 16x5090 Opt Dense vs MoE vs Paper P1 (Fig 3!)
# Apples-to-apples % deltas computed against Paper P1 (20.31k, 24G)!
# ---------------------------------------------------------------------------
def make_fig13_5090_compare():
    fig, ax = plt.subplots(figsize=(5.6, 4.25))

    l1 = [
        "Paper Avg (24–96G)",
        "Paper P1 (24G)",
        "Opt Dense (16G BF16)",
        "Safe MoE v2 (16G BF16)",
        "MoE v1 (16G FP8, div.)",
    ]
    v1 = [17.28, 20.31, 22.64, 23.34, 28.85]
    t1 = ["17.3k", "20.3k (P1)", "22.6k (+11.5%)", "23.3k (+14.9%)", "28.9k (+42%)"]
    cols = [SLATE, SLATE, TEAL, GREEN, RED]
    y1 = np.arange(len(l1))
    ax.barh(y1, v1, height=0.52, color=cols, zorder=3)
    ax.invert_yaxis()
    for i, (v, t) in enumerate(zip(v1, t1)):
        ax.text(v - 0.45, i, t, va="center", ha="right", color="white", fontsize=10.0, fontweight="bold")
    ax.set_yticks(y1)
    ax.set_yticklabels(l1, fontsize=10.2)
    ax.set_ylim(4.65, -0.55)
    ax.set_xlim(0, 31.0)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xticklabels(["0", "10k", "20k", "30k"])
    ax.set_xlabel("Throughput (tok/s/GPU; % vs Paper P1)")
    ax.set_title("16×5090 Throughput vs Paper P1", pad=10)
    style_hbar(ax)

    save_fig(fig, "fig13_5090_compare")


# ---------------------------------------------------------------------------
# FIG 14 (Slide 14): Combined 5090 Savings (Consistent with Slide 8!)
# Only MoE + Unif-65% (35.57%) and MoE + Tail-55% (35.64%) beat Dense 100%!
# ---------------------------------------------------------------------------
def make_fig14_5090_combined():
    fig, ax = plt.subplots(figsize=(10.4, 3.95))

    # Exact math (assumes 16G per-GPU throughput holds in P2, +5% buffer):
    # Paper 1.40T = 22.51k H (24G P1 + 96G P2)
    # 16x5090 + 5% buf at 1.40T: Opt Dense = 18.04k H (-20%), Safe MoE v2 = 17.50k H (-22%)
    # H100-verified MoE winners (Slide 8):
    #   RegMix (-15% P1: 373B) + Unif-65% (-35% P2: 624B) = 997B -> 12.48k H (-45%)
    #   RegMix (-15% P1: 373B) + Tail-55% (-45% P2: 528B) = 901B -> 11.27k H (-50%)
    labels = [
        "Paper Baseline (1.40T)",
        "Opt Dense Only (1.40T*)",
        "Safe MoE v2 Only (1.40T*)",
        "Safe MoE v2 + RegMix & Unif-65%*",
        "Safe MoE v2 + RegMix & Tail-55%*",
    ]
    vals = [22.51, 18.04, 17.50, 12.48, 11.27]
    cols = [SLATE, TEAL, TEAL, GREEN, GREEN]
    tags = ["22.5k", "18.0k (-20%)", "17.5k (-22%)", "12.5k (-45%)", "11.3k (-50%)"]

    y = np.arange(len(labels))
    ax.barh(y, vals, height=0.50, color=cols, zorder=3)
    ax.invert_yaxis()

    for i, (v, t) in enumerate(zip(vals, tags)):
        ax.text(v - 0.35, i, t, va="center", ha="right", color="white", fontsize=10.8, fontweight="bold")

    ax.axvline(15.76, color=RED, ls="--", lw=1.6, zorder=2)
    ax.text(16.1, 4.45, "Target: 15.8k H (-30%)", ha="left", va="center",
            color=RED, fontsize=10.8, fontweight="bold")

    ax.annotate(
        "H100-verified MoE\nwinners (35.57–35.64%)",
        xy=(12.65, 3.35), xytext=(20.4, 3.25),
        ha="center", va="center", fontsize=10.4, fontweight="bold", color=GREEN,
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=2.2, connectionstyle="arc3,rad=-0.12"),
    )

    handles = [
        Patch(facecolor=SLATE, label="Paper Baseline"),
        Patch(facecolor=TEAL, label="16×5090 Speed (+5% buf)"),
        Patch(facecolor=GREEN, label="+ H100 MoE Data Cut (*assumes P2 scaling)"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.03),
              frameon=False, ncol=3, handlelength=1.1, handleheight=1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11.0)
    ax.set_ylim(4.72, -0.52)
    ax.set_xlim(0, 25.4)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_xticklabels(["0", "5k", "10k", "15k", "20k", "25k"])
    ax.set_xlabel("RTX 5090 GPU-Hours (*16G rate extrapolated; multi-node P2 eval next)", labelpad=8)
    style_hbar(ax)

    save_fig(fig, "fig14_5090_combined")


if __name__ == "__main__":
    prepare_hero()
    make_fig00_all_speedups()
    make_fig01()
    make_fig02()
    make_fig03()
    make_fig04()
    make_fig05()
    make_fig06()
    make_fig07_puro15_eval()
    make_fig07()
    make_fig08_crossnode()
    make_fig08()
    make_fig09_dense_5090()
    make_fig09()
    make_fig10()
    make_fig11_live()
    make_fig12()
    make_fig12_5090_outlook()
    make_fig13_5090_loss_clean()
    make_fig13_5090_compare()
    make_fig14_5090_combined()
    print("Generated ALL Fig 3/4 minimalist vector figures in:", OUT_DIR)
