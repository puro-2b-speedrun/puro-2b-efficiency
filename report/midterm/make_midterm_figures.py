import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Rectangle

# Publication styling — unified Academic Cobalt + Warm Slate + Alert Rust
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.4,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.3,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

DEEP_BLUE = "#1E3A8A"
BLUE = "#1D4ED8"
MID_BLUE = "#3B82F6"
LIGHT_BLUE = "#EFF6FF"
SLATE_DARK = "#475569"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
RUST = "#B91C1C"
RUST_SOFT = "#FEF2F2"
INK = "#18181B"

OUT_DIR = pathlib.Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ROOT = pathlib.Path(__file__).resolve().parents[2]


def save_both(fig, stem):
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=260, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig1():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.05), gridspec_kw={"width_ratios": [1.0, 1.18]})
    fig.subplots_adjust(wspace=0.40)

    # Panel (a): Isolated True-2B MLP Layer Wall-Clock (MBS=2, 1xH100)
    labels = [
        "Stock TEGroupedMLP\n(FP8, k=2)",
        "Stock TEGroupedMLP\n(BF16, k=2)",
        "Official Dense MLP\n(BF16)",
        "Official Dense MLP\n(FP8 Baseline)",
        "Our FastGroupedMoE v3\n(Single-Kernel, k=2)",
    ]
    vals = [6.87, 5.26, 3.45, 3.08, 1.355]
    colors = [RUST, "#DC2626", SLATE_LIGHT, SLATE_DARK, BLUE]
    alphas = [0.78, 0.56, 0.85, 0.92, 0.96]
    tags = ["6.87 ms (2.23x)", "5.26 ms (1.52x)", "3.45 ms (1.00x)", "3.08 ms (1.00x)", "1.36 ms (-56%!)"]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vals, height=0.56, color=colors, edgecolor="none")
    for b, a in zip(bars, alphas):
        b.set_alpha(a)
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0, 10.6)
    ax1.set_xlabel("Single-Layer Fwd + Bwd Time (ms, lower is better)")
    ax1.set_title("(a) Single-Layer MLP Wall-Clock (2B, MBS=2)")
    ax1.grid(axis="x", linestyle="--", alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for yi, (v, t) in enumerate(zip(vals, tags)):
        ax1.text(
            v + 0.16, yi, t, va="center", ha="left",
            fontsize=7.5, fontweight="bold" if yi in (0, 4) else "normal",
            color=BLUE if yi == 4 else (RUST if yi == 0 else INK),
        )

    # Panel (b): Tier-1 RTX 5090 Compute Waterfall (Full 1.4T, Full Attention)
    steps = [
        ("Official\nDense", 0, 22514, "22,514 H", "100%", SLATE_DARK),
        ("Pillar 1\nFastMoE", 16210, 22514, "-6,304 H", "-28%", MID_BLUE),
        ("Pillar 2a\nRegMix", 14850, 16210, "-1,360 H", "", MID_BLUE),
        ("Pillar 2b\nTail-55%", 11343, 14850, "-3,507 H", "-16%", BLUE),
        ("Tier-1\nTotal", 0, 11343, "11,343 H", "-49.6%", DEEP_BLUE),
    ]
    x = np.arange(len(steps))
    w = 0.64
    for i, (lbl, s, e, top_txt, in_txt, col) in enumerate(steps):
        h = e - s
        ax2.bar(i, h, bottom=s, width=w, color=col, alpha=0.93, zorder=3)
        if i > 0:
            prev_end = steps[i - 1][2] if i == 1 else steps[i - 1][1]
            ax2.plot([i - 1 + w / 2, i - w / 2], [prev_end, prev_end], color="#94A3B8", ls=":", lw=0.9, zorder=2)

        if i == 2:
            ax2.text(i, e + 500, "-1,360 H\n(-6.0%)", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=col)
        elif i == 3:
            ax2.text(i, s - 550, "-3,507 H", ha="center", va="top", fontsize=7.2, fontweight="bold", color=col)
        else:
            ax2.text(i, e + 420, top_txt, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col)

        if in_txt:
            ax2.text(i, s + h / 2, in_txt, ha="center", va="center", fontsize=6.4, fontweight="bold", color="white", zorder=4)

    ax2.axhline(15760, color=RUST, ls="--", lw=1.2, zorder=5)
    ax2.text(
        5.32, 16450, "Target: 15,760 H (-30%)", ha="right", va="bottom",
        fontsize=7.2, fontweight="bold", color=RUST,
        bbox=dict(boxstyle="round,pad=0.20", facecolor=RUST_SOFT, edgecolor="#FECACA", lw=0.6),
    )

    # Clean margin arrow well to the right of bar 4 (zero overlap with 11,343 H)
    ax2.annotate(
        "", xy=(4.62, 11343), xytext=(4.62, 15760),
        arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1.1),
    )
    ax2.text(4.70, 13550, "+19.6 pp\nmargin", ha="left", va="center", fontsize=6.8, fontweight="bold", color=BLUE)

    ax2.set_xticks(x)
    ax2.set_xticklabels([s[0] for s in steps])
    ax2.set_xlim(-0.55, 5.45)
    ax2.set_ylim(0, 26400)
    ax2.set_yticks([0, 5000, 10000, 15000, 20000, 25000])
    ax2.set_yticklabels(["0", "5k", "10k", "15k", "20k", "25k"])
    ax2.set_ylabel("Projected RTX 5090 GPU-Hours (1.4T)")
    ax2.set_title("(b) Tier-1 Full-Attention Compute Budget (-49.6%)")
    ax2.grid(axis="y", linestyle="--", alpha=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig1_moe_and_budget")


def make_fig2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.05), gridspec_kw={"width_ratios": [1.10, 1.08]})
    fig.subplots_adjust(wspace=0.30)

    # Panel (a): Phase-2 10-Decile Math Ramp & Exact Tail-55% Cut
    math_ramp = [19.9, 20.6, 21.3, 22.1, 23.0, 24.0, 25.0, 26.0, 27.0, 27.9]
    x = np.arange(10)
    bw = 0.78
    for i, m in enumerate(math_ramp):
        if i < 4:
            ax1.bar(i, m, width=bw, color="#F1F5F9", edgecolor="#CBD5E1", hatch="///", lw=0.7, zorder=3)
        elif i == 4:
            ax1.bar(i - bw / 4, m, width=bw / 2, color="#F1F5F9", edgecolor="#CBD5E1", hatch="///", lw=0.7, zorder=3)
            ax1.bar(i + bw / 4, m, width=bw / 2, color=BLUE, alpha=0.92, edgecolor="none", zorder=3)
        else:
            ax1.bar(i, m, width=bw, color=BLUE, alpha=0.92, edgecolor="none", zorder=3)
        ax1.text(i, m + 0.40, f"{m:.0f}%", ha="center", va="bottom", fontsize=6.7,
                 color=INK if i >= 4 else SLATE_LIGHT, fontweight="bold" if i >= 5 else "normal")

    ax1.axvline(4.0, color=RUST, ls="--", lw=1.3, zorder=5)
    ax1.text(1.75, 32.8, "Skipped Prefix (0-45%)\n-45% Phase-2 Compute", ha="center", va="top", fontsize=6.8,
             color=SLATE_DARK, bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7))
    ax1.text(6.85, 32.8, "Trained Tail-55% (45-100%)\nHigh-Density Math/Code", ha="center", va="top", fontsize=6.8,
             fontweight="bold", color=BLUE, bbox=dict(boxstyle="round,pad=0.25", facecolor=LIGHT_BLUE, edgecolor="#93C5FD", lw=0.7))

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{i*10}-{(i+1)*10}%" for i in range(10)], rotation=32, ha="right", fontsize=6.7)
    ax1.set_ylim(14, 34.0)
    ax1.set_ylabel("Math Content Share (%)")
    ax1.set_xlabel("Official Phase-2 Stream Order (0B -> 960B, Single Stage)")
    ax1.set_title("(a) Phase-2 Quality Ramp & Tail-55% Truncation")
    ax1.grid(axis="y", linestyle="--", alpha=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): True-2B Two-Stage Official Puro-15 Pareto Plane
    ax2.add_patch(Rectangle((38, 35.28), 62, 0.57, facecolor=LIGHT_BLUE, edgecolor="none", zorder=1))
    ax2.axhline(35.28, color=SLATE, ls="--", lw=1.0, zorder=2)
    ax2.axvline(100, color=SLATE, ls="--", lw=1.0, zorder=2)
    ax2.text(40.0, 35.81, "Pareto-Dominant Zone (Less Compute & Higher Avg-15)", ha="left", va="top",
             fontsize=6.9, fontweight="bold", color=BLUE, zorder=3)

    ax2.plot([45, 55, 65], [35.43, 35.64, 35.57], color="#93C5FD", ls="--", lw=1.4, zorder=3)

    pts = [
        (100, 35.28, SLATE_DARK, "s", 44, "Official Dense 100%\n(35.28%)", (-4, 15), "right"),
        (45,  35.43, MID_BLUE,   "o", 40, "MoE Tail-45%\n(35.43%)", (7, -2), "left"),
        (65,  35.57, MID_BLUE,   "o", 40, "MoE Unif-65%\n(35.57%)", (7, -4), "left"),
        (55,  35.64, DEEP_BLUE,  "o", 64, "MoE Tail-55% [Opt]\n35.64% (+0.36 pp)", (9, 2), "left"),
    ]
    for px, py, col, mk, sz, lbl, (dx, dy), ha in pts:
        if px == 55:
            ax2.scatter([px], [py], s=165, facecolors="none", edgecolors=DEEP_BLUE, lw=1.3, zorder=4)
        ax2.scatter([px], [py], s=sz, color=col, marker=mk, edgecolors="white", lw=0.9, zorder=5)
        ax2.annotate(
            lbl, xy=(px, py), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=7.0,
            fontweight="bold" if px == 55 else "normal",
            color=DEEP_BLUE if px == 55 else INK,
        )

    ax2.text(
        0.03, 0.04,
        "Phase-3 Frozen-Router 6-Ckpt Soup beats Uniform Soup 2/2 (+0.05~+0.11 pp)",
        transform=ax2.transAxes, ha="left", va="bottom", fontsize=6.4, color=SLATE_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=0.7),
    )

    ax2.set_xlim(38, 107)
    ax2.set_ylim(35.10, 35.85)
    ax2.set_xticks([45, 55, 65, 80, 100])
    ax2.set_xticklabels(["45%", "55%", "65%", "80%", "100%"])
    ax2.set_xlabel("Phase-2 Compute Budget (% of Official)")
    ax2.set_ylabel("True-2B Official Puro-15 Avg (%)")
    ax2.set_title("(b) True-2B Two-Stage Proxy (64,464 Qs)")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig2_curriculum_pareto")


def make_fig3():
    d = json.loads((ROOT / "results" / "sprint2_scaling_law_p1.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.05), gridspec_kw={"width_ratios": [1.02, 1.14]})
    fig.subplots_adjust(wspace=0.38)

    # Panel (a): 32 GB RTX 5090 Peak VRAM Audit + Real Cross-Node 2N x 2G Timing
    labels = [
        "Official 9|9|9|1\n+ MoE k=3 (Unbal.)",
        "Cross-Node PP=2\n14|14 (k=3, DP=2)",
        "Official 9|9|9|1\nDense Baseline",
        "Our 8|8|8|4 PP=4\nMoE k=2 (Cross-Node)",
        "Our 7|8|8|5 PP=4\nFull-Attn MoE k=3",
    ]
    vrams = [36.78, 31.91, 31.46, 30.15, 29.82]
    cols = [RUST, "#DC2626", SLATE_DARK, MID_BLUE, DEEP_BLUE]
    alphas = [0.85, 0.52, 0.88, 0.90, 0.96]
    notes = [
        "36.8G OOM!",
        "31.9G (+22.4% slow!)",
        "31.5G (2,177 ms)",
        "30.2G (-9.5% fast)",
        "29.8G (~26G @96G)",
    ]

    y = np.arange(len(labels))
    bars = ax1.barh(y, vrams, height=0.55, color=cols)
    for b, a in zip(bars, alphas):
        b.set_alpha(a)
    ax1.axvline(32.0, color=RUST, ls="--", lw=1.3, zorder=5)
    ax1.text(32.0, -0.58, "32 GB Limit", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=RUST,
             bbox=dict(boxstyle="round,pad=0.16", facecolor=RUST_SOFT, edgecolor="none"))

    for yi, (v, n) in enumerate(zip(vrams, notes)):
        x_txt = max(v + 0.5, 32.85) if yi != 0 else v + 0.5
        ax1.text(
            x_txt, yi, n, va="center", ha="left", fontsize=7.0,
            fontweight="bold" if yi in (0, 1, 4) else "normal",
            color=DEEP_BLUE if yi == 4 else (RUST if yi in (0, 1) else INK),
        )

    ax1.set_ylim(4.60, -0.78)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.3)
    ax1.set_xlim(0, 56.0)
    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xlabel("Worst-Case DP=1 Peak VRAM (GB, MBS=2)")
    ax1.set_title("(a) 32 GB VRAM & Cross-Node (2N x 2G)")
    ax1.grid(axis="x", linestyle="--", alpha=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): 4-Scale Iso-Annealed Scaling Law + Leave-2B-Out Blind Validation
    f = d["full_fit"]
    scales = {
        "0b17": (0.0954, SLATE_LIGHT, (3.0, 9.0)),
        "0b35": (0.1982, SLATE, (2.2, 14.5)),
        "0b6":  (0.3524, MID_BLUE, (6.0, 35.0)),
        "2b":   (1.4094, DEEP_BLUE, (3.3, 13.0)),
    }
    def pred(N, D, is_moe):
        eta = f["eta"] if is_moe else 1.0
        return f["E"] + f["A"] / ((eta * N) ** f["alpha"]) + f["B"] / (D ** f["beta"])

    for sk, (N, col, (d0, d1)) in scales.items():
        ds = np.geomspace(d0, d1, 40)
        ax2.plot(ds, pred(N, ds, False), color=col, ls="--", lw=1.4 if sk == "2b" else 1.1, alpha=0.85)
        if sk != "2b":
            ax2.plot(ds, pred(N, ds, True), color=col, ls="-", lw=1.3, alpha=0.92)

    for p in d["points"]:
        col = scales[p["scale"]][1]
        is_d = p["kind"] == "dense"
        ax2.scatter(
            [p["tokens_B"]], [p["valid_phase1"]],
            color=col, marker="o" if is_d else "s",
            s=34 if p["scale"] == "2b" else 22,
            edgecolors="white", lw=0.7, zorder=4,
        )

    # Leave-2B-Out blind predictions (hollow rust diamonds)
    for idx, b in enumerate(d["leave_2b_out_blind"]["predictions"]):
        ax2.plot([b["tokens_B"], b["tokens_B"]], [b["observed"], b["predicted"]], color=RUST, lw=1.2, zorder=5)
        ax2.scatter(
            [b["tokens_B"]], [b["predicted"]],
            facecolors="white", edgecolors=RUST, marker="D", s=38, lw=1.5, zorder=6,
        )
        if idx == 0:
            ax2.annotate(
                "Blind 2B @ 4.19B:\n2.277 vs 2.283\n(0.27% error)",
                xy=(b["tokens_B"], b["predicted"]), xytext=(2.18, 2.10),
                fontsize=6.7, fontweight="bold", color=RUST,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=RUST_SOFT, edgecolor="#FECACA", lw=0.6),
                arrowprops=dict(arrowstyle="->", color=RUST, lw=0.95, connectionstyle="arc3,rad=-0.15"),
            )

    # Compact legend / summary badge cleanly inside open top-right white space
    ax2.text(
        0.98, 0.97,
        "4-Scale Fit (13 pts, LR=1e-5)\n"
        "RMSE=0.0143 | OOS 2B=0.0285\n"
        "o=Dense  []=MoE  <>=Blind 2B\n"
        "1.4T MoE (5090): -33.7%\n"
        "(All E in [1.2,1.8]: -35.6~-52.8%)",
        transform=ax2.transAxes, ha="right", va="top", fontsize=6.3, color=INK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FAF9F5", edgecolor="#CBD5E1", lw=0.8),
    )

    # Non-overlapping direct scale labels
    ax2.text(2.45, 2.742, "0.17B", fontsize=6.8, color=SLATE_LIGHT, fontweight="bold")
    ax2.text(2.15, 2.575, "0.35B", fontsize=6.8, color=SLATE, fontweight="bold")
    ax2.text(6.0,  2.425, "0.60B", fontsize=6.8, color=MID_BLUE, fontweight="bold")
    ax2.text(3.3,  2.350, "True 2B", fontsize=6.9, color=DEEP_BLUE, fontweight="bold")

    ax2.set_xscale("log")
    ax2.set_xlim(2.0, 42.0)
    ax2.set_ylim(2.07, 2.82)
    ax2.set_xticks([2, 4, 8, 16, 32])
    ax2.set_xticklabels(["2B", "4B", "8B", "16B", "32B"])
    ax2.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_xlabel("Training Tokens (Log Scale, Iso-Annealed)")
    ax2.set_ylabel("Valid Phase-1 Loss (nats)")
    ax2.set_title("(b) 4-Scale Scaling Law & Blind 2B Check")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_both(fig, "fig3_5090_and_scaling")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    print("REGENERATED 3 CLEAN VECTOR PDF + PNG FIGURES IN", OUT_DIR)
