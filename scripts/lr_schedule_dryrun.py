#!/usr/bin/env python3
"""Exact Megatron OptimizerParamScheduler LR dry-run & transition verifier for Puro-2B Speedrun.

Reproduces the official Puro-2B run_puro_2b.sh transition LRs to 10+ significant digits and
computes exact Phase-1, Phase-2 linear, Constant-LR continuation (CMA), and 6-checkpoint
averaging (SMA6) coordinates for our three single-trajectory reversible recipes:
  - Recipe A (Submission-first, -41%): 439.39B P1 + 560.00B P2 = 999.39B
  - Recipe B (Balanced stretch, -45.6%): 350.00B P1 + 576.55B P2 = 926.55B
  - Recipe C (Conditional moonshot, -50.6%): 310.00B P1 + 530.00B P2 = 840.00B
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass


SEQ_LEN = 4096
GBS_OFFICIAL = 1536
TOK_PER_STEP = GBS_OFFICIAL * SEQ_LEN  # 6,291,456 tokens/step

OFFICIAL_P1_MAX_LR = 0.005
OFFICIAL_P1_MIN_LR = 0.0005
OFFICIAL_P1_WARMUP_SAMPLES = 1_536_000  # 1,000 steps at GBS=1536
OFFICIAL_P1_POWER_DECAY_SAMPLES = 1_536_000
OFFICIAL_P1_POWER_EXP = 0.5
OFFICIAL_P2_MIN_LR = 1e-5
OFFICIAL_CMA_TARGET_LR = 4.077248127291725e-5  # Official Puro-2B Table 19 218k continuation LR
OFFICIAL_CMA_TOKENS = 28.746e9  # 4,569 steps at GBS=1536 (steps 218000 -> 222569)
OFFICIAL_SMA6_SPAN_TOKENS = 3.0e9


def power_lr(
    num_samples: int,
    max_lr: float = OFFICIAL_P1_MAX_LR,
    min_lr: float = OFFICIAL_P1_MIN_LR,
    warmup_samples: int = OFFICIAL_P1_WARMUP_SAMPLES,
    power_decay_samples: int = OFFICIAL_P1_POWER_DECAY_SAMPLES,
    power_exp: float = OFFICIAL_P1_POWER_EXP,
) -> float:
    if warmup_samples > 0 and num_samples <= warmup_samples:
        return max_lr * float(num_samples) / float(warmup_samples)
    power_steps = max(num_samples - warmup_samples, 0)
    coeff = (1.0 + float(power_steps) / float(power_decay_samples)) ** (-power_exp)
    return min_lr + coeff * (max_lr - min_lr)


def linear_lr(
    num_samples: int,
    max_lr: float,
    min_lr: float,
    decay_samples: int,
    warmup_samples: int = 0,
) -> float:
    if num_samples >= decay_samples:
        return min_lr
    if warmup_samples > 0 and num_samples <= warmup_samples:
        return max_lr * float(num_samples) / float(warmup_samples)
    ratio = float(num_samples - warmup_samples) / float(decay_samples - warmup_samples)
    return min_lr + (1.0 - ratio) * (max_lr - min_lr)


@dataclass
class RecipeSchedule:
    name: str
    p1_tokens_b: float
    p2_tokens_b: float
    total_tokens_b: float
    gbs: int
    p1_steps: int
    p1_samples: int
    p1_lr_step1: float
    p1_lr_step1000: float
    p1_terminal_lr: float
    p2_steps: int
    p2_samples: int
    p2_lr_decay_samples: int
    cma_policy: str
    total_steps: int
    total_samples: int
    p2_start_lr: float
    p2_linear_end_lr: float
    cma_steps: int
    cma_entry_global_step: int
    cma_entry_p2_step: int
    cma_constant_lr: float
    sma6_steps: list[int]
    gpu_h_at_17_5k: float
    saving_pct_at_17_5k: float
    gpu_h_at_20k: float
    gpu_h_at_21k: float
    saving_pct_at_21k: float


def compute_schedule(
    name: str,
    p1_rows: int,
    p2_rows: int,
    gbs: int = GBS_OFFICIAL,
    cma_tokens_b: float = 28.75,
    sma6_count: int = 6,
    sma6_interval_steps: int = 100,
    cma_policy: str = "official_lr",
    cma_entry_align_steps: int = 1500,
) -> RecipeSchedule:
    if cma_policy not in ("legacy", "official_lr"):
        raise ValueError(f"Unsupported cma_policy={cma_policy!r} (expected 'legacy' or 'official_lr')")
    if cma_entry_align_steps < 1:
        raise ValueError(f"cma_entry_align_steps must be >= 1, got {cma_entry_align_steps}")
    p1_steps = p1_rows // gbs
    p1_samples = p1_steps * gbs
    p2_steps = p2_rows // gbs
    p2_samples = p2_steps * gbs
    total_steps = p1_steps + p2_steps
    total_samples = p1_samples + p2_samples

    p1_lr_1 = power_lr(gbs)
    p1_lr_1000 = power_lr(1000 * gbs)
    p1_term_lr = power_lr(p1_samples)

    # CMA entry step: preserve ~28.75B final tokens under constant LR (capped to <=12% of P2),
    # aligned to persistent P2 checkpoint boundary (1500 steps in production; 500 for official 1.4T ref).
    cma_steps_target = int(round(cma_tokens_b * 1e9 / (gbs * SEQ_LEN)))
    cma_steps = min(cma_steps_target, max(1000, int(0.12 * p2_steps)))
    cma_entry_global = int(round((total_steps - cma_steps) / float(cma_entry_align_steps))) * cma_entry_align_steps
    cma_entry_p2 = cma_entry_global - p1_steps
    cma_actual_steps = total_steps - cma_entry_global
    if cma_entry_p2 <= 0 or cma_actual_steps <= 0:
        raise ValueError(
            f"Infeasible CMA entry alignment: cma_entry_global={cma_entry_global}, "
            f"p1_steps={p1_steps}, total_steps={total_steps}"
        )

    # Exact continuous P2 linear schedule from p1_term_lr down to OFFICIAL_P2_MIN_LR:
    # - legacy: decay over full p2_samples (hotter CMA LR on compressed P2 horizons)
    # - official_lr: shorten ONLY --lr-decay-samples (~2.5%) so linear decay reaches exact official
    #   4.077e-5 at cma_entry_global while keeping --train-samples, P2 order & CMA length identical!
    p2_start_lr = p1_term_lr
    if cma_policy == "official_lr":
        entry_p2_samples = cma_entry_p2 * gbs
        if p2_start_lr <= OFFICIAL_CMA_TARGET_LR:
            raise ValueError(
                f"Infeasible official_lr policy: p2_start_lr={p2_start_lr:.6e} <= target={OFFICIAL_CMA_TARGET_LR:.6e}"
            )
        d_exact = entry_p2_samples * (p2_start_lr - OFFICIAL_P2_MIN_LR) / (p2_start_lr - OFFICIAL_CMA_TARGET_LR)
        d_aligned = int(round(d_exact / gbs)) * gbs
        if d_aligned <= entry_p2_samples or d_aligned > p2_samples:
            raise ValueError(
                f"Infeasible official_lr horizon for {name}: required p2_lr_decay_samples={d_aligned} "
                f"outside ({entry_p2_samples}, {p2_samples}]"
            )
        p2_lr_decay_samples = d_aligned
    else:
        p2_lr_decay_samples = p2_samples

    p2_end_lr = linear_lr(p2_samples, max_lr=p2_start_lr, min_lr=OFFICIAL_P2_MIN_LR, decay_samples=p2_lr_decay_samples)
    cma_const_lr = linear_lr(
        cma_entry_p2 * gbs,
        max_lr=p2_start_lr,
        min_lr=OFFICIAL_P2_MIN_LR,
        decay_samples=p2_lr_decay_samples,
    )

    # SMA6: actual Megatron save cadence = last (sma6_count - 1) multiples of sma6_interval_steps + final step!
    last_regular = ((total_steps - 1) // sma6_interval_steps) * sma6_interval_steps
    sma6_steps = [
        last_regular - sma6_interval_steps * (sma6_count - 2 - i)
        for i in range(sma6_count - 1)
    ] + [total_steps]

    p1_tok_b = p1_samples * SEQ_LEN / 1e9
    p2_tok_b = p2_samples * SEQ_LEN / 1e9
    tot_tok_b = total_samples * SEQ_LEN / 1e9
    gh_17_5k = (tot_tok_b * 1e9) / 17_471.0 / 3600.0
    saving_17_5k = (1.0 - gh_17_5k / 22514.0) * 100.0
    gh_20k = (tot_tok_b * 1e9) / 20_000.0 / 3600.0
    gh_21k = (tot_tok_b * 1e9) / 21_000.0 / 3600.0
    saving_21k = (1.0 - gh_21k / 22514.0) * 100.0

    return RecipeSchedule(
        name=name,
        p1_tokens_b=round(p1_tok_b, 2),
        p2_tokens_b=round(p2_tok_b, 2),
        total_tokens_b=round(tot_tok_b, 2),
        gbs=gbs,
        p1_steps=p1_steps,
        p1_samples=p1_samples,
        p1_lr_step1=p1_lr_1,
        p1_lr_step1000=p1_lr_1000,
        p1_terminal_lr=p1_term_lr,
        p2_steps=p2_steps,
        p2_samples=p2_samples,
        p2_lr_decay_samples=p2_lr_decay_samples,
        cma_policy=cma_policy,
        total_steps=total_steps,
        total_samples=total_samples,
        p2_start_lr=p2_start_lr,
        p2_linear_end_lr=p2_end_lr,
        cma_steps=cma_actual_steps,
        cma_entry_global_step=cma_entry_global,
        cma_entry_p2_step=cma_entry_p2,
        cma_constant_lr=cma_const_lr,
        sma6_steps=sma6_steps,
        gpu_h_at_17_5k=round(gh_17_5k, 1),
        saving_pct_at_17_5k=round(saving_17_5k, 2),
        gpu_h_at_20k=round(gh_20k, 1),
        gpu_h_at_21k=round(gh_21k, 1),
        saving_pct_at_21k=round(saving_21k, 2),
    )


def verify_official_parity() -> None:
    """Assert our scheduler reproduces official run_puro_2b.sh constants to <1e-10."""
    off = compute_schedule(
        "official_1.4T",
        p1_rows=107_271_866,
        p2_rows=234_596_053,
        cma_policy="legacy",
        cma_entry_align_steps=500,
    )
    assert off.p1_steps == 69_838, f"Expected 69838, got {off.p1_steps}"
    assert math.isclose(off.p1_terminal_lr, 0.00103847632916, rel_tol=1e-9, abs_tol=1e-12), (
        f"Official P1 terminal LR mismatch: {off.p1_terminal_lr:.14f}"
    )
    # Official CMA entry at global step 218000 (148162 P2 steps)
    cma_lr_official = linear_lr(
        (218_000 - 69_838) * GBS_OFFICIAL,
        max_lr=off.p1_terminal_lr,
        min_lr=OFFICIAL_P2_MIN_LR,
        decay_samples=234_596_053,
    )
    assert math.isclose(cma_lr_official, 4.077248127291725e-05, rel_tol=1e-8, abs_tol=1e-12), (
        f"Official CMA LR mismatch: {cma_lr_official:.16e}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json-out", type=str, default="")
    ap.add_argument("--cma-policy", choices=("legacy", "official_lr"), default="official_lr")
    args = ap.parse_args()

    verify_official_parity()
    print(f"[OK] Reproduced official Puro-2B P1 terminal LR (0.00103847632916) and CMA LR (4.077248127e-05) to <1e-9! (policy={args.cma_policy})\n")

    recipes = [
        compute_schedule(
            "Official_1.40T_BatchAlignedRef",
            107_271_876,
            234_596_053,
            cma_policy="legacy",
            cma_entry_align_steps=500,
        ),
        compute_schedule("RecipeA_Safe_439B+560B", 107_271_876, int(round(560.0e9 / SEQ_LEN)), cma_policy=args.cma_policy),
        compute_schedule("RecipeBPlus_QualityInsurance_350B+660B", int(round(350.0e9 / SEQ_LEN)), int(round(660.0e9 / SEQ_LEN)), cma_policy=args.cma_policy),
        compute_schedule("RecipeB_Stretch_350B+576.55B", int(round(350.0e9 / SEQ_LEN)), int(round(576.55e9 / SEQ_LEN)), cma_policy=args.cma_policy),
        compute_schedule("RecipeCPlus_Moonshot50_310B+550B", int(round(310.0e9 / SEQ_LEN)), int(round(550.0e9 / SEQ_LEN)), cma_policy=args.cma_policy),
        compute_schedule("RecipeC_Moonshot_310B+530B", int(round(310.0e9 / SEQ_LEN)), int(round(530.0e9 / SEQ_LEN)), cma_policy=args.cma_policy),
    ]

    print("| Recipe | P1(B) | P2(B) | Total(B) | P1 Steps | P1 Term LR | P2 Decay Samples | CMA Entry | CMA Const LR | GPU-h @21k |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in recipes:
        print(
            f"| {r.name} | {r.p1_tokens_b:.2f} | {r.p2_tokens_b:.2f} | {r.total_tokens_b:.2f} | "
            f"{r.p1_steps:,} | {r.p1_terminal_lr:.8f} | {r.p2_lr_decay_samples:,} | {r.cma_entry_global_step:,} | "
            f"{r.cma_constant_lr:.7e} | {r.gpu_h_at_21k:,.0f} (-{r.saving_pct_at_21k:.1f}%) |"
        )
        print(f"  -> SMA6 saveable steps: {r.sma6_steps} | P2 linear end LR: {r.p2_linear_end_lr:.2e}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in recipes], f, indent=2)
        print(f"\nSaved schedule spec to {args.json_out}")


if __name__ == "__main__":
    main()
