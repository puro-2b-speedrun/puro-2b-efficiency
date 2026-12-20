#!/usr/bin/env python3
"""Official Puro-2B 15-Benchmark OpenCompass Parity Verifier, Config Emitter & Budget Tracker.

Matches the exact official Puro-2B evaluation protocol (arXiv:2608.27370, Tables 4-5 & §4.1.3):
  - 9 Likelihood/PPL 5-shot benchmarks (supporting cloze `cf` and multiple-choice `mcf` best-of-two):
      MMLU, BoolQ, CommonsenseQA, ARC-Easy, ARC-Challenge, HellaSwag, PIQA, SIQA, WinoGrande
  - 6 Generative benchmarks:
      MMLU-Pro (5-shot CoT), BBH (4-shot), GSM8K (4-shot), MATH (4-shot),
      HumanEval (0-shot), Sanitized MBPP (3-shot)

Subcommands:
  - `spec`: Print the locked 15-benchmark official protocol table (9 PPL + 6 Gen).
  - `emit-config`: Emit an OpenCompass 0.4.2 config for an exported HF Qwen3ForCausalLM dir
    with disambiguated CF/MCF `abbr` tags, `OC_MODEL_TOKENIZER_PATH` wiring, and direct
    Python imports compatible with editable OpenCompass installs.
  - `verify-summary`: Fail-closed verification requiring ALL 15 official tasks, explicit
    per-task `modes`, explicit per-task `shots`, AND complete dual CF+MCF evidence for all 8
    dual-formulation PPL tasks before computing Avg15 vs 57.81%.
  - `budget`: Live operational GPU-hour & calendar-day tracker for Recipes A, B+, B, C.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple


OFFICIAL_PURO2B_AVG15 = 57.81
OFFICIAL_PURO2B_GPU_H = 22514.0
TARGET_30PCT_MAX_GPU_H = OFFICIAL_PURO2B_GPU_H * 0.70  # 15,759.8 GPU-h


@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    display: str
    mode: str  # "ppl" | "gen"
    category: str  # "general" | "reasoning" | "math" | "code"
    shots: int
    metric: str
    supports_cf_mcf: bool
    opencompass_cf_module: str
    opencompass_mcf_module: Optional[str]


# Exact official Puro-2B 15-benchmark short suite (arXiv:2608.27370 Tables 4-5 & §4.1.3)
# Note: 18 of these 23 dataset module paths come from the cluster's custom Puro/THU-PACMAN
# OpenCompass 0.4.2 editable repo (not stock PyPI 0.4.2 wheel); always validate with
# `mmengine.Config.fromfile()` inside the target eval environment before launching scoring.
OFFICIAL_PURO15_SPECS: Tuple[BenchmarkSpec, ...] = (
    # 9 Likelihood / PPL 5-shot benchmarks (official evaluates CF & MCF where supported and takes best per model)
    BenchmarkSpec("mmlu", "MMLU", "ppl", "general", 5, "accuracy", True,
                  "mmlu.mmlu_ppl_5shot_base_cf", "mmlu.mmlu_ppl"),
    BenchmarkSpec("boolq", "BoolQ", "ppl", "general", 5, "accuracy", False,
                  "SuperGLUE_BoolQ.SuperGLUE_BoolQ_few_shot_ppl", None),
    BenchmarkSpec("commonsenseqa", "CommonsenseQA", "ppl", "general", 5, "accuracy", True,
                  "commonsenseqa.commonsenseqa_ppl_5shot_base_cf", "commonsenseqa.commonsenseqa_ppl_5shot_base_mcf"),
    BenchmarkSpec("arc_e", "ARC-Easy", "ppl", "general", 5, "accuracy", True,
                  "ARC_e.ARC_e_ppl_5shot_base_cf", "ARC_e.ARC_e_ppl_5shot_base_mcf"),
    BenchmarkSpec("arc_c", "ARC-Challenge", "ppl", "general", 5, "accuracy", True,
                  "ARC_c.ARC_c_ppl_5shot_base_cf", "ARC_c.ARC_c_ppl_5shot_base_mcf"),
    BenchmarkSpec("hellaswag", "HellaSwag", "ppl", "general", 5, "accuracy", True,
                  "hellaswag.hellaswag_ppl_5shot_base_cf", "hellaswag.hellaswag_ppl_5shot_base_mcf"),
    BenchmarkSpec("piqa", "PIQA", "ppl", "general", 5, "accuracy", True,
                  "piqa.piqa_ppl_5shot_base_cf", "piqa.piqa_ppl_5shot_base_mcf"),
    BenchmarkSpec("siqa", "SocialIQA", "ppl", "general", 5, "accuracy", True,
                  "siqa.siqa_ppl_5shot_base_cf", "siqa.siqa_ppl_5shot_base_mcf"),
    BenchmarkSpec("winogrande", "WinoGrande", "ppl", "general", 5, "accuracy", True,
                  "winogrande.winogrande_ppl_5shot_base_cf", "winogrande.winogrande_ppl_5shot_base_mcf"),
    # 6 Generative benchmarks
    BenchmarkSpec("mmlu_pro", "MMLU-Pro", "gen", "reasoning", 5, "accuracy", False,
                  "mmlu_pro.mmlu_pro_hf_official_5shot_cot_gen", None),
    BenchmarkSpec("bbh", "BBH", "gen", "reasoning", 4, "accuracy", False,
                  "bbh.bbh_gen_4shot", None),
    BenchmarkSpec("gsm8k", "GSM8K", "gen", "math", 4, "accuracy", False,
                  "gsm8k.gsm8k_4shot_ncot_base", None),
    BenchmarkSpec("math", "MATH", "gen", "math", 4, "accuracy", False,
                  "math.math_4shot_base_gen_43d5b6", None),
    BenchmarkSpec("humaneval", "HumanEval", "gen", "code", 0, "pass@1", False,
                  "humaneval.humaneval_gen", None),
    BenchmarkSpec("sanitized_mbpp", "Sanitized MBPP", "gen", "code", 3, "pass@1", False,
                  "mbpp.sanitized_mbpp_gen_830460", None),
)

DUAL_CF_MCF_KEYS: Tuple[str, ...] = tuple(b.key for b in OFFICIAL_PURO15_SPECS if b.supports_cf_mcf)

# Exact batch-aligned integer sample counts (GBS=1536, SEQ=4096) matching scripts/launch_puro2b_5090.sh
RECIPE_SAMPLES: Dict[str, tuple[int, int]] = {
    "A": (107_271_168, 136_717_824),
    "B+": (85_449_216, 161_132_544),
    "B": (85_449_216, 140_759_040),
    "C+": (75_683_328, 134_277_120),
    "C": (75_683_328, 129_394_176),
}
RECIPE_TOKENS_B: Dict[str, tuple[float, float]] = {
    k: (p1 * 4096 / 1e9, p2 * 4096 / 1e9) for k, (p1, p2) in RECIPE_SAMPLES.items()
}


def _check_score_value(label: str, val: object) -> float:
    if isinstance(val, bool):
        raise ValueError(f"Score for {label} must be numeric, got bool")
    f = float(val)
    if not math.isfinite(f) or not (0.0 <= f <= 100.0):
        raise ValueError(f"Score for {label} out of finite [0, 100] range: {val}")
    return f


def validate_protocol_spec() -> dict:
    ppl = [b.key for b in OFFICIAL_PURO15_SPECS if b.mode == "ppl"]
    gen = [b.key for b in OFFICIAL_PURO15_SPECS if b.mode == "gen"]
    assert len(OFFICIAL_PURO15_SPECS) == 15
    assert len(ppl) == 9 and len(gen) == 6
    assert len(DUAL_CF_MCF_KEYS) == 8
    assert "boolq" in ppl and "commonsenseqa" in ppl
    assert "mmlu_pro" in gen and "bbh" in gen and "sanitized_mbpp" in gen
    return {
        "total": 15,
        "ppl_count": len(ppl),
        "gen_count": len(gen),
        "dual_cf_mcf_count": len(DUAL_CF_MCF_KEYS),
        "ppl": ppl,
        "gen": gen,
        "dual_cf_mcf": list(DUAL_CF_MCF_KEYS),
    }


def reduce_cf_mcf_scores(
    cf_scores: Mapping[str, float],
    mcf_scores: Optional[Mapping[str, float]],
    require_both_dual: bool = True,
) -> Tuple[Dict[str, float], Dict[str, str]]:
    """Apply official Puro-2B best-of-two (CF vs MCF) selection per dual-formulation PPL task.

    Fail-closed by default (`require_both_dual=True`): rejects any missing CF or MCF result
    among the 8 dual-formulation benchmarks so incomplete MCF runs can never slip through.
    """
    if cf_scores is None:
        raise ValueError("cf_scores must be provided")
    mcf_map = mcf_scores or {}

    if require_both_dual:
        missing_cf = [k for k in DUAL_CF_MCF_KEYS if k not in cf_scores]
        missing_mcf = [k for k in DUAL_CF_MCF_KEYS if k not in mcf_map]
        if missing_cf or missing_mcf:
            raise ValueError(
                f"Incomplete dual CF/MCF evaluation: missing_cf={missing_cf}, missing_mcf={missing_mcf}"
            )

    merged: Dict[str, float] = {}
    chosen: Dict[str, str] = {}
    for b in OFFICIAL_PURO15_SPECS:
        has_cf = b.key in cf_scores
        has_mcf = b.supports_cf_mcf and b.key in mcf_map
        if not has_cf and not has_mcf:
            continue
        if has_cf and has_mcf:
            cf_v = _check_score_value(f"{b.key}:cf", cf_scores[b.key])
            mcf_v = _check_score_value(f"{b.key}:mcf", mcf_map[b.key])
            if mcf_v > cf_v:
                merged[b.key] = mcf_v
                chosen[b.key] = "mcf"
            else:
                merged[b.key] = cf_v
                chosen[b.key] = "cf"
        elif has_cf:
            merged[b.key] = _check_score_value(f"{b.key}:cf", cf_scores[b.key])
            chosen[b.key] = "cf" if b.mode == "ppl" else "gen"
        else:
            merged[b.key] = _check_score_value(f"{b.key}:mcf", mcf_map[b.key])
            chosen[b.key] = "mcf"
    return merged, chosen


def verify_opencompass_scores(
    scores: Mapping[str, float],
    modes: Optional[Mapping[str, str]],
    shots: Optional[Mapping[str, int]],
    cf_scores: Optional[Mapping[str, float]],
    mcf_scores: Optional[Mapping[str, float]],
) -> dict:
    """Fail-closed official certification requiring ALL 15 tasks, modes, shots, AND full CF+MCF evidence."""
    expected_keys = [b.key for b in OFFICIAL_PURO15_SPECS]
    missing = [k for k in expected_keys if k not in scores]
    if missing:
        raise ValueError(f"Incomplete Puro-15 evaluation: missing {len(missing)} tasks: {missing}")

    if not modes:
        raise ValueError("Explicit per-task `modes` evidence is required for all 15 tasks (got empty/None)")
    missing_modes = [k for k in expected_keys if k not in modes]
    if missing_modes:
        raise ValueError(f"Incomplete per-task `modes` evidence: missing {missing_modes}")

    mode_mismatches = []
    for b in OFFICIAL_PURO15_SPECS:
        if modes[b.key] != b.mode:
            mode_mismatches.append(f"{b.key}: got {modes[b.key]!r}, official requires {b.mode!r}")
    if mode_mismatches:
        raise ValueError(f"Protocol mode mismatch against official Puro-2B: {mode_mismatches}")

    if not shots:
        raise ValueError("Explicit per-task `shots` evidence is required for all 15 tasks (got empty/None)")
    shot_mismatches = []
    for b in OFFICIAL_PURO15_SPECS:
        if b.key not in shots:
            shot_mismatches.append(f"{b.key}: missing shot count (official={b.shots})")
        elif isinstance(shots[b.key], bool) or not isinstance(shots[b.key], int) or shots[b.key] != b.shots:
            shot_mismatches.append(f"{b.key}: got {shots[b.key]!r}-shot, official requires {b.shots}-shot")
    if shot_mismatches:
        raise ValueError(f"Protocol shot-count mismatch against official Puro-2B: {shot_mismatches}")

    if not cf_scores or not mcf_scores:
        raise ValueError(
            "Explicit `cf_scores` and `mcf_scores` evidence are required for all 8 dual-formulation PPL tasks"
        )
    reduced, chosen = reduce_cf_mcf_scores(cf_scores, mcf_scores, require_both_dual=True)

    vals = {b.key: _check_score_value(b.key, scores[b.key]) for b in OFFICIAL_PURO15_SPECS}
    dual_mismatches = []
    for k in DUAL_CF_MCF_KEYS:
        if abs(vals[k] - reduced[k]) > 1e-6:
            dual_mismatches.append(
                f"{k}: reported {vals[k]} != max(cf={cf_scores[k]}, mcf={mcf_scores[k]})={reduced[k]}"
            )
    if dual_mismatches:
        raise ValueError(f"Dual CF/MCF score reduction mismatch: {dual_mismatches}")

    avg15 = sum(vals.values()) / 15.0
    ppl_avg = sum(vals[b.key] for b in OFFICIAL_PURO15_SPECS if b.mode == "ppl") / 9.0
    gen_avg = sum(vals[b.key] for b in OFFICIAL_PURO15_SPECS if b.mode == "gen") / 6.0
    mc4_avg = sum(vals[k] for k in ("gsm8k", "math", "humaneval", "sanitized_mbpp")) / 4.0

    return {
        "complete_15": True,
        "dual_cf_mcf_verified": True,
        "avg15": round(avg15, 2),
        "delta_vs_official_57_81": round(avg15 - OFFICIAL_PURO2B_AVG15, 2),
        "passes_official": avg15 >= OFFICIAL_PURO2B_AVG15,
        "ppl9_avg": round(ppl_avg, 2),
        "gen6_avg": round(gen_avg, 2),
        "mc4_avg": round(mc4_avg, 2),
        "chosen_formulation": {k: chosen[k] for k in DUAL_CF_MCF_KEYS},
        "per_task": vals,
    }


def emit_opencompass_config_text(
    model_path: str,
    model_abbr: str,
    max_seq_len: int = 4096,
    mode: str = "all",
    formulation: str = "both",
) -> str:
    """Emit an OpenCompass 0.4.2 config matching official Puro-2B (9 5-shot PPL CF/MCF + 6 Gen).

    Key production fixes verified on cluster OpenCompass 0.4.2 editable installs:
      1. Sets `OC_MODEL_TOKENIZER_PATH` before importing dataset configs (required by MMLU-Pro CoT).
      2. Uses standard Python imports (avoids `mmengine.utils.get_installed_path` bug with
         `with read_base():` on PEP-660 editable OpenCompass installs).
      3. Deep-copies and disambiguates all 8 dual CF/MCF dataset `abbr` names (`__cf` / `__mcf`)
         and enforces zero `abbr` collisions via runtime assertion so CF & MCF results can NEVER
         overwrite each other on disk.

    Parallelize across 8 GPUs using OpenCompass's runner:
      opencompass <cfg.py> --work-dir <out_dir> --max-num-workers 8
    """
    if mode not in ("all", "ppl", "gen"):
        raise ValueError(f"Invalid mode {mode!r} (expected all|ppl|gen)")
    if formulation not in ("both", "cf", "mcf"):
        raise ValueError(f"Invalid formulation {formulation!r} (expected both|cf|mcf)")

    return f'''"""Auto-generated OpenCompass 0.4.2 config matching official Puro-2B 15-benchmark protocol.

Run with cluster vllm/opencompass env (`transformers>=4.51` with Qwen3ForCausalLM):
  opencompass <this_file.py> --work-dir <out_dir> --max-num-workers 8
"""
import copy
import importlib
import os

os.environ["OC_MODEL_TOKENIZER_PATH"] = {model_path!r}

from opencompass.models import HuggingFaceBaseModel


def _load_tagged(module_name, attr_name, suffix):
    mod = importlib.import_module(module_name)
    tagged = []
    for item in getattr(mod, attr_name):
        d = copy.deepcopy(item)
        if suffix:
            d["abbr"] = f"{{d['abbr']}}__{{suffix}}"
        tagged.append(d)
    return tagged


# 9 Likelihood / PPL 5-shot benchmarks (Cloze CF formulations)
_PPL_CF = sum([
    _load_tagged("opencompass.configs.datasets.mmlu.mmlu_ppl_5shot_base_cf", "mmlu_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.SuperGLUE_BoolQ.SuperGLUE_BoolQ_few_shot_ppl", "BoolQ_datasets", ""),
    _load_tagged("opencompass.configs.datasets.commonsenseqa.commonsenseqa_ppl_5shot_base_cf", "commonsenseqa_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.ARC_e.ARC_e_ppl_5shot_base_cf", "ARC_e_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.ARC_c.ARC_c_ppl_5shot_base_cf", "ARC_c_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.hellaswag.hellaswag_ppl_5shot_base_cf", "hellaswag_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.piqa.piqa_ppl_5shot_base_cf", "piqa_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.siqa.siqa_ppl_5shot_base_cf", "siqa_datasets", "cf"),
    _load_tagged("opencompass.configs.datasets.winogrande.winogrande_ppl_5shot_base_cf", "winogrande_datasets", "cf"),
], [])

# Multiple-Choice (MCF) formulations for best-of-two per-model evaluation
_PPL_MCF = sum([
    _load_tagged("opencompass.configs.datasets.mmlu.mmlu_ppl", "mmlu_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.commonsenseqa.commonsenseqa_ppl_5shot_base_mcf", "commonsenseqa_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.ARC_e.ARC_e_ppl_5shot_base_mcf", "ARC_e_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.ARC_c.ARC_c_ppl_5shot_base_mcf", "ARC_c_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.hellaswag.hellaswag_ppl_5shot_base_mcf", "hellaswag_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.piqa.piqa_ppl_5shot_base_mcf", "piqa_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.siqa.siqa_ppl_5shot_base_mcf", "siqa_datasets", "mcf"),
    _load_tagged("opencompass.configs.datasets.winogrande.winogrande_ppl_5shot_base_mcf", "winogrande_datasets", "mcf"),
], [])

_PPL_DATASETS = (
    _PPL_CF if {formulation!r} == "cf"
    else (
        _PPL_MCF + _load_tagged("opencompass.configs.datasets.SuperGLUE_BoolQ.SuperGLUE_BoolQ_few_shot_ppl", "BoolQ_datasets", "")
        if {formulation!r} == "mcf"
        else _PPL_CF + _PPL_MCF
    )
)

# 6 Generative benchmarks (MMLU-Pro 5-shot CoT, BBH 4-shot, GSM8K 4-shot, MATH 4-shot, HumanEval 0-shot, Sanitized MBPP 3-shot)
_GEN_DATASETS = sum([
    _load_tagged("opencompass.configs.datasets.mmlu_pro.mmlu_pro_hf_official_5shot_cot_gen", "mmlu_pro_datasets", ""),
    _load_tagged("opencompass.configs.datasets.bbh.bbh_gen_4shot", "bbh_datasets", ""),
    _load_tagged("opencompass.configs.datasets.gsm8k.gsm8k_4shot_ncot_base", "gsm8k_datasets", ""),
    _load_tagged("opencompass.configs.datasets.math.math_4shot_base_gen_43d5b6", "math_datasets", ""),
    _load_tagged("opencompass.configs.datasets.humaneval.humaneval_gen", "humaneval_datasets", ""),
    _load_tagged("opencompass.configs.datasets.mbpp.sanitized_mbpp_gen_830460", "sanitized_mbpp_datasets", ""),
], [])

datasets = (
    _PPL_DATASETS if {mode!r} == "ppl"
    else (_GEN_DATASETS if {mode!r} == "gen" else _PPL_DATASETS + _GEN_DATASETS)
)

_all_abbrs = [d["abbr"] for d in datasets]
if len(_all_abbrs) != len(set(_all_abbrs)):
    raise ValueError("Duplicate OpenCompass dataset abbr detected; CF/MCF result paths would collide!")

models = [
    dict(
        type=HuggingFaceBaseModel,
        abbr={model_abbr!r},
        path={model_path!r},
        tokenizer_path={model_path!r},
        model_kwargs=dict(torch_dtype="bfloat16", trust_remote_code=False),
        tokenizer_kwargs=dict(padding_side="left", truncation_side="left", use_fast=True),
        generation_kwargs=dict(do_sample=False, eos_token_id=[151643, 151645], pad_token_id=151643),
        stop_words=["<|endoftext|>", "<|im_end|>"],
        max_out_len=1024,
        max_seq_len={max_seq_len},
        batch_size=16,
        run_cfg=dict(num_gpus=1),
    )
]
'''


def compute_budget_dashboard(
    tok_s_gpu: float,
    overhead_mult: float = 1.05,
    elapsed_tokens_b: float = 0.0,
    elapsed_gpu_h: float = 0.0,
    num_gpus: int = 64,
) -> List[dict]:
    """Compute live remaining GPU-h, total savings vs 22,514h, and wall-clock days per recipe."""
    if tok_s_gpu <= 0 or overhead_mult < 1.0 or num_gpus < 1:
        raise ValueError("Invalid throughput / overhead / num_gpus")
    rows = []
    for name, (p1_b, p2_b) in RECIPE_TOKENS_B.items():
        tot_b = p1_b + p2_b
        rem_b = max(0.0, tot_b - elapsed_tokens_b)
        rem_gpu_h = (rem_b * 1e9) / tok_s_gpu / 3600.0 * overhead_mult
        proj_total_gpu_h = elapsed_gpu_h + rem_gpu_h
        saving_pct = (1.0 - proj_total_gpu_h / OFFICIAL_PURO2B_GPU_H) * 100.0
        rows.append({
            "recipe": name,
            "p1_b": round(p1_b, 2),
            "p2_b": round(p2_b, 2),
            "total_b": round(tot_b, 2),
            "remaining_b": round(rem_b, 2),
            "projected_gpu_h": round(proj_total_gpu_h, 1),
            "saving_pct": round(saving_pct, 2),
            "passes_30pct_bar": proj_total_gpu_h <= TARGET_30PCT_MAX_GPU_H,
            "remaining_days_at_ngpu": round(rem_gpu_h / (num_gpus * 24.0), 2),
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Official Puro-2B OpenCompass parity & budget tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("spec")

    p_cfg = sub.add_parser("emit-config")
    p_cfg.add_argument("--model-path", type=str, required=True)
    p_cfg.add_argument("--model-abbr", type=str, default="puro2b_speedrun")
    p_cfg.add_argument("--mode", choices=("all", "ppl", "gen"), default="all")
    p_cfg.add_argument("--formulation", choices=("both", "cf", "mcf"), default="both")
    p_cfg.add_argument("--out", type=Path, required=True)

    p_ver = sub.add_parser("verify-summary")
    p_ver.add_argument("--scores-json", type=Path, required=True)

    p_bud = sub.add_parser("budget")
    p_bud.add_argument("--tok-s-gpu", type=float, default=20826.7)
    p_bud.add_argument("--overhead", type=float, default=1.05)
    p_bud.add_argument("--elapsed-tokens-b", type=float, default=0.0)
    p_bud.add_argument("--elapsed-gpu-h", type=float, default=0.0)
    p_bud.add_argument("--num-gpus", type=int, default=64)

    args = ap.parse_args()
    if args.cmd == "spec":
        info = validate_protocol_spec()
        print(json.dumps({
            "summary": info,
            "benchmarks": [asdict(b) for b in OFFICIAL_PURO15_SPECS],
        }, indent=2))
    elif args.cmd == "emit-config":
        txt = emit_opencompass_config_text(
            args.model_path, args.model_abbr, mode=args.mode, formulation=args.formulation
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
        print(f"Wrote OpenCompass config to {args.out}")
    elif args.cmd == "verify-summary":
        raw = json.loads(args.scores_json.read_text(encoding="utf-8"))
        cf_scores = raw.get("cf_scores")
        mcf_scores = raw.get("mcf_scores")
        if "scores" in raw:
            scores = raw["scores"]
        elif cf_scores is not None:
            scores, _ = reduce_cf_mcf_scores(cf_scores, mcf_scores, require_both_dual=True)
        else:
            raise ValueError("scores-json must contain `cf_scores` + `mcf_scores` (or `scores` + `cf_scores` + `mcf_scores`)")
        out = verify_opencompass_scores(
            scores,
            modes=raw.get("modes"),
            shots=raw.get("shots"),
            cf_scores=cf_scores,
            mcf_scores=mcf_scores,
        )
        print(json.dumps(out, indent=2))
    elif args.cmd == "budget":
        rows = compute_budget_dashboard(
            args.tok_s_gpu, args.overhead, args.elapsed_tokens_b, args.elapsed_gpu_h, args.num_gpus
        )
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
