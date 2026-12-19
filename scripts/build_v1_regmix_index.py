#!/usr/bin/env python3
"""Build a RegMix-Puro15 int32 (shard, row) order for CustomGPTDataset.

Full coverage emits as many samples as there are indexed rows. Reweighting can
repeat individual rows, so metadata records unique rows and peak multiplicity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Tuple

import numpy as np
try:
    from tokenizers import Tokenizer
except ImportError:  # Only required for raw token-decoding scans, not order construction
    Tokenizer = None


DOMAIN_NAMES = ["en_web_synth", "zh_web_edu", "code", "math", "academic_arxiv"]

# Exact 5-macro-domain aggregation of our verified 10-domain Nemotron RegMix-Puro15 (job 39921):
#   en_web_synth   = pub_en_web_edu(12.63) + pub_synthetic_edu(10.14) + nem_hq_web(14.87) + nem_hq_synth(10.06) = 47.70%
#   zh_web_edu     = pub_zh_web_edu(15.56) = 15.56%
#   code           = pub_code(15.40) + nem_synth_code(8.91) = 24.31%
#   math           = pub_math(3.83) + nem_math_4plus(6.61) = 10.44%
#   academic_arxiv = pub_academic_arxiv(2.00) = 2.00%
_REGMIX_BASIS_POINTS = np.array([4770, 1556, 2431, 1044, 200], dtype=np.int64)
REGMIX_PURO15_WEIGHTS = _REGMIX_BASIS_POINTS / _REGMIX_BASIS_POINTS.sum()

# Initialized once per process on both fork and spawn.
_G_LUT: np.ndarray | None = None
_G_DATA_DIR: str = ""
_G_STRIDE: int = 2048


def _init_worker(lut: np.ndarray, data_dir: str, stride: int) -> None:
    global _G_LUT, _G_DATA_DIR, _G_STRIDE
    _G_LUT, _G_DATA_DIR, _G_STRIDE = lut, data_dir, stride


def build_token_class_lut(tokenizer_path: str, vocab_size: int = 151936) -> np.ndarray:
    """Build uint8 bitmask LUT[vocab_size] for fast vectorized bigram + syntax classification:
       bit 0 (1):  CJK / Chinese character
       bit 1 (2):  Code keyword token
       bit 2 (4):  LaTeX math command token (matches when preceded by a backslash token!)
       bit 3 (8):  Academic / ArXiv LaTeX document macro token (preceded by backslash!)
       bit 4 (16): Token ending with backslash '\\' (LaTeX command prefix)
       bit 5 (32): Strong code structural punctuation / indentation token
    """
    if Tokenizer is None:
        raise RuntimeError(
            "The 'tokenizers' package is required for build_token_class_lut(); "
            "install 'tokenizers' or use precomputed domain labels."
        )
    tok = Tokenizer.from_file(tokenizer_path)
    lut = np.zeros(vocab_size, dtype=np.uint8)

    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    code_kw = {
        "def", "class", "import", "return", "elif", "nullptr", "sizeof", "typedef",
        "struct", "public", "private", "protected", "namespace", "const", "void",
        "printf", "println", "malloc", "async", "await", "lambda", "SELECT", "WHERE",
        "JOIN", "INSERT", "UPDATE", "CREATE", "TABLE", "kwargs", "func", "fn", "impl",
        "pub", "mut", "enum", "bool", "char", "float", "double", "vector", "foreach",
        "endif", "ifdef", "pragma", "include", "stdlib", "stdio", "iostream", "function",
        "isinstance", "len", "dict", "tuple", "nullptr", "constexpr", "typename",
    }
    code_struct_sub = (
        "->", "=>", "::", "!=", "==", "<=", ">=", "&&", "||", "+=", "-=",
        ";\n", "{\n", "}\n", "):\n", ");\n", "};\n", "[]", "(self", "self.", "this.",
        "__init__", "```", "#include", "std::", "   ", "\t",
    )
    math_after_bs = {
        "frac", "dfrac", "tfrac", "sqrt", "sum", "int", "iint", "oint", "prod", "lim",
        "infty", "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta",
        "eta", "theta", "vartheta", "kappa", "lambda", "mu", "nu", "xi", "pi", "rho",
        "sigma", "tau", "phi", "varphi", "chi", "psi", "omega", "Gamma", "Delta",
        "Theta", "Lambda", "Sigma", "Phi", "Psi", "Omega", "leq", "le", "geq", "ge",
        "neq", "ne", "approx", "equiv", "sim", "simeq", "cong", "times", "cdot", "cdots",
        "ldots", "pm", "mp", "div", "boxed", "mathbb", "mathcal", "mathbf", "mathrm",
        "mathsf", "mathfrak", "partial", "nabla", "forall", "exists", "subset", "subseteq",
        "supset", "cup", "cap", "in", "notin", "to", "rightarrow", "leftarrow", "implies",
        "iff", "left", "right", "vec", "hat", "bar", "tilde", "overline", "underline",
        "quad", "qquad", "sin", "cos", "tan", "log", "ln", "exp", "det", "dim", "binom",
        "choose", "pmod", "bmod", "text", "operatorname", "arg", "max", "min", "sup", "inf",
    }
    arxiv_after_bs = {
        "cite", "citep", "citet", "citeauthor", "citeyear", "ref", "eqref", "pageref",
        "label", "section", "subsection", "subsubsection", "paragraph", "documentclass",
        "usepackage", "bibliography", "bibliographystyle", "footnote", "caption",
        "centering", "includegraphics", "maketitle", "author", "affiliation", "abstract",
        "emph", "textit", "textbf", "noindent", "vspace", "hspace", "newcommand",
        "renewcommand", "newtheorem", "appendix", "acknowledgments", "tabular", "toprule",
        "midrule", "bottomrule", "hline", "cline", "multicolumn", "multirow",
    }

    for tid in range(vocab_size):
        s = tok.decode([tid], skip_special_tokens=False)
        if not s:
            continue
        bits = 0
        if cjk_re.search(s):
            bits |= 1
        st = s.strip()
        # Code keywords (skip short ambiguous words unless exact match)
        if st in code_kw:
            bits |= 2
        # Strong code structural syntax / indentation
        if any(p in s for p in code_struct_sub):
            bits |= 32
        # Backslash prefix
        if s.endswith("\\"):
            bits |= 16
        # LaTeX command stems (must start right after backslash, so NO leading whitespace!)
        if not s[0].isspace():
            stem = s.split("{")[0].split("[")[0].split("_")[0].split("^")[0]
            if stem in math_after_bs:
                bits |= 4
            if stem in arxiv_after_bs:
                bits |= 8
        lut[tid] = bits
    return lut


def _classify_shard(args: Tuple[int, str]) -> Tuple[int, np.ndarray]:
    shard_idx, rel_path = args
    arr = np.load(os.path.join(_G_DATA_DIR, rel_path), mmap_mode="r")
    if arr.ndim != 2 or not arr.shape[1]:
        raise ValueError(f"Expected a matrix of token rows in {rel_path}, got {arr.shape}")
    # Bound temporary LUT and bigram buffers even with many large shards in flight.
    labels = np.empty(len(arr), dtype=np.uint8)
    for lo in range(0, len(arr), 4096):
        labels[lo : lo + 4096] = _classify_rows(arr[lo : lo + 4096, :_G_STRIDE])
    return shard_idx, labels


def _classify_rows(sub: np.ndarray) -> np.ndarray:
    # Use contiguous prefixes to preserve LaTeX bigrams and code indentation.
    clipped = np.clip(sub, 0, len(_G_LUT) - 1)
    bits = _G_LUT[clipped]  # [R, win] uint8

    zh_cnt = np.count_nonzero(bits & 1, axis=1)
    code_kw_cnt = np.count_nonzero(bits & 2, axis=1)
    code_st_cnt = np.count_nonzero(bits & 32, axis=1)

    # Exact LaTeX bigram matches: prev token ends with `\` (bit 4), next token is math (bit 2) or arxiv (bit 3)
    prev_bs = (bits[:, :-1] & 16) != 0
    math_bi = np.count_nonzero(prev_bs & ((bits[:, 1:] & 4) != 0), axis=1)
    arxiv_bi = np.count_nonzero(prev_bs & ((bits[:, 1:] & 8) != 0), axis=1)

    R, S = bits.shape
    scale = S / 2048.0
    labels = np.zeros(R, dtype=np.uint8)  # default 0 = en_web_synth
    # Calibrated thresholds scaled proportionally to window length S (reference S=2048):
    is_zh = zh_cnt >= int(0.16 * S)
    is_arxiv = (~is_zh) & (arxiv_bi >= max(3, int(round(4 * scale))))
    is_math = (~is_zh) & (~is_arxiv) & (math_bi >= max(5, int(round(6 * scale))))
    is_code = (
        (~is_zh)
        & (~is_arxiv)
        & (~is_math)
        & (code_st_cnt >= int(round(28 * scale)))
        & ((code_st_cnt + code_kw_cnt) >= int(round(48 * scale)))
    )

    labels[is_zh] = 1
    labels[is_code] = 2
    labels[is_math] = 3
    labels[is_arxiv] = 4
    return labels


def _capped_domain_counts(counts: np.ndarray, rows: int, cap: float) -> np.ndarray:
    """Apportion whole rows under strict caps on sampled / natural share."""
    # Floor the exact decimal limit, including at integer boundaries like 1.8 * 5.
    scale = Fraction(str(cap)) * rows / int(counts.sum())
    limits = np.array([min(rows, int(scale * n)) for n in counts.tolist()], dtype=np.int64)
    if limits.sum() < rows:
        raise ValueError("Domain share cap is infeasible for this number of whole rows")

    # Saturate constrained domains, redistributing only among the rest.
    draws = np.zeros_like(limits)
    active = limits > 0
    remaining = rows
    while remaining:
        weights = _REGMIX_BASIS_POINTS * active
        quotas, remainders = np.divmod(weights * remaining, weights.sum())
        saturated = active & (quotas >= limits)
        if not saturated.any():
            draws[active] = quotas[active]
            # Largest remainders among unsaturated domains, one extra row each.
            priority = np.where(active, remainders, -1)
            draws[np.argsort(-priority)[: rows - draws.sum()]] += 1
            break
        draws[saturated] = limits[saturated]
        active[saturated] = False
        remaining -= int(limits[saturated].sum())
    return draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/cfs/datasets/puro/train/phase1")
    ap.add_argument("--tokenizer", default="/cfs/datasets/puro/tokenizer/tokenizer.json")
    ap.add_argument("--num-shards", type=int, help="Shard limit (default 4000, or all shards in full-coverage mode)")
    ap.add_argument("--stride", type=int, default=2048, help="Contiguous prefix tokens inspected per row (default 2048 = 50% of 4096)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--out-dir", type=Path, default=Path("results/v1_regmix_index"))
    ap.add_argument("--block-shards", type=int, default=64, help="Shards per mmap working set (try 8 for 49k-row shards)")
    ap.add_argument("--rows-per-block", type=int, default=96_000, help="Samples per complete block, or 0 for full coverage")
    ap.add_argument("--full-coverage", action="store_true", help="Use each block's actual row count, including the last partial block")
    ap.add_argument("--max-domain-repeat", type=float, default=0.0, help="Limit sampled / natural domain share (>=1, or 0 to disable)")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    if args.num_shards is not None and args.num_shards < 1:
        ap.error("--num-shards must be positive")
    if min(args.block_shards, args.workers, args.stride) < 1 or args.rows_per_block < 0:
        ap.error("Shard counts, workers and stride must be positive and rows per block nonnegative")
    if not np.isfinite(args.max_domain_repeat) or (args.max_domain_repeat and args.max_domain_repeat < 1):
        ap.error("--max-domain-repeat must be 0 or a finite number >= 1")
    full_coverage = args.full_coverage or args.rows_per_block == 0
    if args.num_shards is None and not full_coverage:
        args.num_shards = 4000

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Building Qwen3 token-class LUT from {args.tokenizer}...", flush=True)
    lut = build_token_class_lut(args.tokenizer)
    print(
        f"  LUT ready ({time.time()-t0:.1f}s): ZH={(lut&1).astype(bool).sum()}, "
        f"CODE_KW={(lut&2).astype(bool).sum()}, CODE_ST={(lut&32).astype(bool).sum()}, "
        f"MATH_BS={(lut&4).astype(bool).sum()}, ARXIV_BS={(lut&8).astype(bool).sum()}, "
        f"BS_PREF={(lut&16).astype(bool).sum()}",
        flush=True,
    )

    with open(os.path.join(args.data_dir, "metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    flist = meta["file_list"][: args.num_shards]
    flens = np.asarray(meta["file_len"][: args.num_shards], dtype=np.int64)
    if not flist or len(flist) != len(flens) or np.any(flens < 0) or not flens.any():
        raise ValueError("Expected matching shard names and nonnegative lengths with at least one row")
    if max(len(flist), flens.max()) > 2**31:
        raise ValueError("Shard or row index would overflow int32")
    manifest = json.dumps(list(zip(flist, flens.tolist())), separators=(",", ":"), ensure_ascii=False)
    manifest_hash = hashlib.sha256(manifest.encode("utf-8")).hexdigest()
    cum = np.cumsum(np.r_[0, flens], dtype=np.int64)
    total_rows = int(cum[-1])
    print(f"[2/4] Scanning {len(flist)} shards ({total_rows:,} rows = {total_rows*4096/1e9:.2f}B tokens) with {args.workers} workers...", flush=True)

    all_labels = np.empty(total_rows, dtype=np.uint8)
    tasks = list(enumerate(flist))
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(lut, args.data_dir, args.stride)
    ) as ex:
        for s_idx, lbl in ex.map(_classify_shard, tasks):
            lo, hi = int(cum[s_idx]), int(cum[s_idx + 1])
            if len(lbl) != hi - lo:
                raise ValueError(f"Shard {flist[s_idx]} has {len(lbl)} rows, expected {hi - lo}")
            all_labels[lo:hi] = lbl
            done += 1
            if done % 500 == 0 or done == len(flist):
                print(f"  Scanned {done}/{len(flist)} shards ({time.time()-t0:.1f}s)", flush=True)

    # Save raw uint8 domain labels
    lbl_path = args.out_dir / f"v1_phase1_labels_{len(flist)}sh.npy"
    np.save(lbl_path, all_labels)

    counts = np.bincount(all_labels, minlength=len(DOMAIN_NAMES))
    natural_frac = counts / counts.sum()
    print("\n[3/4] Observed domain distribution:")
    for i, name in enumerate(DOMAIN_NAMES):
        print(f"  [{i}] {name:16s}: {counts[i]:10,d} rows ({natural_frac[i]*100:5.2f}%)  -> RegMix-Puro15 target: {REGMIX_PURO15_WEIGHTS[i]*100:5.2f}%")

    # Print two decoded snippets per domain for a classification spot check.
    tok = Tokenizer.from_file(args.tokenizer)
    rng = np.random.default_rng(args.seed)
    print("\n  Sample verification per classified domain:")
    for i, name in enumerate(DOMAIN_NAMES):
        idxs = np.where(all_labels == i)[0]
        if len(idxs) == 0:
            continue
        picks = rng.choice(idxs, size=min(2, len(idxs)), replace=False)
        for gidx in picks:
            si = int(np.searchsorted(cum, gidx, side="right") - 1)
            arr = np.load(os.path.join(args.data_dir, flist[si]), mmap_mode="r")
            lr = gidx - int(cum[si])
            txt = tok.decode(arr[lr, 1024:1075].tolist()).replace("\n", " ")[:110]
            print(f"    [{name:14s}] row={gidx}: {txt}")

    # Keep the legacy fixed-size recipe's complete blocks. Full coverage also
    # includes any final partial block, with its own actual row count.
    W = min(args.block_shards, len(flist))
    stop = len(flist) if full_coverage else len(flist) // W * W
    starts = range(0, stop, W)
    n_blocks = len(starts)
    n_out = total_rows if full_coverage else n_blocks * args.rows_per_block
    print(
        f"\n[4/4] Building block-local RegMix-Puro15 (shard, row) int32 order: "
        f"{n_blocks} blocks of up to {W} shards, {n_out:,} rows ({n_out*4096/1e9:.2f}B tok)...",
        flush=True,
    )
    order = np.empty((n_out, 2), dtype=np.int32)
    # Fixed-size blocks can differ in natural size, so apportion a single
    # global budget across them. Full coverage can enforce caps locally.
    if args.max_domain_repeat and not full_coverage:
        budget = _capped_domain_counts(counts, n_out, args.max_domain_repeat)

    cursor = 0
    for b in rng.permutation(n_blocks):
        s_lo = starts[b]
        s_hi = min(s_lo + W, len(flist))
        r_lo, r_hi = int(cum[s_lo]), int(cum[s_hi])
        blk_rows = r_hi - r_lo if full_coverage else args.rows_per_block
        if not blk_rows:
            continue
        blk_lbls = all_labels[r_lo:r_hi]
        local_counts = np.bincount(blk_lbls, minlength=len(DOMAIN_NAMES))
        if args.max_domain_repeat:
            if full_coverage:
                draws = _capped_domain_counts(local_counts, blk_rows, args.max_domain_repeat)
            else:
                draws = rng.multivariate_hypergeometric(budget, blk_rows)
                budget -= draws
            chosen_doms = np.repeat(np.arange(len(DOMAIN_NAMES)), draws)
            rng.shuffle(chosen_doms)
        else:
            available = local_counts if full_coverage else counts
            weights = REGMIX_PURO15_WEIGHTS * (available > 0)
            chosen_doms = rng.choice(len(DOMAIN_NAMES), size=blk_rows, p=weights / weights.sum())

        blk_out = order[cursor : cursor + blk_rows]
        for d in range(len(DOMAIN_NAMES)):
            pos = np.flatnonzero(chosen_doms == d)
            if not len(pos):
                continue
            pool = np.flatnonzero(blk_lbls == d) + r_lo
            if not len(pool):
                # Legacy fixed-size orders can draw a missing domain globally.
                pool = np.flatnonzero(all_labels == d)
            rng.shuffle(pool)
            # Exhaust the pool before repeating, without retaining views that
            # would be mutated by the next shuffle.
            picks = np.resize(pool, len(pos)) if len(pos) > len(pool) else pool[:len(pos)]
            shards = np.searchsorted(cum, picks, side="right") - 1
            blk_out[pos, 0] = shards
            blk_out[pos, 1] = picks - cum[shards]
        cursor += blk_rows
    assert cursor == n_out

    # Validate the actual emitted pairs in bounded batches. Count multiplicity
    # by global row id, including any cross-block fallback in fixed-size mode.
    repetitions = np.zeros(total_rows, dtype=np.uint32 if n_out < 2**32 else np.uint64)
    for start in range(0, n_out, 1_000_000):
        shards, rows = order[start : start + 1_000_000].T
        if np.any(shards < 0) or np.any(shards >= len(flist)):
            raise ValueError("Out-of-bounds RegMix shard index")
        if np.any(rows < 0) or np.any(rows >= flens[shards]):
            raise ValueError("Out-of-bounds RegMix row index")
        np.add.at(repetitions, cum[shards] + rows, 1)

    dom_sampled = {}
    unique_rows = {}
    max_repetition = {}
    for d, name in enumerate(DOMAIN_NAMES):
        repeats = repetitions[all_labels == d]
        dom_sampled[name] = int(repeats.sum())
        unique_rows[name] = int(np.count_nonzero(repeats))
        max_repetition[name] = int(repeats.max(initial=0))
        print(
            f"  Domain {name:16s}: sampled {dom_sampled[name]:9,d} rows, "
            f"{unique_rows[name]:9,d} unique (max repetition={max_repetition[name]})"
        )

    order_path = args.out_dir / "v1_phase1_regmix_puro15_order.npy"
    np.save(order_path, order)

    meta_out = {
        "dataset_dir": args.data_dir,
        "format": "int32_shard_row_pairs_block_local",
        "block_shards": W,
        "num_blocks": n_blocks,
        "rows_per_block": 0 if full_coverage else args.rows_per_block,
        "full_coverage": full_coverage,
        "max_domain_repeat": args.max_domain_repeat,
        "dataset_manifest_sha256": manifest_hash,
        "num_shards_indexed": len(flist),
        "total_rows_indexed": total_rows,
        "total_tokens_indexed_B": round(total_rows * 4096 / 1e9, 3),
        "domain_names": DOMAIN_NAMES,
        "observed_counts": {DOMAIN_NAMES[i]: int(counts[i]) for i in range(len(DOMAIN_NAMES))},
        "observed_frac": {DOMAIN_NAMES[i]: round(float(natural_frac[i]), 5) for i in range(len(DOMAIN_NAMES))},
        "regmix_puro15_target": {DOMAIN_NAMES[i]: round(float(REGMIX_PURO15_WEIGHTS[i]), 5) for i in range(len(DOMAIN_NAMES))},
        "sampled_counts": dom_sampled,
        "sampled_frac": {name: n / n_out for name, n in dom_sampled.items()},
        "unique_rows": unique_rows,
        "max_repetition": max_repetition,
        "max_repetition_count": max(max_repetition.values()),
        "mean_domain_epochs": {name: round(dom_sampled[name] / max(1, int(counts[d])), 3) for d, name in enumerate(DOMAIN_NAMES)},
        "order_samples": n_out,
        "order_tokens_B": round(n_out * 4096 / 1e9, 3),
        "order_file": str(order_path),
    }
    meta_path = args.out_dir / "v1_phase1_regmix_meta.json"
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time()-t0:.1f}s! Saved {order_path} ({order_path.stat().st_size/1e6:.1f} MB) and {meta_path}")


if __name__ == "__main__":
    main()
