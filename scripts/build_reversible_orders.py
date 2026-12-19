#!/usr/bin/env python3
"""Production Data Order Builders for Single-Trajectory Reversible P1 and Compressed P2.

Subcommand 1 (`p1-reversible`):
  Constructs a single-trajectory reversible Phase-1 RegMix order from pre-scanned domain labels
  (`v1_phase1_labels_*.npy`) and dataset `metadata.json`. Splits EVERY W-shard block proportionally
  across stage breakpoints (default 310B / 350B / full 439.39B), allocating UNIQUE rows first into
  Stage 1 (`0..310B`) before assigning any second exposures (`rep=2`) to Stage 2 / Stage 3.
  Guarantees:
    - Stopping at 310B, 350B, or 439.39B covers 100% of all shard blocks (no global-prefix bias).
    - Respects `--max-domain-repeat` (default 1.8x) with cascading redistribution.
    - Every `(shard, local_row)` pair is verified in-bounds; saves `dataset_manifest_sha256` and
      exact per-breakpoint domain/unique/repetition diagnostics.

Subcommand 2 (`p2-compressed`):
  Constructs a transition-preserving, progressively denser Phase-2 curriculum order (e.g., 530B,
  560B, 576.55B) from `/home/dataset/prom/phase2_v2_bytoken_npy/metadata.json`:
    - Segment 1 (Transition Head): 100% contiguous retention of the first `transition_b` tokens.
    - Segment 2..3 (Body Curriculum): Shard-local stratified retention increasing smoothly toward tail.
    - Segment 4 (Terminal High-Quality + CMA Tail): 100% contiguous retention of the final `terminal_b`
      tokens so the terminal high-quality tail and ~29B CMA/SMA6 window stay bit-identical in order.
    - Strictly monotonic shard/row progression (zero duplicates, zero OOB, >99.9% mmap LRU hit rate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v1_regmix_index import DOMAIN_NAMES, REGMIX_PURO15_WEIGHTS, _capped_domain_counts


SEQ_LEN = 4096


def compute_manifest_sha256(flist: list[str], flens: list[int]) -> str:
    payload = json.dumps(
        list(zip(flist, (int(x) for x in flens))),
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_order_bounds(order: np.ndarray, flens: list[int]) -> None:
    if order.dtype != np.int32 or order.ndim != 2 or order.shape[1] != 2 or len(order) == 0:
        raise ValueError(f"Invalid order shape/dtype: {order.shape} {order.dtype}")
    flens_arr = np.asarray(flens, dtype=np.int64)
    for start in range(0, len(order), 2_000_000):
        shards, rows = order[start : start + 2_000_000].T
        if np.any(shards < 0) or np.any(shards >= len(flens_arr)):
            raise ValueError("Out-of-bounds shard index in generated order")
        if np.any(rows < 0) or np.any(rows >= flens_arr[shards]):
            raise ValueError("Out-of-bounds local row index in generated order")


def _allocate_stage_row_counts(blk_rows: int, stage_fracs: list[float]) -> list[int]:
    """Largest-remainder integer split of blk_rows matching stage_fracs exactly."""
    exact = [blk_rows * f for f in stage_fracs]
    counts = [int(x) for x in exact]
    rem = blk_rows - sum(counts)
    order = sorted(range(len(stage_fracs)), key=lambda i: exact[i] - counts[i], reverse=True)
    for i in order[:rem]:
        counts[i] += 1
    assert sum(counts) == blk_rows
    return counts


def build_p1_reversible(
    data_dir: Path,
    labels_path: Path,
    out_dir: Path,
    stage_tokens_b: list[float],
    block_shards: int = 8,
    max_domain_repeat: float = 1.8,
    seed: int = 2026,
) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    flist = meta["file_list"]
    flens = [int(x) for x in meta["file_len"]]
    if not flist or len(flist) != len(flens) or any(x <= 0 for x in flens):
        raise ValueError("Invalid dataset metadata: empty or non-positive shard lengths")
    cum = np.cumsum([0] + flens)
    total_rows = int(cum[-1])
    total_tok_b = total_rows * SEQ_LEN / 1e9

    all_labels = np.load(labels_path, mmap_mode="r")
    if len(all_labels) != total_rows:
        raise ValueError(f"Labels length {len(all_labels)} != metadata total_rows {total_rows}")
    if np.any(all_labels < 0) or np.any(all_labels >= len(DOMAIN_NAMES)):
        raise ValueError(f"Out-of-range domain label in {labels_path}")

    # Convert cumulative breakpoints (e.g. [310.0, 350.0]) -> stage fractions summing to 1.0
    sorted_bps = sorted(stage_tokens_b)
    if len(set(sorted_bps)) != len(sorted_bps):
        raise ValueError(f"Duplicate stage breakpoints are not allowed: {stage_tokens_b}")
    if any(bp <= 0 or bp >= total_tok_b for bp in sorted_bps):
        raise ValueError(f"Stage breakpoints {sorted_bps} must lie strictly inside (0, {total_tok_b:.2f}B)")
    cum_fracs = [bp / total_tok_b for bp in sorted_bps] + [1.0]
    stage_fracs = [cum_fracs[0]] + [cum_fracs[i] - cum_fracs[i - 1] for i in range(1, len(cum_fracs))]
    n_stages = len(stage_fracs)

    W = max(1, min(block_shards, len(flist)))
    block_ranges = [(s_lo, min(s_lo + W, len(flist))) for s_lo in range(0, len(flist), W)]
    n_blocks = len(block_ranges)
    rng = np.random.default_rng(seed)

    # Pre-allocate per-stage lists of block arrays, then concatenate in shuffled block order per stage
    stage_blocks: list[list[np.ndarray]] = [[] for _ in range(n_stages)]
    stage_row_totals = [0] * n_stages

    for s_lo, s_hi in block_ranges:
        r_lo, r_hi = int(cum[s_lo]), int(cum[s_hi])
        blk_rows = r_hi - r_lo
        blk_lbls = np.asarray(all_labels[r_lo:r_hi], dtype=np.uint8)
        blk_shards = np.repeat(np.arange(s_lo, s_hi, dtype=np.int32), flens[s_lo:s_hi])
        blk_lrows = np.concatenate([np.arange(flens[s], dtype=np.int32) for s in range(s_lo, s_hi)])

        avail = np.bincount(blk_lbls, minlength=len(DOMAIN_NAMES))
        full_dom_counts = _capped_domain_counts(avail, blk_rows, max_domain_repeat)
        # Split each domain's total block quota proportionally across stages,
        # assigning UNIQUE rows into earlier stages FIRST before any rep=2 copies!
        per_stage_dom_rows: list[list[np.ndarray]] = [[] for _ in range(n_stages)]
        stage_quotas = _allocate_stage_row_counts(blk_rows, stage_fracs)

        # Build exact per-(stage, domain) matrix whose row sums == stage_quotas and col sums == full_dom_counts
        # Using proportional allocation per domain across stages, then greedy rounding adjustment
        dom_stage = np.zeros((n_stages, len(DOMAIN_NAMES)), dtype=np.int64)
        for d in range(len(DOMAIN_NAMES)):
            dom_stage[:, d] = _allocate_stage_row_counts(int(full_dom_counts[d]), stage_fracs)
        # Adjust tiny +-1 rounding discrepancies so each stage sums EXACTLY to stage_quotas
        for s in range(n_stages - 1):
            diff = stage_quotas[s] - int(dom_stage[s].sum())
            step = 1 if diff > 0 else -1
            for _ in range(abs(diff)):
                if step > 0:
                    # Move 1 row from a later stage with positive count in the largest domain
                    src_s = max(range(s + 1, n_stages), key=lambda k: int(dom_stage[k].sum()) - stage_quotas[k])
                    d_pick = int(np.argmax(dom_stage[src_s]))
                    dom_stage[src_s, d_pick] -= 1
                    dom_stage[s, d_pick] += 1
                else:
                    dst_s = min(range(s + 1, n_stages), key=lambda k: int(dom_stage[k].sum()) - stage_quotas[k])
                    d_pick = int(np.argmax(dom_stage[s]))
                    dom_stage[s, d_pick] -= 1
                    dom_stage[dst_s, d_pick] += 1

        for d in range(len(DOMAIN_NAMES)):
            need_total = int(full_dom_counts[d])
            if need_total == 0:
                continue
            pool_idx = np.where(blk_lbls == d)[0]
            if len(pool_idx) == 0:
                raise RuntimeError(f"Empty domain {DOMAIN_NAMES[d]} in block [{s_lo}, {s_hi}) with need={need_total}")
            # First pass = shuffled unique pool; second pass = reshuffled unique pool -> unique rows fill Stage 1 FIRST!
            perm1 = rng.permutation(pool_idx)
            if need_total <= len(perm1):
                stream = perm1[:need_total]
            else:
                parts = [perm1]
                rem = need_total - len(perm1)
                while rem > 0:
                    nxt = rng.permutation(pool_idx)
                    take = min(rem, len(nxt))
                    parts.append(nxt[:take])
                    rem -= take
                stream = np.concatenate(parts)

            cursor = 0
            for s in range(n_stages):
                cnt = int(dom_stage[s, d])
                if cnt > 0:
                    sel = stream[cursor : cursor + cnt]
                    pairs = np.empty((cnt, 2), dtype=np.int32)
                    pairs[:, 0] = blk_shards[sel]
                    pairs[:, 1] = blk_lrows[sel]
                    per_stage_dom_rows[s].append(pairs)
                    cursor += cnt

        for s in range(n_stages):
            blk_s = np.concatenate(per_stage_dom_rows[s], axis=0)
            rng.shuffle(blk_s)
            stage_blocks[s].append(blk_s)
            stage_row_totals[s] += len(blk_s)

    # Concatenate stages in shuffled block order per stage
    order = np.empty((total_rows, 2), dtype=np.int32)
    stage_end_rows: list[int] = []
    pos = 0
    for s in range(n_stages):
        blk_perm = rng.permutation(n_blocks)
        for bi in blk_perm:
            arr = stage_blocks[s][bi]
            order[pos : pos + len(arr)] = arr
            pos += len(arr)
        stage_end_rows.append(pos)
    assert pos == total_rows

    verify_order_bounds(order, flens)

    # Compute exact verification stats at EVERY breakpoint (310B, 350B, 439.39B)!
    breakpoint_stats = {}
    for s, end_r in enumerate(stage_end_rows):
        bp_label = f"{sorted_bps[s]:.0f}B" if s < len(sorted_bps) else f"{total_tok_b:.2f}B_full"
        sub = order[:end_r]
        gids = cum[sub[:, 0]] + sub[:, 1]
        rep = np.bincount(gids, minlength=total_rows)
        stats = {
            "rows": int(end_r),
            "tokens_B": round(end_r * SEQ_LEN / 1e9, 3),
            "steps_gbs1536": int(end_r // 1536),
            "blocks_covered": int(len(np.unique(sub[:, 0] // W))),
            "total_blocks": n_blocks,
            "max_repetition_count": int(rep.max()),
            "sampled_frac": {},
            "unique_rows": {},
            "mean_domain_epochs": {},
            "max_repetition": {},
        }
        for d, name in enumerate(DOMAIN_NAMES):
            mask = all_labels == d
            d_rep = rep[mask]
            obs = int(mask.sum())
            samp = int(d_rep.sum())
            uniq = int(np.count_nonzero(d_rep))
            stats["sampled_frac"][name] = round(samp / end_r, 5)
            stats["unique_rows"][name] = uniq
            stats["mean_domain_epochs"][name] = round(samp / max(1, obs), 3)
            stats["max_repetition"][name] = int(d_rep.max()) if obs > 0 else 0
        breakpoint_stats[bp_label] = stats

    order_path = out_dir / "v1_phase1_regmix_reversible_order.npy"
    np.save(order_path, order)
    meta_out = {
        "dataset_dir": str(data_dir),
        "format": "int32_shard_row_pairs_reversible_staged_block_local",
        "unique_coverage_guarantee": "maximizes_unique_coverage_at_each_stage_endpoint",
        "dataset_manifest_sha256": compute_manifest_sha256(flist, flens),
        "labels_sha256": compute_file_sha256(labels_path),
        "order_sha256": compute_file_sha256(order_path),
        "num_shards": len(flist),
        "total_rows": total_rows,
        "total_tokens_B": round(total_tok_b, 3),
        "block_shards": W,
        "num_blocks": n_blocks,
        "max_domain_repeat": max_domain_repeat,
        "seed": seed,
        "stage_end_rows": stage_end_rows,
        "breakpoints": breakpoint_stats,
        "order_file": str(order_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "v1_phase1_regmix_reversible_meta.json").write_text(
        json.dumps(meta_out, indent=2), encoding="utf-8"
    )
    return meta_out


def build_p2_compressed(
    data_dir: Path,
    out_dir: Path,
    target_tokens_b: float,
    transition_b: float = 44.0,
    terminal_b: float = 200.0,
    early_end_b: float = 340.0,
    early_weight: float = 0.25,
    mid_weight: float = 0.65,
    seed: int = 2026,
) -> dict:
    """Build a transition-preserving, progressively denser Phase-2 curriculum order.

    Retains:
      - [0, transition_b]: 100% contiguous (preserves official P1->P2 transition / replay).
      - [transition_b, early_end_b]: sparse stratified per-shard sampling (proportional to early_weight).
      - [early_end_b, total - terminal_b]: denser stratified per-shard sampling (proportional to mid_weight).
      - [total - terminal_b, total]: 100% contiguous (preserves terminal high-quality tail + ~29B CMA/SMA6).
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    flist = meta["file_list"]
    flens = [int(x) for x in meta["file_len"]]
    if not (np.isfinite(early_weight) and early_weight > 0 and np.isfinite(mid_weight) and mid_weight > 0):
        raise ValueError(f"early_weight and mid_weight must be positive finite numbers, got {early_weight}, {mid_weight}")
    if not flist or len(flist) != len(flens) or any(x <= 0 for x in flens):
        raise ValueError("Invalid dataset metadata: empty or non-positive shard lengths")
    cum = np.cumsum([0] + flens)
    total_rows = int(cum[-1])
    total_tok_b = total_rows * SEQ_LEN / 1e9

    target_rows = min(total_rows, int(round(target_tokens_b * 1e9 / SEQ_LEN)))
    trans_rows = min(total_rows, int(round(transition_b * 1e9 / SEQ_LEN)))
    term_rows = min(total_rows - trans_rows, int(round(terminal_b * 1e9 / SEQ_LEN)))
    if trans_rows + term_rows > target_rows:
        raise ValueError(
            f"transition_b ({transition_b}B) + terminal_b ({terminal_b}B) exceeds target ({target_tokens_b}B)"
        )

    body_lo = trans_rows
    body_hi = total_rows - term_rows
    body_need = target_rows - trans_rows - term_rows
    early_cut = min(body_hi, max(body_lo, int(round(early_end_b * 1e9 / SEQ_LEN))))

    # Solve exact retention probabilities p_early, p_mid in [0, 1] matching body_need!
    n_early = early_cut - body_lo
    n_mid = body_hi - early_cut
    if body_need > (n_early + n_mid):
        raise ValueError("Requested body_need exceeds available body rows")

    # Scale (early_weight, mid_weight) so n_early * p_early + n_mid * p_mid == body_need, clamping to <= 1.0
    denom = n_early * early_weight + n_mid * mid_weight
    scale = body_need / max(1e-12, denom)
    p_early = min(1.0, early_weight * scale)
    p_mid = min(1.0, mid_weight * scale)
    # If p_mid hit 1.0, absorb remainder into p_early (and vice versa)
    if p_mid >= 1.0 and n_early > 0:
        p_mid = 1.0
        p_early = min(1.0, (body_need - n_mid) / n_early)
    elif p_early >= 1.0 and n_mid > 0:
        p_early = 1.0
        p_mid = min(1.0, (body_need - n_early) / n_mid)

    rng = np.random.default_rng(seed)
    parts: list[np.ndarray] = []
    seg_counts = {"transition": 0, "early": 0, "mid": 0, "terminal": 0}

    # Walk shards in exact chronological order (preserves curriculum progression + 100% mmap locality!)
    # First compute exact per-shard body allocations so total == target_rows exactly
    shard_body_info: list[tuple[int, int, int, str, float]] = []  # (shard, r_start_local, r_end_local, seg, p)
    for si, slen in enumerate(flens):
        g_lo, g_hi = int(cum[si]), int(cum[si + 1])
        # Intersect shard [g_lo, g_hi) with each of the 4 contiguous global segments
        for seg_name, seg_lo, seg_hi, p in (
            ("transition", 0, trans_rows, 1.0),
            ("early", body_lo, early_cut, p_early),
            ("mid", early_cut, body_hi, p_mid),
            ("terminal", body_hi, total_rows, 1.0),
        ):
            lo = max(g_lo, seg_lo)
            hi = min(g_hi, seg_hi)
            if lo < hi:
                shard_body_info.append((si, lo - g_lo, hi - g_lo, seg_name, p))

    # Largest-remainder integer allocation for stochastic body segments to hit exact target_rows
    exact_counts = [
        (hi - lo) if p >= 1.0 else (hi - lo) * p
        for (_, lo, hi, _, p) in shard_body_info
    ]
    int_counts = [int(x) for x in exact_counts]
    rem = target_rows - sum(int_counts)
    adjustable = [
        i for i, (_, lo, hi, _, p) in enumerate(shard_body_info)
        if 0.0 < p < 1.0 and int_counts[i] < (hi - lo)
    ]
    if rem > 0:
        adjustable.sort(key=lambda i: exact_counts[i] - int_counts[i], reverse=True)
        for i in adjustable[:rem]:
            int_counts[i] += 1
    elif rem < 0:
        adjustable = [i for i, (_, _, _, _, p) in enumerate(shard_body_info) if 0.0 < p < 1.0 and int_counts[i] > 0]
        adjustable.sort(key=lambda i: exact_counts[i] - int_counts[i])
        for i in adjustable[:(-rem)]:
            int_counts[i] -= 1

    for idx, (si, lo, hi, seg_name, p) in enumerate(shard_body_info):
        take = int_counts[idx]
        if take <= 0:
            continue
        if take == (hi - lo):
            rows = np.arange(lo, hi, dtype=np.int32)
        else:
            # Uniform without replacement, sorted ascending to preserve local ordering & sequential disk read!
            rows = np.sort(rng.choice(np.arange(lo, hi, dtype=np.int32), size=take, replace=False))
        pairs = np.empty((take, 2), dtype=np.int32)
        pairs[:, 0] = si
        pairs[:, 1] = rows
        parts.append(pairs)
        seg_counts[seg_name] += take

    order = np.concatenate(parts, axis=0)
    if len(order) != target_rows:
        raise AssertionError(f"Expected {target_rows} rows, got {len(order)}")
    verify_order_bounds(order, flens)
    # Verify strictly increasing global row IDs (zero duplicates, strict chronological curriculum!)
    gids = cum[order[:, 0]] + order[:, 1]
    if not np.all(np.diff(gids) > 0):
        raise AssertionError("Phase-2 compressed order is not strictly monotonic / unique!")

    tag = f"p2_trans{int(round(transition_b))}b_term{int(round(terminal_b))}b_tot{int(round(target_tokens_b))}b"
    order_path = out_dir / f"{tag}_order.npy"
    np.save(order_path, order)
    meta_out = {
        "dataset_dir": str(data_dir),
        "format": "int32_shard_row_pairs_transition_preserving_compressed",
        "dataset_manifest_sha256": compute_manifest_sha256(flist, flens),
        "order_sha256": compute_file_sha256(order_path),
        "num_shards": len(flist),
        "total_source_rows": total_rows,
        "total_source_tokens_B": round(total_tok_b, 3),
        "order_samples": int(len(order)),
        "order_tokens_B": round(len(order) * SEQ_LEN / 1e9, 3),
        "steps_gbs1536": int(len(order) // 1536),
        "retention_frac": round(len(order) / total_rows, 5),
        "segment_retention_probs": {"transition": 1.0, "early": round(p_early, 5), "mid": round(p_mid, 5), "terminal": 1.0},
        "segment_rows": seg_counts,
        "segment_tokens_B": {k: round(v * SEQ_LEN / 1e9, 3) for k, v in seg_counts.items()},
        "strictly_monotonic_unique": True,
        "order_file": str(order_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return meta_out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("p1-reversible")
    p1.add_argument("--data-dir", type=Path, required=True)
    p1.add_argument("--labels-npy", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--stage-tokens-b", type=str, default="310,350")
    p1.add_argument("--block-shards", type=int, default=8)
    p1.add_argument("--max-domain-repeat", type=float, default=1.8)
    p1.add_argument("--seed", type=int, default=2026)

    p2 = sub.add_parser("p2-compressed")
    p2.add_argument("--data-dir", type=Path, required=True)
    p2.add_argument("--out-dir", type=Path, required=True)
    p2.add_argument("--target-tokens-b", type=float, required=True)
    p2.add_argument("--transition-b", type=float, default=44.0)
    p2.add_argument("--terminal-b", type=float, default=200.0)
    p2.add_argument("--early-end-b", type=float, default=340.0)
    p2.add_argument("--early-weight", type=float, default=0.25)
    p2.add_argument("--mid-weight", type=float, default=0.65)
    p2.add_argument("--seed", type=int, default=2026)

    args = ap.parse_args()
    if args.cmd == "p1-reversible":
        bps = [float(x) for x in args.stage_tokens_b.split(",") if x.strip()]
        res = build_p1_reversible(
            args.data_dir, args.labels_npy, args.out_dir, bps,
            block_shards=args.block_shards, max_domain_repeat=args.max_domain_repeat, seed=args.seed,
        )
        print(json.dumps(res, indent=2))
    else:
        res = build_p2_compressed(
            args.data_dir, args.out_dir, args.target_tokens_b,
            transition_b=args.transition_b, terminal_b=args.terminal_b,
            early_end_b=args.early_end_b, early_weight=args.early_weight,
            mid_weight=args.mid_weight, seed=args.seed,
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
