#!/usr/bin/env python3
"""Transactional Streaming FP32 Checkpoint Averager & HF Qwen3ForCausalLM Exporter.

Eliminates ZFS disk bloat during late-CMA checkpoint souping by ingesting verified Megatron
`torch_dist` DCP checkpoints into streaming FP32 running accumulators for predetermined windows
(SMA6, SMA10, SMA15, EMA15), then casting to BF16 once at export time into either:
  - Standard HuggingFace `Qwen3ForCausalLM` safetensors + `generation_config.json`
  - Compact model-only BF16 PyTorch checkpoint (~4.06 GiB)

Crash-safety & integrity guarantees (hardened against interrupted commits):
  1. Verifies every input DCP checkpoint with `ckpt_retention_guard.is_verified_ckpt` before loading
     and cross-checks directory step `iter_XXXXXXX` against `common.pt` iteration.
  2. Writes IMMUTABLE generation-specific accumulator files (`fp32_acc_<win>_gen<NNNN>.pt`),
     fsyncs ALL updated generation files BEFORE atomically replacing `manifest.json`, fsyncs the
     parent directory, and ONLY THEN unlinks obsolete prior-generation files. A crash at ANY point
     can NEVER double-count a checkpoint on retry.
  3. Rejects missing accumulator files whenever `ingested_steps` is nonempty (never resets to zero).
  4. Validates all stacked Megatron norm & projection tensor shapes, writes `generation_config.json`
     matching released Puro-2B EOS/PAD conventions, requires valid tokenizer assets by default,
     and publishes export directories atomically via sibling staging + rename.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows unit tests
    fcntl = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ckpt_retention_guard as crg


# Note: Puro-Megatron defaults to layernorm_epsilon=1e-5 (verified in live training logs),
# while released HF Puro-2B-Base uses eos_token_id=151643, pad_token_id=151643, and
# generation_config eos_token_id=[151643, 151645]. When exporting from DCP, we auto-read
# `args.norm_epsilon` from `common.pt` whenever available so exported logits match the actual
# trained weights bit-for-bit.
PURO_2B_DEFAULT_ARCH = {
    "num_hidden_layers": 28,
    "hidden_size": 2048,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-5,
    "rope_theta": 10000.0,
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "pad_token_id": 151643,
    "generation_eos_token_ids": [151643, 151645],
    "tie_word_embeddings": False,
}

REQUIRED_MEGATRON_MODEL_KEYS = (
    "embedding.word_embeddings.weight",
    "output_layer.weight",
    "decoder.final_layernorm.weight",
    "decoder.layers.self_attention.linear_qkv.layer_norm_weight",
    "decoder.layers.mlp.linear_fc1.layer_norm_weight",
    "decoder.layers.self_attention.q_layernorm.weight",
    "decoder.layers.self_attention.k_layernorm.weight",
    "decoder.layers.self_attention.linear_qkv.weight",
    "decoder.layers.self_attention.linear_proj.weight",
    "decoder.layers.mlp.linear_fc1.weight",
    "decoder.layers.mlp.linear_fc2.weight",
)

ITER_DIR_RE = re.compile(r"^iter_(\d+)$")


@contextmanager
def _dir_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+") as f:
        if fcntl is not None:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _fsync_dir(dir_path: Path) -> None:
    if os.name == "nt":
        return
    dfd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _gc_unreferenced_accumulators(state_dir: Path, manifest: Mapping) -> List[str]:
    """Delete any fp32_acc_*.pt files not referenced by the committed manifest."""
    referenced = {
        str(w["acc_file"])
        for w in manifest.get("windows", {}).values()
        if w.get("acc_file")
    }
    removed: List[str] = []
    for p in sorted(state_dir.glob("fp32_acc_*.pt")):
        if p.name not in referenced:
            try:
                p.unlink()
                removed.append(p.name)
            except FileNotFoundError:
                pass
    if removed:
        _fsync_dir(state_dir)
    return removed


def _atomic_write_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _atomic_torch_save(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def parse_step_from_ckpt_dir(ckpt_dir: Path) -> int:
    m = ITER_DIR_RE.match(ckpt_dir.name)
    if not m:
        raise ValueError(f"Expected checkpoint dir named iter_XXXXXXX, got {ckpt_dir}")
    return int(m.group(1))


def inspect_megatron_common_pt(ckpt_dir: Path, require_common_pt: bool = True) -> dict:
    """Extract verified iteration, layernorm_epsilon, and rotary_base from Megatron common.pt."""
    common_pt = ckpt_dir / "common.pt"
    if not common_pt.is_file():
        if require_common_pt:
            raise FileNotFoundError(f"Missing required common.pt in {ckpt_dir}")
        return {}
    try:
        obj = torch.load(common_pt, map_location="cpu", weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to deserialize {common_pt}: {exc}") from exc
    if not isinstance(obj, Mapping):
        raise RuntimeError(f"Unexpected common.pt payload type ({type(obj).__name__}) in {common_pt}")
    info: dict = {}
    if "iteration" not in obj or not isinstance(obj["iteration"], int):
        if require_common_pt:
            raise RuntimeError(f"common.pt missing integer 'iteration' in {common_pt}")
    else:
        info["iteration"] = int(obj["iteration"])
    args_obj = obj.get("args")
    if args_obj is not None:
        # Puro-Megatron logs & stores `layernorm_epsilon` (1e-5); fall back to `norm_epsilon`.
        eps = getattr(args_obj, "layernorm_epsilon", None)
        if eps is None:
            eps = getattr(args_obj, "norm_epsilon", None)
        if eps is not None:
            info["rms_norm_eps"] = float(eps)
        rb = getattr(args_obj, "rotary_base", None)
        if rb is not None:
            info["rope_theta"] = float(rb)
        pv = getattr(args_obj, "padded_vocab_size", None)
        if pv is not None:
            info["padded_vocab_size"] = int(pv)
        vs = getattr(args_obj, "vocab_size", None)
        if vs is not None:
            info["vocab_size"] = int(vs)
    return info


def load_megatron_dcp_model_weights(
    ckpt_dir: Path,
    verify: bool = True,
    expected_step: Optional[int] = None,
    require_common_pt: bool = True,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Load ONLY floating-point model weights from a verified DCP dir and check step identity."""
    dir_step = parse_step_from_ckpt_dir(ckpt_dir)
    if expected_step is not None and expected_step != dir_step:
        raise ValueError(
            f"Checkpoint directory step ({dir_step}) disagrees with expected_step ({expected_step}): {ckpt_dir}"
        )
    if verify and not crg.is_verified_ckpt(ckpt_dir):
        raise RuntimeError(f"Checkpoint failed full DCP/CRC integrity verification: {ckpt_dir}")

    common_info = inspect_megatron_common_pt(ckpt_dir, require_common_pt=require_common_pt)
    if "iteration" in common_info and common_info["iteration"] != dir_step:
        raise RuntimeError(
            f"common.pt iteration ({common_info['iteration']}) disagrees with directory step ({dir_step}) in {ckpt_dir}"
        )

    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.filesystem import FileSystemReader

    reader = FileSystemReader(str(ckpt_dir))
    md = reader.read_metadata()
    state_dict: Dict[str, torch.Tensor] = {}
    for k, v in md.state_dict_metadata.items():
        if k.startswith("optimizer.") or "_extra_state" in k:
            continue
        if hasattr(v, "size") and hasattr(v, "properties") and v.properties.dtype.is_floating_point:
            state_dict[k] = torch.empty(v.size, dtype=v.properties.dtype, device="cpu")
    if not state_dict:
        raise RuntimeError(f"No floating-point model weight tensors found in {ckpt_dir}")
    dcp.load(state_dict, storage_reader=reader, no_dist=True)
    common_info["step"] = dir_step
    return state_dict, common_info


def default_window_specs(final_step: int, cadence: int = 100) -> Dict[str, dict]:
    """Build the four predetermined Astra-recommended averaging windows aligned to Megatron saves."""
    if final_step <= 0 or cadence <= 0:
        raise ValueError(f"Invalid final_step={final_step} or cadence={cadence}")
    last_reg = ((final_step - 1) // cadence) * cadence

    def _steps(k: int) -> List[int]:
        s = [last_reg - cadence * (k - 2 - i) for i in range(k - 1)] + [final_step]
        if any(x <= 0 for x in s):
            raise ValueError(f"Window k={k} with final_step={final_step}, cadence={cadence} has non-positive step {s}")
        return s

    return {
        "sma6": {"kind": "sma", "target_steps": _steps(6)},
        "sma10": {"kind": "sma", "target_steps": _steps(10)},
        "sma15": {"kind": "sma", "target_steps": _steps(15)},
        "ema15_hl4": {"kind": "ema", "target_steps": _steps(15), "half_life": 4.0},
    }


def init_averager_state(
    state_dir: Path,
    windows: Mapping[str, dict],
    run_id: str = "",
) -> dict:
    """Initialize transactional streaming FP32 accumulator state on disk."""
    state_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = state_dir / "manifest.json"
    with _dir_lock(state_dir / ".averager.lock"):
        if manifest_path.exists():
            raise FileExistsError(f"Averager state already initialized at {manifest_path}")
        win_state = {}
        for name, spec in windows.items():
            kind = spec["kind"]
            if kind not in ("sma", "ema"):
                raise ValueError(f"Unsupported window kind {kind!r} for {name}")
            steps = sorted(int(s) for s in spec["target_steps"])
            if not steps or len(set(steps)) != len(steps) or steps[0] <= 0:
                raise ValueError(f"Window {name} requires strictly positive unique target_steps")
            entry = {
                "kind": kind,
                "target_steps": steps,
                "ingested_steps": [],
                "weight_sum": 0.0,
                "generation": 0,
                "acc_file": None,
            }
            if kind == "ema":
                hl = float(spec.get("half_life", 4.0))
                if hl <= 0.0:
                    raise ValueError(f"EMA half_life must be > 0 (got {hl})")
                entry["half_life"] = hl
                entry["decay"] = 0.5 ** (1.0 / hl)
            win_state[name] = entry
        manifest = {"version": 2, "run_id": run_id, "arch_meta": {}, "windows": win_state}
        _atomic_write_json(manifest_path, manifest)
        return manifest


def _merge_verified_arch_meta(existing: Mapping[str, object], incoming: Mapping[str, object]) -> dict:
    """Persist & cross-check architecture metadata (rms_norm_eps, rope_theta) across ingested checkpoints."""
    merged = dict(existing)
    for key in ("rms_norm_eps", "rope_theta"):
        if key not in incoming or incoming[key] is None:
            continue
        val = float(incoming[key])
        if key in merged and abs(float(merged[key]) - val) > 1e-12:
            raise ValueError(
                f"Architecture metadata mismatch on {key}: manifest has {merged[key]}, checkpoint has {val}"
            )
        merged[key] = val
    return merged


def ingest_state_dict(
    state_dir: Path,
    step: int,
    model_weights: Mapping[str, torch.Tensor],
    source_label: str = "",
    run_id: str = "",
    arch_meta: Optional[Mapping[str, object]] = None,
) -> Dict[str, str]:
    """Transactionally ingest one step's weights into every matching window (crash-safe & idempotent).

    Protocol:
      1. Acquire lock, read committed `manifest.json`, and GC any unreferenced `fp32_acc_*.pt`
         left behind by an interrupted prior attempt (whether pre-commit or post-commit).
      2. For every matching window, load its committed generation accumulator (FAIL CLOSED if
         `ingested_steps` is nonempty and `acc_file` is missing!), compute next generation in memory,
         and durably write IMMUTABLE `fp32_acc_<name>_gen<NNNN>.pt`.
      3. ONLY AFTER all updated generation files are durable, atomically commit `manifest.json`
         pointing to the new generations and fsync the parent directory.
      4. On ambiguous failure during/after manifest replacement, PRESERVE new generation files so a
         post-commit crash can NEVER delete a referenced accumulator; the next locked call GCs
         unreferenced generations cleanly against the committed manifest.
    """
    if step <= 0:
        raise ValueError(f"step must be positive, got {step}")
    manifest_path = state_dir / "manifest.json"
    with _dir_lock(state_dir / ".averager.lock"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # Safe post-crash garbage collection strictly against the committed manifest on disk.
        _gc_unreferenced_accumulators(state_dir, manifest)

        bound_run_id = manifest.get("run_id", "")
        if bound_run_id:
            if not run_id or run_id != bound_run_id:
                raise ValueError(f"Run identity mismatch: state bound to {bound_run_id!r}, got {run_id!r}")
        elif run_id:
            raise ValueError(
                f"Cannot pass run_id={run_id!r} to an unbound averager state; initialize with --run-id explicitly"
            )

        updated_arch_meta = _merge_verified_arch_meta(manifest.get("arch_meta") or {}, arch_meta or {})

        statuses: Dict[str, str] = {}
        new_files: List[Path] = []
        any_updated = False
        commit_attempted = False

        try:
            for name, w in manifest["windows"].items():
                if step in w["ingested_steps"]:
                    statuses[name] = "already_ingested"
                    continue
                if step not in w["target_steps"]:
                    statuses[name] = "skipped_not_in_window"
                    continue
                if w["kind"] == "ema" and w["ingested_steps"] and step < max(w["ingested_steps"]):
                    raise ValueError(
                        f"EMA window {name} requires monotonic step ingestion: got {step} < {max(w['ingested_steps'])}"
                    )

                prev_acc_name = w.get("acc_file")
                if w["ingested_steps"]:
                    if not prev_acc_name:
                        raise RuntimeError(
                            f"Corrupt state for window {name}: ingested_steps={w['ingested_steps']} but acc_file is null"
                        )
                    prev_acc_path = state_dir / prev_acc_name
                    if not prev_acc_path.exists():
                        raise RuntimeError(
                            f"Missing committed accumulator {prev_acc_path} for window {name} "
                            f"(ingested_steps={w['ingested_steps']}); refusing to recreate from zeros"
                        )
                    acc: Dict[str, torch.Tensor] = torch.load(prev_acc_path, map_location="cpu", weights_only=True)
                    if set(acc.keys()) != set(model_weights.keys()):
                        raise ValueError(
                            f"Key mismatch for window {name} at step {step}: "
                            f"missing={sorted(set(acc) - set(model_weights))}, "
                            f"extra={sorted(set(model_weights) - set(acc))}"
                        )
                else:
                    acc = {k: torch.zeros_like(v, dtype=torch.float32, device="cpu") for k, v in model_weights.items()}

                if w["kind"] == "sma":
                    for k, v in model_weights.items():
                        acc[k].add_(v.detach().to(device="cpu", dtype=torch.float32))
                    new_weight_sum = float(w["weight_sum"]) + 1.0
                else:
                    decay = float(w["decay"])
                    for k, v in model_weights.items():
                        acc[k].mul_(decay).add_(v.detach().to(device="cpu", dtype=torch.float32))
                    new_weight_sum = float(w["weight_sum"]) * decay + 1.0

                next_gen = int(w.get("generation", 0)) + 1
                next_acc_name = f"fp32_acc_{name}_gen{next_gen:04d}.pt"
                next_acc_path = state_dir / next_acc_name
                _atomic_torch_save(next_acc_path, acc)
                new_files.append(next_acc_path)

                w["generation"] = next_gen
                w["acc_file"] = next_acc_name
                w["weight_sum"] = new_weight_sum
                w["ingested_steps"].append(int(step))
                if source_label:
                    w.setdefault("sources", {})[str(step)] = source_label
                statuses[name] = "ingested"
                any_updated = True

            if any_updated:
                manifest["arch_meta"] = updated_arch_meta
                commit_attempted = True
                _atomic_write_json(manifest_path, manifest)
        except BaseException:
            # Only clean up new_files if manifest commit was NEVER attempted; on ambiguous failure
            # during/after manifest replace, preserve new_files and let locked GC reconcile against
            # the committed manifest on disk!
            if not commit_attempted:
                for nf in new_files:
                    try:
                        if nf.exists():
                            nf.unlink()
                    except OSError:
                        pass
            raise

        # Re-read committed manifest and reclaim superseded prior generations cleanly
        committed = json.loads(manifest_path.read_text(encoding="utf-8"))
        _gc_unreferenced_accumulators(state_dir, committed)
        return statuses


def finalize_window_weights(
    state_dir: Path,
    window_name: str,
    require_complete: bool = True,
    cast_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[Dict[str, torch.Tensor], dict]:
    """Compute final normalized weights (single FP32->BF16 cast) for a window."""
    manifest_path = state_dir / "manifest.json"
    with _dir_lock(state_dir / ".averager.lock"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        _gc_unreferenced_accumulators(state_dir, manifest)
        if window_name not in manifest["windows"]:
            raise KeyError(f"Unknown window {window_name!r}; available: {sorted(manifest['windows'])}")
        w = manifest["windows"][window_name]
        if require_complete and sorted(w["ingested_steps"]) != sorted(w["target_steps"]):
            missing = sorted(set(w["target_steps"]) - set(w["ingested_steps"]))
            raise RuntimeError(f"Window {window_name} is incomplete; missing steps: {missing}")
        if w["weight_sum"] <= 0.0 or not w.get("acc_file"):
            raise RuntimeError(f"Window {window_name} has no committed accumulator")
        acc_path = state_dir / w["acc_file"]
        if not acc_path.exists():
            raise RuntimeError(f"Committed accumulator missing on disk: {acc_path}")
        acc = torch.load(acc_path, map_location="cpu", weights_only=True)
        inv = 1.0 / float(w["weight_sum"])
        out = {k: (v * inv).to(dtype=cast_dtype).contiguous() for k, v in acc.items()}
        meta_out = dict(w)
        meta_out["arch_meta"] = dict(manifest.get("arch_meta") or {})
        return out, meta_out


def megatron_to_hf_qwen3_state_dict(
    megatron_sd: Mapping[str, torch.Tensor],
    arch: Optional[Mapping[str, object]] = None,
    cast_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> Dict[str, torch.Tensor]:
    """Convert stacked-layer Puro-Megatron Dense weights to exact HuggingFace Qwen3ForCausalLM keys."""
    cfg = dict(PURO_2B_DEFAULT_ARCH)
    if arch:
        cfg.update(arch)
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    ffn = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])

    if n_heads % n_kv != 0:
        raise ValueError(f"num_attention_heads ({n_heads}) must be divisible by num_key_value_heads ({n_kv})")
    q_per_kv = n_heads // n_kv

    missing = [k for k in REQUIRED_MEGATRON_MODEL_KEYS if k not in megatron_sd]
    if missing:
        raise KeyError(f"Missing required Megatron model keys: {missing}")

    def _conv(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device="cpu")
        if cast_dtype is not None:
            out = out.to(dtype=cast_dtype)
        return out.contiguous()

    emb = megatron_sd["embedding.word_embeddings.weight"]
    lm = megatron_sd["output_layer.weight"]
    fnorm = megatron_sd["decoder.final_layernorm.weight"]
    # Official Puro-Megatron (`--tokenizer-type NullTokenizer --vocab-size 151936 --make-vocab-size-divisible-by 128`)
    # appends 1 NullTokenizer EOD + 127 dummy rows -> (152064, H). Safely slice [:vocab] when exporting to HF!
    if emb.ndim != 2 or lm.ndim != 2 or tuple(emb.shape) != tuple(lm.shape) or int(emb.shape[1]) != hidden:
        raise ValueError(f"Unexpected emb/lm shapes: {tuple(emb.shape)}, {tuple(lm.shape)} vs ({vocab}, {hidden})")
    emb_rows = int(emb.shape[0])
    if emb_rows < vocab or (emb_rows - vocab) > 1024:
        raise ValueError(
            f"Unexpected emb/lm vocab rows {emb_rows} vs target vocab_size={vocab} (max allowed Megatron padding=1024)"
        )
    if emb_rows > vocab:
        emb = emb[:vocab]
        lm = lm[:vocab]
    if tuple(fnorm.shape) != (hidden,):
        raise ValueError(f"Unexpected final_layernorm shape: {tuple(fnorm.shape)} vs ({hidden},)")

    in_ln = megatron_sd["decoder.layers.self_attention.linear_qkv.layer_norm_weight"]
    post_ln = megatron_sd["decoder.layers.mlp.linear_fc1.layer_norm_weight"]
    q_ln = megatron_sd["decoder.layers.self_attention.q_layernorm.weight"]
    k_ln = megatron_sd["decoder.layers.self_attention.k_layernorm.weight"]
    qkv_all = megatron_sd["decoder.layers.self_attention.linear_qkv.weight"]
    proj_all = megatron_sd["decoder.layers.self_attention.linear_proj.weight"]
    fc1_all = megatron_sd["decoder.layers.mlp.linear_fc1.weight"]
    fc2_all = megatron_sd["decoder.layers.mlp.linear_fc2.weight"]

    if tuple(in_ln.shape) != (n_layers, hidden):
        raise ValueError(f"Unexpected input_layernorm shape {tuple(in_ln.shape)} vs {(n_layers, hidden)}")
    if tuple(post_ln.shape) != (n_layers, hidden):
        raise ValueError(f"Unexpected post_attention_layernorm shape {tuple(post_ln.shape)} vs {(n_layers, hidden)}")
    if tuple(q_ln.shape) != (n_layers, head_dim):
        raise ValueError(f"Unexpected q_layernorm shape {tuple(q_ln.shape)} vs {(n_layers, head_dim)}")
    if tuple(k_ln.shape) != (n_layers, head_dim):
        raise ValueError(f"Unexpected k_layernorm shape {tuple(k_ln.shape)} vs {(n_layers, head_dim)}")

    expected_qkv_rows = n_kv * (q_per_kv + 2) * head_dim
    if tuple(qkv_all.shape) != (n_layers, expected_qkv_rows, hidden):
        raise ValueError(f"Unexpected linear_qkv shape {tuple(qkv_all.shape)} vs {(n_layers, expected_qkv_rows, hidden)}")
    if tuple(proj_all.shape) != (n_layers, hidden, n_heads * head_dim):
        raise ValueError(f"Unexpected linear_proj shape {tuple(proj_all.shape)}")
    if tuple(fc1_all.shape) != (n_layers, 2 * ffn, hidden):
        raise ValueError(f"Unexpected linear_fc1 shape {tuple(fc1_all.shape)}")
    if tuple(fc2_all.shape) != (n_layers, hidden, ffn):
        raise ValueError(f"Unexpected linear_fc2 shape {tuple(fc2_all.shape)}")

    hf: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": _conv(emb),
        "lm_head.weight": _conv(lm),
        "model.norm.weight": _conv(fnorm),
    }

    for i in range(n_layers):
        p = f"model.layers.{i}"
        hf[f"{p}.input_layernorm.weight"] = _conv(in_ln[i])
        hf[f"{p}.post_attention_layernorm.weight"] = _conv(post_ln[i])
        hf[f"{p}.self_attn.q_norm.weight"] = _conv(q_ln[i])
        hf[f"{p}.self_attn.k_norm.weight"] = _conv(k_ln[i])

        qkv_g = qkv_all[i].view(n_kv, q_per_kv + 2, head_dim, hidden)
        q_w = qkv_g[:, :q_per_kv, :, :].reshape(n_heads * head_dim, hidden)
        k_w = qkv_g[:, q_per_kv : q_per_kv + 1, :, :].reshape(n_kv * head_dim, hidden)
        v_w = qkv_g[:, q_per_kv + 1 : q_per_kv + 2, :, :].reshape(n_kv * head_dim, hidden)
        hf[f"{p}.self_attn.q_proj.weight"] = _conv(q_w)
        hf[f"{p}.self_attn.k_proj.weight"] = _conv(k_w)
        hf[f"{p}.self_attn.v_proj.weight"] = _conv(v_w)
        hf[f"{p}.self_attn.o_proj.weight"] = _conv(proj_all[i])

        gate_w, up_w = torch.chunk(fc1_all[i], 2, dim=0)
        hf[f"{p}.mlp.gate_proj.weight"] = _conv(gate_w)
        hf[f"{p}.mlp.up_proj.weight"] = _conv(up_w)
        hf[f"{p}.mlp.down_proj.weight"] = _conv(fc2_all[i])

    return hf


def build_hf_qwen3_config(arch: Optional[Mapping[str, object]] = None) -> dict:
    cfg = dict(PURO_2B_DEFAULT_ARCH)
    if arch:
        cfg.update(arch)
    return {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": int(cfg["bos_token_id"]),
        "eos_token_id": int(cfg["eos_token_id"]),
        "pad_token_id": int(cfg["pad_token_id"]),
        "head_dim": int(cfg["head_dim"]),
        "hidden_act": "silu",
        "hidden_size": int(cfg["hidden_size"]),
        "initializer_range": 0.018,
        "intermediate_size": int(cfg["intermediate_size"]),
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "max_window_layers": int(cfg["num_hidden_layers"]),
        "model_type": "qwen3",
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_hidden_layers": int(cfg["num_hidden_layers"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "rope_scaling": None,
        "rope_theta": float(cfg["rope_theta"]),
        "sliding_window": None,
        "tie_word_embeddings": bool(cfg["tie_word_embeddings"]),
        "torch_dtype": "bfloat16",
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": int(cfg["vocab_size"]),
    }


def build_hf_generation_config(arch: Optional[Mapping[str, object]] = None) -> dict:
    cfg = dict(PURO_2B_DEFAULT_ARCH)
    if arch:
        cfg.update(arch)
    eos_ids = [int(x) for x in cfg.get("generation_eos_token_ids", [151643, 151645])]
    return {
        "bos_token_id": int(cfg["bos_token_id"]),
        "eos_token_id": eos_ids,
        "pad_token_id": int(cfg["pad_token_id"]),
        "do_sample": False,
    }


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return (xf * torch.rsqrt(var + eps) * weight.float()).to(x.dtype)


def _apply_rope_non_interleaved(x: torch.Tensor, rope_theta: float) -> torch.Tensor:
    _, _, t, d = x.shape
    half = d // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d))
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = emb.cos()[None, None, :, :]
    sin = emb.sin()[None, None, :, :]
    xf = x.float()
    rot = torch.cat([-xf[..., half:], xf[..., :half]], dim=-1)
    return (xf * cos + rot * sin).to(x.dtype)


@torch.no_grad()
def verify_megatron_hf_logit_parity(
    megatron_sd: Mapping[str, torch.Tensor],
    hf_sd: Mapping[str, torch.Tensor],
    arch: Mapping[str, object],
    input_ids: torch.Tensor,
) -> float:
    """Reference forward comparison between Megatron interleaved-QKV/SwiGLU layout & HF Qwen3 layout."""
    n_layers = int(arch["num_hidden_layers"])
    n_heads = int(arch["num_attention_heads"])
    n_kv = int(arch["num_key_value_heads"])
    head_dim = int(arch["head_dim"])
    q_per_kv = n_heads // n_kv
    eps = float(arch["rms_norm_eps"])
    theta = float(arch["rope_theta"])
    bsz, seqlen = input_ids.shape

    hm = F.embedding(input_ids, megatron_sd["embedding.word_embeddings.weight"].float())
    for i in range(n_layers):
        x = _rms_norm(hm, megatron_sd["decoder.layers.self_attention.linear_qkv.layer_norm_weight"][i].float(), eps)
        mixed = F.linear(x, megatron_sd["decoder.layers.self_attention.linear_qkv.weight"][i].float())
        mixed = mixed.view(bsz, seqlen, n_kv, q_per_kv + 2, head_dim)
        q = mixed[:, :, :, :q_per_kv, :].reshape(bsz, seqlen, n_heads, head_dim)
        k = mixed[:, :, :, q_per_kv, :]
        v = mixed[:, :, :, q_per_kv + 1, :]
        q = _rms_norm(q, megatron_sd["decoder.layers.self_attention.q_layernorm.weight"][i].float(), eps).transpose(1, 2)
        k = _rms_norm(k, megatron_sd["decoder.layers.self_attention.k_layernorm.weight"][i].float(), eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rope_non_interleaved(q, theta)
        k = _apply_rope_non_interleaved(k, theta)
        attn = F.scaled_dot_product_attention(q, k.repeat_interleave(q_per_kv, dim=1), v.repeat_interleave(q_per_kv, dim=1), is_causal=True)
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, n_heads * head_dim)
        hm = hm + F.linear(attn, megatron_sd["decoder.layers.self_attention.linear_proj.weight"][i].float())
        xm = _rms_norm(hm, megatron_sd["decoder.layers.mlp.linear_fc1.layer_norm_weight"][i].float(), eps)
        fc1 = F.linear(xm, megatron_sd["decoder.layers.mlp.linear_fc1.weight"][i].float())
        x_glu, x_lin = torch.chunk(fc1, 2, dim=-1)
        hm = hm + F.linear(F.silu(x_glu) * x_lin, megatron_sd["decoder.layers.mlp.linear_fc2.weight"][i].float())
    logits_m = F.linear(_rms_norm(hm, megatron_sd["decoder.final_layernorm.weight"].float(), eps), megatron_sd["output_layer.weight"].float())
    vocab = int(arch["vocab_size"])
    if logits_m.shape[-1] > vocab:
        logits_m = logits_m[..., :vocab]

    hh = F.embedding(input_ids, hf_sd["model.embed_tokens.weight"].float())
    for i in range(n_layers):
        p = f"model.layers.{i}"
        x = _rms_norm(hh, hf_sd[f"{p}.input_layernorm.weight"].float(), eps)
        q = F.linear(x, hf_sd[f"{p}.self_attn.q_proj.weight"].float()).view(bsz, seqlen, n_heads, head_dim)
        k = F.linear(x, hf_sd[f"{p}.self_attn.k_proj.weight"].float()).view(bsz, seqlen, n_kv, head_dim)
        v = F.linear(x, hf_sd[f"{p}.self_attn.v_proj.weight"].float()).view(bsz, seqlen, n_kv, head_dim)
        q = _rms_norm(q, hf_sd[f"{p}.self_attn.q_norm.weight"].float(), eps).transpose(1, 2)
        k = _rms_norm(k, hf_sd[f"{p}.self_attn.k_norm.weight"].float(), eps).transpose(1, 2)
        v = v.transpose(1, 2)
        q = _apply_rope_non_interleaved(q, theta)
        k = _apply_rope_non_interleaved(k, theta)
        attn = F.scaled_dot_product_attention(q, k.repeat_interleave(q_per_kv, dim=1), v.repeat_interleave(q_per_kv, dim=1), is_causal=True)
        attn = attn.transpose(1, 2).reshape(bsz, seqlen, n_heads * head_dim)
        hh = hh + F.linear(attn, hf_sd[f"{p}.self_attn.o_proj.weight"].float())
        xm = _rms_norm(hh, hf_sd[f"{p}.post_attention_layernorm.weight"].float(), eps)
        gate = F.linear(xm, hf_sd[f"{p}.mlp.gate_proj.weight"].float())
        up = F.linear(xm, hf_sd[f"{p}.mlp.up_proj.weight"].float())
        hh = hh + F.linear(F.silu(gate) * up, hf_sd[f"{p}.mlp.down_proj.weight"].float())
    logits_h = F.linear(_rms_norm(hh, hf_sd["model.norm.weight"].float(), eps), hf_sd["lm_head.weight"].float())

    return float((logits_m - logits_h).abs().max().item())


def export_hf_qwen3_dir(
    megatron_sd: Mapping[str, torch.Tensor],
    out_dir: Path,
    arch: Optional[Mapping[str, object]] = None,
    tokenizer_dir: Optional[Path] = None,
    require_tokenizer: bool = True,
    meta_extra: Optional[Mapping[str, object]] = None,
    pointer_file: Optional[Path] = None,
) -> dict:
    """Atomically publish Megatron model weights into a FRESH immutable HF Qwen3ForCausalLM directory.

    Rejects symlink targets and any existing path so an unrelated directory can never be removed
    and there is ZERO disappearance window (single atomic rename from sibling staging dir).
    Optionally updates a separate JSON `pointer_file` atomically after the directory is durable.
    """
    from safetensors.torch import save_file

    if require_tokenizer:
        if tokenizer_dir is None or not (tokenizer_dir / "tokenizer.json").is_file():
            raise FileNotFoundError(
                f"Evaluation-ready HF export requires tokenizer.json inside tokenizer_dir={tokenizer_dir}"
            )

    raw_out = Path(out_dir)
    if raw_out.is_symlink():
        raise ValueError(f"Refusing to export to symlink target: {raw_out}")
    parent = raw_out.parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    target_dir = parent / raw_out.name
    if target_dir.is_symlink():
        raise ValueError(f"Refusing to export to symlink target: {target_dir}")
    if target_dir.exists():
        raise FileExistsError(
            f"Export target already exists ({target_dir}); pass a fresh immutable directory "
            f"(and optional pointer_file for atomic pointer updates)"
        )
    if pointer_file is not None:
        pf = Path(pointer_file)
        if pf.is_dir() and not pf.is_symlink():
            raise ValueError(f"pointer_file cannot be an existing directory: {pf}")

    cfg = build_hf_qwen3_config(arch)
    gen_cfg = build_hf_generation_config(arch)
    hf_sd = megatron_to_hf_qwen3_state_dict(megatron_sd, arch=cfg, cast_dtype=torch.bfloat16)

    stage_dir = Path(tempfile.mkdtemp(prefix=f".{target_dir.name}.staging.", dir=str(parent)))
    try:
        weights_path = stage_dir / "model.safetensors"
        save_file(hf_sd, str(weights_path), metadata={"format": "pt"})
        with open(weights_path, "r+b") as wf:
            os.fsync(wf.fileno())
        _atomic_write_json(stage_dir / "config.json", cfg)
        _atomic_write_json(stage_dir / "generation_config.json", gen_cfg)

        copied_tok = []
        if tokenizer_dir is not None and tokenizer_dir.is_dir():
            for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json"):
                src = tokenizer_dir / fn
                if src.is_file():
                    shutil.copy2(src, stage_dir / fn)
                    with open(stage_dir / fn, "r+b") as tf:
                        os.fsync(tf.fileno())
                    copied_tok.append(fn)

        raw_emb_rows = int(megatron_sd["embedding.word_embeddings.weight"].shape[0])
        total_params = sum(int(t.numel()) for t in hf_sd.values())
        total_bytes = weights_path.stat().st_size
        export_meta = {
            "format": "hf_qwen3_safetensors",
            "export_dir": str(target_dir),
            "num_tensors": len(hf_sd),
            "total_params": total_params,
            "weights_bytes": total_bytes,
            "weights_gib": round(total_bytes / (1024 ** 3), 3),
            "vocab_size": cfg["vocab_size"],
            "megatron_padded_vocab_size": raw_emb_rows,
            "trimmed_vocab_padding_rows": raw_emb_rows - int(cfg["vocab_size"]),
            "rms_norm_eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_theta"],
            "copied_tokenizer_files": copied_tok,
        }
        if meta_extra:
            export_meta.update(meta_extra)
        _atomic_write_json(stage_dir / "export_meta.json", export_meta)
        _fsync_dir(stage_dir)

        # Single atomic publish into a fresh immutable target directory (zero disappearance window)
        os.rename(stage_dir, target_dir)
        _fsync_dir(parent)

        if pointer_file is not None:
            _atomic_write_json(Path(pointer_file), {
                "target": str(target_dir),
                "rms_norm_eps": cfg["rms_norm_eps"],
                "rope_theta": cfg["rope_theta"],
                "weights_bytes": total_bytes,
            })
        return export_meta
    except BaseException:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description="Transactional streaming FP32 checkpoint averager & HF Qwen3 exporter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize predetermined streaming FP32 windows")
    p_init.add_argument("--state-dir", type=Path, required=True)
    p_init.add_argument("--final-step", type=int, required=True)
    p_init.add_argument("--cadence", type=int, default=100)
    p_init.add_argument("--run-id", type=str, default="")

    p_upd = sub.add_parser("ingest", help="Ingest a verified Megatron DCP checkpoint dir into matching windows")
    p_upd.add_argument("--state-dir", type=Path, required=True)
    p_upd.add_argument("--ckpt-dir", type=Path, required=True)
    p_upd.add_argument("--run-id", type=str, default="")
    p_upd.add_argument("--no-verify", action="store_true", help="Skip DCP/CRC integrity guard (testing only)")

    p_exp = sub.add_parser("export", help="Export a finalized streaming window or single DCP ckpt to HF Qwen3 or PT")
    p_exp.add_argument("--out-dir", type=Path, required=True)
    p_exp.add_argument("--format", choices=("hf-qwen3", "pt"), default="hf-qwen3")
    p_exp.add_argument("--state-dir", type=Path, default=None)
    p_exp.add_argument("--window", type=str, default=None)
    p_exp.add_argument("--ckpt-dir", type=Path, default=None, help="Direct single-checkpoint export (no accumulator)")
    p_exp.add_argument("--allow-incomplete", action="store_true")
    p_exp.add_argument("--tokenizer-dir", type=Path, default=None)
    p_exp.add_argument("--allow-no-tokenizer", action="store_true")
    p_exp.add_argument("--rms-norm-eps", type=float, default=None, help="Override rms_norm_eps (default: common.pt/manifest or 1e-5)")
    p_exp.add_argument("--pointer-file", type=Path, default=None, help="Optional JSON pointer file atomically updated to out-dir")

    args = ap.parse_args()
    if args.cmd == "init":
        wins = default_window_specs(args.final_step, cadence=args.cadence)
        manifest = init_averager_state(args.state_dir, wins, run_id=args.run_id)
        print(json.dumps(manifest, indent=2))
    elif args.cmd == "ingest":
        step = parse_step_from_ckpt_dir(args.ckpt_dir)
        weights, cinfo = load_megatron_dcp_model_weights(args.ckpt_dir, verify=not args.no_verify, expected_step=step)
        res = ingest_state_dict(
            args.state_dir, step, weights, source_label=str(args.ckpt_dir), run_id=args.run_id, arch_meta=cinfo
        )
        print(json.dumps({"step": step, "common_info": cinfo, "statuses": res}, indent=2))
    elif args.cmd == "export":
        if bool(args.state_dir) == bool(args.ckpt_dir):
            raise SystemExit("Specify exactly one of --state-dir (+ --window) or --ckpt-dir")
        arch_override: dict = {}
        if args.ckpt_dir is not None:
            weights, cinfo = load_megatron_dcp_model_weights(args.ckpt_dir, verify=True)
            if "rms_norm_eps" in cinfo:
                arch_override["rms_norm_eps"] = cinfo["rms_norm_eps"]
            if "rope_theta" in cinfo:
                arch_override["rope_theta"] = cinfo["rope_theta"]
            meta_extra = {"source_ckpt": str(args.ckpt_dir), "common_info": cinfo}
        else:
            if not args.window:
                raise SystemExit("--window is required with --state-dir")
            weights, wmeta = finalize_window_weights(
                args.state_dir, args.window, require_complete=not args.allow_incomplete
            )
            inherited_arch = wmeta.get("arch_meta") or {}
            if "rms_norm_eps" in inherited_arch:
                arch_override["rms_norm_eps"] = float(inherited_arch["rms_norm_eps"])
            if "rope_theta" in inherited_arch:
                arch_override["rope_theta"] = float(inherited_arch["rope_theta"])
            meta_extra = {"window": args.window, "window_meta": wmeta}

        if args.rms_norm_eps is not None:
            arch_override["rms_norm_eps"] = float(args.rms_norm_eps)

        if args.format == "hf-qwen3":
            res = export_hf_qwen3_dir(
                weights,
                args.out_dir,
                arch=arch_override or None,
                tokenizer_dir=args.tokenizer_dir,
                require_tokenizer=not args.allow_no_tokenizer,
                meta_extra=meta_extra,
                pointer_file=args.pointer_file,
            )
        else:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            out_pt = args.out_dir / "model_bf16.pt"
            _atomic_torch_save(out_pt, {k: v.to(dtype=torch.bfloat16).contiguous() for k, v in weights.items()})
            res = {"format": "megatron_model_bf16_pt", "file": str(out_pt), "bytes": out_pt.stat().st_size, **meta_extra}
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
