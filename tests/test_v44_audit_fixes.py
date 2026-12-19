"""CPU regression tests for the v4.4 fast MoE, data and launch paths."""

import ast
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "scripts/build_v1_regmix_index.py"
PROXY = ROOT / "scripts/run_proxy.sh"
PATCH = ROOT / "patches/fast_moe_puro_megatron.patch"


@pytest.fixture(scope="module")
def moe():
    # Import the real Python wrappers on CPU-only installations. A kernel launch
    # must be mocked explicitly, so an unexpected GPU dependency still fails.
    triton = ModuleType("triton")
    triton.language = ModuleType("triton.language")
    triton.jit = lambda fn: fn
    triton.cdiv = lambda x, y: (x + y - 1) // y
    triton.next_power_of_2 = lambda x: 1 << (x - 1).bit_length()
    with patch.dict(sys.modules, {"triton": triton, "triton.language": triton.language}):
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            from fast_moe import fp8_triton_ops, megatron_moe, subsampled_mtp, triton_ops

    return SimpleNamespace(fp8=fp8_triton_ops, layer=megatron_moe, mtp=subsampled_mtp, ops=triton_ops)


@pytest.mark.parametrize("k", [16, 32, 48, 64])
def test_mix_unique_valid_first(moe, k):
    lengths = torch.tensor([0, 1, 2, 7, 15, 16, 64]).repeat(16)
    valid = torch.rand(len(lengths), 64).argsort(dim=1) < lengths[:, None]
    losses = torch.rand(valid.shape).masked_fill_(~valid, 1e10)
    idx = moe.mtp.select_mtp_token_indices(losses, valid, k / 64, "mix")
    assert idx.shape == (len(lengths), k)
    assert torch.all(idx.sort(dim=1).values.diff(dim=1) > 0)
    assert torch.equal(valid.gather(1, idx).sum(1), lengths.clamp_max(k))
    assert torch.equal(valid.gather(1, idx[:, : k // 2]).sum(1), lengths.clamp_max(k // 2))


def test_mix_small_odd_k(moe):
    for k in range(1, 16):
        valid = torch.arange(15)[None, :] < torch.arange(16)[:, None]
        idx = moe.mtp.select_mtp_token_indices(torch.zeros_like(valid), valid, k / 15)
        assert torch.all(idx.sort(dim=1).values.diff(dim=1) > 0)
        assert torch.equal(valid.gather(1, idx).sum(1), torch.arange(16).clamp_max(k))


@pytest.fixture
def fp8(moe, monkeypatch):
    ops = moe.fp8
    ops.invalidate_fp8_weight_cache()
    monkeypatch.delenv("PURO_FAST_MOE_FP8_CACHE", raising=False)
    monkeypatch.setattr(ops, "_get_curr_iter", lambda: 3)
    monkeypatch.setattr(ops, "quantize_rowwise_fp8", Mock(side_effect=lambda w: (w.detach().clone(), None)))
    yield ops
    ops.clear_fp8_weight_cache()


@pytest.mark.parametrize("off", ["0", "OFF", "false", "None"])
def test_cache_modes_and_eviction(fp8, monkeypatch, off):
    w = torch.randn(2, 3, 4)
    get = fp8.get_weight_fp8_cached
    q, qt = get(w)[0], get(w, True)[0]
    torch.testing.assert_close(qt, w.transpose(1, 2))
    for mode in ("1", "On", "TRUE", "all"):
        monkeypatch.setenv("PURO_FAST_MOE_FP8_CACHE", mode)
        assert get(w)[0] is q and get(w, True)[0] is qt
    for mode in ("fwd", "Forward"):
        monkeypatch.setenv("PURO_FAST_MOE_FP8_CACHE", mode)
        assert get(w)[0] is q
        assert set(fp8._FP8_W_CACHE) == {(id(w), False)}
        assert get(w, True)[0] is not get(w, True)[0]
    for mode in ("bwd", "Backward"):
        monkeypatch.setenv("PURO_FAST_MOE_FP8_CACHE", mode)
        qb = get(w, True)[0]
        assert get(w, True)[0] is qb
        assert set(fp8._FP8_W_CACHE) == {(id(w), True)}
        assert get(w, False)[0] is not get(w, False)[0]
    monkeypatch.setenv("PURO_FAST_MOE_FP8_CACHE", off)
    assert get(w)[0] is not q
    assert not fp8._FP8_W_CACHE
    assert get(w)[0] is not get(w)[0]


def test_stale_eval_and_step_invalidation(fp8, monkeypatch):
    w = torch.ones(2, 3, 4)
    get = fp8.get_weight_fp8_cached
    q = get(w)[0]
    epoch = fp8._FP8_W_CACHE_EPOCH
    w.data.add_(1)  # Simulate a master-weight update that bypasses _version.
    with torch.no_grad():
        fresh = get(w)[0]
        torch.testing.assert_close(fresh, w)
        assert fresh is not q and fresh is not get(w)[0]
    assert fp8._FP8_W_CACHE[id(w), False][4] is q
    with torch.inference_mode():
        get(torch.ones_like(w))  # Inference tensors have no version counter.
    assert len(fp8._FP8_W_CACHE) == 1
    fp8.invalidate_fp8_weight_cache()
    assert not fp8._FP8_W_CACHE and fp8._FP8_W_CACHE_EPOCH == epoch + 1
    updated = get(w)[0]
    torch.testing.assert_close(updated, w)
    assert updated is not q
    w.add_(1)
    newer = get(w)[0]
    assert newer is not updated
    monkeypatch.setattr(fp8, "_get_curr_iter", lambda: 4)
    assert get(w)[0] is not newer


def test_training_cache_survives_custom_autograd_no_grad(fp8, monkeypatch):
    # Exercise the actual .apply and backward boundary, mocking only GPU work.
    monkeypatch.setenv("PURO_FAST_MOE_FP8_TRITON_GMM", "0")
    monkeypatch.setenv("PURO_FAST_MOE_FP8_FULL_WGRAD", "0")
    for name in ("_moe_unpermute_fwd_kernel", "_fused_unpermute_bwd_dual_kernel",
                 "_zero_pad_rows_dual_kernel", "_fused_swiglu_bwd_dual_kernel",
                 "_moe_permute_bwd_kernel", "_fused_swiglu_fp8_quant_kernel"):
        monkeypatch.setattr(fp8, name, MagicMock())
    x = torch.ones(1, 4, dtype=torch.bfloat16, requires_grad=True)
    w1, w2 = torch.ones(1, 6, 4), torch.ones(1, 4, 3)
    starts, offs = torch.tensor([0]), torch.tensor([16])
    monkeypatch.setattr(fp8, "fused_permute_pad_dual", lambda *a, **kw: (None, x, None))
    monkeypatch.setattr(fp8, "_scaled_grouped_mm_nt", lambda a, b, *_: x.new_zeros(16, b.size(1)))
    monkeypatch.setattr(fp8, "_reconstruct_x_pad_bf16", lambda *_: x)
    monkeypatch.setattr(fp8, "_grouped_wgrad", lambda a, b, *_: x.new_zeros(1, a.size(1), b.size(1)))
    args = (x, torch.ones(1, 1), w1, w2, starts, starts, starts, offs, starts, offs, offs, 16, 1)
    for _ in range(2):
        fp8.fast_fp8_grouped_experts_forward(*args).sum().backward()
    assert fp8.quantize_rowwise_fp8.call_count == 4
    assert fp8._fused_swiglu_fp8_quant_kernel.__getitem__.return_value.call_args.args[3] is offs
    assert fp8._fused_swiglu_bwd_dual_kernel.__getitem__.return_value.call_args.args[6] is offs
    with torch.no_grad():
        fp8.fast_fp8_grouped_experts_forward(*args)
    assert fp8.quantize_rowwise_fp8.call_count == 6
    fp8.fused_swiglu_fp8(torch.zeros(2, 6))
    assert fp8._fused_swiglu_fp8_quant_kernel.__getitem__.return_value.call_args.kwargs["E"] == 0


@pytest.mark.parametrize("align", [0, 1, 8, 32])
def test_alignment_guard(fp8, align):
    with pytest.raises(ValueError, match="align must be 16"):
        fp8.compute_padded_routing_indices(torch.tensor([[0]]), 1, align)


@pytest.mark.parametrize("major,gmm,bf16,full,expected", [
    (12, "auto", "0", False, "bf16"),
    (10, "auto", "0", False, "native"),
    (10, "1", "0", False, "bf16"),
    (10, "0", "1", False, "bf16"),
    (12, "auto", "1", True, "fp8"),
])
def test_wgrad_dispatch(fp8, monkeypatch, major, gmm, bf16, full, expected):
    monkeypatch.setenv("PURO_FAST_MOE_FP8_TRITON_GMM", gmm)
    monkeypatch.setenv("PURO_FAST_MOE_TRITON_BF16_WGRAD", bf16)
    monkeypatch.setattr(fp8, "_TRITON_GMM_CAP_CACHE", {})
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (major, 0))
    native, bf, f8 = Mock(), MagicMock(), MagicMock()
    monkeypatch.setattr(torch, "_grouped_mm", native, raising=False)
    monkeypatch.setattr(fp8, "_triton_bf16_grouped_wgrad_kernel", bf)
    monkeypatch.setattr(fp8, "_triton_fp8_grouped_wgrad_blk_kernel", f8)
    a, b = torch.zeros(16, 3), torch.zeros(16, 5)
    out = fp8._grouped_wgrad(a, b, torch.tensor([0, 0]), torch.tensor([0, 16]), full)
    assert native.called == (expected == "native")
    for name, kernel in (("bf16", bf), ("fp8", f8)):
        assert kernel.__getitem__.called == (expected == name)
        if expected == name:
            assert out.shape == (2, 3, 5) and out.dtype == torch.bfloat16
            assert kernel.__getitem__.return_value.call_args.kwargs["num_stages"] == 3


def test_triton_kernel_contracts():
    tree = ast.parse((ROOT / "fast_moe/fp8_triton_ops.py").read_text(encoding="utf-8"))
    kernels = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    f8 = kernels["_triton_fp8_grouped_wgrad_blk_kernel"]
    bf = kernels["_triton_bf16_grouped_wgrad_kernel"]
    for fn in (f8, bf):
        assert not any(isinstance(n, ast.While) for n in ast.walk(fn))
        body = ast.unparse(fn)
        assert body.index("acc = tl.zeros((BM, BN), dtype=tl.float32)") < body.index(
            "for k0 in range(e_start, e_end, BK):") < body.index("tl.store(")
        assert isinstance(fn.body[-1], ast.Expr) and "acc.to(tl.bfloat16)" in ast.unparse(fn.body[-1])
    assert "acc = tl.dot(a_bf, b_bf, acc)" in ast.unparse(bf)
    for expr in ("tl.max(tl.abs(a_bf), axis=1)", "tl.max(tl.abs(b_bf), axis=0)",
                 "tl.clamp(a_bf / sa[:, None], -448.0, 448.0).to(tl.float8e4nv)",
                 "tl.clamp(b_bf / sb[None, :], -448.0, 448.0).to(tl.float8e4nv)",
                 "acc += tl.dot(a_f8, b_f8) * (sa[:, None] * sb[None, :])"):
        assert expr in ast.unparse(f8)
    unpermute = ast.unparse(kernels["_fused_unpermute_bwd_dual_kernel"])
    assert unpermute.count("sc = abs_p * base_scale") == 2
    assert "tl.maximum(abs_p * base_scale" not in unpermute
    for name, stores in (("_fused_swiglu_fp8_quant_kernel", 1), ("_fused_swiglu_bwd_dual_kernel", 5)):
        fn = kernels[name]
        guard = next(n for n in ast.walk(fn) if isinstance(n, ast.If) and ast.unparse(n.test) == "row >= total_valid")
        assert "total_valid = tl.load(PadOffs_ptr + (E - 1))" in ast.unparse(fn)
        assert isinstance(guard.body[-1], ast.Return)
        assert ast.unparse(guard).count("mask=mask") == stores
        assert "tl.zeros([BLOCK_F]" in ast.unparse(guard)
        assert "+ row, 1.0)" in ast.unparse(guard)
        assert guard.end_lineno < next(n.lineno for n in fn.body if ast.unparse(n).startswith("gate ="))


@pytest.mark.parametrize("setting,dtype", [
    ("fp32", torch.float32), (torch.float32, torch.float32),
    ("fp64", torch.float64), (torch.float64, torch.float64), (None, torch.bfloat16),
])
def test_router_projection(moe, setting, dtype):
    x = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(4, 16, dtype=torch.bfloat16, requires_grad=True)
    saved_dtypes = []
    def _pack(t):
        saved_dtypes.append(t.dtype)
        return t
    with torch.autograd.graph.saved_tensors_hooks(_pack, lambda t: t):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = moe.layer._router_logits(x, w, setting)
    expected = torch.nn.functional.linear(x.to(dtype), w.to(dtype))
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)
    # B3 verification: FP32/FP64 router must NOT save an upcast FP32/FP64 copy of x_2d!
    assert all(dt == torch.bfloat16 for dt in saved_dtypes), f"Saved upcast tensors: {saved_dtypes}"
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    with torch.autocast("cpu", enabled=False):
        ref_logits = torch.nn.functional.linear(x_ref.to(dtype), w_ref.to(dtype))
    grad_out = torch.randn_like(logits)
    logits.backward(grad_out)
    ref_logits.backward(grad_out)
    assert x.grad.dtype == x.dtype and w.grad.dtype == w.dtype
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w.grad, w_ref.grad, rtol=0, atol=0)


def test_fp32_fused_router_grad_buffer(moe, monkeypatch):
    ops = moe.ops
    forward, backward = MagicMock(), MagicMock()
    monkeypatch.setattr(ops, "_sigmoid_bias_topk_fwd_kernel", forward)
    monkeypatch.setattr(ops, "_sigmoid_bias_topk_bwd_kernel", backward)
    logits = torch.randn(8, 4, requires_grad=True)
    probs, _, pi = ops.triton_sigmoid_bias_topk(logits, None, 2, torch.bfloat16)
    (probs.sum() + pi.sum()).backward()
    assert probs.dtype == torch.bfloat16
    assert forward.__getitem__.return_value.call_args.args[0].dtype == torch.float32
    inputs = backward.__getitem__.return_value.call_args.args
    assert inputs[0].dtype == inputs[4].dtype == logits.grad.dtype == torch.float32
    source = (ROOT / "fast_moe/triton_ops.py").read_text(encoding="utf-8")
    assert "gl.to(GradLogits_ptr.dtype.element_ty)" in source


def test_v3_sync_warning_once(moe, monkeypatch):
    warn = moe.layer._warn_bf16_grouped_mm
    warn.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10 + device.index * 2, 0))
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        warn(torch.device("cuda:0"))
        assert not recorded
        warn(torch.device("cuda:1"))
        warn(torch.device("cuda:1"))
        assert len(recorded) == 1 and "sm_120" in str(recorded[0].message)
    warn.cache_clear()


def test_regmix_cli_full_coverage_and_caps(tmp_path):
    # Exercise the actual worker initializer and token classification on spawn.
    vocab = {"hello": 0, "\u4e2d": 1, "->": 2, "\\": 3, "frac": 4, "cite": 5}
    tokenizer = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel(vocab)).save(str(tokenizer))
    names, lengths = [], []
    for shard in range(19):
        names.append(f"{shard}.npy")
        lengths.append(20 + shard % 3)
        tokens = np.zeros((lengths[-1], 128), dtype=np.int32)
        tokens[:4] = 1
        tokens[4] = 2
        tokens[5:8, ::2] = 3
        tokens[5:7, 1::2] = 4
        tokens[7, 1::2] = 5
        np.save(tmp_path / names[-1], tokens)
    manifest = json.dumps(list(zip(names, lengths)), separators=(",", ":"))
    metadata = {"size": sum(lengths), "file_list": names, "file_len": lengths}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def build(*flags):
        subprocess.run([
            sys.executable, str(BUILDER), "--data-dir", str(tmp_path), "--tokenizer", str(tokenizer),
            "--out-dir", str(tmp_path), "--stride", "128", "--workers", "2", "--block-shards", "8",
            *flags,
        ], check=True, timeout=90)
        return np.load(tmp_path / "v1_phase1_regmix_puro15_order.npy")

    order = build("--full-coverage", "--max-domain-repeat", "1.8")
    meta = json.loads((tmp_path / "v1_phase1_regmix_meta.json").read_text(encoding="utf-8"))
    assert meta["num_blocks"] == 3 and meta["order_samples"] == sum(lengths)
    assert meta["dataset_manifest_sha256"] == hashlib.sha256(manifest.encode()).hexdigest()
    assert order.shape == (sum(lengths), 2) and order.dtype == np.int32
    shards, rows = order.T
    assert np.all((shards >= 0) & (shards < len(names)))
    assert np.all((rows >= 0) & (rows < np.array(lengths)[shards]))
    for block in range(3):
        assert (shards // 8 == block).sum() == sum(lengths[8 * block : 8 * (block + 1)])
    labels = np.load(tmp_path / "v1_phase1_labels_19sh.npy")
    repeats = np.bincount(np.cumsum([0] + lengths)[shards] + rows, minlength=sum(lengths))
    assert repeats.max() == meta["max_repetition_count"] == 2
    for i, name in enumerate(meta["domain_names"]):
        domain = repeats[labels == i]
        assert len(domain) == meta["observed_counts"][name] > 0
        assert domain.sum() == meta["sampled_counts"][name] <= 1.8 * len(domain)
        assert np.count_nonzero(domain) == meta["unique_rows"][name]
        assert domain.max() == meta["max_repetition"][name]
    assert meta["sampled_counts"]["code"] == 14 + 14 + 5
    assert sum(meta["sampled_counts"].values()) == sum(lengths)
    np.testing.assert_array_equal(order, build("--rows-per-block", "0", "--max-domain-repeat", "1.8"))
    once = build("--full-coverage", "--max-domain-repeat", "1", "--num-shards", "9")
    ids = np.cumsum([0] + lengths)[once[:, 0]] + once[:, 1]
    np.testing.assert_array_equal(np.sort(ids), np.arange(sum(lengths[:9])))
    assert build("--rows-per-block", "17").shape == (34, 2)


def test_patch_hunks_and_hooks():
    lines = PATCH.read_text(encoding="utf-8").splitlines()
    headers = [i for i, line in enumerate(lines) if line.startswith(("@@", "diff --git "))]
    assert headers and headers[0] == 0
    for start, stop in zip(headers, headers[1:] + [len(lines)]):
        if lines[start].startswith("diff --git "):
            delta = 0
            continue
        header = re.match(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@", lines[start])
        assert header, lines[start]
        old, removed, new, added = map(int, header.groups())
        assert new == old + delta
        body = lines[start + 1 : stop]
        assert all(line and line[0] in " +-" for line in body)
        assert sum(line[0] != "+" for line in body) == removed
        assert sum(line[0] != "-" for line in body) == added
        delta += added - removed
    additions = "\n".join(line[1:] for line in lines if line.startswith("+"))
    assert "PURO_NO_BATCH_P2P_SYNC" in additions and "kw_args['batch_p2p_sync'] = False" in additions
    assert "fp8_ops.invalidate_fp8_weight_cache()" in additions


def test_regmix_dataset_guards(tmp_path, monkeypatch):
    # Run the dataset code in the patch without importing Megatron or requiring a checkout.
    from collections import OrderedDict

    lines = PATCH.read_text(encoding="utf-8").splitlines()
    init = lines.index("+        self._regmix_order = None")
    end = lines.index("+        self.stripe_width = int(os.environ.get(\"PURO_STRIPE_SHUFFLE\", \"0\"))")
    method = lines.index("     def _logical_to_real_idx(self, idx):")
    stop = lines.index("         return idx % self.real_size", method)
    body = "\n".join(line[1:] for line in lines[init:end] + lines[method : stop + 1])
    state = {"train_samples": 5}
    ns = dict(np=np, os=os, OrderedDict=OrderedDict, print_rank_0=lambda *_: None,
              get_args=lambda: SimpleNamespace(train_samples=state["train_samples"]))
    exec("class CustomGPTDataset:\n    def __init__(self):\n" + body, ns)
    dataset = ns["CustomGPTDataset"]
    dataset.file_list, dataset.file_len_list = ["a", "b"], [1, 2]
    dataset.real_size, dataset.sample_index_offset = 3, 2
    monkeypatch.setenv("PURO_REGMIX_ALLOW_WRAP", "0")
    monkeypatch.setenv("PURO_REGMIX_LRU", "2")
    monkeypatch.setenv("PURO_REGMIX_ORDER_NPY", str(tmp_path / "missing.npy"))
    with pytest.raises(FileNotFoundError):
        dataset()
    valid = np.array([[1, 1], [0, 0], [1, 0]], dtype=np.int32)
    # With train_samples=5 and sample_index_offset=2, requested samples = 3 -> valid[:2] fails init!
    invalid = [valid.ravel(), valid[:, :1], valid.astype(np.float32), valid.astype(np.int64), valid[:0], valid[:2]]
    for pair in [(-1, 0), (2, 0), (1, -1), (0, 1), (1, 2)]:
        bad = valid.copy()
        bad[-1] = pair
        invalid.append(bad)

    def use_order(name, order):
        path = tmp_path / f"{name}.npy"
        np.save(path, order)
        monkeypatch.setenv("PURO_REGMIX_ORDER_NPY", str(path))

    for i, order in enumerate(invalid):
        use_order(i, order)
        with pytest.raises(ValueError):
            dataset()
    # B2 / P0-01: Phase-2 subset order (len=2 < real_size=3) MUST succeed when PURO_REGMIX_REQUIRED_SAMPLES <= 2,
    # and _logical_to_real_idx MUST stay strictly phase-local (NEVER subtracting sample_index_offset!).
    monkeypatch.setenv("PURO_REGMIX_REQUIRED_SAMPLES", "2")
    use_order("tail_subset", valid[:2])
    ds_sub = dataset()
    assert [ds_sub._logical_to_real_idx(i) for i in (0, 1)] == [0, 1]
    for idx in (-1, 2, 3):
        with pytest.raises(ValueError):
            ds_sub._logical_to_real_idx(idx)

    monkeypatch.setenv("PURO_REGMIX_REQUIRED_SAMPLES", "3")
    use_order("full", valid)
    ds = dataset()
    assert [ds._logical_to_real_idx(i) for i in (0, 1, 2)] == [0, 1, 2]
    for idx in (-1, 3, 5):
        with pytest.raises(ValueError):
            ds._logical_to_real_idx(idx)
    monkeypatch.setenv("PURO_REGMIX_ALLOW_WRAP", "1")
    assert dataset()._logical_to_real_idx(3) == 0
    use_order("short", valid[:2])
    assert dataset()._logical_to_real_idx(4) == 0
    use_order("bad-row", invalid[-1])
    with pytest.raises(ValueError):
        dataset()


def test_python_syntax(tmp_path):
    for path in (BUILDER, Path(__file__), *(ROOT / "fast_moe").glob("*.py")):
        py_compile.compile(str(path), cfile=str(tmp_path / (path.name + "c")), doraise=True)


def test_proxy_arguments(tmp_path):
    git_bash = Path(os.environ.get("ProgramFiles", "")) / "Git/bin/bash.exe"
    bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
    assert bash, "Bash is required for the launcher test"
    subprocess.run([bash, "-n", PROXY.as_posix()], check=True)
    # Capture the final exec arguments in Bash without launching torchrun.
    capture = r'''
        function exec {
            printf '%s\n' "$PURO_NO_BATCH_P2P_SYNC" "${NVTE_NVFP4_4OVER6-unset}" "$@"
        }
        source "$@"
    '''

    def launch(**settings):
        env = {k: os.environ[k] for k in ("PATH", "HOME", "SYSTEMROOT", "TEMP", "TMP") if k in os.environ}
        env.update(TRAIN_DATA_PATH="train", VALID_DATA_PATH="valid", PURO_MEGATRON_ROOT=".",
                   RUN_DIR="run dir", WARMUP_SAMPLES="321", TRAIN_SAMPLES="1000", **settings)
        result = subprocess.run([bash, "-c", capture, "proxy", PROXY.as_posix(), "--extra", "a b"],
                                cwd=tmp_path, env=env, text=True, capture_output=True, check=True)
        args = result.stdout.splitlines()
        assert args[-2:] == ["--extra", "a b"]
        return args

    opt_in = {"--layerwise-optimizer-memory-balance", "--overlap-param-gather", "--manual-gc", "--rerun-mode"}
    defaults = launch()
    assert opt_in.issubset(defaults) and "--no-mmap-bin-files" in defaults
    assert defaults[defaults.index("--rerun-mode") + 1] == "skip"
    assert "--load" in defaults and "--save" in defaults
    assert defaults[defaults.index("--num-workers") + 1] == "0"
    assert defaults[defaults.index("--lr-power-decay-samples") + 1] == "321"
    opt_out = launch(LAYERWISE_MEM_BALANCE="0", OVERLAP_PARAM_GATHER="0", MANUAL_GC="0", RERUN_MODE="")
    assert opt_in.isdisjoint(opt_out)
    args = launch(LAYERWISE_MEM_BALANCE="1", OVERLAP_PARAM_GATHER="1", MANUAL_GC="1", RERUN_MODE="skip",
                  NUM_WORKERS="4", USE_MMAP_BIN_FILES="1", LR_POWER_DECAY_SAMPLES="1536000",
                  PURO_NO_BATCH_P2P_SYNC="1", PRECISION="nvfp4", NO_SAVE="1")
    assert args[:2] == ["1", "none"] and opt_in.issubset(args)
    assert {"--no-mmap-bin-files", "--save", "--load", "--save-interval"}.isdisjoint(args)
    for option, value in [("--ckpt-format", "torch_dist"), ("--num-workers", "4"), ("--rerun-mode", "skip"),
                          ("--lr-power-decay-samples", "1536000"), ("--lr-warmup-samples", "321"),
                          ("--fp4-recipe", "nvfp4")]:
        assert args.count(option) == 1 and args[args.index(option) + 1] == value
    override = launch(CKPT_FORMAT="torch", PRECISION="nvfp4", NVTE_NVFP4_4OVER6="custom")
    assert override[1] == "custom" and override[override.index("--ckpt-format") + 1] == "torch"
