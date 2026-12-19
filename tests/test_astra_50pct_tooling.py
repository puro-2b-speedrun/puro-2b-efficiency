"""Comprehensive unit & lifecycle integration tests for Dense 5090 Speedrun tooling:
- scripts/lr_schedule_dryrun.py (official parity + Megatron-saveable SMA6 steps)
- scripts/ckpt_retention_guard.py (fail-closed DCP metadata verification, tracker enforcement, race safety)
- scripts/build_reversible_orders.py (staged P1, transition-preserving P2, SHA-256 identity, edge cases)
- patches/fast_moe_puro_megatron.patch (P0-01 phase-local sampler x CustomGPTDataset + P1-06 BF16 comm)
- scripts/launch_puro2b_5090.sh (G1 full P1/P2/CMA x fresh/transition/resume lifecycle, allowlist & completed-stage guards)
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_reversible_orders as bro
import ckpt_retention_guard as crg
import lr_schedule_dryrun as lrs

PATCH = REPO_ROOT / "patches" / "fast_moe_puro_megatron.patch"
LAUNCHER = REPO_ROOT / "scripts" / "launch_puro2b_5090.sh"


def _find_bash() -> str:
    git_bash = Path(os.environ.get("ProgramFiles", "")) / "Git/bin/bash.exe"
    bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
    assert bash, "Bash is required for launcher integration tests"
    return bash


def test_lr_official_parity_exact():
    p1_lr = lrs.power_lr(
        num_samples=69_838 * 1536,
        max_lr=0.005,
        min_lr=0.0005,
        warmup_samples=1_536_000,
        power_decay_samples=1_536_000,
        power_exp=0.5,
    )
    assert abs(p1_lr - 0.00103847632916) < 1e-9

    p2_cma_lr = lrs.linear_lr(
        num_samples=(218_000 - 69_838) * 1536,
        max_lr=p1_lr,
        min_lr=1e-5,
        decay_samples=234_596_053,
    )
    assert abs(p2_cma_lr - 4.077248127291725e-5) < 1e-9

    ref = lrs.compute_schedule("Official_1.40T_BatchAlignedRef", 107_271_876, 234_596_053)
    assert ref.cma_entry_global_step == 218_000
    assert abs(ref.cma_constant_lr - 4.076722045907584e-5) < 1e-9


def test_lr_recipes_monotonic_and_saveable_sma6():
    rpb = 1e9 / lrs.SEQ_LEN
    a = lrs.compute_schedule("A", 107_271_876, int(round(560.0 * rpb)))
    b = lrs.compute_schedule("B", int(round(350.0 * rpb)), int(round(576.55 * rpb)))
    c = lrs.compute_schedule("C", int(round(310.0 * rpb)), int(round(530.0 * rpb)))

    assert c.p1_terminal_lr > b.p1_terminal_lr > a.p1_terminal_lr
    assert a.sma6_steps == [158400, 158500, 158600, 158700, 158800, 158847]
    assert b.sma6_steps == [146800, 146900, 147000, 147100, 147200, 147271]
    assert c.sma6_steps == [133100, 133200, 133300, 133400, 133500, 133514]
    for r in (a, b, c):
        assert r.p1_terminal_lr > r.cma_constant_lr > r.p2_linear_end_lr == pytest.approx(1e-5)
        assert r.cma_entry_global_step % 1500 == 0
        assert r.saving_pct_at_21k > 30.0


def _make_fake_ckpt(
    base: Path,
    step: int,
    shards: dict[str, tuple[int, int]] | None = None,
    valid_common_pt: bool = True,
) -> Path:
    d = base / f"iter_{step:07d}"
    d.mkdir(parents=True, exist_ok=True)
    if valid_common_pt:
        torch.save({"iteration": step}, d / "common.pt")
    else:
        (d / "common.pt").write_bytes(b"not-a-valid-zip-archive")
    if shards is None:
        shards = {"__0_0.distcp": (2048, 2048), "__1_0.distcp": (2048, 2048)}
    storage_data = {}
    for idx, (fname, (decl_len, actual_len)) in enumerate(shards.items()):
        storage_data[f"t_{idx}"] = {"relative_path": fname, "offset": 0, "length": decl_len}
        if actual_len > 0:
            (d / fname).write_bytes(b"s" * actual_len)
    (d / "metadata.json").write_text(json.dumps({"storage_data": storage_data}), encoding="utf-8")
    return d


def test_ckpt_retention_guard_hardened_safety(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    _make_fake_ckpt(ckpt_dir, 1000)
    _make_fake_ckpt(ckpt_dir, 2000)
    _make_fake_ckpt(ckpt_dir, 3000)
    _make_fake_ckpt(ckpt_dir, 4000)
    # Partial save, truncated save, non-zip common.pt, CRC-corrupted zip common.pt, non-.distcp shard -> ALL fail!
    _make_fake_ckpt(ckpt_dir, 5000, shards={"__0_0.distcp": (2048, 2048), "__1_0.distcp": (2048, 0)})
    _make_fake_ckpt(ckpt_dir, 6000, shards={"__0_0.distcp": (4096, 1024)})
    _make_fake_ckpt(ckpt_dir, 6500, valid_common_pt=False)
    _make_fake_ckpt(ckpt_dir, 6600, shards={"arbitrary.txt": (16, 16)})
    corrupt_zip_dir = _make_fake_ckpt(ckpt_dir, 6700)
    common_p = corrupt_zip_dir / "common.pt"
    with zipfile.ZipFile(common_p, "r") as zf:
        pkl_info = next(i for i in zf.infolist() if i.filename.endswith("data.pkl"))
        # Local header layout: 30 bytes fixed + filename_len + extra_len (read actual local extra len from bytes 28..30)
        raw_zip = bytearray(common_p.read_bytes())
        off = pkl_info.header_offset
        fn_len = int.from_bytes(raw_zip[off + 26 : off + 28], "little")
        ex_len = int.from_bytes(raw_zip[off + 28 : off + 30], "little")
        payload_off = off + 30 + fn_len + ex_len
    raw_zip[payload_off] ^= 0xFF
    common_p.write_bytes(bytes(raw_zip))

    for bad in (5000, 6000, 6500, 6600, 6700):
        assert not crg.is_verified_ckpt(ckpt_dir / f"iter_{bad:07d}")

    # Missing tracker MUST refuse destructive pruning!
    with pytest.raises(RuntimeError, match="tracker"):
        crg.prune_checkpoints(ckpt_dir, keep_full=2, pin_steps={1000}, dry_run=False, allow_unlocked=True)

    # Without allow_unlocked on Windows (fcntl is None), destructive mode MUST fail closed!
    if crg.fcntl is None:
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("4000\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="fcntl unavailable"):
            crg.prune_checkpoints(ckpt_dir, keep_full=2, pin_steps={1000}, dry_run=False)

    # Tracker pointing to a missing/corrupt checkpoint MUST refuse destructive pruning!
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("5000\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="failed full DCP verification"):
        crg.prune_checkpoints(ckpt_dir, keep_full=2, pin_steps={1000}, dry_run=False, allow_unlocked=True)

    # Malformed pin steps & keep_full < 1 MUST be rejected
    with pytest.raises(ValueError):
        crg.parse_pin_steps("1000,abc")
    with pytest.raises(ValueError):
        crg.prune_checkpoints(ckpt_dir, keep_full=0, dry_run=True)

    # Valid tracker at 4000 + uncommitted valid 7000 (> tracker): only 2000 is eligible
    (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("4000\n", encoding="utf-8")
    _make_fake_ckpt(ckpt_dir, 7000)

    rep_dry = crg.prune_checkpoints(ckpt_dir, keep_full=2, pin_steps={1000}, dry_run=True)
    assert rep_dry["latest_verified"] is True
    assert rep_dry["deleted_steps"] == [2000]
    assert rep_dry["uncommitted_steps"] == [5000, 6000, 6500, 6600, 6700, 7000]
    assert set(rep_dry["protected_steps"]) == {1000, 3000, 4000}

    rep_live = crg.prune_checkpoints(ckpt_dir, keep_full=2, pin_steps={1000}, dry_run=False, allow_unlocked=True)
    assert rep_live["deleted_steps"] == [2000]
    assert not (ckpt_dir / "iter_0002000").exists()
    for kept in (1000, 3000, 4000, 5000, 6000, 6500, 6600, 6700, 7000):
        assert (ckpt_dir / f"iter_{kept:07d}").exists()


def test_p0_01_megatron_sampler_phase_local_contract(tmp_path: Path, monkeypatch):
    lines = PATCH.read_text(encoding="utf-8").splitlines()
    init = lines.index("+        self._regmix_order = None")
    end = lines.index('+        self.stripe_width = int(os.environ.get("PURO_STRIPE_SHUFFLE", "0"))')
    method = lines.index("     def _logical_to_real_idx(self, idx):")
    stop = lines.index("         return idx % self.real_size", method)
    body = "\n".join(line[1:] for line in lines[init:end] + lines[method : stop + 1])

    flist, flens = ["s0.npy", "s1.npy", "s2.npy"], [300, 400, 300]
    manifest_sha = bro.compute_manifest_sha256(flist, flens)
    order = np.column_stack([np.zeros(200, dtype=np.int32), np.arange(200, dtype=np.int32)])
    order_path = tmp_path / "p2_order.npy"
    np.save(order_path, order)

    args = SimpleNamespace(train_samples=350, phase_transition_iterations=[15], global_batch_size=10)
    ns = dict(np=np, os=os, OrderedDict=OrderedDict, print_rank_0=lambda *_: None, get_args=lambda: args)
    exec("class CustomGPTDataset:\n    def __init__(self):\n" + body, ns)
    DS = ns["CustomGPTDataset"]
    DS.file_list, DS.file_len_list, DS.real_size, DS.size = flist, flens, sum(flens), sum(flens)

    monkeypatch.setenv("PURO_REGMIX_ORDER_NPY", str(order_path))
    monkeypatch.setenv("PURO_REGMIX_ALLOW_WRAP", "0")
    monkeypatch.setenv("PURO_REGMIX_REQUIRED_SAMPLES", "200")
    monkeypatch.setenv("PURO_REGMIX_MANIFEST_SHA256", manifest_sha)

    for meta_offset in (0, 150):
        DS.sample_index_offset = meta_offset
        ds = DS()
        assert ds.size == 200
        assert ds._logical_to_real_idx(0) == 0
        assert ds._logical_to_real_idx(100) == 100
        assert ds._logical_to_real_idx(190) == 190
        assert ds._logical_to_real_idx(199) == 199
        with pytest.raises(ValueError):
            ds._logical_to_real_idx(200)

    monkeypatch.setenv("PURO_REGMIX_MANIFEST_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        DS()


def test_build_p1_reversible_and_p2_compressed_with_hashes(tmp_path: Path):
    p1_dir, p1_out = tmp_path / "p1_data", tmp_path / "p1_out"
    p1_dir.mkdir()
    flens_p1 = [900, 1100, 1000, 1000] * 4
    total_p1 = sum(flens_p1)
    (p1_dir / "metadata.json").write_text(
        json.dumps({"file_list": [f"s_{i:04d}.npy" for i in range(16)], "file_len": flens_p1}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    labels = rng.choice(5, size=total_p1, p=[0.59, 0.15, 0.10, 0.09, 0.07]).astype(np.uint8)
    lbl_path = tmp_path / "labels.npy"
    np.save(lbl_path, labels)

    # Negative signed label check
    bad_lbl = tmp_path / "bad_labels.npy"
    np.save(bad_lbl, np.full(total_p1, -1, dtype=np.int16))
    tot_b = total_p1 * bro.SEQ_LEN / 1e9
    with pytest.raises(ValueError, match="Out-of-range"):
        bro.build_p1_reversible(p1_dir, bad_lbl, p1_out, [tot_b * 0.7], block_shards=4)

    with pytest.raises(ValueError, match="Duplicate"):
        bro.build_p1_reversible(p1_dir, lbl_path, p1_out, [tot_b * 0.7, tot_b * 0.7], block_shards=4)

    res1 = bro.build_p1_reversible(p1_dir, lbl_path, p1_out, [tot_b * 0.70, tot_b * 0.85], block_shards=4, seed=42)
    assert len(res1["order_sha256"]) == 64 and len(res1["labels_sha256"]) == 64
    order1 = np.load(res1["order_file"])
    assert order1.shape == (total_p1, 2)
    for st in res1["breakpoints"].values():
        assert st["blocks_covered"] == 4 and st["max_repetition_count"] <= 2
        assert st["sampled_frac"]["code"] + st["sampled_frac"]["math"] > 0.25

    p2_dir, p2_out = tmp_path / "p2_data", tmp_path / "p2_out"
    p2_dir.mkdir()
    flens_p2 = [733, 1267, 1000, 1000] * 5
    (p2_dir / "metadata.json").write_text(
        json.dumps({"file_list": [f"p_{i:04d}.npy" for i in range(20)], "file_len": flens_p2}),
        encoding="utf-8",
    )
    p2_tot_b = sum(flens_p2) * bro.SEQ_LEN / 1e9
    with pytest.raises(ValueError, match="positive finite"):
        bro.build_p2_compressed(p2_dir, p2_out, p2_tot_b * 0.6, early_weight=0.0)

    res2 = bro.build_p2_compressed(
        p2_dir, p2_out, target_tokens_b=p2_tot_b * 0.60,
        transition_b=p2_tot_b * 0.10, terminal_b=p2_tot_b * 0.25, early_end_b=p2_tot_b * 0.45,
    )
    order2 = np.load(res2["order_file"])
    cum2 = np.cumsum([0] + flens_p2)
    gids2 = cum2[order2[:, 0]] + order2[:, 1]
    assert len(order2) == 12_000 and len(res2["order_sha256"]) == 64
    assert np.all(gids2[1:] > gids2[:-1])
    assert np.array_equal(gids2[:2000], np.arange(2000))
    assert np.array_equal(gids2[-5000:], np.arange(15_000, 20_000))
    assert res2["segment_retention_probs"]["mid"] > res2["segment_retention_probs"]["early"] > 0.0
    assert len(np.unique(order2[:, 0])) == 20


def test_bf16_comm_allreduce_patch_and_numerics():
    patch_text = PATCH.read_text(encoding="utf-8")
    assert "a/megatron/core/distributed/param_and_grad_buffer.py" in patch_text
    assert "PURO_BF16_COMM_ALLREDUCE" in patch_text
    assert "requires FP32 local main_grad accumulation" in patch_text
    assert "assert self.grad_reduce_handle is None" in patch_text

    torch.manual_seed(123)
    dp, mbs_count, dim = 4, 24, 65536
    signal = torch.randn(dim) * 1e-4
    micro_grads = signal.view(1, 1, dim) + torch.randn(dp, mbs_count, dim) * 2e-3
    fp32_local = micro_grads.sum(dim=1) * (1.0 / dp)
    fp32_reduced = fp32_local.sum(dim=0)
    bf16_comm_reduced = fp32_local.to(torch.bfloat16).sum(dim=0).to(torch.float32)
    cos_ours = torch.nn.functional.cosine_similarity(fp32_reduced.double(), bf16_comm_reduced.double(), dim=0).item()
    assert cos_ours > 0.9999


def test_launcher_g1_lifecycle_allowlist_and_completed_stage_guards(tmp_path: Path):
    bash = _find_bash()
    subprocess.run([bash, "-n", LAUNCHER.as_posix()], check=True)

    run_dir = tmp_path / "should_not_be_created_in_dryrun"
    base_env = {
        **os.environ,
        "PURO_MEGATRON_ROOT": "/opt/puro",
        "DATA_ROOT": "/data/puro",
        "ORDER_ROOT": "/orders/puro",
        "RUN_DIR": run_dir.as_posix(),
        "DRY_RUN": "1",
        "NGPU": "8",
        "NNODES": "8",
        "NODE_RANK": "0",
        "MASTER_ADDR": "10.0.0.1",
    }

    def run_launcher(extra_env: dict[str, str], extra_args: list[str] | None = None):
        env = {**base_env, **extra_env}
        return subprocess.run(
            [bash, LAUNCHER.as_posix(), *(extra_args or [])],
            env=env,
            capture_output=True,
            text=True,
        )

    # 1. Dry-run MUST NOT mutate filesystem; supports EMPTY_UNUSED_MEMORY_LEVEL=1
    p1_b = run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "EMPTY_UNUSED_MEMORY_LEVEL": "1"})
    assert p1_b.returncode == 0, p1_b.stderr
    assert not run_dir.exists()
    assert "--train-samples 107271168" in p1_b.stdout
    assert "--lr-decay-samples 107271168" in p1_b.stdout
    assert "--exit-interval 55631" in p1_b.stdout
    assert "--empty-unused-memory-level 1" in p1_b.stdout

    # 2. P2 transition vs P2 resume & CMA transition vs CMA resume
    p2_tr = run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "transition"})
    assert p2_tr.returncode == 0, p2_tr.stderr
    for flag in (
        "--override-opt-param-scheduler",
        "--reset-opt-param-scheduler-progress",
        "--reset-train-dataloader-progress",
        "--no-load-rng",
        "--phase-transition-iterations 55631",
        "--ckpt-step 55631",
        "--exit-interval 142500",
        "--save-interval 1500",
    ):
        assert flag in p2_tr.stdout

    p2_res = run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "resume"})
    assert p2_res.returncode == 0, p2_res.stderr
    for forbidden in ("--override-opt-param-scheduler", "--reset-opt-param-scheduler-progress", "--reset-train-dataloader-progress", "--no-load-rng", "--ckpt-step"):
        assert forbidden not in p2_res.stdout

    cma_tr = run_launcher({"RECIPE": "B", "STAGE": "cma", "MODE": "transition"})
    assert cma_tr.returncode == 0 and "--override-opt-param-scheduler" in cma_tr.stdout and "--ckpt-step 142500" in cma_tr.stdout
    cma_res = run_launcher({"RECIPE": "B", "STAGE": "cma", "MODE": "resume"})
    assert cma_res.returncode == 0 and "--override-opt-param-scheduler" not in cma_res.stdout and "--ckpt-step" not in cma_res.stdout

    # 3. G1 allowlist, octal & bypass rejections (reproducing EVERY bypass Astra flagged!)
    assert run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "transition", "CKPT_STEP": "49273"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "transition", "CKPT_STEP": "049273"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "GLOBAL_BATCH": "03000"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--empty-unused-memory-level=3"]).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "t*16|t*12"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "Et*020|t*12L"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "Et*16t|t*12L"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "Et*16|t*12L|"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "Et*16|t*12L\nfoo"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--global-batch-size=192"]).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--lr=0.01"]).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--train-data-path", "/mock"]).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "NODE_RANK": "8"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": ""}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "GLOBAL_BATCH": "192"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "NNODES": "9"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "NNODES": "8", "MASTER_ADDR": "127.0.0.1"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "PP_LAYOUT": "Et*15|t*12L"}).returncode != 0
    # Whitelisted diagnostic flags (both space & = forms) MUST pass!
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--seed=42", "--log-memory-to-tensorboard"]).returncode == 0

    # 4. G1 NEW P0 completed-stage & integrity-verified lifecycle guards (CHECK_CKPT_LIFECYCLE=1)
    lc_run = tmp_path / "lc_run"
    p1_ckpt = lc_run / "ckpt_p1"
    _make_fake_ckpt(p1_ckpt, 49273)
    (p1_ckpt / "latest_checkpointed_iteration.txt").write_text("49273\n", encoding="utf-8")

    # 4a. Completed Recipe C P1 resume at VERIFIED 49273 MUST exit 0 cleanly WITHOUT launching!
    c_done = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert c_done.returncode == 0, c_done.stderr
    assert "verified complete at step 49273" in c_done.stdout and "pretrain_gpt.py" not in c_done.stdout

    # 4b. Extending C(49273) -> B(55631) via MODE=resume MUST succeed and emit torchrun command!
    c_to_b = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert c_to_b.returncode == 0 and "pretrain_gpt.py" in c_to_b.stdout and "--exit-interval 55631" in c_to_b.stdout

    # 4c. Fresh P1 rejected when ONLY non_persistent tracker exists OR when external LOAD_PATH is set!
    np_run = tmp_path / "np_run"
    (np_run / "ckpt_p1" / "non_persistent").mkdir(parents=True)
    (np_run / "ckpt_p1" / "non_persistent" / "latest_checkpointed_iteration.txt").write_text("500\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": np_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "CHECK_CKPT_LIFECYCLE": "1"}).returncode != 0
    assert run_launcher({"RUN_DIR": (tmp_path / "fresh_ext").as_posix(), "LOAD_PATH": p1_ckpt.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "CHECK_CKPT_LIFECYCLE": "1"}).returncode != 0

    # 4d. Duplicate P2 transition into already-populated ckpt_p2_C MUST be rejected!
    (lc_run / "ckpt_p2_C").mkdir(parents=True)
    (lc_run / "ckpt_p2_C" / "latest_checkpointed_iteration.txt").write_text("60000\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "transition", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0

    # 4e. Tracker saying 129000 WITHOUT real verified iter_0129000 MUST FAIL CLOSED (never falsely declare complete!)
    (lc_run / "ckpt_p2_C" / "latest_checkpointed_iteration.txt").write_text("129000\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0

    # 4f. Once real verified iter_0129000 exists, P2 resume exits 0 cleanly without relaunch!
    _make_fake_ckpt(lc_run / "ckpt_p2_C", 129000)
    p2_done = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert p2_done.returncode == 0, p2_done.stderr
    assert "verified complete at CMA entry step 129000" in p2_done.stdout and "pretrain_gpt.py" not in p2_done.stdout

    # 4g. Malformed tracker content (including split-newline "129\n000") MUST fail closed!
    (lc_run / "ckpt_p2_C" / "latest_checkpointed_iteration.txt").write_text("not_a_step\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0
    (lc_run / "ckpt_p2_C" / "latest_checkpointed_iteration.txt").write_text("129\n000\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0

    # 4h. FlashAttention-2 default (--attention-backend flash + strict NVTE_FLASH_ATTN_V4=0) & BF16 max_inflight guards!
    fa2_def = run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"})
    assert fa2_def.returncode == 0, fa2_def.stderr
    assert "ATTN=flash" in fa2_def.stdout and "NVTE_FLASH_ATTN_V4=0" in fa2_def.stdout
    assert "--attention-backend flash" in fa2_def.stdout
    assert "PURO_BF16_COMM_MAX_INFLIGHT=2" in fa2_def.stdout
    # Inherited NVTE_FLASH_ATTN_V4=1 MUST be forcibly overridden to 0 in flash mode (blocks beta FA4 sm_120 IMA!)
    fa2_override = run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "NVTE_FLASH_ATTN_V4": "1"})
    assert fa2_override.returncode == 0, fa2_override.stderr
    assert "ATTN=flash" in fa2_override.stdout and "NVTE_FLASH_ATTN_V4=0" in fa2_override.stdout
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "ATTENTION_BACKEND": "bogus"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_BF16_COMM_MAX_INFLIGHT": "0"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_BF16_COMM_MAX_INFLIGHT": "abc"}).returncode != 0
    # Trailing pipe / newline in PP_LAYOUT must also be rejected!
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_SIZE": "2", "PP_LAYOUT": "Et*16|t*12L|"}).returncode != 0

    # 5. Exact schedule parity + repo hygiene
    sh = LAUNCHER.read_text(encoding="utf-8")
    rpb = 1e9 / lrs.SEQ_LEN
    for key, sched in {
        "A": lrs.compute_schedule("A", 107_271_876, int(round(560.0 * rpb))),
        "B": lrs.compute_schedule("B", int(round(350.0 * rpb)), int(round(576.55 * rpb))),
        "C": lrs.compute_schedule("C", int(round(310.0 * rpb)), int(round(530.0 * rpb))),
    }.items():
        blk = re.search(rf"\n  {key}\)(.*?)\n    ;;", sh, flags=re.S).group(1)
        vals = dict(re.findall(r"([A-Z0-9_]+)=\"?([^\s\"]+)\"?", blk))
        assert int(vals["P1_STEPS"]) == sched.p1_steps
        assert int(vals["P1_SAMPLES"]) == sched.p1_samples
        assert int(vals["P2_SAMPLES"]) == sched.p2_samples
        assert int(vals["TOTAL_STEPS"]) == sched.total_steps
        assert int(vals["TOTAL_SAMPLES"]) == sched.total_samples
        assert int(vals["CMA_ENTRY_STEP"]) == sched.cma_entry_global_step
        assert abs(float(vals["P1_TERM_LR"]) - sched.p1_terminal_lr) < 1e-11
        assert abs(float(vals["CMA_CONST_LR"]) - sched.cma_constant_lr) < 1e-11
    # Hygiene: ensure no hardcoded public IPv4 addresses or user home directories leak into launcher
    assert not re.search(r"(?<!127\.0\.0\.)\b(?:10|101|172|192)\.\d+\.\d+\.\d+\b", sh)
    assert "/home/" not in sh
    assert "http://" not in sh and "https://" not in sh


def test_bf16_comm_patch_2slot_pipeline_invariants():
    patch_txt = (REPO_ROOT / "patches" / "fast_moe_puro_megatron.patch").read_text(encoding="utf-8")
    for marker in (
        "_PURO_BF16_INFLIGHT",
        "PURO_BF16_COMM_MAX_INFLIGHT",
        "_puro_drain_bf16_comm",
        "_puro_bf16_early_finished",
        "BucketGroup.reset() called with unfinished grad_reduce_handle or BF16 comm state",
    ):
        assert marker in patch_txt, f"Missing expected 2-slot BF16 comm marker: {marker}"

    # Simulate the exact 2-slot pipelined drain state machine over 6 bucket groups
    from collections import deque
    inflight = deque()
    live_bufs = 0
    peak_live_bufs = 0

    class FakeWork:
        def __init__(self):
            self.waited = False
        def wait(self):
            self.waited = True

    class FakeBucket:
        def __init__(self, val):
            self.grad_data = [float(val)]
            self._puro_bf16_comm_buf = None

    class FakeGroup:
        def __init__(self, idx):
            self.buckets = [FakeBucket(idx + 1)]
            self.grad_reduce_handle = None
            self._puro_bf16_early_finished = False
            self.param_gather_dispatched = True
        def drain(self, early=False):
            nonlocal live_bufs
            assert self.grad_reduce_handle is not None
            self.grad_reduce_handle.wait()
            self.grad_reduce_handle = None
            if self in inflight:
                inflight.remove(self)
            for b in self.buckets:
                if b._puro_bf16_comm_buf is not None:
                    b.grad_data[0] = b._puro_bf16_comm_buf[0]
                    b._puro_bf16_comm_buf = None
                    live_bufs -= 1
            if early:
                self._puro_bf16_early_finished = True
        def start(self, max_inflight=2):
            nonlocal live_bufs, peak_live_bufs
            assert self.grad_reduce_handle is None and not self._puro_bf16_early_finished
            while len(inflight) > max_inflight - 1:
                inflight.popleft().drain(early=True)
            for b in self.buckets:
                b._puro_bf16_comm_buf = [b.grad_data[0] * 2.0]  # simulated all_reduce
                live_bufs += 1
            peak_live_bufs = max(peak_live_bufs, live_bufs)
            self.grad_reduce_handle = FakeWork()
            inflight.append(self)
        def finish(self):
            self.param_gather_dispatched = False
            if self._puro_bf16_early_finished:
                assert self.grad_reduce_handle is None
                self._puro_bf16_early_finished = False
                return
            self.drain(early=False)
        def reset(self):
            assert self.grad_reduce_handle is None and not self._puro_bf16_early_finished

    groups = [FakeGroup(i) for i in range(6)]
    for g in groups:
        g.start(max_inflight=2)
    assert peak_live_bufs == 2
    for g in groups:
        g.finish()
    assert live_bufs == 0 and len(inflight) == 0
    for i, g in enumerate(groups):
        assert g.buckets[0].grad_data[0] == 2.0 * (i + 1)
        assert not g.param_gather_dispatched
        g.reset()
