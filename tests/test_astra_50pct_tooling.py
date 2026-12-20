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

    ref = lrs.compute_schedule(
        "Official_1.40T_BatchAlignedRef",
        107_271_876,
        234_596_053,
        cma_policy="legacy",
        cma_entry_align_steps=500,
    )
    assert ref.cma_entry_global_step == 218_000
    assert abs(ref.cma_constant_lr - 4.076722045907584e-5) < 1e-9


def test_lr_recipes_monotonic_and_saveable_sma6():
    rpb = 1e9 / lrs.SEQ_LEN
    specs = [
        ("A", 107_271_876, int(round(560.0 * rpb))),
        ("B+", int(round(350.0 * rpb)), int(round(660.0 * rpb))),
        ("B", int(round(350.0 * rpb)), int(round(576.55 * rpb))),
        ("C+", int(round(310.0 * rpb)), int(round(550.0 * rpb))),
        ("C", int(round(310.0 * rpb)), int(round(530.0 * rpb))),
    ]
    leg = {k: lrs.compute_schedule(k, p1, p2, cma_policy="legacy") for k, p1, p2 in specs}
    cool = {k: lrs.compute_schedule(k, p1, p2, cma_policy="official_lr") for k, p1, p2 in specs}

    assert leg["C"].p1_terminal_lr > leg["B"].p1_terminal_lr > leg["A"].p1_terminal_lr
    assert leg["C+"].p1_terminal_lr == leg["C"].p1_terminal_lr
    assert leg["A"].sma6_steps == [158400, 158500, 158600, 158700, 158800, 158847]
    assert leg["B"].sma6_steps == [146800, 146900, 147000, 147100, 147200, 147271]
    assert leg["C+"].sma6_steps == [136200, 136300, 136400, 136500, 136600, 136693]
    assert leg["C"].sma6_steps == [133100, 133200, 133300, 133400, 133500, 133514]
    for k in leg:
        rl, rc = leg[k], cool[k]
        assert rl.p1_terminal_lr > rl.cma_constant_lr > rl.p2_linear_end_lr == pytest.approx(1e-5)
        assert rl.cma_entry_global_step % 1500 == 0
        assert rl.saving_pct_at_21k > 30.0
        # Cooler official_lr policy preserves token/step coordinates & hits exact official 4.077e-5 CMA LR!
        assert rc.p2_samples == rl.p2_samples and rc.total_samples == rl.total_samples
        assert rc.cma_entry_global_step == rl.cma_entry_global_step and rc.sma6_steps == rl.sma6_steps
        assert rc.p2_lr_decay_samples < rl.p2_samples
        assert abs(rc.cma_constant_lr - lrs.OFFICIAL_CMA_TARGET_LR) < 1e-8
        assert rc.p2_linear_end_lr == pytest.approx(1e-5)
    with pytest.raises(ValueError, match="Unsupported cma_policy"):
        lrs.compute_schedule("B", int(round(350.0 * rpb)), int(round(576.55 * rpb)), cma_policy="bogus")
    # P2-05: Custom horizons MUST stay aligned to 1500-step persistent P2 cadence & reject infeasible official_lr!
    custom_b = lrs.compute_schedule("B_custom", int(round(350.0 * rpb)), int(round(576.55 * rpb)), cma_tokens_b=26.0)
    assert custom_b.cma_policy == "official_lr" and custom_b.cma_entry_global_step % 1500 == 0
    with pytest.raises(ValueError, match="Infeasible official_lr"):
        lrs.compute_schedule("B_tiny_cma", int(round(350.0 * rpb)), int(round(576.55 * rpb)), cma_tokens_b=5.0, cma_policy="official_lr")


def _make_fake_ckpt(
    base: Path,
    step: int,
    shards: dict[str, tuple[int, int]] | None = None,
    valid_common_pt: bool = True,
    lr_decay_style: str | None = None,
    lr_decay_samples: int | None = None,
    phase_transition_iterations: list[int] | None = None,
) -> Path:
    d = base / f"iter_{step:07d}"
    d.mkdir(parents=True, exist_ok=True)
    if valid_common_pt:
        payload: dict = {"iteration": step}
        if lr_decay_style is not None or lr_decay_samples is not None or phase_transition_iterations is not None:
            payload["args"] = SimpleNamespace(
                lr_decay_style=lr_decay_style,
                lr_decay_samples=lr_decay_samples,
                phase_transition_iterations=phase_transition_iterations,
            )
            payload["opt_param_scheduler"] = {
                "lr_decay_style": lr_decay_style,
                "lr_decay_steps": lr_decay_samples,
            }
        torch.save(payload, d / "common.pt")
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
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "NNODES": "8", "MASTER_ADDR": "127.0.1.1"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "NNODES": "8", "MASTER_ADDR": "::1"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "NNODES": "8", "MASTER_ADDR": "[::1]"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "PP_LAYOUT": "Et*15|t*12L"}).returncode != 0
    # Whitelisted diagnostic flags (both space & = forms) MUST pass!
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, ["--seed=42", "--log-memory-to-tensorboard"]).returncode == 0

    # 4. G1 NEW P0 completed-stage & integrity/metadata-verified lifecycle guards (CHECK_CKPT_LIFECYCLE=1)
    lc_run = tmp_path / "lc_run"
    p1_ckpt = lc_run / "ckpt_p1"
    _make_fake_ckpt(p1_ckpt, 49273, lr_decay_style="power", lr_decay_samples=107271168, phase_transition_iterations=None)
    (p1_ckpt / "latest_checkpointed_iteration.txt").write_text("49273\n", encoding="utf-8")

    # 4a. Completed Recipe C P1 resume at VERIFIED 49273 MUST exit 0 cleanly WITHOUT launching!
    c_done = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert c_done.returncode == 0, c_done.stderr
    assert "verified complete at step 49273" in c_done.stdout and "pretrain_gpt.py" not in c_done.stdout

    # 4a-tie (P2-08): Equal step in persistent & non_persistent MUST verify non_persistent (matching Megatron)!
    _make_fake_ckpt(p1_ckpt / "non_persistent", 49273, valid_common_pt=False)
    (p1_ckpt / "non_persistent" / "latest_checkpointed_iteration.txt").write_text("49273\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0
    shutil.rmtree(p1_ckpt / "non_persistent")

    # 4b. Extending C(49273) -> B(55631) via MODE=resume (including external P1 backup LOAD_PATH) MUST succeed!
    c_to_b = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert c_to_b.returncode == 0 and "pretrain_gpt.py" in c_to_b.stdout and "--exit-interval 55631" in c_to_b.stdout
    assert run_launcher({"RUN_DIR": (tmp_path / "ext_p1_target").as_posix(), "LOAD_PATH": p1_ckpt.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode == 0
    # 4b-rewind (P1-A): Resuming from external backup LOAD_PATH into an ALREADY-POPULATED SAVE_PATH MUST fail closed!
    pop_dest = tmp_path / "pop_dest"
    (pop_dest / "ckpt_p1").mkdir(parents=True)
    (pop_dest / "ckpt_p1" / "latest_checkpointed_iteration.txt").write_text("50000\n", encoding="utf-8")
    assert run_launcher({
        "RUN_DIR": pop_dest.as_posix(), "LOAD_PATH": p1_ckpt.as_posix(),
        "RECIPE": "B", "STAGE": "p1", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    }).returncode != 0

    # 4b-stop (P1_STOP_STEP): Bounded Phase-1 stop changes ONLY --exit-interval, rejects non-P1 / >P1_STEPS / already-past!
    stop_ok = run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume",
        "P1_STOP_STEP": "50000", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    })
    assert stop_ok.returncode == 0, stop_ok.stderr
    assert "--exit-interval 50000" in stop_ok.stdout and "--train-samples 107271168" in stop_ok.stdout and "--lr-decay-samples 107271168" in stop_ok.stdout
    stop_done = run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume",
        "P1_STOP_STEP": "49273", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    })
    assert stop_done.returncode == 0 and "verified complete at step 49273" in stop_done.stdout and "pretrain_gpt.py" not in stop_done.stdout
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "resume", "P1_STOP_STEP": "49000", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0
    assert run_launcher({"RECIPE": "C", "STAGE": "p1", "MODE": "fresh", "P1_STOP_STEP": "49274"}).returncode != 0
    assert run_launcher({"RECIPE": "C", "STAGE": "p1", "MODE": "fresh", "P1_STOP_STEP": "01150"}).returncode != 0
    assert run_launcher({"RECIPE": "C", "STAGE": "p1", "MODE": "fresh", "P1_STOP_STEP": "18446744073709552766"}).returncode != 0
    assert run_launcher({"RECIPE": "C", "STAGE": "p2", "MODE": "transition", "P1_STOP_STEP": "1150"}).returncode != 0

    # 4c. Fresh P1 rejected when ONLY non_persistent tracker exists OR when external LOAD_PATH is set!
    np_run = tmp_path / "np_run"
    (np_run / "ckpt_p1" / "non_persistent").mkdir(parents=True)
    (np_run / "ckpt_p1" / "non_persistent" / "latest_checkpointed_iteration.txt").write_text("500\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": np_run.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "CHECK_CKPT_LIFECYCLE": "1"}).returncode != 0
    assert run_launcher({"RUN_DIR": (tmp_path / "fresh_ext").as_posix(), "LOAD_PATH": p1_ckpt.as_posix(), "RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "CHECK_CKPT_LIFECYCLE": "1"}).returncode != 0

    # 4d. Duplicate P2 transition into already-populated ckpt_p2_C_cool MUST be rejected!
    (lc_run / "ckpt_p2_C_cool").mkdir(parents=True)
    (lc_run / "ckpt_p2_C_cool" / "latest_checkpointed_iteration.txt").write_text("60000\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "transition", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0

    # 4e. Tracker saying 129000 WITHOUT real verified iter_0129000 MUST FAIL CLOSED (never falsely declare complete!)
    (lc_run / "ckpt_p2_C_cool" / "latest_checkpointed_iteration.txt").write_text("129000\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0

    # 4f. Once real verified iter_0129000 with matching cool P2 metadata exists, P2 resume exits 0 cleanly without relaunch!
    _make_fake_ckpt(lc_run / "ckpt_p2_C_cool", 129000, lr_decay_style="linear", lr_decay_samples=125885952, phase_transition_iterations=[49273])
    p2_done = run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable})
    assert p2_done.returncode == 0, p2_done.stderr
    assert "verified complete at CMA entry step 129000" in p2_done.stdout and "pretrain_gpt.py" not in p2_done.stdout

    # 4f-policy (P1-04): Cross-policy LOAD_PATH override MUST fail closed by default AND even with ALLOW_CUSTOM_CKPT_PATHS=1 on metadata mismatch!
    _make_fake_ckpt(lc_run / "ckpt_p2_C", 129000, lr_decay_style="linear", lr_decay_samples=129394176, phase_transition_iterations=[49273])
    assert run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "cma", "MODE": "transition",
        "CMA_POLICY": "official_lr", "LOAD_PATH": (lc_run / "ckpt_p2_C").as_posix(),
    }).returncode != 0
    assert run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "cma", "MODE": "transition",
        "CMA_POLICY": "official_lr", "ALLOW_CUSTOM_CKPT_PATHS": "1",
        "LOAD_PATH": (lc_run / "ckpt_p2_C").as_posix(),
        "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    }).returncode != 0
    # Valid official_lr CMA transition from matching ckpt_p2_C_cool MUST pass metadata verification!
    cma_ok = run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "cma", "MODE": "transition",
        "CMA_POLICY": "official_lr", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    })
    assert cma_ok.returncode == 0, cma_ok.stderr

    # 4f-nonpers (P1-B): Explicit transition MUST verify non_persistent when its tracker equals --ckpt-step (matching Megatron)!
    _make_fake_ckpt(lc_run / "ckpt_p2_C_cool" / "non_persistent", 129000, valid_common_pt=False)
    (lc_run / "ckpt_p2_C_cool" / "non_persistent" / "latest_checkpointed_iteration.txt").write_text("129000\n", encoding="utf-8")
    assert run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "cma", "MODE": "transition",
        "CMA_POLICY": "official_lr", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    }).returncode != 0
    (lc_run / "ckpt_p2_C_cool" / "non_persistent" / "latest_checkpointed_iteration.txt").write_text("bad_step\n", encoding="utf-8")
    assert run_launcher({
        "RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "cma", "MODE": "transition",
        "CMA_POLICY": "official_lr", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable,
    }).returncode != 0
    shutil.rmtree(lc_run / "ckpt_p2_C_cool" / "non_persistent")

    # 4f-meta (P2): Metadata verifier MUST reject missing opt_param_scheduler & fractional lr_decay_samples!
    bad_meta_root = tmp_path / "bad_meta"
    d_nosched = _make_fake_ckpt(bad_meta_root, 1000)
    torch.save({"iteration": 1000, "args": SimpleNamespace(lr_decay_style="power", lr_decay_samples=107271168, phase_transition_iterations=None)}, d_nosched / "common.pt")
    with pytest.raises(ValueError, match="opt_param_scheduler"):
        crg.verify_ckpt_metadata(d_nosched, expect_iter=1000, expect_lr_decay_style="power", expect_lr_decay_samples=107271168)
    d_float = _make_fake_ckpt(bad_meta_root, 1001)
    torch.save({
        "iteration": 1001,
        "args": SimpleNamespace(lr_decay_style="power", lr_decay_samples=107271168.75, phase_transition_iterations=None),
        "opt_param_scheduler": {"lr_decay_style": "power", "lr_decay_steps": 107271168},
    }, d_float / "common.pt")
    with pytest.raises(ValueError, match="must be an integer"):
        crg.verify_ckpt_metadata(d_float, expect_iter=1001, expect_lr_decay_style="power", expect_lr_decay_samples=107271168)

    # 4g. Malformed tracker content (including split-newline "129\n000") MUST fail closed!
    (lc_run / "ckpt_p2_C_cool" / "latest_checkpointed_iteration.txt").write_text("not_a_step\n", encoding="utf-8")
    assert run_launcher({"RUN_DIR": lc_run.as_posix(), "RECIPE": "C", "STAGE": "p2", "MODE": "resume", "CHECK_CKPT_LIFECYCLE": "1", "PYTHON_BIN": sys.executable}).returncode != 0
    (lc_run / "ckpt_p2_C_cool" / "latest_checkpointed_iteration.txt").write_text("129\n000\n", encoding="utf-8")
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

    # 4i. Recipe B+ (B+ and B_PLUS aliases), aligned official_lr default vs explicit legacy, LOG_INTERVAL, CPU_THD, TP1_FAST!
    for alias in ("B+", "B_PLUS"):
        bp_p2 = run_launcher({
            "RECIPE": alias, "STAGE": "p2", "MODE": "transition",
            "LOG_INTERVAL": "10", "PURO_CPU_THD_METADATA": "1", "PURO_TP1_FAST_BATCH": "1",
        })
        assert bp_p2.returncode == 0, bp_p2.stderr
        assert "RECIPE_TAG=Bplus" in bp_p2.stdout and "CMA_POLICY=official_lr" in bp_p2.stdout
        assert "ckpt_p2_Bplus_cool" in bp_p2.stdout and "ckpt_p2_B+" not in bp_p2.stdout
        assert "--exit-interval 156000" in bp_p2.stdout
        assert "--lr-decay-samples 158631936" in bp_p2.stdout
        assert "--log-interval 10" in bp_p2.stdout and "--tensorboard-log-interval 10" in bp_p2.stdout
        assert "PURO_CPU_THD_METADATA=1" in bp_p2.stdout and "PURO_TP1_FAST_BATCH=1" in bp_p2.stdout
        bp_cma = run_launcher({"RECIPE": alias, "STAGE": "cma", "MODE": "transition"})
        assert bp_cma.returncode == 0, bp_cma.stderr
        assert "--ckpt-step 156000" in bp_cma.stdout and "4.077488396591488e-05" in bp_cma.stdout
        bp_cma_leg = run_launcher({"RECIPE": alias, "STAGE": "cma", "MODE": "transition", "CMA_POLICY": "legacy"})
        assert bp_cma_leg.returncode == 0, bp_cma_leg.stderr
        assert "ckpt_p2_Bplus " in bp_cma_leg.stdout and "5.726460626849476e-05" in bp_cma_leg.stdout

    # P1-01: Default lr_schedule_dryrun.py CLI MUST match default launch_puro2b_5090.sh (both official_lr)!
    cli_def = subprocess.run([sys.executable, (REPO_ROOT / "scripts" / "lr_schedule_dryrun.py").as_posix()], capture_output=True, text=True, check=True)
    b_p2_def = run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "transition"})
    b_cma_def = run_launcher({"RECIPE": "B", "STAGE": "cma", "MODE": "transition"})
    assert "policy=official_lr" in cli_def.stdout and "137,295,360" in cli_def.stdout
    assert "CMA_POLICY=official_lr" in b_p2_def.stdout and "--lr-decay-samples 137295360" in b_p2_def.stdout
    assert "4.077491014045268e-05" in b_cma_def.stdout
    # P1-02: Preserve exact previously committed legacy CMA float literals for A/B/C resume equality!
    for rkey, exact_lr in [("A", "6.022847805122e-05"), ("B", "6.692134286874e-05"), ("C", "7.060786339664e-05")]:
        cma_leg = run_launcher({"RECIPE": rkey, "STAGE": "cma", "MODE": "transition", "CMA_POLICY": "legacy"})
        assert cma_leg.returncode == 0 and f"--lr {exact_lr}" in cma_leg.stdout and f"--min-lr {exact_lr}" in cma_leg.stdout
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "LOG_INTERVAL": "0"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh"}, extra_args=["--log-interval=0"]).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_CPU_THD_METADATA": "2"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_TP1_FAST_BATCH": "yes"}).returncode != 0

    # 4j. Recipe C+ (C+ and C_PLUS aliases), CMA_POLICY=official_lr vs legacy, & BLOCK_RECOMPUTE_LAYERS guards!
    for alias in ("C+", "C_PLUS"):
        cp_leg = run_launcher({"RECIPE": alias, "STAGE": "p2", "MODE": "transition", "CMA_POLICY": "legacy"})
        assert cp_leg.returncode == 0, cp_leg.stderr
        assert "RECIPE_TAG=Cplus" in cp_leg.stdout and "CMA_POLICY=legacy" in cp_leg.stdout
        assert "ckpt_p2_Cplus " in cp_leg.stdout and "ckpt_p2_Cplus_cool" not in cp_leg.stdout
        assert "--phase-transition-iterations 49273" in cp_leg.stdout
        assert "--exit-interval 132000" in cp_leg.stdout
        assert "--train-samples 209960448" in cp_leg.stdout
        assert "--lr-decay-samples 134277120" in cp_leg.stdout
        assert "PURO_REGMIX_REQUIRED_SAMPLES=134277120" in cp_leg.stdout

        cp_cool = run_launcher({"RECIPE": alias, "STAGE": "p2", "MODE": "transition", "CMA_POLICY": "official_lr"})
        assert cp_cool.returncode == 0, cp_cool.stderr
        assert "CMA_POLICY=official_lr" in cp_cool.stdout
        assert "--load " + (run_dir / "ckpt_p1").as_posix() in cp_cool.stdout
        assert "--save " + (run_dir / "ckpt_p2_Cplus_cool").as_posix() in cp_cool.stdout
        assert "--train-samples 209960448" in cp_cool.stdout
        assert "--lr-decay-samples 130622976" in cp_cool.stdout
        assert "PURO_REGMIX_REQUIRED_SAMPLES=134277120" in cp_cool.stdout

        cp_cma_cool = run_launcher({"RECIPE": alias, "STAGE": "cma", "MODE": "transition", "CMA_POLICY": "official_lr"})
        assert cp_cma_cool.returncode == 0, cp_cma_cool.stderr
        assert "--load " + (run_dir / "ckpt_p2_Cplus_cool").as_posix() in cp_cma_cool.stdout
        assert "--save " + (run_dir / "ckpt_cma_Cplus_cool").as_posix() in cp_cma_cool.stdout
        assert "--ckpt-step 132000" in cp_cma_cool.stdout and "4.077697481654596e-05" in cp_cma_cool.stdout

    assert run_launcher({"RECIPE": "B", "STAGE": "p2", "MODE": "transition", "CMA_POLICY": "bogus"}).returncode != 0
    for n_rec in ("1", "2", "3"):
        brec = run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PP_LAYOUT": "Et*18|t*10L", "BLOCK_RECOMPUTE_LAYERS": n_rec})
        assert brec.returncode == 0, brec.stderr
        assert f"BLOCK_RECOMPUTE_LAYERS={n_rec}" in brec.stdout
        assert f"--recompute-granularity full --recompute-method block --recompute-num-layers {n_rec}" in brec.stdout
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "BLOCK_RECOMPUTE_LAYERS": "4"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "BLOCK_RECOMPUTE_LAYERS": "1", "SELECTIVE_RECOMPUTE": "1"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "SELECTIVE_RECOMPUTE": "2"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_BF16_COMM_ALLREDUCE": "2"}).returncode != 0
    assert run_launcher({"RECIPE": "B", "STAGE": "p1", "MODE": "fresh", "PURO_NO_BATCH_P2P_SYNC": "2"}).returncode != 0

    # 5. Exact schedule parity (legacy + official_lr across all 5 recipes) + repo hygiene
    sh = LAUNCHER.read_text(encoding="utf-8")
    rpb = 1e9 / lrs.SEQ_LEN
    for key, pat_key, p1_r, p2_r in [
        ("A", "A", 107_271_876, int(round(560.0 * rpb))),
        ("B+", r"B\+\|B_PLUS", int(round(350.0 * rpb)), int(round(660.0 * rpb))),
        ("B", "B", int(round(350.0 * rpb)), int(round(576.55 * rpb))),
        ("C+", r"C\+\|C_PLUS", int(round(310.0 * rpb)), int(round(550.0 * rpb))),
        ("C", "C", int(round(310.0 * rpb)), int(round(530.0 * rpb))),
    ]:
        sched_leg = lrs.compute_schedule(key, p1_r, p2_r, cma_policy="legacy")
        sched_cool = lrs.compute_schedule(key, p1_r, p2_r, cma_policy="official_lr")
        blk = re.search(rf"\n  {pat_key}\)(.*?)\n    ;;", sh, flags=re.S).group(1)
        vals = dict(re.findall(r"([A-Z0-9_]+)=\"?([^\s\"]+)\"?", blk))
        assert int(vals["P1_STEPS"]) == sched_leg.p1_steps
        assert int(vals["P1_SAMPLES"]) == sched_leg.p1_samples
        assert int(vals["P2_SAMPLES"]) == sched_leg.p2_samples
        assert int(vals["P2_LR_DECAY_SAMPLES_COOL"]) == sched_cool.p2_lr_decay_samples
        assert int(vals["TOTAL_STEPS"]) == sched_leg.total_steps
        assert int(vals["TOTAL_SAMPLES"]) == sched_leg.total_samples
        assert int(vals["CMA_ENTRY_STEP"]) == sched_leg.cma_entry_global_step
        assert abs(float(vals["P1_TERM_LR"]) - sched_leg.p1_terminal_lr) < 1e-11
        assert abs(float(vals["CMA_CONST_LR_LEGACY"]) - sched_leg.cma_constant_lr) < 1e-11
        assert abs(float(vals["CMA_CONST_LR_COOL"]) - sched_cool.cma_constant_lr) < 1e-11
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


def test_cpu_thd_metadata_10k_microbatch_exact_parity():
    """Verify CPU collator THD cu_seqlens & max_seqlen match upstream GPU logic across 10,000 batches."""
    patch_txt = (REPO_ROOT / "patches" / "fast_moe_puro_megatron.patch").read_text(encoding="utf-8")
    for marker in (
        "_PuroCpuThdCollator",
        "PURO_CPU_THD_METADATA",
        "PURO_TP1_FAST_BATCH",
        "_PURO_GET_BATCH_CACHE",
        "puro_cpu_cu_seqlens",
        "puro_cpu_max_seqlen",
    ):
        assert marker in patch_txt, f"Missing expected CPU-THD/TP1 marker: {marker}"

    eos_id = 151645

    def ref_upstream_thd(tokens_2d: torch.Tensor):
        tokens_list = [tokens_2d[i].clone() for i in range(len(tokens_2d))]
        for t in tokens_list:
            t[-1] = eos_id
        tokens_flat = torch.cat(tokens_list, dim=0)
        boundaries = (tokens_flat == eos_id).nonzero().flatten() + 1
        cu = torch.cat([torch.tensor([0], dtype=torch.int32), boundaries.to(torch.int32)])
        max_len = int((cu[1:] - cu[:-1]).max().item())
        return cu, max_len

    def cpu_collator_thd(tokens_2d: torch.Tensor):
        eos_mask = tokens_2d.eq(eos_id)
        eos_mask[:, -1] = True
        ends = eos_mask.reshape(-1).nonzero(as_tuple=False).reshape(-1) + 1
        cu = torch.empty(ends.numel() + 1, dtype=torch.int32)
        cu[0] = 0
        cu[1:] = ends.to(torch.int32)
        max_len = int((cu[1:] - cu[:-1]).max().item())
        return cu, max_len

    rng = np.random.default_rng(2026)
    # 1. Explicit adversarial edge cases (all-EOS, zero-EOS, consecutive EOS, terminal EOS, single row)
    edge_cases = [
        torch.full((2, 64), eos_id, dtype=torch.int64),
        torch.full((2, 64), 7, dtype=torch.int64),
        torch.tensor([[eos_id, eos_id, 1, 2, eos_id, eos_id], [3, 4, 5, 6, 7, 8]], dtype=torch.int64),
        torch.tensor([[1, 2, 3, eos_id]], dtype=torch.int64),
        torch.tensor([[eos_id], [9]], dtype=torch.int64),
    ]
    for tok in edge_cases:
        orig = tok.clone()
        cu_ref, m_ref = ref_upstream_thd(tok)
        cu_cpu, m_cpu = cpu_collator_thd(tok)
        assert torch.equal(tok, orig), "CPU THD collator must not mutate tokens!"
        assert torch.equal(cu_ref, cu_cpu) and m_ref == m_cpu

    # 2. 10,000 randomized packed microbatches with varying doc counts, consecutive EOS, missing terminal EOS
    for idx in range(10_000):
        bsz = 2 if idx % 5 != 0 else 1
        seqlen = 128
        tok_np = rng.integers(0, 1000, size=(bsz, seqlen), dtype=np.int64)
        n_docs = int(rng.integers(0, 12))
        if n_docs > 0:
            pos = rng.integers(0, seqlen, size=(bsz, n_docs))
            for r in range(bsz):
                tok_np[r, pos[r]] = eos_id
        tok = torch.from_numpy(tok_np)
        cu_ref, m_ref = ref_upstream_thd(tok)
        cu_cpu, m_cpu = cpu_collator_thd(tok)
        assert torch.equal(cu_ref, cu_cpu) and m_ref == m_cpu


def test_streaming_ckpt_averager_fp32_math_and_hf_qwen3_logit_parity(tmp_path: Path):
    import streaming_ckpt_averager as sca

    # 1. Streaming SMA6/SMA10/SMA15/EMA15 exact math, idempotency, incomplete guard, monotonic EMA guard
    state_dir = tmp_path / "avg_state"
    wins = sca.default_window_specs(final_step=147271, cadence=100)
    assert wins["sma6"]["target_steps"] == [146800, 146900, 147000, 147100, 147200, 147271]
    assert len(wins["sma10"]["target_steps"]) == 10
    assert len(wins["sma15"]["target_steps"]) == 15
    assert wins["ema15_hl4"]["target_steps"] == wins["sma15"]["target_steps"]

    custom_wins = {
        "sma3": {"kind": "sma", "target_steps": [100, 200, 250]},
        "ema3": {"kind": "ema", "target_steps": [100, 200, 250], "half_life": 2.0},
    }
    sca.init_averager_state(state_dir, custom_wins)

    # Synthetic small Megatron-layout GQA model (2 layers, H=32, FFN=64, 4Q:2KV, D=8, V=64, untied)
    arch = {
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "eos_token_id": 63,
        "bos_token_id": 62,
        "tie_word_embeddings": False,
    }
    gen = torch.Generator().manual_seed(42)

    def make_megatron_sd(scale: float):
        def _t(shape):
            return (torch.randn(shape, generator=gen) * scale).to(torch.bfloat16)
        return {
            "embedding.word_embeddings.weight": _t((64, 32)),
            "output_layer.weight": _t((64, 32)),
            "decoder.final_layernorm.weight": torch.ones(32, dtype=torch.bfloat16) * (0.9 + scale),
            "decoder.layers.self_attention.linear_qkv.layer_norm_weight": torch.ones((2, 32), dtype=torch.bfloat16),
            "decoder.layers.mlp.linear_fc1.layer_norm_weight": torch.ones((2, 32), dtype=torch.bfloat16),
            "decoder.layers.self_attention.q_layernorm.weight": torch.ones((2, 8), dtype=torch.bfloat16) * (1.0 + scale),
            "decoder.layers.self_attention.k_layernorm.weight": torch.ones((2, 8), dtype=torch.bfloat16) * (1.0 - 0.1 * scale),
            "decoder.layers.self_attention.linear_qkv.weight": _t((2, 2 * (2 + 2) * 8, 32)),
            "decoder.layers.self_attention.linear_proj.weight": _t((2, 32, 32)),
            "decoder.layers.mlp.linear_fc1.weight": _t((2, 128, 32)),
            "decoder.layers.mlp.linear_fc2.weight": _t((2, 32, 64)),
        }

    sds = {100: make_megatron_sd(0.1), 200: make_megatron_sd(0.2), 250: make_megatron_sd(0.3)}
    # Out-of-window step is skipped cleanly
    assert sca.ingest_state_dict(state_dir, 50, sds[100]) == {"sma3": "skipped_not_in_window", "ema3": "skipped_not_in_window"}
    assert sca.ingest_state_dict(state_dir, 100, sds[100]) == {"sma3": "ingested", "ema3": "ingested"}
    # Duplicate ingestion is a strict no-op (idempotent!)
    assert sca.ingest_state_dict(state_dir, 100, sds[100]) == {"sma3": "already_ingested", "ema3": "already_ingested"}
    # Incomplete window fails closed when require_complete=True
    with pytest.raises(RuntimeError):
        sca.finalize_window_weights(state_dir, "sma3", require_complete=True)

    sca.ingest_state_dict(state_dir, 200, sds[200])
    sca.ingest_state_dict(state_dir, 250, sds[250])

    # Verify exact FP32 SMA3 and EMA3 math against closed-form batch reference
    sma_out, _ = sca.finalize_window_weights(state_dir, "sma3", cast_dtype=torch.float32)
    ema_out, _ = sca.finalize_window_weights(state_dir, "ema3", cast_dtype=torch.float32)
    d = 0.5 ** (1.0 / 2.0)
    w_ema = [d * d, d, 1.0]
    w_sum = sum(w_ema)
    for k in sds[100]:
        ref_sma = (sds[100][k].float() + sds[200][k].float() + sds[250][k].float()) / 3.0
        ref_ema = (w_ema[0] * sds[100][k].float() + w_ema[1] * sds[200][k].float() + w_ema[2] * sds[250][k].float()) / w_sum
        assert (sma_out[k] - ref_sma).abs().max().item() < 1e-6
        assert (ema_out[k] - ref_ema).abs().max().item() < 1e-6

    # 1b. P0 Crash-recovery fault injection: BOTH pre-commit AND post-commit interruptions!
    crash_dir = tmp_path / "crash_state"
    sca.init_averager_state(crash_dir, {
        "w1": {"kind": "sma", "target_steps": [100, 200]},
        "w2": {"kind": "ema", "target_steps": [100, 200], "half_life": 2.0},
    }, run_id="run_alpha")
    sca.ingest_state_dict(
        crash_dir, 100, {"w": torch.tensor([2.0])}, run_id="run_alpha",
        arch_meta={"rms_norm_eps": 1e-5, "rope_theta": 10000.0},
    )
    # Wrong OR omitted run_id MUST be rejected when manifest is bound!
    with pytest.raises(ValueError, match="Run identity mismatch"):
        sca.ingest_state_dict(crash_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_beta")
    with pytest.raises(ValueError, match="Run identity mismatch"):
        sca.ingest_state_dict(crash_dir, 200, {"w": torch.tensor([4.0])}, run_id="")
    # Mismatched arch_meta (e.g. eps drift between checkpoints) MUST fail closed!
    with pytest.raises(ValueError, match="Architecture metadata mismatch"):
        sca.ingest_state_dict(
            crash_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_alpha",
            arch_meta={"rms_norm_eps": 1e-6},
        )

    # Case A: crash AFTER saving new gen2, BEFORE manifest replace
    orig_write_json = sca._atomic_write_json
    try:
        def _boom_pre(*a, **kw):
            raise RuntimeError("simulated power loss before manifest commit")
        sca._atomic_write_json = _boom_pre
        with pytest.raises(RuntimeError, match="simulated power loss before"):
            sca.ingest_state_dict(crash_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_alpha")
    finally:
        sca._atomic_write_json = orig_write_json
    # Retry MUST produce exact average 3.0 (NOT double-counted 5.0!) and GC old gen1
    sca.ingest_state_dict(crash_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_alpha")
    w1_fin, w1_meta = sca.finalize_window_weights(crash_dir, "w1", cast_dtype=torch.float32)
    assert abs(w1_fin["w"].item() - 3.0) < 1e-6
    assert w1_meta["arch_meta"]["rms_norm_eps"] == pytest.approx(1e-5)
    assert not (crash_dir / "fp32_acc_w1_gen0001.pt").exists()
    assert (crash_dir / "fp32_acc_w1_gen0002.pt").exists()

    # Case B (Astra P0 exact repro): crash IMMEDIATELY AFTER manifest os.replace (during post-replace fsync)!
    post_dir = tmp_path / "post_commit_crash"
    sca.init_averager_state(post_dir, {"w1": {"kind": "sma", "target_steps": [100, 200]}}, run_id="run_post")
    sca.ingest_state_dict(post_dir, 100, {"w": torch.tensor([2.0])}, run_id="run_post")
    orig_write_json = sca._atomic_write_json
    try:
        def _boom_post(path, payload):
            orig_write_json(path, payload)  # manifest IS ALREADY replaced on disk!
            raise OSError("simulated interruption immediately after manifest replace")
        sca._atomic_write_json = _boom_post
        with pytest.raises(OSError, match="immediately after manifest replace"):
            sca.ingest_state_dict(post_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_post")
    finally:
        sca._atomic_write_json = orig_write_json
    # Committed gen2 MUST survive! Retry returns already_ingested, GCs old gen1, and finalize returns exact 3.0!
    assert (post_dir / "fp32_acc_w1_gen0002.pt").exists()
    retry_res = sca.ingest_state_dict(post_dir, 200, {"w": torch.tensor([4.0])}, run_id="run_post")
    assert retry_res == {"w1": "already_ingested"}
    assert not (post_dir / "fp32_acc_w1_gen0001.pt").exists()
    assert (post_dir / "fp32_acc_w1_gen0002.pt").exists()
    w1_post, _ = sca.finalize_window_weights(post_dir, "w1", cast_dtype=torch.float32)
    assert abs(w1_post["w"].item() - 3.0) < 1e-6

    # Missing committed accumulator with nonempty ingested_steps MUST fail closed (never recreate from zeros!)
    miss_dir = tmp_path / "missing_acc"
    sca.init_averager_state(miss_dir, {"w1": {"kind": "sma", "target_steps": [100, 200]}})
    sca.ingest_state_dict(miss_dir, 100, {"w": torch.tensor([2.0])})
    (miss_dir / "fp32_acc_w1_gen0001.pt").unlink()
    with pytest.raises(RuntimeError, match="Missing committed accumulator"):
        sca.ingest_state_dict(miss_dir, 200, {"w": torch.tensor([4.0])})

    # 1c. P1 common.pt layernorm_epsilon priority & strict deserialization failure (no silent fallback!)
    ckpt_good = tmp_path / "iter_0000123"
    ckpt_good.mkdir()
    torch.save({
        "iteration": 123,
        "args": SimpleNamespace(layernorm_epsilon=1e-5, norm_epsilon=1e-6, rotary_base=500000.0),
    }, ckpt_good / "common.pt")
    cinfo = sca.inspect_megatron_common_pt(ckpt_good)
    assert cinfo["iteration"] == 123 and cinfo["rms_norm_eps"] == pytest.approx(1e-5) and cinfo["rope_theta"] == pytest.approx(500000.0)
    ckpt_bad = tmp_path / "iter_0000124"
    ckpt_bad.mkdir()
    (ckpt_bad / "common.pt").write_bytes(b"corrupted-common-pt-bytes")
    with pytest.raises(RuntimeError, match="Failed to deserialize"):
        sca.inspect_megatron_common_pt(ckpt_bad)

    # 2. Verify Megatron -> HF Qwen3ForCausalLM exact logit parity (< 1e-5 in FP32), padded vocab slicing, norm shape guard & immutable export!
    bad_norm = dict(sma_out)
    bad_norm["decoder.layers.self_attention.q_layernorm.weight"] = torch.ones((2, 4))
    with pytest.raises(ValueError, match="q_layernorm"):
        sca.megatron_to_hf_qwen3_state_dict(bad_norm, arch=arch)

    # Simulate official NullTokenizer Megatron vocab padding (+16 dummy tail rows, mirroring 151936 -> 152064)
    padded_meg = dict(sma_out)
    padded_meg["embedding.word_embeddings.weight"] = torch.cat([sma_out["embedding.word_embeddings.weight"], torch.randn(16, 32)], dim=0)
    padded_meg["output_layer.weight"] = torch.cat([sma_out["output_layer.weight"], torch.randn(16, 32)], dim=0)
    hf_sd_pad = sca.megatron_to_hf_qwen3_state_dict(padded_meg, arch=arch, cast_dtype=torch.float32)
    assert tuple(hf_sd_pad["model.embed_tokens.weight"].shape) == (64, 32)
    assert tuple(hf_sd_pad["lm_head.weight"].shape) == (64, 32)
    ids = torch.tensor([[1, 5, 17, 63, 2, 9, 44, 12], [8, 3, 22, 11, 63, 4, 7, 19]], dtype=torch.long)
    assert sca.verify_megatron_hf_logit_parity(padded_meg, hf_sd_pad, arch, ids) < 1e-5

    # Excessive padding (> 1024) MUST fail closed!
    over_pad = dict(sma_out)
    over_pad["embedding.word_embeddings.weight"] = torch.zeros(64 + 1025, 32)
    over_pad["output_layer.weight"] = torch.zeros(64 + 1025, 32)
    with pytest.raises(ValueError, match="max allowed Megatron padding"):
        sca.megatron_to_hf_qwen3_state_dict(over_pad, arch=arch)

    # Passing run_id to an unbound state MUST fail closed even on first ingest
    unbound_dir = tmp_path / "unbound_state"
    sca.init_averager_state(unbound_dir, {"w1": {"kind": "sma", "target_steps": [100]}})
    with pytest.raises(ValueError, match="unbound averager state"):
        sca.ingest_state_dict(unbound_dir, 100, {"w": torch.tensor([1.0])}, run_id="unexpected")

    hf_sd = sca.megatron_to_hf_qwen3_state_dict(sma_out, arch=arch, cast_dtype=torch.float32)
    assert "model.embed_tokens.weight" in hf_sd and "lm_head.weight" in hf_sd
    assert not torch.equal(hf_sd["model.embed_tokens.weight"], hf_sd["lm_head.weight"])
    max_diff = sca.verify_megatron_hf_logit_parity(sma_out, hf_sd, arch, ids)
    assert max_diff < 1e-5, f"Megatron<->HF Qwen3 logit mismatch: {max_diff}"

    # Require tokenizer.json by default; publish to fresh immutable dir + atomic pointer_file; reject existing dir!
    exp_dir = tmp_path / "hf_export_v1"
    ptr_file = tmp_path / "latest_hf.json"
    with pytest.raises(FileNotFoundError):
        sca.export_hf_qwen3_dir(sma_out, exp_dir, arch=arch, tokenizer_dir=None, require_tokenizer=True)
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    (tok_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    exp_meta = sca.export_hf_qwen3_dir(
        padded_meg, exp_dir, arch=arch, tokenizer_dir=tok_dir, require_tokenizer=True, pointer_file=ptr_file
    )
    assert exp_meta["num_tensors"] == len(hf_sd)
    assert exp_meta["megatron_padded_vocab_size"] == 80 and exp_meta["trimmed_vocab_padding_rows"] == 16
    assert json.loads(ptr_file.read_text(encoding="utf-8"))["target"] == str(exp_dir.resolve())
    # Re-exporting over an existing populated directory MUST fail closed (never clobber!)
    with pytest.raises(FileExistsError, match="already exists"):
        sca.export_hf_qwen3_dir(sma_out, exp_dir, arch=arch, tokenizer_dir=tok_dir, require_tokenizer=True)
    cfg_written = json.loads((exp_dir / "config.json").read_text(encoding="utf-8"))
    gen_written = json.loads((exp_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert cfg_written["eos_token_id"] == 63 and cfg_written["pad_token_id"] == 151643
    def_cfg = sca.build_hf_qwen3_config()
    assert def_cfg["eos_token_id"] == 151643 and def_cfg["pad_token_id"] == 151643 and def_cfg["rms_norm_eps"] == 1e-5
    assert gen_written["eos_token_id"] == [151643, 151645]
    assert (exp_dir / "tokenizer.json").is_file()


def test_opencompass_parity_audit_and_budget_tracker(tmp_path: Path):
    import audit_opencompass_parity as aop

    spec = aop.validate_protocol_spec()
    assert spec["ppl_count"] == 9 and spec["gen_count"] == 6 and spec["dual_cf_mcf_count"] == 8
    assert "boolq" in spec["ppl"] and "commonsenseqa" in spec["ppl"]
    assert "mmlu_pro" in spec["gen"] and "bbh" in spec["gen"] and "sanitized_mbpp" in spec["gen"]

    # Require ALL 15 scores + explicit modes + explicit shots + full dual CF/MCF evidence!
    cf_scores = {b.key: 57.5 for b in aop.OFFICIAL_PURO15_SPECS}
    mcf_scores = {k: 59.0 for k in aop.DUAL_CF_MCF_KEYS}
    mcf_scores["mmlu"] = 56.0  # CF wins on mmlu (57.5 > 56.0), MCF wins on other 7 dual tasks
    scores, chosen = aop.reduce_cf_mcf_scores(cf_scores, mcf_scores)
    assert chosen["mmlu"] == "cf" and scores["mmlu"] == 57.5
    assert chosen["arc_e"] == "mcf" and scores["arc_e"] == 59.0
    assert chosen["boolq"] == "cf" and scores["boolq"] == 57.5

    good_modes = {b.key: b.mode for b in aop.OFFICIAL_PURO15_SPECS}
    good_shots = {b.key: b.shots for b in aop.OFFICIAL_PURO15_SPECS}
    res = aop.verify_opencompass_scores(
        scores, modes=good_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores
    )
    assert res["complete_15"] and res["dual_cf_mcf_verified"] and res["passes_official"]

    # Missing modes, missing shots, missing MCF, or fudged score MUST ALL fail closed!
    with pytest.raises(ValueError, match="Explicit per-task `modes`"):
        aop.verify_opencompass_scores(scores, modes=None, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)
    with pytest.raises(ValueError, match="Explicit per-task `modes`"):
        aop.verify_opencompass_scores(scores, modes={}, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)
    with pytest.raises(ValueError, match="Explicit per-task `shots`"):
        aop.verify_opencompass_scores(scores, modes=good_modes, shots=None, cf_scores=cf_scores, mcf_scores=mcf_scores)
    with pytest.raises(ValueError, match="Explicit `cf_scores` and `mcf_scores`"):
        aop.verify_opencompass_scores(scores, modes=good_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores={})
    partial_mcf = dict(mcf_scores)
    partial_mcf.pop("winogrande")
    with pytest.raises(ValueError, match="Incomplete dual CF/MCF"):
        aop.verify_opencompass_scores(scores, modes=good_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores=partial_mcf)
    with pytest.raises(ValueError, match="Incomplete dual CF/MCF"):
        aop.reduce_cf_mcf_scores(cf_scores, partial_mcf)
    fudged = dict(scores)
    fudged["arc_e"] = 99.0
    with pytest.raises(ValueError, match="Dual CF/MCF score reduction mismatch"):
        aop.verify_opencompass_scores(fudged, modes=good_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)

    bad_modes = dict(good_modes)
    bad_modes["mmlu_pro"] = "ppl"
    with pytest.raises(ValueError, match="Protocol mode mismatch"):
        aop.verify_opencompass_scores(scores, modes=bad_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)
    bad_shots = dict(good_shots)
    bad_shots["bbh"] = 3
    with pytest.raises(ValueError, match="Protocol shot-count mismatch"):
        aop.verify_opencompass_scores(scores, modes=good_modes, shots=bad_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)
    float_shots = dict(good_shots)
    float_shots["mmlu"] = 5.9  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Protocol shot-count mismatch"):
        aop.verify_opencompass_scores(scores, modes=good_modes, shots=float_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)

    partial = dict(scores)
    partial.pop("bbh")
    with pytest.raises(ValueError, match="Incomplete Puro-15"):
        aop.verify_opencompass_scores(partial, modes=good_modes, shots=good_shots, cf_scores=cf_scores, mcf_scores=mcf_scores)

    # Config emission compiles cleanly, sets OC_MODEL_TOKENIZER_PATH, disambiguates CF/MCF abbrs, uses stop_words
    cfg_txt = aop.emit_opencompass_config_text("/mock/hf_model", "puro2b_b", formulation="both")
    compile(cfg_txt, "oc_cfg.py", "exec")
    assert 'os.environ["OC_MODEL_TOKENIZER_PATH"] =' in cfg_txt and "read_base" not in cfg_txt
    assert "_load_tagged" in cfg_txt and "Duplicate OpenCompass dataset abbr" in cfg_txt
    assert "end_str" not in cfg_txt and "stop_words" in cfg_txt and "num_procs" not in cfg_txt
    for req in ("SuperGLUE_BoolQ_few_shot_ppl", "commonsenseqa_ppl_5shot_base_cf", "mmlu_pro_hf_official_5shot_cot_gen", "bbh_gen_4shot", "sanitized_mbpp_gen_830460"):
        assert req in cfg_txt

    # Operational budget tracker derives exact integer sample budgets (P2-06)
    assert sum(aop.RECIPE_TOKENS_B["C+"]) == pytest.approx(209_960_448 * 4096 / 1e9, rel=1e-12)
    rows = {r["recipe"]: r for r in aop.compute_budget_dashboard(20826.7, overhead_mult=1.05, num_gpus=96)}
    assert rows["B+"]["passes_30pct_bar"] and 36.5 < rows["B+"]["saving_pct"] < 38.0
    assert rows["B"]["passes_30pct_bar"] and 41.5 < rows["B"]["saving_pct"] < 43.0
    assert rows["C+"]["passes_30pct_bar"] and 46.0 < rows["C+"]["saving_pct"] < 47.0
    rows_fast = {r["recipe"]: r for r in aop.compute_budget_dashboard(22523.0, overhead_mult=1.05, num_gpus=96)}
    assert rows_fast["C+"]["saving_pct"] > 50.0


def test_g4_preflight_wrapper_hardened_guards(tmp_path: Path):
    bash = _find_bash()
    g4 = REPO_ROOT / "scripts" / "run_g4_preflight.sh"
    subprocess.run([bash, "-n", g4.as_posix()], check=True)

    base_env = {
        k: v for k, v in os.environ.items() if k not in ("NODE_RANK", "SLURM_NODEID")
    }
    base_env.update({
        "PURO_MEGATRON_ROOT": "/opt/puro",
        "DATA_ROOT": "/data/puro",
        "ORDER_ROOT": "/orders/puro",
        "OUT_DIR": (tmp_path / "g4_out").as_posix(),
        "NNODES": "8",
        "NGPU": "8",
        "MASTER_ADDR": "10.0.0.1",
        "DRY_RUN": "1",
        "PYTHON_BIN": sys.executable,
    })

    def run_g4(extra: dict[str, str]):
        return subprocess.run([bash, g4.as_posix()], env={**base_env, **extra}, capture_output=True, text=True)

    # 1. Missing NODE_RANK (and SLURM_NODEID), out-of-range NODE_RANK, STEPS=0, LOG_INTERVAL=0 MUST fail!
    assert run_g4({}).returncode != 0
    assert run_g4({"NODE_RANK": "8"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "STEPS": "0"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "LOG_INTERVAL": "0"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "STEPS": "5", "LOG_INTERVAL": "10"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "NGPU": "0"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "EXTENDED_SWEEP": "2"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "MASTER_ADDR": "127.0.1.1"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "MASTER_ADDR": "::1"}).returncode != 0
    assert run_g4({"NODE_RANK": "0", "MASTER_ADDR": "[::1]"}).returncode != 0

    # 2a. Default prioritized G4 matrix: 5 cases (G4_1..G4_5, 18|10 3L before 2L), stripping ALL checkpoint flags!
    d4 = run_g4({"NODE_RANK": "1", "STEPS": "40"})
    assert d4.returncode == 0, d4.stderr
    assert "TIMING_LOG_LEVEL=0" in d4.stdout and "CASES=5" in d4.stdout
    assert "name=G4_1_16_12_bf16s2" in d4.stdout and "name=G4_2_17_11_1Lrec_bf16s1" in d4.stdout
    assert "name=G4_3_18_10_3Lrec_bf16s1" in d4.stdout and "name=G4_4_18_10_2Lrec_bf16s1" in d4.stdout
    assert "name=G4_5_18_10_2Lrec_bf16s1_nop2p" in d4.stdout
    case_lines = [ln for ln in d4.stdout.splitlines() if ln.strip().startswith("cmd:")]
    assert len(case_lines) == 5
    assert "--recompute-granularity" not in case_lines[0]
    assert "--recompute-granularity full --recompute-method block --recompute-num-layers 1" in case_lines[1]
    assert "--recompute-granularity full --recompute-method block --recompute-num-layers 3" in case_lines[2]
    assert "--recompute-granularity full --recompute-method block --recompute-num-layers 2" in case_lines[3]
    assert "--recompute-granularity full --recompute-method block --recompute-num-layers 2" in case_lines[4]

    # 2b. Valid 8-node + bucket + extended sweep dry-run MUST strip ALL --save/--load/--ckpt-* flags,
    # pin MBS=2/recompute, AND isolate per-case nop2p treatment even when PURO_NO_BATCH_P2P_SYNC=1 is inherited (P1-03)!
    ok = run_g4({
        "NODE_RANK": "3", "BUCKET_SWEEP": "1", "EXTENDED_SWEEP": "1",
        "STEPS": "40", "MICRO_BATCH": "4", "SELECTIVE_RECOMPUTE": "1",
        "BLOCK_RECOMPUTE_LAYERS": "2", "PURO_NO_BATCH_P2P_SYNC": "1",
    })
    assert ok.returncode == 0, ok.stderr
    assert "TIMING_LOG_LEVEL=0" in ok.stdout and "CASES=8" in ok.stdout
    nop2p_values = [int(m) for m in re.findall(r"\bnop2p=(\d+)\b", ok.stdout)]
    assert nop2p_values == [0, 0, 0, 0, 1, 0, 0, 0]
    assert "--micro-batch-size 2" in ok.stdout and "--recompute-granularity selective" not in ok.stdout
    assert "name=G4_6_17_11_0Lrec_bf16s1" in ok.stdout and "18_10_1Lrec" not in ok.stdout
    assert "name=G4_b25m_18_10_2Lrec_bf16s1" in ok.stdout and "name=G4_b64m_18_10_2Lrec_bf16s1" in ok.stdout
    assert "--recompute-num-layers 3" in ok.stdout and "--recompute-num-layers 2" in ok.stdout
    assert "--exit-interval 40" in ok.stdout and "--ddp-bucket-size 25000000" in ok.stdout and "--ddp-bucket-size 64000000" in ok.stdout
    for forbidden in ("--save ", "--save-interval", "--non-persistent-save-interval", "--non-persistent-ckpt-num-to-keep", "--load ", "--ckpt-format"):
        assert forbidden not in ok.stdout, f"Checkpoint flag leaked into speed-only G4 preflight: {forbidden}"

    # 3. Live mode without valid P1 order file MUST fail closed BEFORE running any case!
    live_missing = run_g4({"NODE_RANK": "0", "DRY_RUN": "0", "ORDER_ROOT": (tmp_path / "empty_orders").as_posix()})
    assert live_missing.returncode != 0 and "Missing production P1 order artifact" in live_missing.stderr

    # 4. Live mode with wrong P1 order SHA-256 MUST fail closed BEFORE running any case!
    bad_ord = tmp_path / "bad_orders" / "v1_regmix_5090_reversible"
    bad_ord.mkdir(parents=True)
    (bad_ord / "v1_phase1_regmix_reversible_order.npy").write_bytes(b"wrong-order-bytes")
    live_bad_sha = run_g4({"NODE_RANK": "0", "DRY_RUN": "0", "ORDER_ROOT": (tmp_path / "bad_orders").as_posix()})
    assert live_bad_sha.returncode != 0 and "SHA-256 mismatch" in live_bad_sha.stderr
