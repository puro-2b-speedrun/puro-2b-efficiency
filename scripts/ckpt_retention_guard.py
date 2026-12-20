#!/usr/bin/env python3
"""Safe Checkpoint Retention Guard for tight shared filesystems (e.g. ZFS /home).

Fail-closed retention policy for Megatron `torch_dist` checkpoints:
  1. Rejects symlinked checkpoint roots or iteration directories, malformed `--pin-steps`,
     and `keep_full < 1`.
  2. In destructive (`--apply`) mode:
     - Acquires an exclusive advisory lock (`ckpt_root/.retention_guard.lock` on POSIX) so
       pruning never races another pruner/writer holding the lock.
     - REQUIRES a valid `latest_checkpointed_iteration.txt` tracker AND requires that the
       tracked `latest_step` checkpoint ITSELF passes full verification!
     - Counts ONLY committed iterations `step <= latest_step` as recoverable.
  3. Verifies EVERY referenced `.distcp` storage file and required byte range from PyTorch
     DCP `.metadata` (via `FileSystemReader`) or structured `metadata.json` `storage_data`
     (requiring `.distcp` filenames only), plus a valid ZIP/PyTorch `common.pt` archive.
  4. Never deletes any checkpoint unless at least `keep_full` NEWER verified committed
     checkpoints exist, plus protects `latest_step` and all pinned milestone steps.
  5. Immediately before EACH `shutil.rmtree()`, re-checks strict tracker equality
     (`cur_latest == latest_step`) AND re-verifies all protected recovery checkpoints!
  6. Operates strictly on one checkpoint root (manage persistent and `non_persistent/`
     roots separately). Never delete individual `.distcp` files inside a checkpoint dir.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None


ITER_RE = re.compile(r"^iter_(\d{7})$")


def parse_iter_step(path: Path) -> int | None:
    m = ITER_RE.match(path.name)
    return int(m.group(1)) if m else None


def parse_pin_steps(raw: str) -> set[int]:
    """Strictly parse comma-separated positive integer pin steps (rejects typos)."""
    if not raw or not raw.strip():
        return set()
    pins: set[int] = set()
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            raise ValueError(f"Empty token in --pin-steps: {raw!r}")
        if not s.isdigit() or int(s) <= 0:
            raise ValueError(f"Invalid step {s!r} in --pin-steps: expected positive integer")
        pins.add(int(s))
    return pins


def _read_tracker_step(ckpt_root: Path) -> int | None:
    latest_file = ckpt_root / "latest_checkpointed_iteration.txt"
    if not latest_file.is_file() or latest_file.is_symlink():
        return None
    raw = latest_file.read_text(encoding="utf-8").strip()
    if not raw.isdigit():
        return None
    step = int(raw)
    return step if step > 0 else None


def _is_valid_common_pt(common: Path) -> bool:
    """Verify `common.pt` is a non-empty valid ZIP/PyTorch archive (not arbitrary bytes)."""
    if common.is_symlink() or not common.is_file() or common.stat().st_size <= 0:
        return False
    # Modern PyTorch torch.save writes ZIP archives (with data.pkl); accept legacy pickle header 0x80 too only if valid zip fails?
    # Megatron torch_dist always writes PyTorch ZIP common.pt -> strictly verify zipfile integrity!
    try:
        if not zipfile.is_zipfile(common):
            return False
        with zipfile.ZipFile(common, "r") as zf:
            names = zf.namelist()
            return (
                bool(names)
                and any(n.split("/")[-1] == "data.pkl" for n in names)
                and zf.testzip() is None
            )
    except Exception:
        return False


def _extract_required_storage_ranges(ckpt_dir: Path) -> dict[str, int] | None:
    """Return {relative_path: min_required_bytes} from DCP `.metadata` or `metadata.json`.

    Requires every referenced relative_path to end with `.distcp`.
    """
    required: dict[str, int] = {}

    dcp_meta = ckpt_dir / ".metadata"
    if dcp_meta.is_file() and not dcp_meta.is_symlink():
        try:
            from torch.distributed.checkpoint.filesystem import FileSystemReader

            md = FileSystemReader(str(ckpt_dir)).read_metadata()
            storage_data = getattr(md, "storage_data", None) or {}
            for info in storage_data.values():
                rel = getattr(info, "relative_path", None)
                offset = int(getattr(info, "offset", 0))
                length = int(getattr(info, "length", 0))
                if not isinstance(rel, str) or not rel.endswith(".distcp") or offset < 0 or length <= 0:
                    return None
                required[rel] = max(required.get(rel, 0), offset + length)
            return required if required else None
        except Exception:
            return None

    json_meta = ckpt_dir / "metadata.json"
    if json_meta.is_file() and not json_meta.is_symlink():
        try:
            data = json.loads(json_meta.read_text(encoding="utf-8"))
        except Exception:
            return None
        storage_data = data.get("storage_data")
        if isinstance(storage_data, dict) and storage_data:
            for info in storage_data.values():
                if not isinstance(info, dict):
                    return None
                rel = info.get("relative_path")
                try:
                    offset = int(info.get("offset", 0))
                    length = int(info.get("length", 0))
                except (TypeError, ValueError):
                    return None
                if not isinstance(rel, str) or not rel.endswith(".distcp") or offset < 0 or length <= 0:
                    return None
                required[rel] = max(required.get(rel, 0), offset + length)
            return required if required else None
        return None

    return None


def is_verified_ckpt(ckpt_dir: Path) -> bool:
    """Strictly verify a Megatron `torch_dist` checkpoint directory."""
    if ckpt_dir.is_symlink() or not ckpt_dir.is_dir():
        return False
    if not _is_valid_common_pt(ckpt_dir / "common.pt"):
        return False
    required = _extract_required_storage_ranges(ckpt_dir)
    if not required:
        return False
    resolved_root = ckpt_dir.resolve()
    for rel, min_bytes in required.items():
        shard = ckpt_dir / rel
        if shard.is_symlink() or not shard.is_file():
            return False
        try:
            shard.resolve().relative_to(resolved_root)
        except ValueError:
            return False
        if shard.stat().st_size < min_bytes:
            return False
    return True


def _load_common_pt_dict(common_pt: Path) -> dict:
    """Deserialize Megatron `common.pt`, tolerating absent `megatron.*` modules offline."""
    import pickle
    import types
    import torch

    try:
        obj = torch.load(common_pt, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as first_exc:
        if "megatron" not in str(first_exc):
            raise

        class _MegatronStub:
            def __init__(self, *args, **kwargs):
                self._stub_args = args
                self._stub_kwargs = kwargs

            def __setstate__(self, state):
                if isinstance(state, dict):
                    self.__dict__.update(state)

        class _SafeMegatronUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "megatron" or module.startswith("megatron."):
                    return type(name, (_MegatronStub,), {"__module__": module})
                return super().find_class(module, name)

        stub_pickle = types.ModuleType("_puro_stub_pickle")
        stub_pickle.__dict__.update(pickle.__dict__)
        stub_pickle.Unpickler = _SafeMegatronUnpickler
        obj = torch.load(common_pt, map_location="cpu", weights_only=False, pickle_module=stub_pickle)

    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict in {common_pt}, got {type(obj).__name__}")
    return obj


def verify_ckpt_metadata(
    ckpt_dir: Path,
    expect_iter: int | None = None,
    expect_lr_decay_style: str | None = None,
    expect_lr_decay_samples: int | None = None,
    expect_phase_transition_iter: int | None = None,
) -> dict:
    """Verify DCP structure plus optional Megatron `common.pt` scheduler/phase metadata."""
    if not is_verified_ckpt(ckpt_dir):
        raise RuntimeError(f"Checkpoint failed full DCP/CRC verification: {ckpt_dir}")
    if (
        expect_iter is None
        and expect_lr_decay_style is None
        and expect_lr_decay_samples is None
        and expect_phase_transition_iter is None
    ):
        return {}

    payload = _load_common_pt_dict(ckpt_dir / "common.pt")
    ck_iter = payload.get("iteration")
    ck_args = payload.get("args")
    opt_sched = payload.get("opt_param_scheduler")
    if opt_sched is not None and not isinstance(opt_sched, dict):
        raise ValueError(f"Unexpected opt_param_scheduler type in {ckpt_dir}: {type(opt_sched).__name__}")

    def _require_strict_int(label: str, val: object) -> int:
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"Checkpoint {label} in {ckpt_dir} must be an integer, got {val!r} ({type(val).__name__})")
        return val

    if expect_iter is not None:
        got_iter = _require_strict_int("iteration", ck_iter)
        if got_iter != expect_iter:
            raise ValueError(
                f"Checkpoint iteration mismatch in {ckpt_dir}: expected {expect_iter}, got {got_iter}"
            )

    if expect_lr_decay_style is not None:
        if opt_sched is None:
            raise ValueError(f"Checkpoint missing required opt_param_scheduler dict in {ckpt_dir}")
        sched_style = opt_sched.get("lr_decay_style")
        if not isinstance(sched_style, str) or sched_style != expect_lr_decay_style:
            raise ValueError(
                f"Checkpoint opt_param_scheduler.lr_decay_style mismatch in {ckpt_dir}: "
                f"expected {expect_lr_decay_style!r}, got {sched_style!r}"
            )
        if ck_args is None:
            raise ValueError(f"Checkpoint missing required args namespace in {ckpt_dir}")
        arg_style = getattr(ck_args, "lr_decay_style", None)
        if not isinstance(arg_style, str) or arg_style != expect_lr_decay_style:
            raise ValueError(
                f"Checkpoint args.lr_decay_style mismatch in {ckpt_dir}: "
                f"expected {expect_lr_decay_style!r}, got {arg_style!r}"
            )

    if expect_lr_decay_samples is not None:
        if opt_sched is None:
            raise ValueError(f"Checkpoint missing required opt_param_scheduler dict in {ckpt_dir}")
        sched_decay = _require_strict_int("opt_param_scheduler.lr_decay_steps", opt_sched.get("lr_decay_steps"))
        if sched_decay != expect_lr_decay_samples:
            raise ValueError(
                f"Checkpoint opt_param_scheduler.lr_decay_steps mismatch in {ckpt_dir}: "
                f"expected {expect_lr_decay_samples}, got {sched_decay}"
            )
        if ck_args is None:
            raise ValueError(f"Checkpoint missing required args namespace in {ckpt_dir}")
        arg_decay = _require_strict_int("args.lr_decay_samples", getattr(ck_args, "lr_decay_samples", None))
        if arg_decay != expect_lr_decay_samples:
            raise ValueError(
                f"Checkpoint args.lr_decay_samples mismatch in {ckpt_dir}: "
                f"expected {expect_lr_decay_samples}, got {arg_decay}"
            )

    if expect_phase_transition_iter is not None:
        if ck_args is None:
            raise ValueError(f"Checkpoint missing args metadata for phase_transition_iterations in {ckpt_dir}")
        pti = getattr(ck_args, "phase_transition_iterations", None)
        if expect_phase_transition_iter == 0:
            if pti not in (None, [], ()):
                raise ValueError(
                    f"Checkpoint phase_transition_iterations mismatch in {ckpt_dir}: expected None/empty, got {pti!r}"
                )
        else:
            if isinstance(pti, (list, tuple)):
                got_pti = [_require_strict_int("args.phase_transition_iterations[]", x) for x in pti]
            elif isinstance(pti, int) and not isinstance(pti, bool):
                got_pti = [pti]
            else:
                got_pti = []
            if got_pti != [expect_phase_transition_iter]:
                raise ValueError(
                    f"Checkpoint phase_transition_iterations mismatch in {ckpt_dir}: "
                    f"expected [{expect_phase_transition_iter}], got {pti!r}"
                )

    opt_sched_safe = opt_sched or {}
    return {
        "iteration": ck_iter,
        "lr_decay_style": opt_sched_safe.get("lr_decay_style", getattr(ck_args, "lr_decay_style", None)),
        "lr_decay_samples": opt_sched_safe.get("lr_decay_steps", getattr(ck_args, "lr_decay_samples", None)),
        "phase_transition_iterations": getattr(ck_args, "phase_transition_iterations", None) if ck_args is not None else None,
    }


def dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += (Path(root) / fn).stat().st_size
            except OSError:
                pass
    return total


@contextlib.contextmanager
def _exclusive_guard_lock(ckpt_root: Path, active: bool, allow_unlocked: bool = False):
    if not active or not ckpt_root.is_dir():
        yield
        return
    if fcntl is None:
        if allow_unlocked:
            yield
            return
        raise RuntimeError(
            "Refusing destructive prune without POSIX advisory locking (fcntl unavailable)"
        )
    lock_path = ckpt_root / ".retention_guard.lock"
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def prune_checkpoints(
    ckpt_root: Path,
    keep_full: int = 2,
    pin_steps: set[int] | None = None,
    min_free_gb: float = 60.0,
    dry_run: bool = True,
    allow_unlocked: bool = False,
) -> dict:
    if keep_full < 1:
        raise ValueError(f"keep_full must be >= 1, got {keep_full}")
    if ckpt_root.is_symlink():
        raise ValueError(f"Refusing to operate on symlinked checkpoint root: {ckpt_root}")
    pin_steps = set(pin_steps or set())
    if any(s <= 0 for s in pin_steps):
        raise ValueError(f"All pinned steps must be positive integers: {pin_steps}")

    with _exclusive_guard_lock(ckpt_root, active=not dry_run, allow_unlocked=allow_unlocked):
        latest_step = _read_tracker_step(ckpt_root)
        if not dry_run and latest_step is None:
            raise RuntimeError(
                f"Refusing destructive prune on {ckpt_root}: missing or invalid "
                "latest_checkpointed_iteration.txt tracker"
            )

        iter_dirs: list[tuple[int, Path, bool]] = []
        if ckpt_root.is_dir():
            for entry in sorted(ckpt_root.iterdir()):
                step = parse_iter_step(entry)
                if step is not None:
                    if entry.is_symlink():
                        raise ValueError(f"Refusing to operate with symlinked iteration dir: {entry}")
                    if entry.is_dir():
                        iter_dirs.append((step, entry, is_verified_ckpt(entry)))

        iter_dirs.sort(key=lambda x: x[0])
        step_map = {s: (p, ok) for s, p, ok in iter_dirs}

        # Fail-closed: tracked latest_step MUST exist and pass full verification before pruning!
        latest_verified = (
            latest_step is not None
            and latest_step in step_map
            and step_map[latest_step][1]
        )
        if not dry_run and not latest_verified:
            raise RuntimeError(
                f"Refusing destructive prune on {ckpt_root}: tracked latest_step={latest_step} "
                "is missing or failed full DCP verification!"
            )

        committed_verified = [
            (s, p)
            for s, p, ok in iter_dirs
            if ok and (latest_step is None or s <= latest_step)
        ]
        uncommitted_steps = [
            s for s, _, _ in iter_dirs if latest_step is not None and s > latest_step
        ]
        unverified_steps = [s for s, _, ok in iter_dirs if not ok]

        recovery_set = committed_verified[-keep_full:]
        protected = {s for s, _ in recovery_set} | pin_steps
        if latest_step is not None:
            protected.add(latest_step)

        to_delete: list[tuple[int, Path, int]] = []
        if latest_verified and len(committed_verified) > keep_full:
            for step, path in committed_verified:
                if step not in protected:
                    to_delete.append((step, path, dir_size_bytes(path)))

        stat_target = ckpt_root if ckpt_root.exists() else ckpt_root.parent
        free_before_gb = shutil.disk_usage(stat_target).free / (1024**3)

        reclaimed_bytes = 0
        deleted_steps: list[int] = []
        for step, path, sz in to_delete:
            if not dry_run:
                # Strict fail-closed revalidation before EVERY deletion:
                # 1) Tracker must NOT have changed concurrently (strict equality)
                # 2) All recovery checkpoints must STILL pass full verification!
                cur_latest = _read_tracker_step(ckpt_root)
                if cur_latest != latest_step:
                    raise RuntimeError(
                        f"Aborting prune: tracker changed concurrently ({latest_step} -> {cur_latest})"
                    )
                for rec_step, rec_path in recovery_set:
                    if not is_verified_ckpt(rec_path):
                        raise RuntimeError(
                            f"Aborting prune: protected recovery checkpoint iter_{rec_step:07d} failed revalidation!"
                        )
                if step in protected or path.is_symlink() or not path.is_dir():
                    continue
                shutil.rmtree(path)
            reclaimed_bytes += sz
            deleted_steps.append(step)

        free_after_gb = shutil.disk_usage(stat_target).free / (1024**3)
        return {
            "ckpt_root": str(ckpt_root),
            "latest_step": latest_step,
            "latest_verified": latest_verified,
            "verified_committed_steps": [s for s, _ in committed_verified],
            "uncommitted_steps": uncommitted_steps,
            "unverified_steps": unverified_steps,
            "protected_steps": sorted(protected),
            "deleted_steps": deleted_steps,
            "reclaimed_dir_gb": round(reclaimed_bytes / (1024**3), 4),
            "free_gb_before": round(free_before_gb, 2),
            "free_gb_after": round(free_after_gb, 2),
            "free_gb_delta": round(free_after_gb - free_before_gb, 4),
            "free_gb": round(free_after_gb, 2),
            "low_space_warning": free_after_gb < min_free_gb,
            "dry_run": dry_run,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-ckpt", type=Path, default=None, help="Verify one iter_* checkpoint dir and exit 0/2")
    ap.add_argument("--expect-iter", type=int, default=None, help="Expected integer iteration in common.pt")
    ap.add_argument("--expect-lr-decay-style", type=str, default=None, help="Expected lr_decay_style in common.pt")
    ap.add_argument("--expect-lr-decay-samples", type=int, default=None, help="Expected lr_decay_samples in common.pt")
    ap.add_argument(
        "--expect-phase-transition-iter",
        type=int,
        default=None,
        help="Expected phase_transition_iterations entry (0 requires None/empty)",
    )
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--keep-full", type=int, default=2)
    ap.add_argument(
        "--pin-steps",
        type=str,
        default="",
        help="Comma-separated positive integer milestone steps to never delete",
    )
    ap.add_argument("--min-free-gb", type=float, default=60.0)
    ap.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete pruned checkpoints (requires verified tracker; default: dry-run)",
    )
    args = ap.parse_args()

    if args.verify_ckpt is not None:
        try:
            verify_ckpt_metadata(
                args.verify_ckpt,
                expect_iter=args.expect_iter,
                expect_lr_decay_style=args.expect_lr_decay_style,
                expect_lr_decay_samples=args.expect_lr_decay_samples,
                expect_phase_transition_iter=args.expect_phase_transition_iter,
            )
        except Exception as exc:
            print(f"[ckpt_retention_guard] FAIL: {exc}", file=sys.stderr)
            sys.exit(2)
        sys.exit(0)
    if args.ckpt_dir is None:
        ap.error("--ckpt-dir is required unless --verify-ckpt is specified")

    pins = parse_pin_steps(args.pin_steps)
    report = prune_checkpoints(
        args.ckpt_dir,
        keep_full=args.keep_full,
        pin_steps=pins,
        min_free_gb=args.min_free_gb,
        dry_run=not args.apply,
    )
    print(json.dumps(report, indent=2))
    if report["low_space_warning"]:
        print(
            f"[WARNING] Free space {report['free_gb']:.1f} GiB < threshold {args.min_free_gb:.1f} GiB!",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
