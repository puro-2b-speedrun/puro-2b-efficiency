#!/usr/bin/env bash
# Generic Multi-Node Gate G4 Preflight Runner for Dense Puro-2B on RTX 5090 Clusters.
#
# Runs Astra's prioritized Gate G4.1 multi-node topology & communication sweep at real production
# GBS=1536, MBS=2, PP=2, FA2 (NVTE_FLASH_ATTN_V4=0), native allocator, with per-node
# nvidia-smi driver-free VRAM telemetry and per-node FlashAttention version verification:
#   - G4-1: Et*16|t*12L, 2-slot BF16 comm, 0L recompute (established fallback)
#   - G4-2: Et*17|t*11L, 1-slot BF16 comm, 1L block recompute (reference)
#   - G4-3: Et*18|t*10L, 1-slot BF16 comm, 3L block recompute (memory-safe challenger, run before 2L)
#   - G4-4: Et*18|t*10L, 1-slot BF16 comm, 2L block recompute (primary speed candidate)
#   - G4-5: Et*18|t*10L, 1-slot BF16 comm, 2L block recompute, NO_BATCH_P2P_SYNC=1 (isolated max-speed challenger)
#   - Optional EXTENDED_SWEEP=1: adds G4-6 (Et*17|t*11L, 0L recompute)
#   - Optional BUCKET_SWEEP=1: 25M and 64M DDP bucket sizes on Et*18|t*10L 2L-rec 1-slot BF16
#
# Safety & fairness guarantees:
#   - Speed-only sweep: strips ALL --save/--load/--ckpt-* flags before launching pretrain_gpt.py
#     so Megatron's exit-hook checkpoint save can NEVER trigger on rank-local /tmp.
#   - Verifies production Phase-1 reversible order SHA-256 BEFORE launching any case.
#   - Uses TIMING_LOG_LEVEL=0 by default (zero torch.cuda.synchronize() timer distortion);
#     set TIMING_LOG_LEVEL=1 explicitly only for diagnostic breakdown runs.
#   - Requires explicit NODE_RANK (or SLURM_NODEID), checks bounds & positive step counts,
#     and fails fast with non-zero exit code if any case fails.
#
# Usage (invoke identically on every allocated node via srun / pdsh):
#   NNODES=8 NGPU=8 NODE_RANK=$SLURM_NODEID MASTER_ADDR=$MASTER_ADDR \
#   PURO_MEGATRON_ROOT=... DATA_ROOT=... ORDER_ROOT=... OUT_DIR=... \
#   bash scripts/run_g4_preflight.sh
set -euo pipefail

: "${PURO_MEGATRON_ROOT:?set PURO_MEGATRON_ROOT}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${ORDER_ROOT:?set ORDER_ROOT}"
: "${OUT_DIR:?set OUT_DIR}"

NNODES=${NNODES:-8}
NGPU=${NGPU:-8}
NODE_RANK="${NODE_RANK:-${SLURM_NODEID:-}}"
if [[ -z $NODE_RANK ]]; then
  echo "[run_g4_preflight] ERROR: NODE_RANK (or SLURM_NODEID) must be explicitly set for multi-node G4" >&2
  exit 2
fi
MASTER_ADDR=${MASTER_ADDR:?set non-loopback MASTER_ADDR for multi-node G4}
BASE_PORT=${BASE_PORT:-29610}
STEPS=${STEPS:-50}
LOG_INTERVAL=${LOG_INTERVAL:-1}
TIMING_LOG_LEVEL=${TIMING_LOG_LEVEL:-0}
PURO_CPU_THD_METADATA=${PURO_CPU_THD_METADATA:-0}
PURO_TP1_FAST_BATCH=${PURO_TP1_FAST_BATCH:-0}
EXTENDED_SWEEP=${EXTENDED_SWEEP:-0}
BUCKET_SWEEP=${BUCKET_SWEEP:-0}
DRY_RUN=${DRY_RUN:-0}
PYTHON_BIN=${PYTHON_BIN:-python3}

for _pair in \
  "NNODES:$NNODES" "NGPU:$NGPU" "NODE_RANK:$NODE_RANK" \
  "BASE_PORT:$BASE_PORT" "STEPS:$STEPS" "LOG_INTERVAL:$LOG_INTERVAL" \
  "TIMING_LOG_LEVEL:$TIMING_LOG_LEVEL"; do
  _k="${_pair%%:*}"
  _v="${_pair#*:}"
  if [[ ! $_v =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "[run_g4_preflight] ERROR: $_k must be a canonical base-10 integer (got '$_v')" >&2
    exit 2
  fi
done
for _bpair in \
  "PURO_CPU_THD_METADATA:$PURO_CPU_THD_METADATA" \
  "PURO_TP1_FAST_BATCH:$PURO_TP1_FAST_BATCH" \
  "EXTENDED_SWEEP:$EXTENDED_SWEEP" \
  "BUCKET_SWEEP:$BUCKET_SWEEP" \
  "DRY_RUN:$DRY_RUN"; do
  _bk="${_bpair%%:*}"
  _bv="${_bpair#*:}"
  if [[ ! $_bv =~ ^[01]$ ]]; then
    echo "[run_g4_preflight] ERROR: $_bk must be 0 or 1 (got '$_bv')" >&2
    exit 2
  fi
done

if (( NNODES < 2 )); then
  echo "[run_g4_preflight] ERROR: Gate G4 requires NNODES >= 2 (got $NNODES)" >&2
  exit 2
fi
if (( NGPU < 1 )); then
  echo "[run_g4_preflight] ERROR: NGPU must be >= 1 (got $NGPU)" >&2
  exit 2
fi
if (( NODE_RANK < 0 || NODE_RANK >= NNODES )); then
  echo "[run_g4_preflight] ERROR: NODE_RANK=$NODE_RANK out of range [0, $NNODES)" >&2
  exit 2
fi
if (( STEPS < 1 )); then
  echo "[run_g4_preflight] ERROR: STEPS must be >= 1 (got $STEPS)" >&2
  exit 2
fi
if (( LOG_INTERVAL < 1 || LOG_INTERVAL > STEPS )); then
  echo "[run_g4_preflight] ERROR: LOG_INTERVAL=$LOG_INTERVAL must be in [1, $STEPS]" >&2
  exit 2
fi
if (( TIMING_LOG_LEVEL < 0 || TIMING_LOG_LEVEL > 2 )); then
  echo "[run_g4_preflight] ERROR: TIMING_LOG_LEVEL must be 0, 1, or 2 (got $TIMING_LOG_LEVEL)" >&2
  exit 2
fi
if [[ $MASTER_ADDR == "localhost" || $MASTER_ADDR == "::1" || $MASTER_ADDR == "[::1]" || $MASTER_ADDR =~ ^127\. ]]; then
  echo "[run_g4_preflight] ERROR: Multi-node G4 requires non-loopback MASTER_ADDR (got $MASTER_ADDR)" >&2
  exit 2
fi
WORLD_SIZE=$((NNODES * NGPU))
if (( WORLD_SIZE % 2 != 0 )); then
  echo "[run_g4_preflight] ERROR: WORLD_SIZE=$WORLD_SIZE must be divisible by PP=2" >&2
  exit 2
fi
DP_SIZE=$((WORLD_SIZE / 2))
if (( 1536 % (DP_SIZE * 2) != 0 )); then
  echo "[run_g4_preflight] ERROR: GBS=1536 not divisible by DP*MBS=$((DP_SIZE * 2)) (use e.g. 2, 4, 8, or 12 nodes of 8 GPUs)" >&2
  exit 2
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
LAUNCHER="${SCRIPT_DIR}/launch_puro2b_5090.sh"
if [[ ! -f "$LAUNCHER" ]]; then
  echo "[run_g4_preflight] ERROR: Missing launcher $LAUNCHER" >&2
  exit 2
fi

# Format: name|p0|p1|bf16_wire|bf16_slots|block_recomp_layers|no_batch_p2p_sync|ddp_bucket_size
# Per-case no_batch_p2p_sync treatment is hardcoded (0 baseline, 1 ONLY on G4_5) so inherited env
# can never silently contaminate the isolated P2P synchronization comparison.
# G4_3 (18|10 3L) runs BEFORE G4_4 (18|10 2L) so a tight-VRAM abort on 2L cannot skip 3L.
CASES=(
  "G4_1_16_12_bf16s2|Et*16|t*12L|1|2|0|0|0"
  "G4_2_17_11_1Lrec_bf16s1|Et*17|t*11L|1|1|1|0|0"
  "G4_3_18_10_3Lrec_bf16s1|Et*18|t*10L|1|1|3|0|0"
  "G4_4_18_10_2Lrec_bf16s1|Et*18|t*10L|1|1|2|0|0"
  "G4_5_18_10_2Lrec_bf16s1_nop2p|Et*18|t*10L|1|1|2|1|0"
)
if [[ $EXTENDED_SWEEP == 1 ]]; then
  CASES+=(
    "G4_6_17_11_0Lrec_bf16s1|Et*17|t*11L|1|1|0|0|0"
  )
fi
if [[ $BUCKET_SWEEP == 1 ]]; then
  CASES+=(
    "G4_b25m_18_10_2Lrec_bf16s1|Et*18|t*10L|1|1|2|0|25000000"
    "G4_b64m_18_10_2Lrec_bf16s1|Et*18|t*10L|1|1|2|0|64000000"
  )
fi

if (( BASE_PORT < 1024 || BASE_PORT + ${#CASES[@]} > 65535 )); then
  echo "[run_g4_preflight] ERROR: BASE_PORT=$BASE_PORT out of valid range for ${#CASES[@]} cases" >&2
  exit 2
fi

P1_ORDER_NPY="${ORDER_ROOT}/v1_regmix_5090_reversible/v1_phase1_regmix_reversible_order.npy"
P1_ORDER_SHA256="c4c1b0de5a056416fc467bea12d257f4734424fc8d55ccd17a0f6fdafc58f0b3"
P1_MANIFEST_SHA256="c14454bf47321cfb23edeccbe9d986536264767701a5fcfd68c04daf5ba8cba2"

# Helper: build speed-only argv from launcher DRY_RUN=1 output, stripping ALL checkpoint save/load
# flags so Megatron's exit-hook checkpoint save can NEVER execute on rank-local /tmp.
build_speed_only_argv() {
  local raw_cmd="$1" steps="$2" bucket="$3"
  "$PYTHON_BIN" - "$raw_cmd" "$steps" "$bucket" << 'PY'
import shlex, sys
raw_cmd, steps, bucket = sys.argv[1], sys.argv[2], int(sys.argv[3])
tokens = shlex.split(raw_cmd)
if not tokens or not any(t.endswith("pretrain_gpt.py") for t in tokens):
    raise SystemExit(f"Unexpected launcher dry-run command (missing pretrain_gpt.py): {tokens[:4]}")
strip_with_val = {
    "--save", "--save-interval", "--non-persistent-save-interval",
    "--non-persistent-ckpt-type", "--non-persistent-global-ckpt-dir",
    "--non-persistent-ckpt-num-to-keep",
    "--load", "--ckpt-format", "--ckpt-step", "--exit-interval",
    "--ddp-bucket-size",
}
strip_flags = {
    "--ckpt-fully-parallel-load", "--ckpt-fully-parallel-save",
    "--async-save", "--use-persistent-ckpt-worker",
    "--auto-detect-ckpt-format", "--no-save-optim", "--no-save-rng",
}
out = []
i = 0
while i < len(tokens):
    tok = tokens[i]
    flag = tok.split("=", 1)[0]
    if flag in strip_with_val:
        i += 1 if "=" in tok else 2
        continue
    if flag in strip_flags:
        i += 1
        continue
    out.append(tok)
    i += 1
out.extend(["--exit-interval", str(steps)])
if bucket > 0:
    out.extend(["--ddp-bucket-size", str(bucket)])
for forbidden in ("--save", "--load", "--save-interval", "--non-persistent-save-interval"):
    if any(t == forbidden or t.startswith(forbidden + "=") for t in out):
        raise SystemExit(f"Forbidden checkpoint flag survived sanitizer: {forbidden}")
sys.stdout.buffer.write(b"\0".join(t.encode("utf-8") for t in out) + b"\0")
PY
}

if [[ $DRY_RUN == 1 ]]; then
  echo "G4_PREFLIGHT DRY_RUN NNODES=$NNODES NGPU=$NGPU NODE_RANK=$NODE_RANK DP=$DP_SIZE STEPS=$STEPS TIMING_LOG_LEVEL=$TIMING_LOG_LEVEL CASES=${#CASES[@]}"
  for _idx in "${!CASES[@]}"; do
    IFS='|' read -r _name _p0 _p1 _bf16 _infl _rec _nop2p _bkt <<< "${CASES[$_idx]}"
    _layout="${_p0}|${_p1}"
    _port=$((BASE_PORT + _idx))
    _raw_cmd=$(
      RECIPE=B STAGE=p1 MODE=fresh PRECISION=fp8 ATTENTION_BACKEND=flash \
      PP_SIZE=2 PP_LAYOUT="$_layout" MICRO_BATCH=2 SELECTIVE_RECOMPUTE=0 BLOCK_RECOMPUTE_LAYERS="$_rec" EMPTY_UNUSED_MEMORY_LEVEL=0 \
      LOG_INTERVAL="$LOG_INTERVAL" \
      PURO_BF16_COMM_ALLREDUCE="$_bf16" PURO_BF16_COMM_MAX_INFLIGHT="$_infl" \
      PURO_CPU_THD_METADATA="$PURO_CPU_THD_METADATA" PURO_TP1_FAST_BATCH="$PURO_TP1_FAST_BATCH" \
      PURO_NO_BATCH_P2P_SYNC="$_nop2p" \
      NNODES="$NNODES" NGPU="$NGPU" NODE_RANK="$NODE_RANK" \
      MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$_port" \
      PURO_MEGATRON_ROOT="$PURO_MEGATRON_ROOT" DATA_ROOT="$DATA_ROOT" \
      ORDER_ROOT="$ORDER_ROOT" RUN_DIR="/tmp/puro_g4_dryrun_${_name}_r${NODE_RANK}" DRY_RUN=1 \
      bash "$LAUNCHER" --eval-interval 100000 --eval-iters 1 --seed 42 --timing-log-level "$TIMING_LOG_LEVEL" | tail -n 1
    )
    mapfile -d '' -t _sanitized_argv < <(build_speed_only_argv "$_raw_cmd" "$STEPS" "$_bkt")
    if (( ${#_sanitized_argv[@]} == 0 )); then
      echo "[run_g4_preflight] ERROR: Failed to sanitize launcher command for ${_name}" >&2
      exit 2
    fi
    echo "  case[$_idx]: name=$_name layout=${_layout} bf16=$_bf16 inflight=$_infl rec=$_rec nop2p=$_nop2p bucket=$_bkt port=${_port} argv_len=${#_sanitized_argv[@]}"
    printf '    cmd:'
    printf ' %q' "${_sanitized_argv[@]}"
    printf '\n'
  done
  exit 0
fi

# Verify production order artifact SHA-256 BEFORE launching any case (never bypassed by DRY_RUN reuse!)
if [[ ! -f "$P1_ORDER_NPY" ]]; then
  echo "[run_g4_preflight] ERROR: Missing production P1 order artifact: $P1_ORDER_NPY" >&2
  exit 2
fi
_got_sha="$("$PYTHON_BIN" -c 'import hashlib, sys; h=hashlib.sha256(); f=open(sys.argv[1],"rb"); [h.update(c) for c in iter(lambda: f.read(1<<22), b"")]; print(h.hexdigest())' "$P1_ORDER_NPY")"
if [[ "$_got_sha" != "$P1_ORDER_SHA256" ]]; then
  echo "[run_g4_preflight] ERROR: P1 order SHA-256 mismatch: got $_got_sha expected $P1_ORDER_SHA256 ($P1_ORDER_NPY)" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
HOST_TAG="$(hostname -s 2>/dev/null || echo node${NODE_RANK})"
"$PYTHON_BIN" - "$HOST_TAG" "$NODE_RANK" > "${OUT_DIR}/env_node${NODE_RANK}_${HOST_TAG}.json" << 'PY'
import json, os, sys
info = {"host": sys.argv[1], "node_rank": int(sys.argv[2])}
for mod_name in ("torch", "flash_attn", "transformer_engine"):
    try:
        m = __import__(mod_name)
        info[mod_name] = getattr(m, "__version__", "ok")
    except Exception as e:
        info[mod_name] = f"MISSING:{type(e).__name__}"
for env_k in ("NCCL_IB_HCA", "NCCL_SOCKET_IFNAME", "NCCL_ALGO", "NCCL_P2P_LEVEL", "NCCL_IB_QPS_PER_CONNECTION"):
    info[env_k] = os.environ.get(env_k, "")
print(json.dumps(info, indent=2))
PY

VMON_PID=""
start_vram_mon() {
  local out="$1"
  rm -f "$out"
  (
    while true; do
      nvidia-smi --query-gpu=index,memory.used,memory.free,temperature.gpu,clocks.sm --format=csv,noheader,nounits >> "$out" 2>/dev/null || true
      sleep 3
    done
  ) </dev/null >/dev/null 2>&1 &
  VMON_PID=$!
}
stop_vram_mon() {
  if [[ -n ${VMON_PID:-} ]]; then
    kill "$VMON_PID" 2>/dev/null || true
    wait "$VMON_PID" 2>/dev/null || true
    VMON_PID=""
  fi
}

trap stop_vram_mon EXIT

for _idx in "${!CASES[@]}"; do
  IFS='|' read -r _name _p0 _p1 _bf16 _infl _rec _nop2p _bkt <<< "${CASES[$_idx]}"
  _layout="${_p0}|${_p1}"
  _port=$((BASE_PORT + _idx))
  _run_dir="/tmp/puro_g4_${_name}_r${NODE_RANK}"
  rm -rf "$_run_dir" && mkdir -p "${_run_dir}/tb" "${_run_dir}/data_cache"

  echo "[G4 node=${NODE_RANK}/${NNODES}] Starting ${_name} layout=${_layout} bf16=${_bf16} inflight=${_infl} rec=${_rec} nop2p=${_nop2p} bucket=${_bkt} port=${_port} timing_lvl=${TIMING_LOG_LEVEL}"
  start_vram_mon "${OUT_DIR}/${_name}_node${NODE_RANK}.vram.csv"

  _raw_cmd=$(
    RECIPE=B STAGE=p1 MODE=fresh PRECISION=fp8 ATTENTION_BACKEND=flash \
    PP_SIZE=2 PP_LAYOUT="$_layout" MICRO_BATCH=2 SELECTIVE_RECOMPUTE=0 BLOCK_RECOMPUTE_LAYERS="$_rec" EMPTY_UNUSED_MEMORY_LEVEL=0 \
    LOG_INTERVAL="$LOG_INTERVAL" \
    PURO_BF16_COMM_ALLREDUCE="$_bf16" PURO_BF16_COMM_MAX_INFLIGHT="$_infl" \
    PURO_CPU_THD_METADATA="$PURO_CPU_THD_METADATA" PURO_TP1_FAST_BATCH="$PURO_TP1_FAST_BATCH" \
    PURO_NO_BATCH_P2P_SYNC="$_nop2p" \
    NNODES="$NNODES" NGPU="$NGPU" NODE_RANK="$NODE_RANK" \
    MASTER_ADDR="$MASTER_ADDR" MASTER_PORT="$_port" \
    PURO_MEGATRON_ROOT="$PURO_MEGATRON_ROOT" DATA_ROOT="$DATA_ROOT" \
    ORDER_ROOT="$ORDER_ROOT" RUN_DIR="$_run_dir" DRY_RUN=1 \
    bash "$LAUNCHER" --eval-interval 100000 --eval-iters 1 --seed 42 --timing-log-level "$TIMING_LOG_LEVEL" | tail -n 1
  )
  mapfile -d '' -t _cmd_argv < <(build_speed_only_argv "$_raw_cmd" "$STEPS" "$_bkt")
  if (( ${#_cmd_argv[@]} == 0 )); then
    echo "[run_g4_preflight] ERROR: Failed to sanitize launcher command for ${_name}" >&2
    exit 2
  fi

  # Export exact hygiene env for preflight execution
  export PURO_FAST_MOE=0 PURO_STRIPE_SHUFFLE=0 PURO_TE_FP8_LM_HEAD=0 PURO_FP8_LM_HEAD=0
  export PURO_CHUNKED_LM_CE="" PURO_BLOCK_ATTNRES=0 PURO_ENGRAM=0 PURO_MTP_SUBSAMPLE=1.0 PURO_NVFP4_SIM=0
  export PURO_REGMIX_ALLOW_WRAP=0
  export PURO_REGMIX_ORDER_NPY="$P1_ORDER_NPY"
  export PURO_REGMIX_REQUIRED_SAMPLES=$((1536 * STEPS))
  export PURO_REGMIX_MANIFEST_SHA256="$P1_MANIFEST_SHA256"
  export PURO_BF16_COMM_ALLREDUCE="$_bf16"
  export PURO_BF16_COMM_MAX_INFLIGHT="$_infl"
  export PURO_CPU_THD_METADATA="$PURO_CPU_THD_METADATA"
  export PURO_TP1_FAST_BATCH="$PURO_TP1_FAST_BATCH"
  export PURO_NO_BATCH_P2P_SYNC="$_nop2p"
  export PYTORCH_ALLOC_CONF="backend:native,expandable_segments:False"
  export NVTE_FLASH_ATTN_V4=0
  unset PYTORCH_CUDA_ALLOC_CONF NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN || true

  _rc=0
  "${_cmd_argv[@]}" > "${OUT_DIR}/${_name}_node${NODE_RANK}.log" 2>&1 || _rc=$?
  stop_vram_mon
  rm -rf "$_run_dir"

  if (( _rc != 0 )); then
    echo "[G4 node=${NODE_RANK}] ${_name} STATUS=FAILED (rc=${_rc}) — aborting sweep to preserve multi-node lockstep" >&2
    exit "$_rc"
  fi
  echo "[G4 node=${NODE_RANK}] ${_name} STATUS=OK"
done
