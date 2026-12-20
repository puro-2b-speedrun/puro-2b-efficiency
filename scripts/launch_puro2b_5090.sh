#!/usr/bin/env bash
# Production launcher for Dense Puro-2B Single-Trajectory Speedrun on RTX 5090 clusters.
#
# Hardened lifecycle & single-trajectory guarantees:
#   RECIPE=A      (Safe):              439.38B P1 + 560.00B P2 =   999.38B total
#   RECIPE=B+|B_PLUS (Quality Ins.):   350.00B P1 + 660.00B P2 = 1,010.00B total
#   RECIPE=B      (Primary):           350.00B P1 + 576.55B P2 =   926.55B total
#   RECIPE=C+|C_PLUS (-50% Moonshot):  310.00B P1 + 550.00B P2 =   860.00B total
#   RECIPE=C      (Aggressive -50%):   310.00B P1 + 530.00B P2 =   840.00B total
#
# Explicit stage x mode lifecycle:
#   STAGE=p1  MODE=fresh|resume
#     - Invariant max P1 horizon (--train-samples 107271168 --lr-decay-samples 107271168)
#       so extending C(49273) -> B(55631) -> A(69838) never fails Megatron's scheduler check.
#     - Pre-launch checkpoint-step guard guarantees completed stages exit 0 cleanly instead
#       of running past --exit-interval on requeue!
#   STAGE=p2  MODE=transition|resume
#     - transition: loads exact P1 branch checkpoint (--ckpt-step P1_STEPS), requires empty
#       destination checkpoint dir, resets scheduler/dataloader to P2-local 0.
#     - resume: restores P2 checkpoint WITHOUT reset/override flags; exits 0 cleanly if
#       already at CMA_ENTRY_STEP.
#     - --save-interval 1500 divides all three CMA entry steps (154500, 142500, 129000)
#       and --exit-interval stops P2 cleanly right at CMA entry.
#   STAGE=cma MODE=transition|resume
#     - transition: loads exact P2 CMA_ENTRY_STEP checkpoint, requires empty destination dir,
#       overrides scheduler to constant CMA_CONST_LR, runs to TOTAL_SAMPLES.
#     - resume: restores latest CMA checkpoint WITHOUT re-overriding scheduler or ckpt-step;
#       exits 0 cleanly if already at TOTAL_STEPS.
set -euo pipefail

: "${PURO_MEGATRON_ROOT:?set PURO_MEGATRON_ROOT}"
: "${DATA_ROOT:?set DATA_ROOT}"
: "${ORDER_ROOT:?set ORDER_ROOT}"
: "${RUN_DIR:?set RUN_DIR}"

RECIPE=${RECIPE:-B}
STAGE=${STAGE:-p1}
MODE=${MODE:-""}
PRECISION=${PRECISION:-fp8}
PP_SIZE=${PP_SIZE:-2}
PP_LAYOUT=${PP_LAYOUT:-'Et*16|t*12L'}
MICRO_BATCH=${MICRO_BATCH:-2}
GLOBAL_BATCH=${GLOBAL_BATCH:-1536}
NGPU=${NGPU:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
MASTER_PORT=${MASTER_PORT:-29500}
SELECTIVE_RECOMPUTE=${SELECTIVE_RECOMPUTE:-0}
BLOCK_RECOMPUTE_LAYERS=${BLOCK_RECOMPUTE_LAYERS:-0}
CMA_POLICY=${CMA_POLICY:-official_lr}
ALLOW_CUSTOM_CKPT_PATHS=${ALLOW_CUSTOM_CKPT_PATHS:-0}
P1_STOP_STEP=${P1_STOP_STEP:-}
EMPTY_UNUSED_MEMORY_LEVEL=${EMPTY_UNUSED_MEMORY_LEVEL:-0}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-flash}
LOG_INTERVAL=${LOG_INTERVAL:-1}
DRY_RUN=${DRY_RUN:-0}

# Require explicit MODE for P2/CMA so restarts can NEVER silently reset LR/dataloader!
if [[ -z $MODE ]]; then
  if [[ $STAGE == p1 ]]; then
    MODE=fresh
  else
    echo "[launch_puro2b_5090] ERROR: MODE must be explicitly set to 'transition' or 'resume' for STAGE=$STAGE" >&2
    exit 2
  fi
fi

case "${STAGE}:${MODE}" in
  p1:fresh|p1:resume|p2:transition|p2:resume|cma:transition|cma:resume) ;;
  *)
    echo "[launch_puro2b_5090] ERROR: Invalid STAGE=$STAGE MODE=$MODE" >&2
    exit 2
    ;;
esac

# Validate canonical decimal integers BEFORE arithmetic (blocks Bash octal e.g. 03000 -> 1536!)
_require_uint() {
  local name="$1" val="$2"
  if [[ ! $val =~ ^(0|[1-9][0-9]*)$ ]]; then
    echo "[launch_puro2b_5090] ERROR: $name must be a canonical base-10 integer (got '$val')" >&2
    exit 2
  fi
}
_require_uint GLOBAL_BATCH "$GLOBAL_BATCH"
_require_uint PP_SIZE "$PP_SIZE"
_require_uint NGPU "$NGPU"
_require_uint NNODES "$NNODES"
_require_uint NODE_RANK "$NODE_RANK"
_require_uint MICRO_BATCH "$MICRO_BATCH"
_require_uint MASTER_PORT "$MASTER_PORT"
_require_uint LOG_INTERVAL "$LOG_INTERVAL"
if (( LOG_INTERVAL < 1 )); then
  echo "[launch_puro2b_5090] ERROR: LOG_INTERVAL must be >= 1 (got $LOG_INTERVAL)" >&2
  exit 2
fi

if (( GLOBAL_BATCH != 1536 )); then
  echo "[launch_puro2b_5090] ERROR: Recipe coordinates require GLOBAL_BATCH=1536 (got $GLOBAL_BATCH)" >&2
  exit 2
fi
if (( PP_SIZE < 1 || NGPU < 1 || NNODES < 1 || MICRO_BATCH < 1 )); then
  echo "[launch_puro2b_5090] ERROR: Invalid positive topology integers (NGPU=$NGPU NNODES=$NNODES PP_SIZE=$PP_SIZE MBS=$MICRO_BATCH)" >&2
  exit 2
fi
if (( NODE_RANK < 0 || NODE_RANK >= NNODES )); then
  echo "[launch_puro2b_5090] ERROR: NODE_RANK=$NODE_RANK out of range [0, $NNODES)" >&2
  exit 2
fi
WORLD_SIZE=$((NGPU * NNODES))
if (( WORLD_SIZE % PP_SIZE != 0 )); then
  echo "[launch_puro2b_5090] ERROR: WORLD_SIZE=$WORLD_SIZE not divisible by PP_SIZE=$PP_SIZE" >&2
  exit 2
fi
DP_SIZE=$((WORLD_SIZE / PP_SIZE))
if (( GLOBAL_BATCH % (DP_SIZE * MICRO_BATCH) != 0 )); then
  echo "[launch_puro2b_5090] ERROR: GLOBAL_BATCH=$GLOBAL_BATCH not divisible by DP*MBS=$((DP_SIZE * MICRO_BATCH)) (WORLD_SIZE=$WORLD_SIZE, PP=$PP_SIZE)" >&2
  exit 2
fi
if (( NNODES > 1 )) && [[ $MASTER_ADDR == "localhost" || $MASTER_ADDR == "::1" || $MASTER_ADDR == "[::1]" || $MASTER_ADDR =~ ^127\. ]]; then
  echo "[launch_puro2b_5090] ERROR: Multinode launch (NNODES=$NNODES) requires non-loopback MASTER_ADDR (got $MASTER_ADDR)" >&2
  exit 2
fi
if [[ ! $EMPTY_UNUSED_MEMORY_LEVEL =~ ^[012]$ ]]; then
  echo "[launch_puro2b_5090] ERROR: EMPTY_UNUSED_MEMORY_LEVEL must be 0, 1, or 2 (got $EMPTY_UNUSED_MEMORY_LEVEL)" >&2
  exit 2
fi
if [[ ! $SELECTIVE_RECOMPUTE =~ ^[01]$ ]]; then
  echo "[launch_puro2b_5090] ERROR: SELECTIVE_RECOMPUTE must be 0 or 1 (got '$SELECTIVE_RECOMPUTE')" >&2
  exit 2
fi
if [[ ! $BLOCK_RECOMPUTE_LAYERS =~ ^[0123]$ ]]; then
  echo "[launch_puro2b_5090] ERROR: BLOCK_RECOMPUTE_LAYERS must be 0, 1, 2, or 3 (got '$BLOCK_RECOMPUTE_LAYERS')" >&2
  exit 2
fi
if (( BLOCK_RECOMPUTE_LAYERS > 0 && SELECTIVE_RECOMPUTE == 1 )); then
  echo "[launch_puro2b_5090] ERROR: BLOCK_RECOMPUTE_LAYERS=$BLOCK_RECOMPUTE_LAYERS and SELECTIVE_RECOMPUTE=1 are mutually exclusive" >&2
  exit 2
fi
if [[ $CMA_POLICY != legacy && $CMA_POLICY != official_lr ]]; then
  echo "[launch_puro2b_5090] ERROR: Unsupported CMA_POLICY='$CMA_POLICY' (expected legacy or official_lr)" >&2
  exit 2
fi
if [[ ! $ALLOW_CUSTOM_CKPT_PATHS =~ ^[01]$ ]]; then
  echo "[launch_puro2b_5090] ERROR: ALLOW_CUSTOM_CKPT_PATHS must be 0 or 1 (got '$ALLOW_CUSTOM_CKPT_PATHS')" >&2
  exit 2
fi
case "$ATTENTION_BACKEND" in
  flash|fused|auto|unfused|local) ;;
  *)
    echo "[launch_puro2b_5090] ERROR: Unsupported ATTENTION_BACKEND='$ATTENTION_BACKEND' (expected flash|fused|auto|unfused|local)" >&2
    exit 2
    ;;
esac
if [[ -n ${PURO_BF16_COMM_MAX_INFLIGHT:-} && ! $PURO_BF16_COMM_MAX_INFLIGHT =~ ^[1-9][0-9]*$ ]]; then
  echo "[launch_puro2b_5090] ERROR: PURO_BF16_COMM_MAX_INFLIGHT must be a positive base-10 integer (got '$PURO_BF16_COMM_MAX_INFLIGHT')" >&2
  exit 2
fi

# Verify anchored PP_LAYOUT grammar, stage count == PP_SIZE, canonical base-10 counts, sum == 28 layers
if [[ ! $PP_LAYOUT =~ ^E[t0-9\*\|]+L$ ]]; then
  echo "[launch_puro2b_5090] ERROR: Malformed PP_LAYOUT '$PP_LAYOUT' (disallowed chars, trailing delimiter, or newline)" >&2
  exit 2
fi
_layout_layers=0
_layout_stages=0
IFS='|' read -ra _stages <<< "$PP_LAYOUT"
_n_stages=${#_stages[@]}
for (( _si=0; _si < _n_stages; _si++ )); do
  _st="${_stages[$_si]}"
  _layout_stages=$((_layout_stages + 1))
  _pat='^t(\*([1-9][0-9]*))?$'
  if (( _n_stages == 1 )); then
    _pat='^Et(\*([1-9][0-9]*))?L$'
  elif (( _si == 0 )); then
    _pat='^Et(\*([1-9][0-9]*))?$'
  elif (( _si == _n_stages - 1 )); then
    _pat='^t(\*([1-9][0-9]*))?L$'
  fi
  if [[ ! $_st =~ $_pat ]]; then
    echo "[launch_puro2b_5090] ERROR: Malformed PP_LAYOUT stage '$_st' in '$PP_LAYOUT'" >&2
    exit 2
  fi
  if [[ -n ${BASH_REMATCH[2]:-} ]]; then
    _layout_layers=$((_layout_layers + BASH_REMATCH[2]))
  else
    _layout_layers=$((_layout_layers + 1))
  fi
done
if (( _layout_stages != PP_SIZE || _layout_layers != 28 )); then
  echo "[launch_puro2b_5090] ERROR: PP_LAYOUT='$PP_LAYOUT' has $_layout_stages stages / $_layout_layers layers (expected $PP_SIZE / 28)" >&2
  exit 2
fi

# Strict allowlist for trailing "$@" (normalizing --flag=value via ${arg%%=*}, closing P1-07 bypass!)
_expect_val=0
for _arg in "$@"; do
  if [[ $_arg == -* ]]; then
    if (( _expect_val == 1 )); then
      echo "[launch_puro2b_5090] ERROR: Missing value before extra flag '$_arg'" >&2
      exit 2
    fi
    _flag="${_arg%%=*}"
    _has_eq=0
    [[ $_arg == *=* ]] && _has_eq=1
    case "$_flag" in
      --log-memory-to-tensorboard|--profile|--record-memory-history)
        ;;
      --timing-log-level|--timing-log-option|\
      --eval-interval|--eval-iters|--seed|\
      --profile-step-start|--profile-step-end)
        if (( _has_eq == 0 )); then
          _expect_val=1
        fi
        ;;
      *)
        echo "[launch_puro2b_5090] ERROR: Disallowed extra flag '$_arg' (only whitelisted diagnostic/memory flags allowed)" >&2
        exit 2
        ;;
    esac
  else
    if (( _expect_val == 0 )); then
      echo "[launch_puro2b_5090] ERROR: Unexpected positional extra arg '$_arg'" >&2
      exit 2
    fi
    _expect_val=0
  fi
done
if (( _expect_val == 1 )); then
  echo "[launch_puro2b_5090] ERROR: Trailing extra flag missing its value" >&2
  exit 2
fi

# Safety: P2 and CMA finishing default to Blockwise FP8 unless explicitly overridden
if [[ ($STAGE == p2 || $STAGE == cma) && $PRECISION == nvfp4 && ${ALLOW_P2_NVFP4:-0} != 1 ]]; then
  echo "[launch_puro2b_5090] Enforcing PRECISION=fp8 for STAGE=$STAGE finishing (set ALLOW_P2_NVFP4=1 to override)." >&2
  PRECISION=fp8
fi

# Strict environment hygiene: explicitly disable ALL experimental hooks (P2-14)
export PURO_FAST_MOE=0
export PURO_STRIPE_SHUFFLE=0
export PURO_TE_FP8_LM_HEAD=0
export PURO_FP8_LM_HEAD=0
export PURO_CHUNKED_LM_CE=""
export PURO_BLOCK_ATTNRES=0
export PURO_ENGRAM=0
export PURO_MTP_SUBSAMPLE=1.0
export PURO_NVFP4_SIM=0
export PURO_REGMIX_ALLOW_WRAP=0
export PURO_NO_BATCH_P2P_SYNC="${PURO_NO_BATCH_P2P_SYNC:-0}"
export PURO_BF16_COMM_ALLREDUCE="${PURO_BF16_COMM_ALLREDUCE:-0}"
export PURO_BF16_COMM_MAX_INFLIGHT="${PURO_BF16_COMM_MAX_INFLIGHT:-2}"
export PURO_CPU_THD_METADATA="${PURO_CPU_THD_METADATA:-0}"
export PURO_TP1_FAST_BATCH="${PURO_TP1_FAST_BATCH:-0}"
if [[ ! $PURO_BF16_COMM_ALLREDUCE =~ ^[01]$ || ! $PURO_NO_BATCH_P2P_SYNC =~ ^[01]$ || ! $PURO_CPU_THD_METADATA =~ ^[01]$ || ! $PURO_TP1_FAST_BATCH =~ ^[01]$ ]]; then
  echo "[launch_puro2b_5090] ERROR: PURO_BF16_COMM_ALLREDUCE, PURO_NO_BATCH_P2P_SYNC, PURO_CPU_THD_METADATA, and PURO_TP1_FAST_BATCH must be 0 or 1" >&2
  exit 2
fi
# Prevent stale NVTE_*_ATTN overrides from conflicting with Megatron --attention-backend.
# Default ATTENTION_BACKEND=flash locks FlashAttention-2 (2.7.3) via NVTE_FLASH_ATTN_V4=0,
# eliminating cuDNN THD plan-cache VRAM leak (+4.4 MiB/step) and beta FA4 sm_120 crash.
unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN || true
if [[ $ATTENTION_BACKEND == flash ]]; then
  export NVTE_FLASH_ATTN_V4=0
fi
if [[ ${ALLOW_CUSTOM_ALLOC_CONF:-0} == 1 ]]; then
  export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-backend:native,expandable_segments:False}"
else
  export PYTORCH_ALLOC_CONF="backend:native,expandable_segments:False"
fi
unset PYTORCH_CUDA_ALLOC_CONF || true

# Canonical dataset manifest & order artifact SHA-256 bindings (P1-09)
P1_MANIFEST_SHA256="c14454bf47321cfb23edeccbe9d986536264767701a5fcfd68c04daf5ba8cba2"
P2_MANIFEST_SHA256="d12feaa36a311dd80d185320f02f26b89e463a805bc2a08ed218be969091b0af"
P1_ORDER_SHA256="c4c1b0de5a056416fc467bea12d257f4734424fc8d55ccd17a0f6fdafc58f0b3"
P1_MAX_SAMPLES=107271168
P1_ORDER="${ORDER_ROOT}/v1_regmix_5090_reversible/v1_phase1_regmix_reversible_order.npy"

case "$RECIPE" in
  A)
    RECIPE_TAG="A"
    P1_STEPS=69838
    P1_SAMPLES=107271168
    P1_TERM_LR="0.00103847632916"
    P2_SAMPLES=136717824
    P2_LR_DECAY_SAMPLES_COOL=134051328
    TOTAL_STEPS=158847
    TOTAL_SAMPLES=243988992
    CMA_ENTRY_STEP=154500
    CMA_CONST_LR_LEGACY="6.022847805122e-05"
    CMA_CONST_LR_COOL="4.076955868869541e-05"
    P2_ORDER="${ORDER_ROOT}/v1_p2_5090_compressed/p2_trans44b_term200b_tot560b_order.npy"
    P2_ORDER_SHA256="10e3eba62cc6aa5d2fe97111af890d92fcf0b0c62aa57f7872b312080c80ca70"
    ;;
  B+|B_PLUS)
    RECIPE_TAG="Bplus"
    P1_STEPS=55631
    P1_SAMPLES=85449216
    P1_TERM_LR="0.00110332883263"
    P2_SAMPLES=161132544
    P2_LR_DECAY_SAMPLES_COOL=158631936
    TOTAL_STEPS=160535
    TOTAL_SAMPLES=246581760
    CMA_ENTRY_STEP=156000
    CMA_CONST_LR_LEGACY="5.726460626849476e-05"
    CMA_CONST_LR_COOL="4.077488396591488e-05"
    P2_ORDER="${ORDER_ROOT}/v1_p2_5090_compressed/p2_trans44b_term200b_tot660b_order.npy"
    P2_ORDER_SHA256="f18659eed7e0a14b9f49d1d113becaa9bf3214dbfbbf9992973dc68f2f50a5f5"
    ;;
  B)
    RECIPE_TAG="B"
    P1_STEPS=55631
    P1_SAMPLES=85449216
    P1_TERM_LR="0.00110332883263"
    P2_SAMPLES=140759040
    P2_LR_DECAY_SAMPLES_COOL=137295360
    TOTAL_STEPS=147271
    TOTAL_SAMPLES=226208256
    CMA_ENTRY_STEP=142500
    CMA_CONST_LR_LEGACY="6.692134286874e-05"
    CMA_CONST_LR_COOL="4.077491014045268e-05"
    P2_ORDER="${ORDER_ROOT}/v1_p2_5090_compressed/p2_trans44b_term200b_tot577b_order.npy"
    P2_ORDER_SHA256="03f24caa5803954d789c274cb9037b93ff0a4b5bba64927ba305ba899a7a0bee"
    ;;
  C+|C_PLUS)
    RECIPE_TAG="Cplus"
    P1_STEPS=49273
    P1_SAMPLES=75683328
    P1_TERM_LR="0.00114107377501"
    P2_SAMPLES=134277120
    P2_LR_DECAY_SAMPLES_COOL=130622976
    TOTAL_STEPS=136693
    TOTAL_SAMPLES=209960448
    CMA_ENTRY_STEP=132000
    CMA_CONST_LR_LEGACY="7.071984930363131e-05"
    CMA_CONST_LR_COOL="4.077697481654596e-05"
    P2_ORDER="${ORDER_ROOT}/v1_p2_5090_compressed/p2_trans44b_term200b_tot550b_order.npy"
    P2_ORDER_SHA256="663ed45243ef1d2a347164c117d969fb42670560b6b6b792a90059bb1f0f39b1"
    ;;
  C)
    RECIPE_TAG="C"
    P1_STEPS=49273
    P1_SAMPLES=75683328
    P1_TERM_LR="0.00114107377501"
    P2_SAMPLES=129394176
    P2_LR_DECAY_SAMPLES_COOL=125885952
    TOTAL_STEPS=133514
    TOTAL_SAMPLES=205077504
    CMA_ENTRY_STEP=129000
    CMA_CONST_LR_LEGACY="7.060786339664e-05"
    CMA_CONST_LR_COOL="4.077582779107360e-05"
    P2_ORDER="${ORDER_ROOT}/v1_p2_5090_compressed/p2_trans44b_term200b_tot530b_order.npy"
    P2_ORDER_SHA256="f6db92548b1200d67ac9418ef57ca4818bd7bb3e0ac379b890ebe8ff05056680"
    ;;
  *)
    echo "[launch_puro2b_5090] ERROR: Unknown RECIPE=$RECIPE (expected A, B+, B_PLUS, B, C+, C_PLUS, or C)" >&2
    exit 2
    ;;
esac

if [[ $CMA_POLICY == official_lr ]]; then
  P2_LR_DECAY_SAMPLES="$P2_LR_DECAY_SAMPLES_COOL"
  CMA_CONST_LR="$CMA_CONST_LR_COOL"
  POLICY_SUFFIX="_cool"
else
  P2_LR_DECAY_SAMPLES="$P2_SAMPLES"
  CMA_CONST_LR="$CMA_CONST_LR_LEGACY"
  POLICY_SUFFIX=""
fi

# Optional bounded Phase-1 stop step (e.g. 2h dev backfill P1_STOP_STEP=1150) — changes ONLY --exit-interval!
P1_EXIT_STEP="$P1_STEPS"
if [[ -n $P1_STOP_STEP ]]; then
  if [[ $STAGE != p1 ]]; then
    echo "[launch_puro2b_5090] ERROR: P1_STOP_STEP is only permitted for STAGE=p1 (got STAGE=$STAGE P1_STOP_STEP=$P1_STOP_STEP)" >&2
    exit 2
  fi
  if [[ ! $P1_STOP_STEP =~ ^[1-9][0-9]{0,4}$ ]]; then
    echo "[launch_puro2b_5090] ERROR: P1_STOP_STEP must be a canonical 1..5 digit positive integer (got '$P1_STOP_STEP')" >&2
    exit 2
  fi
  if (( P1_STOP_STEP > P1_STEPS )); then
    echo "[launch_puro2b_5090] ERROR: P1_STOP_STEP=$P1_STOP_STEP exceeds RECIPE=$RECIPE P1_STEPS=$P1_STEPS" >&2
    exit 2
  fi
  P1_EXIT_STEP="$P1_STOP_STEP"
fi

# Validate CKPT_STEP contract (canonical decimal, prevents octal & cross-recipe mismatch!)
if [[ -n ${CKPT_STEP:-} ]]; then
  if [[ ! $CKPT_STEP =~ ^[1-9][0-9]*$ ]]; then
    echo "[launch_puro2b_5090] ERROR: CKPT_STEP must be a canonical base-10 positive integer (got '$CKPT_STEP')" >&2
    exit 2
  fi
  if [[ $STAGE == p2 && $MODE == transition ]]; then
    if (( CKPT_STEP != P1_STEPS )); then
      echo "[launch_puro2b_5090] ERROR: RECIPE=$RECIPE STAGE=p2 transition requires CKPT_STEP=$P1_STEPS (got $CKPT_STEP)" >&2
      exit 2
    fi
  elif [[ $STAGE == cma && $MODE == transition ]]; then
    if (( CKPT_STEP != CMA_ENTRY_STEP )); then
      echo "[launch_puro2b_5090] ERROR: RECIPE=$RECIPE STAGE=cma transition requires CKPT_STEP=$CMA_ENTRY_STEP (got $CKPT_STEP)" >&2
      exit 2
    fi
  else
    echo "[launch_puro2b_5090] ERROR: CKPT_STEP is only permitted for p2/cma MODE=transition (got STAGE=$STAGE MODE=$MODE CKPT_STEP=$CKPT_STEP)" >&2
    exit 2
  fi
fi

# Stage-isolated checkpoint paths so P2/CMA never clobber reversible P1 branch checkpoints!
case "$STAGE" in
  p1)
    DEFAULT_LOAD="${RUN_DIR}/ckpt_p1"
    DEFAULT_SAVE="${RUN_DIR}/ckpt_p1"
    ;;
  p2)
    DEFAULT_SAVE="${RUN_DIR}/ckpt_p2_${RECIPE_TAG}${POLICY_SUFFIX}"
    if [[ $MODE == transition ]]; then
      DEFAULT_LOAD="${RUN_DIR}/ckpt_p1"
    else
      DEFAULT_LOAD="${DEFAULT_SAVE}"
    fi
    ;;
  cma)
    DEFAULT_SAVE="${RUN_DIR}/ckpt_cma_${RECIPE_TAG}${POLICY_SUFFIX}"
    if [[ $MODE == transition ]]; then
      DEFAULT_LOAD="${RUN_DIR}/ckpt_p2_${RECIPE_TAG}${POLICY_SUFFIX}"
    else
      DEFAULT_LOAD="${DEFAULT_SAVE}"
    fi
    ;;
esac
LOAD_PATH="${LOAD_PATH:-$DEFAULT_LOAD}"
SAVE_PATH="${SAVE_PATH:-$DEFAULT_SAVE}"

# Enforce strict recipe/CMA-policy checkpoint root isolation on P2/CMA (P1 backup overrides stay permitted)
if [[ ($STAGE == p2 || $STAGE == cma) && $ALLOW_CUSTOM_CKPT_PATHS != 1 ]]; then
  if [[ "${LOAD_PATH%/}" != "${DEFAULT_LOAD%/}" || "${SAVE_PATH%/}" != "${DEFAULT_SAVE%/}" ]]; then
    echo "[launch_puro2b_5090] ERROR: Custom LOAD_PATH/SAVE_PATH override rejected for STAGE=$STAGE (expected LOAD=$DEFAULT_LOAD SAVE=$DEFAULT_SAVE; set ALLOW_CUSTOM_CKPT_PATHS=1 for authorized migration)" >&2
    exit 2
  fi
fi

# Helper: resolve max committed step AND its root dir across persistent & non_persistent trackers.
# Fails closed (returns non-zero) on malformed tracker files!
# On equal step ties, Megatron checkpointing.py selects non_persistent, so use >= in persistent->non_persistent order.
_RESOLVED_STEP=0
_RESOLVED_CKPT_DIR=""
resolve_latest_tracker() {
  local dir="$1" max_s=0 best_dir="" raw s tf base
  for base in "$dir" "$dir/non_persistent"; do
    tf="$base/latest_checkpointed_iteration.txt"
    if [[ -f "$tf" ]]; then
      raw=$(cat "$tf")
      if [[ $raw =~ ^[[:space:]]*([1-9][0-9]*)[[:space:]]*$ ]]; then
        s="${BASH_REMATCH[1]}"
      else
        echo "[launch_puro2b_5090] ERROR: Malformed tracker file $tf (content='$raw')" >&2
        return 2
      fi
      if (( s >= max_s )); then
        max_s=$s
        best_dir="$base/iter_$(printf '%07d' "$s")"
      fi
    fi
  done
  _RESOLVED_STEP=$max_s
  _RESOLVED_CKPT_DIR="$best_dir"
  return 0
}

# Helper: resolve exact checkpoint directory Megatron loads for explicit --ckpt-step transitions.
# Per Puro-Megatron checkpointing.py:1225-1249, Megatron selects non_persistent when its tracker
# equals the requested --ckpt-step; fails closed on malformed non_persistent tracker files!
_RESOLVED_STEP_DIR=""
resolve_explicit_step_dir() {
  local dir="$1" target_step="$2" np_tf raw np_s
  np_tf="$dir/non_persistent/latest_checkpointed_iteration.txt"
  if [[ -f "$np_tf" ]]; then
    raw=$(cat "$np_tf")
    if [[ $raw =~ ^[[:space:]]*([1-9][0-9]*)[[:space:]]*$ ]]; then
      np_s="${BASH_REMATCH[1]}"
    else
      echo "[launch_puro2b_5090] ERROR: Malformed non_persistent tracker file $np_tf (content='$raw')" >&2
      return 2
    fi
    if (( np_s == target_step )); then
      _RESOLVED_STEP_DIR="$dir/non_persistent/iter_$(printf '%07d' "$target_step")"
      return 0
    fi
  fi
  _RESOLVED_STEP_DIR="$dir/iter_$(printf '%07d' "$target_step")"
  return 0
}

verify_ckpt_dir_integrity() {
  local ckpt_dir="$1"
  shift
  if [[ ! -d "$ckpt_dir" ]]; then
    echo "[launch_puro2b_5090] ERROR: Checkpoint directory missing: $ckpt_dir" >&2
    return 2
  fi
  local guard_py py_bin
  guard_py="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/ckpt_retention_guard.py"
  if [[ ! -f "$guard_py" ]]; then
    echo "[launch_puro2b_5090] ERROR: Required checkpoint verifier missing: $guard_py" >&2
    return 2
  fi
  py_bin="${PYTHON_BIN:-$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)}"
  if [[ -z $py_bin ]]; then
    echo "[launch_puro2b_5090] ERROR: Python interpreter required for checkpoint verification" >&2
    return 2
  fi
  PYTHONPATH="${PURO_MEGATRON_ROOT}${PYTHONPATH:+:$PYTHONPATH}" \
    "$py_bin" "$guard_py" --verify-ckpt "$ckpt_dir" "$@" || {
    echo "[launch_puro2b_5090] ERROR: Checkpoint failed full DCP/CRC/metadata verification: $ckpt_dir" >&2
    return 2
  }
  return 0
}

has_any_tracker() {
  local dir="$1"
  [[ -f "$dir/latest_checkpointed_iteration.txt" || -f "$dir/non_persistent/latest_checkpointed_iteration.txt" ]]
}

model_args=(
  --use-mcore-models
  --num-layers 28
  --hidden-size 2048
  --ffn-hidden-size 6144
  --num-attention-heads 16
  --group-query-attention
  --num-query-groups 8
  --kv-channels 128
  --seq-length 4096
  --max-position-embeddings 4096
  --position-embedding-type rope
  --rotary-base 10000
  --rotary-percent 1.0
  --attention-dropout 0.0
  --attention-type thd
  --attention-backend "$ATTENTION_BACKEND"
  --hidden-dropout 0.0
  --swiglu
  --init-method-std 0.018
  --normalization RMSNorm
  --qk-layernorm
  --untie-embeddings-and-output-weights
  --disable-bias-linear
  --attention-softmax-in-fp32
  --accumulate-allreduce-grads-in-fp32
)

optimizer_args=(
  --micro-batch-size "$MICRO_BATCH"
  --global-batch-size "$GLOBAL_BATCH"
  --clip-grad 1.0
  --weight-decay 0.1
  --optimizer muon_hyperball
  --muon-hyperball-scalar-optimizer adam
  --muon-hyperball-eps 1e-12
  --muon-hyperball-lr-mult 10.0
  --muon-qkv-norm-mode separate
  --muon-swiglu-norm-mode separate
  --muon-qkv-ns-mode separate
  --muon-swiglu-ns-mode separate
  --adam-beta1 0.9
  --adam-beta2 0.95
  --bf16
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl te
  --calculate-per-token-loss
  --manual-gc
  --rerun-mode skip
  --use-distributed-optimizer
  --layerwise-optimizer-memory-balance
  --overlap-grad-reduce
  --overlap-param-gather
  --tensor-model-parallel-size 1
  --context-parallel-size 1
  --pipeline-model-parallel-size "$PP_SIZE"
  --pipeline-model-parallel-layout "$PP_LAYOUT"
  --use-tp-pp-dp-mapping
)

if (( BLOCK_RECOMPUTE_LAYERS > 0 )); then
  optimizer_args+=(
    --recompute-granularity full
    --recompute-method block
    --recompute-num-layers "$BLOCK_RECOMPUTE_LAYERS"
  )
elif (( SELECTIVE_RECOMPUTE == 1 )); then
  optimizer_args+=(--recompute-granularity selective --recompute-modules core_attn)
fi
if (( EMPTY_UNUSED_MEMORY_LEVEL > 0 )); then
  optimizer_args+=(--empty-unused-memory-level "$EMPTY_UNUSED_MEMORY_LEVEL")
fi

if [[ $PRECISION == fp8 ]]; then
  optimizer_args+=(--fp8-format e4m3 --fp8-recipe blockwise)
elif [[ $PRECISION == nvfp4 ]]; then
  export NVTE_NVFP4_4OVER6=none
  optimizer_args+=(--fp4-format e2m1 --fp4-recipe nvfp4)
else
  echo "[launch_puro2b_5090] ERROR: Unsupported PRECISION=$PRECISION (expected fp8 or nvfp4)" >&2
  exit 2
fi

data_args=(
  --valid-data-path "${DATA_ROOT}/test_npy"
  --tokenizer-type NullTokenizer
  --vocab-size 151936
  --data-cache-path "$RUN_DIR/data_cache"
  --tiktoken-pattern v2
  --eos-token-id 151645
  --num-workers 2
)

runtime_args=(
  --log-interval "$LOG_INTERVAL"
  --tensorboard-log-interval "$LOG_INTERVAL"
  --eval-iters 5
  --eval-interval 200
  --log-throughput
  --log-timers-to-tensorboard
  --timing-log-level 0
  --timing-log-option minmax
  --ckpt-format torch_dist
  --distributed-timeout-minutes 60
  --tensorboard-dir "$RUN_DIR/tb"
  --load "$LOAD_PATH"
  --save "$SAVE_PATH"
)

case "$STAGE" in
  p1)
    export PURO_REGMIX_ORDER_NPY="$P1_ORDER"
    export PURO_REGMIX_REQUIRED_SAMPLES="$P1_SAMPLES"
    export PURO_REGMIX_MANIFEST_SHA256="$P1_MANIFEST_SHA256"
    data_args+=(--train-data-path "${DATA_ROOT}/phase1_v1_npy")
    stage_args=(
      --train-samples "$P1_MAX_SAMPLES"
      --lr-decay-samples "$P1_MAX_SAMPLES"
      --lr-warmup-samples 1536000
      --lr 0.005
      --min-lr 0.0005
      --lr-decay-style power
      --lr-power-decay-samples 1536000
      --lr-power-exponent 0.5
      --exit-interval "$P1_EXIT_STEP"
      --diag-interval 100
      --save-interval 2500
      --non-persistent-save-interval 500
      --non-persistent-ckpt-type global
      --non-persistent-ckpt-num-to-keep 2
    )
    if [[ $MODE == resume ]]; then
      stage_args+=(--exit-on-missing-checkpoint)
    fi
    ;;
  p2)
    export PURO_REGMIX_ORDER_NPY="$P2_ORDER"
    export PURO_REGMIX_REQUIRED_SAMPLES="$P2_SAMPLES"
    export PURO_REGMIX_MANIFEST_SHA256="$P2_MANIFEST_SHA256"
    data_args+=(--train-data-path "${DATA_ROOT}/phase2_v2_bytoken_npy")
    stage_args=(
      --train-samples "$TOTAL_SAMPLES"
      --lr "$P1_TERM_LR"
      --min-lr 1e-5
      --lr-decay-style linear
      --lr-warmup-samples 0
      --lr-decay-samples "$P2_LR_DECAY_SAMPLES"
      --phase-transition-iterations "$P1_STEPS"
      --exit-interval "$CMA_ENTRY_STEP"
      --diag-interval 100
      --dist-ckpt-strictness assume_ok_unexpected
      --exit-on-missing-checkpoint
      --save-interval 1500
      --non-persistent-save-interval 500
      --non-persistent-ckpt-type global
      --non-persistent-ckpt-num-to-keep 2
    )
    if [[ $MODE == transition ]]; then
      stage_args+=(
        --override-opt-param-scheduler
        --reset-opt-param-scheduler-progress
        --reset-train-dataloader-progress
        --no-load-rng
        --ckpt-step "$P1_STEPS"
      )
    fi
    ;;
  cma)
    export PURO_REGMIX_ORDER_NPY="$P2_ORDER"
    export PURO_REGMIX_REQUIRED_SAMPLES="$P2_SAMPLES"
    export PURO_REGMIX_MANIFEST_SHA256="$P2_MANIFEST_SHA256"
    data_args+=(--train-data-path "${DATA_ROOT}/phase2_v2_bytoken_npy")
    stage_args=(
      --train-samples "$TOTAL_SAMPLES"
      --lr "$CMA_CONST_LR"
      --min-lr "$CMA_CONST_LR"
      --lr-decay-style constant
      --lr-warmup-samples 0
      --lr-decay-samples "$P2_LR_DECAY_SAMPLES"
      --phase-transition-iterations "$P1_STEPS"
      --diag-interval 100
      --dist-ckpt-strictness assume_ok_unexpected
      --exit-on-missing-checkpoint
      --save-interval 500
      --non-persistent-save-interval 100
      --non-persistent-ckpt-type global
      --non-persistent-ckpt-num-to-keep 5
    )
    if [[ $MODE == transition ]]; then
      stage_args+=(
        --override-opt-param-scheduler
        --ckpt-step "$CMA_ENTRY_STEP"
      )
    fi
    ;;
esac

# Pre-launch checkpoint-step & duplicate-transition lifecycle guards (P0 completed-stage guard!)
# Evaluated even in DRY_RUN when CHECK_CKPT_LIFECYCLE=1 (and ALWAYS when DRY_RUN != 1).
if [[ $DRY_RUN != 1 || ${CHECK_CKPT_LIFECYCLE:-0} == 1 ]]; then
  case "${STAGE}:${MODE}" in
    p1:fresh)
      if [[ $LOAD_PATH != "$SAVE_PATH" ]]; then
        echo "[launch_puro2b_5090] ERROR: External LOAD_PATH ($LOAD_PATH != $SAVE_PATH) is forbidden in STAGE=p1 MODE=fresh" >&2
        exit 2
      fi
      if has_any_tracker "$SAVE_PATH" || has_any_tracker "$LOAD_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Existing persistent/non-persistent tracker found in $SAVE_PATH; use MODE=resume!" >&2
        exit 2
      fi
      ;;
    p1:resume)
      if [[ "${LOAD_PATH%/}" != "${SAVE_PATH%/}" ]] && has_any_tracker "$SAVE_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Destination $SAVE_PATH already populated while resuming from external LOAD_PATH=$LOAD_PATH; refusing potential rewind (resume directly from $SAVE_PATH)!" >&2
        exit 2
      fi
      resolve_latest_tracker "$LOAD_PATH"
      _loaded=$_RESOLVED_STEP
      if (( _loaded <= 0 || _loaded > P1_EXIT_STEP )); then
        echo "[launch_puro2b_5090] ERROR: Invalid P1 resume step $_loaded in $LOAD_PATH (expected 0 < step <= $P1_EXIT_STEP)" >&2
        exit 2
      fi
      verify_ckpt_dir_integrity "$_RESOLVED_CKPT_DIR" \
        --expect-iter "$_loaded" \
        --expect-lr-decay-style power \
        --expect-lr-decay-samples "$P1_MAX_SAMPLES" \
        --expect-phase-transition-iter 0
      if (( _loaded == P1_EXIT_STEP )); then
        echo "[launch_puro2b_5090] Stage p1 (RECIPE=$RECIPE) verified complete at step $P1_EXIT_STEP ($_RESOLVED_CKPT_DIR); exiting cleanly."
        exit 0
      fi
      ;;
    p2:transition)
      if has_any_tracker "$SAVE_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Destination $SAVE_PATH already populated; refusing duplicate P2 transition (use MODE=resume)!" >&2
        exit 2
      fi
      resolve_explicit_step_dir "$LOAD_PATH" "$P1_STEPS"
      verify_ckpt_dir_integrity "$_RESOLVED_STEP_DIR" \
        --expect-iter "$P1_STEPS" \
        --expect-lr-decay-style power \
        --expect-lr-decay-samples "$P1_MAX_SAMPLES" \
        --expect-phase-transition-iter 0
      ;;
    p2:resume)
      if [[ "${LOAD_PATH%/}" != "${SAVE_PATH%/}" ]] && has_any_tracker "$SAVE_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Destination $SAVE_PATH already populated while resuming from external LOAD_PATH=$LOAD_PATH; refusing potential rewind (resume directly from $SAVE_PATH)!" >&2
        exit 2
      fi
      resolve_latest_tracker "$LOAD_PATH"
      _loaded=$_RESOLVED_STEP
      if (( _loaded < P1_STEPS || _loaded > CMA_ENTRY_STEP )); then
        echo "[launch_puro2b_5090] ERROR: Invalid P2 resume step $_loaded in $LOAD_PATH (expected $P1_STEPS <= step <= $CMA_ENTRY_STEP)" >&2
        exit 2
      fi
      verify_ckpt_dir_integrity "$_RESOLVED_CKPT_DIR" \
        --expect-iter "$_loaded" \
        --expect-lr-decay-style linear \
        --expect-lr-decay-samples "$P2_LR_DECAY_SAMPLES" \
        --expect-phase-transition-iter "$P1_STEPS"
      if (( _loaded == CMA_ENTRY_STEP )); then
        echo "[launch_puro2b_5090] Stage p2 (RECIPE=$RECIPE) verified complete at CMA entry step $CMA_ENTRY_STEP ($_RESOLVED_CKPT_DIR); exiting cleanly."
        exit 0
      fi
      ;;
    cma:transition)
      if has_any_tracker "$SAVE_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Destination $SAVE_PATH already populated; refusing duplicate CMA transition (use MODE=resume)!" >&2
        exit 2
      fi
      resolve_explicit_step_dir "$LOAD_PATH" "$CMA_ENTRY_STEP"
      verify_ckpt_dir_integrity "$_RESOLVED_STEP_DIR" \
        --expect-iter "$CMA_ENTRY_STEP" \
        --expect-lr-decay-style linear \
        --expect-lr-decay-samples "$P2_LR_DECAY_SAMPLES" \
        --expect-phase-transition-iter "$P1_STEPS"
      ;;
    cma:resume)
      if [[ "${LOAD_PATH%/}" != "${SAVE_PATH%/}" ]] && has_any_tracker "$SAVE_PATH"; then
        echo "[launch_puro2b_5090] ERROR: Destination $SAVE_PATH already populated while resuming from external LOAD_PATH=$LOAD_PATH; refusing potential rewind (resume directly from $SAVE_PATH)!" >&2
        exit 2
      fi
      resolve_latest_tracker "$LOAD_PATH"
      _loaded=$_RESOLVED_STEP
      if (( _loaded < CMA_ENTRY_STEP || _loaded > TOTAL_STEPS )); then
        echo "[launch_puro2b_5090] ERROR: Invalid CMA resume step $_loaded in $LOAD_PATH (expected $CMA_ENTRY_STEP <= step <= $TOTAL_STEPS)" >&2
        exit 2
      fi
      verify_ckpt_dir_integrity "$_RESOLVED_CKPT_DIR" \
        --expect-iter "$_loaded" \
        --expect-lr-decay-style constant \
        --expect-lr-decay-samples "$P2_LR_DECAY_SAMPLES" \
        --expect-phase-transition-iter "$P1_STEPS"
      if (( _loaded == TOTAL_STEPS )); then
        echo "[launch_puro2b_5090] Stage cma (RECIPE=$RECIPE) verified complete at final step $TOTAL_STEPS ($_RESOLVED_CKPT_DIR); exiting cleanly."
        exit 0
      fi
      ;;
  esac
fi

cmd=(
  python -m torch.distributed.run
  --nnodes "$NNODES"
  --node-rank "$NODE_RANK"
  --nproc-per-node "$NGPU"
  --master-addr "$MASTER_ADDR"
  --master-port "$MASTER_PORT"
  "$PURO_MEGATRON_ROOT/pretrain_gpt.py"
  "${model_args[@]}"
  "${optimizer_args[@]}"
  "${data_args[@]}"
  "${runtime_args[@]}"
  "${stage_args[@]}"
  "$@"
)

if [[ $DRY_RUN == 1 ]]; then
  echo "RECIPE=$RECIPE RECIPE_TAG=$RECIPE_TAG CMA_POLICY=$CMA_POLICY STAGE=$STAGE MODE=$MODE PRECISION=$PRECISION ATTN=$ATTENTION_BACKEND NVTE_FLASH_ATTN_V4=${NVTE_FLASH_ATTN_V4:-unset} BLOCK_RECOMPUTE_LAYERS=$BLOCK_RECOMPUTE_LAYERS LOG_INTERVAL=$LOG_INTERVAL DP=$DP_SIZE PURO_REGMIX_ORDER_NPY=$PURO_REGMIX_ORDER_NPY PURO_REGMIX_REQUIRED_SAMPLES=$PURO_REGMIX_REQUIRED_SAMPLES PURO_BF16_COMM_ALLREDUCE=$PURO_BF16_COMM_ALLREDUCE PURO_BF16_COMM_MAX_INFLIGHT=$PURO_BF16_COMM_MAX_INFLIGHT PURO_CPU_THD_METADATA=$PURO_CPU_THD_METADATA PURO_TP1_FAST_BATCH=$PURO_TP1_FAST_BATCH"
  printf '%q ' "${cmd[@]}"
  echo
  exit 0
fi

# Verify order artifact SHA-256 before launching (P1-09)
if [[ ${SKIP_ORDER_SHA256:-0} != 1 ]]; then
  _exp_order_sha="$P2_ORDER_SHA256"
  if [[ $STAGE == p1 ]]; then
    _exp_order_sha="$P1_ORDER_SHA256"
  fi
  if [[ ! -f "$PURO_REGMIX_ORDER_NPY" ]]; then
    echo "[launch_puro2b_5090] ERROR: Order file missing: $PURO_REGMIX_ORDER_NPY" >&2
    exit 2
  fi
  _got_order_sha=$(sha256sum "$PURO_REGMIX_ORDER_NPY" | awk '{print $1}')
  if [[ $_got_order_sha != "$_exp_order_sha" ]]; then
    echo "[launch_puro2b_5090] ERROR: Order SHA-256 mismatch for $PURO_REGMIX_ORDER_NPY (expected $_exp_order_sha, got $_got_order_sha)" >&2
    exit 2
  fi
fi

mkdir -p "$SAVE_PATH" "$RUN_DIR/tb" "$RUN_DIR/data_cache"
exec "${cmd[@]}"
