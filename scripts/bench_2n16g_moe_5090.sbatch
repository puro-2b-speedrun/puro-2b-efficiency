#!/usr/bin/env bash
#SBATCH -J exp11_2n16g_moe
#SBATCH -p dev
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:5090:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=384G
#SBATCH --time=0:35:00
#SBATCH -o /home/pcx/projects/puro/diag_moe_5090/exp11_logs/slurm_%j.out
#SBATCH -e /home/pcx/projects/puro/diag_moe_5090/exp11_logs/slurm_%j.out

set -euo pipefail
LOG_DIR=/home/pcx/projects/puro/diag_moe_5090/exp11_logs
mkdir -p "$LOG_DIR"
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
echo "=== EXP 11: 2-Node 16x RTX 5090 Cross-Node Benchmark (GBS=1536, Upstream-Merged fast_moe) ==="
echo "JOB_ID=${SLURM_JOB_ID} NODES=${SLURM_JOB_NODELIST} MASTER=${MASTER_ADDR}"
date

CASE_IDX=0

run_case() {
  local name="$1" pp="$2" layout="$3" fmoe="$4" dropfc2="$5" fp8lm="$6" expseg="$7" eval_int="$8"
  shift 8
  CASE_IDX=$((CASE_IDX + 1))
  local port=$((29540 + CASE_IDX))
  local out="${LOG_DIR}/${name}.log"
  echo ">>> CASE ${CASE_IDX}: ${name} | pp=${pp} layout=${layout} fmoe=${fmoe} dropfc2=${dropfc2} fp8lm=${fp8lm} eval_int=${eval_int}"

  # Serialize extra args safely for srun child bash
  local extra_q=""
  for a in "$@"; do
    extra_q+=" $(printf '%q' "$a")"
  done

  if timeout 300 srun --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 bash -lc "
    set -euo pipefail
    source ~/projects/puro/env_5090.sh
    unset PYTORCH_CUDA_ALLOC_CONF || true
    unset NVTE_FLASH_ATTN NVTE_FUSED_ATTN NVTE_UNFUSED_ATTN || true
    export NVTE_FLASH_ATTN_V4=0
    export TRITON_CACHE_DIR=\"/tmp/pcx_triton_exp11_${SLURM_JOB_ID}_\${SLURM_NODEID}\"
    mkdir -p \"\$TRITON_CACHE_DIR\"
    local_rdir=\"/tmp/pcx_diag_exp11_${SLURM_JOB_ID}/${name}\"
    mkdir -p \"\$local_rdir/data_cache\" \"\$local_rdir/tb\"
    trap 'rm -rf \"\$local_rdir\"' EXIT

    export PURO_FAST_MOE=${fmoe}
    export PURO_FAST_MOE_FP8=${fmoe}
    export PURO_FAST_MOE_FP8_FULL_WGRAD=0
    export PURO_FAST_MOE_FP8_CACHE=1
    export PURO_FAST_MOE_FP8_STATIC_CACHE=1
    export PURO_FAST_MOE_FUSE_MAIN_GRAD=1
    export PURO_FAST_MOE_DROP_FC2=${dropfc2}
    export PURO_TE_FP8_LM_HEAD=${fp8lm}
    export PURO_BF16_COMM_ALLREDUCE=1
    export PURO_BF16_COMM_MAX_INFLIGHT=1
    export PURO_NO_BATCH_P2P_SYNC=0
    export PURO_MOE_TOPK_SCALE=2.5
    export PURO_ENGRAM=0
    export PURO_BLOCK_ATTNRES=0
    export PURO_MTP_SUBSAMPLE=1.0
    export PURO_NVFP4_SIM=0
    export PURO_STRIPE_SHUFFLE=0
    export PURO_CPU_THD_METADATA=1
    export PURO_TP1_FAST_BATCH=1
    if [[ '${expseg}' == '1' ]]; then
      export PYTORCH_ALLOC_CONF='expandable_segments:True'
    else
      export PYTORCH_ALLOC_CONF='backend:native,expandable_segments:False'
    fi

    python -m torch.distributed.run \
      --nnodes 2 --node-rank \"\$SLURM_NODEID\" --nproc-per-node 8 \
      --master-addr '${MASTER_ADDR}' --master-port '${port}' \
      ~/projects/puro/Puro-Megatron/pretrain_gpt.py \
      --use-mcore-models --num-layers 28 --hidden-size 2048 --ffn-hidden-size 6144 \
      --num-attention-heads 16 --group-query-attention --num-query-groups 8 --kv-channels 128 \
      --seq-length 4096 --max-position-embeddings 4096 --position-embedding-type rope --rotary-base 10000 \
      --rotary-percent 1.0 --attention-dropout 0.0 --attention-type thd --attention-backend flash \
      --hidden-dropout 0.0 --swiglu --init-method-std 0.018 --normalization RMSNorm --qk-layernorm \
      --disable-bias-linear --attention-softmax-in-fp32 --accumulate-allreduce-grads-in-fp32 \
      --untie-embeddings-and-output-weights \
      --micro-batch-size 2 --global-batch-size 1536 --clip-grad 1.0 --weight-decay 0.1 \
      --optimizer muon_hyperball --adam-beta1 0.9 --adam-beta2 0.95 --bf16 \
      --cross-entropy-loss-fusion --cross-entropy-fusion-impl te --calculate-per-token-loss \
      --use-distributed-optimizer --overlap-grad-reduce --layerwise-optimizer-memory-balance \
      --overlap-param-gather --manual-gc --rerun-mode skip \
      --tensor-model-parallel-size 1 --pipeline-model-parallel-size ${pp} --context-parallel-size 1 \
      --pipeline-model-parallel-layout '${layout}' --use-tp-pp-dp-mapping \
      --muon-hyperball-scalar-optimizer adam --muon-hyperball-eps 1e-12 --muon-hyperball-lr-mult 3.5 \
      --muon-qkv-norm-mode separate --muon-swiglu-norm-mode separate \
      --muon-qkv-ns-mode separate --muon-swiglu-ns-mode separate \
      --fp8-format e4m3 --fp8-recipe blockwise \
      --train-data-path /home/dataset/prom/phase1_v1_npy --valid-data-path /home/dataset/prom/test_npy \
      --tokenizer-type NullTokenizer --vocab-size 151936 --data-cache-path \"\$local_rdir/data_cache\" \
      --tiktoken-pattern v2 --eos-token-id 151645 --num-workers 2 \
      --train-samples \$((1536 * 7)) --lr-warmup-samples \$((1536 * 2)) --lr-decay-samples \$((1536 * 7)) \
      --lr-power-decay-samples \$((1536 * 2)) --lr-power-exponent 0.5 --lr 0.0005 --min-lr 0.00005 --lr-decay-style power \
      --eval-interval ${eval_int} --eval-iters 1 --log-interval 1 --log-throughput --log-memory-to-tensorboard \
      --timing-log-level 0 --seed 42 ${extra_q}
  " >"$out" 2>&1; then
    echo "  STATUS=OK"
  else
    echo "  STATUS=FAILED"
    grep -E "OutOfMemoryError|RuntimeError|AssertionError" "$out" | tail -n 3 || true
  fi
  grep -E "elapsed time per iteration|validation loss at iteration|max allocated" "$out" | tail -n 8 || true
}

K2_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 2
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
K3_ARGS=(
  --num-experts 16 --moe-ffn-hidden-size 768 --moe-router-topk 3
  --moe-grouped-gemm --moe-token-dispatcher-type alltoall
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-4
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias
  --moe-router-bias-update-rate 0.002 --moe-router-dtype fp32
)
CG_MOE_ARGS=(
  --moe-expert-capacity-factor 1.0 --moe-pad-expert-input-to-capacity
  --cuda-graph-impl transformer_engine --cuda-graph-scope moe --te-rng-tracker
)

# --- Group 1: BF16 LM Head (Exact production 34726 apples-to-apples, GBS=1536) ---
run_case "M01_dense_bf16lm_pp2_18_10_3L"      2 'Et*18|t*10L'       0 0 0 0 1000 --recompute-granularity full --recompute-method block --recompute-num-layers 3
run_case "M02_k2_bf16lm_pp2_17_11_0L_cg"      2 'Et*17|t*11L'       1 1 0 1 5    "${K2_ARGS[@]}" "${CG_MOE_ARGS[@]}"
run_case "M03_k3_bf16lm_pp2_17_11_0L_cg"      2 'Et*17|t*11L'       1 1 0 1 1000 "${K3_ARGS[@]}" "${CG_MOE_ARGS[@]}"
run_case "M04_k2_bf16lm_pp4_7_8_8_5_cg"       4 'Et*7|t*8|t*8|t*5L' 1 1 0 1 1000 "${K2_ARGS[@]}" "${CG_MOE_ARGS[@]}"

# --- Group 2: FP8 LM Head (PURO_TE_FP8_LM_HEAD=1, GBS=1536) ---
run_case "M05_dense_fp8lm_pp2_15_13_0L"       2 'Et*15|t*13L'       0 0 1 0 1000
run_case "M06_k2_fp8lm_pp2_15_13_0L_cg_nodr"  2 'Et*15|t*13L'       1 0 1 1 1000 "${K2_ARGS[@]}" "${CG_MOE_ARGS[@]}"
run_case "M07_k2_fp8lm_pp2_15_13_0L_cg_drop"  2 'Et*15|t*13L'       1 1 1 1 1000 "${K2_ARGS[@]}" "${CG_MOE_ARGS[@]}"
run_case "M08_k3_fp8lm_pp2_15_13_0L_cg_drop"  2 'Et*15|t*13L'       1 1 1 1 5    "${K3_ARGS[@]}" "${CG_MOE_ARGS[@]}"
run_case "M09_k3_fp8lm_pp4_7_8_8_5_cg_drop"   4 'Et*7|t*8|t*8|t*5L' 1 1 1 1 1000 "${K3_ARGS[@]}" "${CG_MOE_ARGS[@]}"

# Cleanup triton cache on both nodes
srun --ntasks=2 --ntasks-per-node=1 bash -lc "rm -rf /tmp/pcx_triton_exp11_${SLURM_JOB_ID}_\${SLURM_NODEID} /tmp/pcx_diag_exp11_${SLURM_JOB_ID}" || true

python3 - "$LOG_DIR" << 'PY'
import json, os, re, statistics, sys
d = sys.argv[1]
it_re = re.compile(r'iteration\s+(\d+)/\s*(\d+).*?elapsed time per iteration \(ms\):\s*([0-9.]+).*?(?:throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.]+).*?)?lm loss:\s*([0-9.E+\-]+)')
mem_re = re.compile(r'\[Rank\s+(\d+)\].*?max allocated:\s*([0-9.]+)')
val_re = re.compile(r'validation loss at iteration\s+(\d+).*?lm loss value:\s*([0-9.E+\-]+)')
print('\n| Case (2-Node 16x5090, GBS=1536) | Status | Med(ms, it5-7) | vs Dense | Tok/s/GPU | TF/s | MaxAlloc(GiB) | Loss@7 | Eval |')
print('|---|---|---:|---:|---:|---:|---:|---:|---|')
b_bf16 = b_fp8 = None
out = {}
for fn in sorted(os.listdir(d)):
    if not fn.endswith('.log'): continue
    name = fn[:-4]
    txt = open(os.path.join(d, fn), errors='replace').read()
    its = [(int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)) if m.group(4) else 0.0, float(m.group(5))) for m in it_re.finditer(txt)]
    vals = [(int(m.group(1)), float(m.group(2))) for m in val_re.finditer(txt)]
    ok = bool(its) and its[-1][0] == its[-1][1]
    steady = [x[2] for x in its if x[0] >= 5]
    tfs = [x[3] for x in its if x[0] >= 5]
    pk = max((float(m.group(2))/1024.0 for m in mem_re.finditer(txt)), default=0.0)
    ev_s = f'it{vals[0][0]}={vals[0][1]:.3f}' if vals else '-'
    if ok and steady:
        med = statistics.median(steady)
        if name == 'M01_dense_bf16lm_pp2_18_10_3L': b_bf16 = med
        if name == 'M05_dense_fp8lm_pp2_15_13_0L': b_fp8 = med
        ref = b_fp8 if 'fp8lm' in name else b_bf16
        rel = f'{(med/ref-1)*100:+.1f}%' if ref else '-'
        tps = (1536 * 4096 / 16) / (med / 1000.0)
        tf = statistics.median(tfs)
        ll = its[-1][4]
        print(f'| {name} | OK | {med:.1f} | {rel} | {tps:,.0f} | {tf:.1f} | {pk:.2f} | {ll:.4f} | {ev_s} |')
        out[name] = {'status':'OK','med_ms':round(med,1),'rel_vs_dense':rel,'tok_s_gpu':round(tps,1),'tflops':round(tf,1),'max_alloc_gib':round(pk,2),'loss7':round(ll,4),'eval':ev_s}
    else:
        m = re.search(r'(OutOfMemoryError:[^\n]+|AssertionError:[^\n]+|RuntimeError:[^\n]+)', txt)
        err = m.group(1)[:55] if m else 'FAIL'
        print(f'| {name} | FAIL ({err}) | - | - | - | - | {pk:.2f} | - | {ev_s} |')
        out[name] = {'status':'FAIL','err':err,'max_alloc_gib':round(pk,2)}
open(os.path.join(d, 'summary.json'), 'w').write(json.dumps(out, indent=2))
PY
date
