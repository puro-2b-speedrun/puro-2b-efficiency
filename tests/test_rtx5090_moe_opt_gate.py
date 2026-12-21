import os
import sys
import torch
import torch.nn.functional as F

os.environ["PURO_FAST_MOE"] = "1"
os.environ["PURO_FAST_MOE_FP8"] = "1"
os.environ["PURO_FAST_MOE_FP8_FULL_WGRAD"] = "0"
os.environ["PURO_FAST_MOE_FP8_CACHE"] = "1"
os.environ["PURO_FAST_MOE_FP8_STATIC_CACHE"] = "1"

import fast_moe.fp8_triton_ops as fp8_ops

device = torch.device("cuda:0")
torch.manual_seed(42)

E, H, F_dim, T, K = 16, 2048, 768, 4096, 3

def cos(a, b):
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()

def run_step(x, probs, w1, w2, topk_idx, fuse_mg: bool, drop_fc2: bool, with_tm: bool):
    os.environ["PURO_FAST_MOE_FUSE_MAIN_GRAD"] = "1" if fuse_mg else "0"
    os.environ["PURO_FAST_MOE_DROP_FC2"] = "1" if drop_fc2 else "0"
    if with_tm:
        tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max, tm = (
            fp8_ops.compute_padded_routing_indices(topk_idx, E, align=16, return_tile_meta=True)
        )
    else:
        tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max = (
            fp8_ops.compute_padded_routing_indices(topk_idx, E, align=16, return_tile_meta=False)
        )
        tm = None
    out = fp8_ops.fast_fp8_grouped_experts_forward(
        x, probs, w1, w2, tok_ids, dst_row, inv_dst, counts, pad_starts, pad_counts, pad_offs, m_pad_max, K, tile_meta=tm
    )
    return out

# 1. Exact parity: FusedMG=1 + DropFC2=0/1 + tile_meta vs FusedMG=0 reference (incl. 2 empty experts + 2 microbatches!)
x_base = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
p_base = torch.softmax(torch.randn(T, K, device=device, dtype=torch.float32), dim=-1).to(torch.bfloat16)
w1_base = torch.randn(E, 2 * F_dim, H, device=device, dtype=torch.bfloat16) * 0.02
w2_base = torch.randn(E, H, F_dim, device=device, dtype=torch.bfloat16) * 0.02
g_out = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
# Force experts 0 and 15 to be empty!
topk_idx = torch.randint(1, E - 1, (T, K), device=device, dtype=torch.int64)

# Reference (non-fused, DropFC2=0)
x0 = x_base.clone().requires_grad_(True)
p0 = p_base.clone().requires_grad_(True)
w1_0 = torch.nn.Parameter(w1_base.clone())
w2_0 = torch.nn.Parameter(w2_base.clone())
fp8_ops.clear_fp8_weight_cache(free_static=True)
y0 = run_step(x0, p0, w1_0, w2_0, topk_idx, fuse_mg=False, drop_fc2=False, with_tm=False)
y0.backward(g_out)
mg1_ref = w1_0.grad.float().clone()
mg2_ref = w2_0.grad.float().clone()
# Second microbatch accumulation
w1_0.grad = None; w2_0.grad = None
y0_2 = run_step(x0, p0, w1_0, w2_0, topk_idx, fuse_mg=False, drop_fc2=False, with_tm=False)
y0_2.backward(g_out * 0.7)
mg1_ref += w1_0.grad.float()
mg2_ref += w2_0.grad.float()

for drop_fc2 in (False, True):
    x1 = x_base.clone().requires_grad_(True)
    p1 = p_base.clone().requires_grad_(True)
    w1_1 = torch.nn.Parameter(w1_base.clone())
    w2_1 = torch.nn.Parameter(w2_base.clone())
    w1_1.main_grad = torch.zeros_like(w1_1, dtype=torch.float32)
    w2_1.main_grad = torch.zeros_like(w2_1, dtype=torch.float32)
    w1_1.grad_added_to_main_grad = False
    w2_1.grad_added_to_main_grad = False
    fp8_ops.clear_fp8_weight_cache(free_static=True)

    # Zero-sync check on MB1
    y1 = run_step(x1, p1, w1_1, w2_1, topk_idx, fuse_mg=True, drop_fc2=drop_fc2, with_tm=True)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y1_sync = run_step(x1, p1, w1_1, w2_1, topk_idx, fuse_mg=True, drop_fc2=drop_fc2, with_tm=True)
        y1_sync.backward(g_out)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    assert w1_1.grad_added_to_main_grad and w2_1.grad_added_to_main_grad, "grad_added_to_main_grad not set!"
    assert w1_1.grad is not None and w1_1.grad.shape == w1_1.shape and w1_1.grad.abs().max().item() == 0.0
    assert w1_1.main_grad[0].abs().max().item() == 0.0 and w1_1.main_grad[15].abs().max().item() == 0.0
    assert w2_1.main_grad[0].abs().max().item() == 0.0 and w2_1.main_grad[15].abs().max().item() == 0.0

    dx_cos = cos(x1.grad, x0.grad)  # note x0 accumulated 2x? compare single-step below
    # Accumulate MB2
    y1_2 = run_step(x1, p1, w1_1, w2_1, topk_idx, fuse_mg=True, drop_fc2=drop_fc2, with_tm=True)
    y1_2.backward(g_out * 0.7)

    c_y = cos(y1_sync, y0)
    c_mg1 = cos(w1_1.main_grad, mg1_ref)
    c_mg2 = cos(w2_1.main_grad, mg2_ref)
    c_dx = cos(x1.grad, x0.grad)
    c_dp = cos(p1.grad, p0.grad)
    print(f"[Parity drop_fc2={drop_fc2}] y={c_y:.6f} dx={c_dx:.6f} dp={c_dp:.6f} mg1={c_mg1:.6f} mg2={c_mg2:.6f} zsync=OK")
    assert min(c_y, c_dx, c_dp, c_mg1, c_mg2) > 0.99999, f"Parity failed! {(c_y, c_dx, c_dp, c_mg1, c_mg2)}"

# 2. Static Cache + Eval + Bucket Refresh + REAL CUDA Graph multi-step weight freshness test!
class DummyBucket:
    def __init__(self, params):
        self.params = params

fp8_ops.clear_fp8_weight_cache(free_static=True)
fp8_ops._SEEN_FINISH_PARAM_SYNC = False
os.environ["PURO_FAST_MOE_FUSE_MAIN_GRAD"] = "1"
os.environ["PURO_FAST_MOE_DROP_FC2"] = "1"

w1_cg = torch.nn.Parameter(w1_base.clone())
w2_cg = torch.nn.Parameter(w2_base.clone())
w1_cg.main_grad = torch.zeros_like(w1_cg, dtype=torch.float32)
w2_cg.main_grad = torch.zeros_like(w2_cg, dtype=torch.float32)
x_in = x_base.clone().requires_grad_(True)
p_in = p_base.clone().requires_grad_(True)
g_in = g_out.clone()

# Warmup outside capture (allocates persistent static buffers)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        w1_cg.main_grad.zero_(); w2_cg.main_grad.zero_()
        x_in.grad = None; p_in.grad = None
        y = run_step(x_in, p_in, w1_cg, w2_cg, topk_idx, fuse_mg=True, drop_fc2=True, with_tm=True)
        y.backward(g_in)
torch.cuda.current_stream().wait_stream(s)

# Record static buffer data_ptrs
ptr_w1_fwd = fp8_ops._FP8_W_STATIC_CACHE[(id(w1_cg), False)][5].data_ptr()
ptr_w2_bwd = fp8_ops._FP8_W_STATIC_CACHE[(id(w2_cg), True)][5].data_ptr()

# Capture CUDA Graph (zero grads in-place so captured grad buffer addresses stay valid!)
g = torch.cuda.CUDAGraph()
w1_cg.main_grad.zero_(); w2_cg.main_grad.zero_()
x_in.grad.zero_(); p_in.grad.zero_()
with torch.cuda.graph(g):
    y_cg = run_step(x_in, p_in, w1_cg, w2_cg, topk_idx, fuse_mg=True, drop_fc2=True, with_tm=True)
    y_cg.backward(g_in)

bucket = DummyBucket([w1_cg, w2_cg])

for step in range(1, 4):
    # Mutate weights in-place (simulating optimizer + AllGather)
    with torch.no_grad():
        w1_cg.data.mul_(0.9).add_(torch.randn_like(w1_cg) * 0.015)
        w2_cg.data.mul_(0.9).add_(torch.randn_like(w2_cg) * 0.015)

    # Interleave a no_grad eval call on step 2!
    if step == 2:
        with torch.no_grad():
            y_eval = run_step(x_base, p_base, w1_cg, w2_cg, topk_idx, fuse_mg=True, drop_fc2=True, with_tm=True)

    # Refresh static buffers via bucket hook (simulating finish_param_sync)
    fp8_ops.invalidate_fp8_weight_cache()
    fp8_ops.refresh_static_fp8_weight_cache_for_buckets([bucket])

    # Static buffer pointers MUST NOT change!
    assert fp8_ops._FP8_W_STATIC_CACHE[(id(w1_cg), False)][5].data_ptr() == ptr_w1_fwd
    assert fp8_ops._FP8_W_STATIC_CACHE[(id(w2_cg), True)][5].data_ptr() == ptr_w2_bwd

    # Replay captured CUDA Graph!
    w1_cg.main_grad.zero_(); w2_cg.main_grad.zero_()
    x_in.grad.zero_(); p_in.grad.zero_()
    g.replay()
    torch.cuda.synchronize()

    # Eager reference on the EXACT same updated weights (with cache OFF)
    os.environ["PURO_FAST_MOE_FP8_CACHE"] = "0"
    x_ref = x_base.clone().requires_grad_(True)
    p_ref = p_base.clone().requires_grad_(True)
    w1_r = torch.nn.Parameter(w1_cg.detach().clone())
    w2_r = torch.nn.Parameter(w2_cg.detach().clone())
    y_ref = run_step(x_ref, p_ref, w1_r, w2_r, topk_idx, fuse_mg=False, drop_fc2=False, with_tm=True)
    y_ref.backward(g_in)
    os.environ["PURO_FAST_MOE_FP8_CACHE"] = "1"

    cy = cos(y_cg, y_ref)
    cdx = cos(x_in.grad, x_ref.grad)
    cmg1 = cos(w1_cg.main_grad, w1_r.grad.float())
    cmg2 = cos(w2_cg.main_grad, w2_r.grad.float())
    extra = f" eval_y={cos(y_eval, y_ref):.6f}" if step == 2 else ""
    print(f"[CUDAGraph Step {step}] y={cy:.6f} dx={cdx:.6f} mg1={cmg1:.6f} mg2={cmg2:.6f}{extra}")
    assert min(cy, cdx, cmg1, cmg2) > 0.99999, f"CG step {step} stale weights!"
    if step == 2:
        assert cos(y_eval, y_ref) > 0.99999, "Eval parity failed!"

# 3. Also test DP=1 path (_SEEN_FINISH_PARAM_SYNC=False): invalidate_fp8_weight_cache() auto-refreshes!
fp8_ops._SEEN_FINISH_PARAM_SYNC = False
with torch.no_grad():
    w1_cg.data.add_(torch.randn_like(w1_cg) * 0.02)
    w2_cg.data.add_(torch.randn_like(w2_cg) * 0.02)
fp8_ops.invalidate_fp8_weight_cache()
w1_cg.main_grad.zero_(); w2_cg.main_grad.zero_()
x_in.grad.zero_(); p_in.grad.zero_()
g.replay()
torch.cuda.synchronize()
os.environ["PURO_FAST_MOE_FP8_CACHE"] = "0"
x_ref = x_base.clone().requires_grad_(True)
p_ref = p_base.clone().requires_grad_(True)
w1_r = torch.nn.Parameter(w1_cg.detach().clone())
w2_r = torch.nn.Parameter(w2_cg.detach().clone())
y_ref = run_step(x_ref, p_ref, w1_r, w2_r, topk_idx, fuse_mg=False, drop_fc2=False, with_tm=True)
y_ref.backward(g_in)
os.environ["PURO_FAST_MOE_FP8_CACHE"] = "1"
cy = cos(y_cg, y_ref); cmg1 = cos(w1_cg.main_grad, w1_r.grad.float())
print(f"[CUDAGraph DP=1 AutoRefresh] y={cy:.6f} mg1={cmg1:.6f}")
assert min(cy, cmg1) > 0.99999

print("ALL_MERGED_GATES_PASSED!")
