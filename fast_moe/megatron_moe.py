"""Megatron-Core drop-in integration for FastGroupedMoE (EP=1, TP=1) and
batched 3D Newton-Schulz for MuonHyperball.

Activated inside Puro-Megatron only when ``PURO_FAST_MOE=1`` is set in the
environment; when unset or 0, upstream Puro-Megatron behavior is unchanged.
"""

from __future__ import annotations

import os
import warnings
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ops import (
    compute_routing_indices,
    fast_moe_permute,
    fast_moe_unpermute_weighted,
    triton_sigmoid_bias_topk,
    triton_swiglu,
)


def newton_schulz_batched_3d(
    x: torch.Tensor,
    steps: int,
    coefficient_type: str = "quintic",
    eps: float = 1e-7,
) -> torch.Tensor:
    """Exact batched 3D equivalent of emerging_optimizers.muon_utils.newton_schulz.

    Args:
        x: Float32 tensor of shape ``(E, M, N)``.
        steps: Number of Newton-Schulz iterations (e.g. 5).
        coefficient_type: Coefficient set name (``"quintic"``, ``"polar_express"``, etc.).
        eps: Normalization epsilon.

    Returns:
        Float32 tensor of shape ``(E, M, N)`` orthogonalized per expert slice.
    """
    from emerging_optimizers.orthogonalized_optimizers.muon_utils import (
        _COEFFICIENT_SETS,
        get_coefficient_iterator,
    )

    if x.ndim != 3:
        raise ValueError(f"Expected 3D tensor (E, M, N), got shape {tuple(x.shape)}")
    if x.dtype != torch.float32:
        raise ValueError(f"Expected float32 tensor, got {x.dtype}")

    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT

    X = F.normalize(x, p=2, dim=(-2, -1), eps=eps)

    if coefficient_type not in _COEFFICIENT_SETS:
        raise ValueError(f"Invalid coefficient type for batched 3D NS: {coefficient_type}")
    iter_mode = "cycle" if coefficient_type != "polar_express" else "repeat_last"
    coeff_iter = get_coefficient_iterator(steps, _COEFFICIENT_SETS[coefficient_type], mode=iter_mode)

    if torch.get_float32_matmul_precision() == "medium":
        X = X.to(torch.bfloat16)

    for a, b, c in coeff_iter:
        A = torch.bmm(X, X.mT)
        B = torch.baddbmm(A, A, A, alpha=c, beta=b)
        X = torch.baddbmm(X, B, X, alpha=1.0, beta=a)

    X = X.to(torch.float32)
    if transpose:
        X = X.mT
    return X


@cache
def _warn_bf16_grouped_mm(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 12:
        warnings.warn(
            "FastGroupedMoE v3 BF16 uses torch._grouped_mm, which can synchronize "
            "with the CPU on sm_120+ (including RTX 5090).",
            RuntimeWarning,
            stacklevel=2,
        )


def build_fast_grouped_experts(num_local_experts: int, config):
    """Build a MegatronModule holding batched 3D expert weights for torch._grouped_mm."""
    from megatron.core.transformer.module import MegatronModule

    class FastGroupedExperts(MegatronModule):
        """Batched 3D expert weights in (E, out, in) layout for zero-copy torch._grouped_mm."""

        def __init__(self, num_experts: int, cfg):
            super().__init__(config=cfg)
            self.num_local_experts = num_experts
            self.hidden_size = cfg.hidden_size
            self.moe_ffn_hidden_size = (
                cfg.moe_ffn_hidden_size if cfg.moe_ffn_hidden_size is not None else cfg.ffn_hidden_size
            )
            assert cfg.gated_linear_unit, "FastGroupedExperts requires SwiGLU (--swiglu)."
            assert not cfg.add_bias_linear, "FastGroupedExperts requires --disable-bias-linear."

            device = torch.device("cpu") if cfg.use_cpu_initialization else torch.cuda.current_device()
            dtype = cfg.params_dtype

            # Stored in standard Megatron (E, out, in) layout so .transpose(1, 2) is zero-copy col-major B
            self.weight_fc1 = nn.Parameter(
                torch.empty(
                    (num_experts, 2 * self.moe_ffn_hidden_size, self.hidden_size),
                    device=device,
                    dtype=dtype,
                )
            )
            self.weight_fc2 = nn.Parameter(
                torch.empty(
                    (num_experts, self.hidden_size, self.moe_ffn_hidden_size),
                    device=device,
                    dtype=dtype,
                )
            )

            if cfg.perform_initialization:
                with torch.no_grad():
                    for e in range(num_experts):
                        cfg.init_method(self.weight_fc1[e])
                        cfg.output_layer_init_method(self.weight_fc2[e])

            # Attributes for Megatron DDP and batched 3D MuonHyperball
            for p in (self.weight_fc1, self.weight_fc2):
                setattr(p, "allreduce", True)
                setattr(p, "is_expert_batched_matrix", True)
                setattr(p, "expert_tp", False)
            setattr(self.weight_fc1, "is_swiglu_fc1_batched", True)

        def forward(
            self,
            x_in: torch.Tensor,
            offs: torch.Tensor,
            fp8_meta: tuple | None = None,
        ) -> torch.Tensor:
            if fp8_meta is not None:
                from .fp8_triton_ops import fast_fp8_grouped_experts_forward

                if len(fp8_meta) == 11:
                    (
                        probs, tok_ids, dst_row, inv_dst, counts,
                        pad_starts, pad_counts, pad_offs, m_pad_max, topk, tile_meta,
                    ) = fp8_meta
                else:
                    (
                        probs, tok_ids, dst_row, inv_dst, counts,
                        pad_starts, pad_counts, pad_offs, m_pad_max, topk,
                    ) = fp8_meta
                    tile_meta = None
                return fast_fp8_grouped_experts_forward(
                    x_in,
                    probs,
                    self.weight_fc1,
                    self.weight_fc2,
                    tok_ids,
                    dst_row,
                    inv_dst,
                    counts,
                    pad_starts,
                    pad_counts,
                    pad_offs,
                    m_pad_max,
                    topk,
                    tile_meta=tile_meta,
                )
            if self.training and os.environ.get("PURO_NVFP4_SIM", "0") == "1":
                from .nvfp4_sim import nvfp4_sim_active, nvfp4_grouped_mm_sim

                if nvfp4_sim_active():
                    return nvfp4_grouped_mm_sim(x_in, self.weight_fc1, self.weight_fc2, offs, triton_swiglu)
            if x_in.dtype == torch.bfloat16:
                _warn_bf16_grouped_mm(x_in.device)
            fc1_out = torch._grouped_mm(x_in, self.weight_fc1.transpose(1, 2), offs=offs)
            act_out = triton_swiglu(fc1_out)
            return torch._grouped_mm(act_out, self.weight_fc2.transpose(1, 2), offs=offs)

    return FastGroupedExperts(num_local_experts, config)


class _RouterLinearFn(torch.autograd.Function):
    """Memory-lean high-precision router projection: saves BF16 (x, w) and upcasts on-the-fly."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, dt: torch.dtype):
        ctx.save_for_backward(x, w)
        ctx.dt = dt
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.linear(x.to(dt), w.to(dt))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w = ctx.saved_tensors
        dt = ctx.dt
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = grad_out.to(dt)
            gx = (g @ w.to(dt)).to(x.dtype) if ctx.needs_input_grad[0] else None
            gw = (g.t() @ x.to(dt)).to(w.dtype) if ctx.needs_input_grad[1] else None
        return gx, gw, None


def _router_logits(
    x_2d: torch.Tensor, router_w: torch.Tensor, router_dtype: str | torch.dtype | None
) -> torch.Tensor:
    if router_dtype in ("fp32", torch.float32):
        return _RouterLinearFn.apply(x_2d, router_w, torch.float32)
    if router_dtype in ("fp64", torch.float64):
        return _RouterLinearFn.apply(x_2d, router_w, torch.float64)
    return F.linear(x_2d, router_w.to(x_2d.dtype))


def fast_moe_layer_forward(moe_layer, hidden_states: torch.Tensor, padding_mask=None):
    """GPU forward pass for EP=1, TP=1 MoELayer with zero-atomic permutation.

    Reuses ``moe_layer.router.weight`` directly so parameter names, optimizer routing
    (AdamW for router), and aux_loss logging stay fully compatible with Puro-Megatron.
    Invokes ``moe_layer.experts(...)`` via nn.Module.__call__ (and fires router pre-hooks)
    so Megatron DDP ``--overlap-param-gather`` finishes async parameter all-gathers before
    any parameter is read.
    """
    from megatron.core.transformer.moe.moe_utils import (
        MoEAuxLossAutoScaler,
        save_to_aux_losses_tracker,
    )

    cfg = moe_layer.config
    orig_shape = hidden_states.shape
    H = cfg.hidden_size
    E = cfg.num_moe_experts
    k = cfg.moe_router_topk

    x_2d = hidden_states.reshape(-1, H)
    T = x_2d.shape[0]

    # Fire router forward pre-hooks so DDP overlap-param-gather syncs router.weight before use
    for hook in moe_layer.router._forward_pre_hooks.values():
        hook(moe_layer.router, (x_2d,))

    # 1. Project in the configured router dtype, then score in FP32.
    router_w = moe_layer.router.weight
    router_dtype = getattr(cfg, "moe_router_dtype", None)
    logits_raw = _router_logits(x_2d, router_w, router_dtype)
    use_sigmoid = getattr(cfg, "moe_router_score_function", "softmax") == "sigmoid"
    use_alf_bias = getattr(cfg, "moe_router_enable_expert_bias", False) and moe_layer.router.expert_bias is not None
    need_pi = moe_layer.training and torch.is_grad_enabled()
    fused_p_i = None

    if (
        use_sigmoid
        and not cfg.moe_router_force_load_balancing
        and E <= 64
        and 1 <= k <= 4
        and os.environ.get("PURO_FAST_MOE_NO_FUSED_ROUTER", "0") != "1"
    ):
        bias_t = None
        if use_alf_bias:
            moe_layer.router._maintain_float32_expert_bias()
            bias_t = moe_layer.router.expert_bias
        probs, topk_idx, fused_p_i = triton_sigmoid_bias_topk(
            logits_raw, bias_t, k, x_2d.dtype, compute_pi=need_pi
        )
        scores_full = None
    else:
        logits = logits_raw.float()
        scores_full = torch.sigmoid(logits) if use_sigmoid else torch.softmax(logits, dim=-1)

        if cfg.moe_router_force_load_balancing:
            base = torch.arange(T, device=x_2d.device, dtype=torch.int64).unsqueeze(1)
            offsets = torch.arange(k, device=x_2d.device, dtype=torch.int64).unsqueeze(0)
            topk_idx = (base * k + offsets) % E
            topk_vals = torch.gather(logits, 1, topk_idx)
            probs = torch.softmax(topk_vals, dim=-1).to(x_2d.dtype)
        elif use_alf_bias:
            moe_layer.router._maintain_float32_expert_bias()
            scores_for_routing = scores_full + moe_layer.router.expert_bias.float().unsqueeze(0)
            _, topk_idx = torch.topk(scores_for_routing, k, dim=-1)
            probs_f = torch.gather(scores_full, 1, topk_idx)
            if k > 1 or not use_sigmoid:
                probs_f = probs_f / (probs_f.sum(dim=-1, keepdim=True) + 1e-20)
            probs = probs_f.to(x_2d.dtype)
        elif cfg.moe_router_pre_softmax or use_sigmoid:
            probs_f, topk_idx = torch.topk(scores_full, k, dim=-1)
            if use_sigmoid and k > 1:
                probs_f = probs_f / (probs_f.sum(dim=-1, keepdim=True) + 1e-20)
            probs = probs_f.to(x_2d.dtype)
        else:
            topk_vals, topk_idx = torch.topk(logits, k, dim=-1)
            probs = torch.softmax(topk_vals, dim=-1).to(x_2d.dtype)

    # Optional DeepSeek-V3 routed_scaling_factor (e.g. 2.0 / 2.5 to match Dense MLP init output variance)
    topk_scale = getattr(cfg, "moe_router_topk_scaling_factor", None)
    _env_ts = os.environ.get("PURO_MOE_TOPK_SCALE", "").strip()
    if _env_ts:
        topk_scale = float(_env_ts)
    if topk_scale is not None and float(topk_scale) != 1.0:
        probs = probs * float(topk_scale)

    use_fp8_experts = os.environ.get("PURO_FAST_MOE_FP8", "0") == "1"

    # 2. GPU-only routing indices (zero host sync)
    tile_meta = None
    if use_fp8_experts:
        from .fp8_triton_ops import compute_padded_routing_indices

        tok_ids, dst_row, inv_order, counts, pad_starts, pad_counts, pad_offs, m_pad_max, tile_meta = (
            compute_padded_routing_indices(topk_idx, E, align=16, return_tile_meta=True)
        )
        offs = pad_offs
    else:
        tok_ids, inv_order, counts, offs = compute_routing_indices(topk_idx, E)

    # Accumulate token counts for Megatron's distributed expert_bias update (in finalize_model_grads).
    # Optional DeepSeek-V3 annealing freeze: set PURO_MOE_BIAS_FREEZE_FRAC=0.90 to freeze bias in final 10%.
    if (
        moe_layer.training
        and torch.is_grad_enabled()
        and getattr(cfg, "moe_router_enable_expert_bias", False)
        and moe_layer.router.local_tokens_per_expert is not None
    ):
        bias_frozen = False
        freeze_frac_s = os.environ.get("PURO_MOE_BIAS_FREEZE_FRAC", "")
        if freeze_frac_s:
            try:
                from megatron.training import get_args as _get_args

                _a = _get_args()
                if getattr(_a, "train_samples", None) and _a.consumed_train_samples >= int(
                    float(freeze_frac_s) * _a.train_samples
                ):
                    bias_frozen = True
            except Exception:
                pass
        if not bias_frozen:
            with torch.no_grad():
                moe_layer.router.local_tokens_per_expert += counts.to(
                    moe_layer.router.local_tokens_per_expert.dtype
                )

    # 3. Switch/GShard load balancing aux loss (and balance metric tracking even when aux_loss=0)
    aux_coeff = cfg.moe_aux_loss_coeff
    if isinstance(aux_coeff, (list, tuple)):
        aux_coeff = aux_coeff[0] if aux_coeff else 0.0
    lb_type = cfg.moe_router_load_balancing_type
    if isinstance(lb_type, (list, tuple)):
        lb_type = lb_type[0] if lb_type else "none"

    if moe_layer.training and torch.is_grad_enabled():
        f_i = counts.float() / (T * k)
        if fused_p_i is not None:
            p_i = fused_p_i
        else:
            # Normalize scores for sigmoid so balanced load always yields raw_lb == 1.0
            scores_prob = (
                scores_full / (scores_full.sum(dim=-1, keepdim=True) + 1e-20)
                if use_sigmoid
                else scores_full
            )
            p_i = scores_prob.mean(dim=0)
        raw_lb = E * torch.sum(f_i * p_i)
        num_layers = cfg.num_layers + (cfg.mtp_num_layers or 0)
        if aux_coeff and aux_coeff > 0.0 and lb_type != "none":
            aux_loss = raw_lb * float(aux_coeff)
            save_to_aux_losses_tracker(
                "load_balancing_loss",
                raw_lb,
                moe_layer.layer_number,
                num_layers,
                reduce_group=None,
                reduce_group_has_dp=False,
            )
            if cfg.calculate_per_token_loss:
                probs = MoEAuxLossAutoScaler.apply(probs, aux_loss * T)
            else:
                probs = MoEAuxLossAutoScaler.apply(probs, aux_loss)
        elif getattr(cfg, "moe_router_enable_expert_bias", False):
            # Log balance metric without injecting aux_loss gradient
            save_to_aux_losses_tracker(
                "load_balancing_loss",
                raw_lb.detach(),
                moe_layer.layer_number,
                num_layers,
                reduce_group=None,
                reduce_group_has_dp=False,
            )

    # 4. Zero-atomic Triton permute -> experts.__call__ (triggers DDP pre-hook!) -> weighted unpermute
    if use_fp8_experts:
        fp8_meta = (
            probs, tok_ids, dst_row, inv_order, counts,
            pad_starts, pad_counts, pad_offs, m_pad_max, k, tile_meta,
        )
        out = moe_layer.experts(x_2d, offs, fp8_meta)
    else:
        x_perm = fast_moe_permute(x_2d, tok_ids, inv_order, k)
        fc2_out = moe_layer.experts(x_perm, offs)
        out = fast_moe_unpermute_weighted(fc2_out, probs, inv_order, k)

    # 5. Optional Shared Expert (DeepSeekMoE style, reusing Megatron's SharedExpertMLP)
    if moe_layer.use_shared_expert:
        shared_out = moe_layer.shared_experts(hidden_states)
        out = out + shared_out.reshape(-1, H)

    return out.reshape(orig_shape), None
