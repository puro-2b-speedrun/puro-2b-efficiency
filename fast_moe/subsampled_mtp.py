"""Subsampled & Loss-Guided Hard-Token Multi-Token Prediction (MTP) Helper.

Standard MTP-1 computes a second full [S, B, V=151936] vocabulary GEMM and
cross-entropy loss over 100% of tokens, adding ~16% FLOPs and ~4.98 GB of
BF16 logits activation memory on the last pipeline stage (causing 32 GB RTX 5090
pressure and ~30% step slowdown on True-2B).

This module subsamples token positions RIGHT BEFORE the MTP vocabulary head
(keeping full causal context intact inside the MTP Transformer layer!) using
one of three env-controlled policies:
  - ``PURO_MTP_SUBSAMPLE`` (float in (0, 1], default 1.0 = vanilla full MTP)
  - ``PURO_MTP_SUBSAMPLE_MODE``:
      * ``random``: uniform random K tokens from valid (unmasked) positions
      * ``hard``:   Top-K highest main-LM-loss tokens (loss-guided focus on
                    math/code/reasoning tokens instead of trivial stopwords!)
      * ``mix``:    K/2 highest main-loss tokens + K/2 uniform random remaining
                    tokens (low-variance unbiased coverage + hard-token focus)
"""

from __future__ import annotations

import os
import torch


def get_mtp_subsample_config() -> tuple[float, str]:
    frac = float(os.environ.get("PURO_MTP_SUBSAMPLE", "1.0"))
    mode = os.environ.get("PURO_MTP_SUBSAMPLE_MODE", "mix").strip().lower()
    if mode not in ("random", "hard", "mix"):
        mode = "mix"
    return frac, mode


def select_mtp_token_indices(
    main_loss: torch.Tensor | None,
    loss_mask: torch.Tensor,
    frac: float,
    mode: str = "mix",
) -> torch.Tensor:
    """Return [B, K] int64 token positions along S for subsampled MTP head.

    All selection operations are strictly detached (zero gradient through indices).
    ``K`` is rounded to a multiple of 16 (when S >= 16) for optimal Tensor Core
    GEMM alignment on H100 and RTX 5090.
    """
    B, S = loss_mask.shape
    raw_k = max(1, int(round(S * frac)))
    if S >= 16:
        K = max(16, (raw_k // 16) * 16)
        K = min(K, S)
    else:
        K = min(raw_k, S)

    device = loss_mask.device
    valid = loss_mask > 0.5
    invalid_pen = (~valid).to(torch.float32) * 1e9

    if mode == "random" or main_loss is None:
        score = torch.rand((B, S), device=device, dtype=torch.float32) - invalid_pen
        return torch.topk(score, k=K, dim=1, sorted=False).indices

    # Detach main CE loss so token selection never distorts main-head gradients
    ml = main_loss.detach().float()
    if ml.shape != (B, S):
        ml = ml.reshape(B, S)

    jitter = 1e-5 * torch.rand((B, S), device=device, dtype=torch.float32)
    hard_score = (ml + jitter).masked_fill_(~valid, -torch.inf)

    if mode == "hard" or K < 2:
        return torch.topk(hard_score, k=K, dim=1, sorted=False).indices

    # mode == "mix": K_hard hardest + K_rand uniform random from remaining valid tokens
    K_hard = K // 2
    K_rand = K - K_hard
    sel_hard = torch.topk(hard_score, k=K_hard, dim=1, sorted=False).indices

    # When valid tokens run out, prefer unused padding to any hard token.
    rand_score = torch.rand((B, S), device=device, dtype=torch.float32) - invalid_pen
    rand_score.scatter_(1, sel_hard, -2e9)
    sel_rand = torch.topk(rand_score, k=K_rand, dim=1, sorted=False).indices
    return torch.cat([sel_hard, sel_rand], dim=1)


def gather_mtp_subbatch(
    h_mtp: torch.Tensor,
    mtp_labels: torch.Tensor,
    loss_mask: torch.Tensor,
    sel_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather subsampled [K, B, H], [B, K] labels/mask, and scalar num_tokens_sub."""
    # h_mtp is [S, B, H] (Megatron sequence-first convention)
    H = h_mtp.shape[-1]
    h_bsh = h_mtp.transpose(0, 1)  # [B, S, H]
    idx_h = sel_idx.unsqueeze(-1).expand(-1, -1, H)
    h_sub = torch.gather(h_bsh, 1, idx_h).transpose(0, 1).contiguous()  # [K, B, H]
    lbl_sub = torch.gather(mtp_labels, 1, sel_idx).contiguous()         # [B, K]
    msk_sub = torch.gather(loss_mask, 1, sel_idx).contiguous()          # [B, K]
    num_tokens_sub = msk_sub.sum().clamp_min(1.0)
    return h_sub, lbl_sub, msk_sub, num_tokens_sub
