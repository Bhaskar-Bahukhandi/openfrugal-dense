"""
Train-only auxiliary modules and losses for OpenFrugal-Dense v3:
  1. Loss-Guided Dense-Annealed Mixture-of-Depths (mod_mlp / mod_block)
  2. Fast Sampled Multi-Token Prediction (fast_mtp, horizons t+2, t+3)
  3. Latent-JEPA Multi-Horizon InfoNCE Predictor (latent_jepa, horizons t+2, t+4)
  4. Goldilocks Zero-Proxy Token Weighting (downweights trivial & outlier noise tokens)
  5. Exact honest FLOP accounting for all v3 mechanisms

All modules here exist ONLY during training and are completely discarded at inference
(model.state_dict() remains 100% identical to standard dense GPT).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ModelCfg, attn_param_count, swiglu_hidden


def effective_mod_cap(frac: float, mod_cap: float, anneal_start: float, anneal_end: float) -> float:
    if frac < anneal_start:
        return float(mod_cap)
    if frac >= anneal_end:
        return 1.0
    t = (frac - anneal_start) / max(1e-6, anneal_end - anneal_start)
    return float(mod_cap + (1.0 - mod_cap) * t)


def effective_aux_weight(frac: float, base_weight: float, fade_start: float = 0.80, fade_end: float = 0.90) -> float:
    if frac < fade_start:
        return float(base_weight)
    if frac >= fade_end:
        return 0.0
    t = (frac - fade_start) / max(1e-6, fade_end - fade_start)
    return float(base_weight * (1.0 - t))


def goldilocks_loss(
    loss_tok: torch.Tensor,
    frac: float,
    anneal_start: float = 0.75,
    low_q: float = 0.25,
    high_q: float = 0.95,
    low_w: float = 0.25,
    high_w: float = 0.25,
) -> torch.Tensor:
    lt_det = loss_tok.detach().float()
    ql = torch.quantile(lt_det, low_q)
    qh = torch.quantile(lt_det, high_q)
    w = torch.ones_like(lt_det)
    w = torch.where(lt_det < ql, torch.full_like(w, low_w), w)
    w = torch.where(lt_det > qh, torch.full_like(w, high_w), w)
    w = w / w.mean().clamp_min(1e-6)
    if frac >= anneal_start:
        alpha = min(1.0, (frac - anneal_start) / max(1e-6, 1.0 - anneal_start))
        w = (1.0 - alpha) * w + alpha
    return (loss_tok.float() * w).mean()


class V3AuxModules(nn.Module):
    def __init__(
        self,
        d: int,
        n_layer: int,
        mod_type: str = "",
        fast_mtp: bool = False,
        latent_jepa: bool = False,
    ):
        super().__init__()
        self.d = d
        self.n_layer = n_layer
        self.mod_type = mod_type
        self.fast_mtp = fast_mtp
        self.latent_jepa = latent_jepa

        if mod_type in ("mod_mlp", "mod_block"):
            self.routers = nn.ModuleList([nn.Linear(d, 1, bias=True) for _ in range(n_layer)])
            for r in self.routers:
                nn.init.normal_(r.weight, std=0.02)
                nn.init.zeros_(r.bias)
        else:
            self.routers = nn.ModuleList()

        if fast_mtp:
            self.mtp_heads = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in (2, 3)])
            for h in self.mtp_heads:
                nn.init.normal_(h.weight, std=d ** -0.5)
        else:
            self.mtp_heads = nn.ModuleList()

        if latent_jepa:
            self.jepa_heads = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in (2, 4)])
            for h in self.jepa_heads:
                nn.init.normal_(h.weight, std=d ** -0.5)
        else:
            self.jepa_heads = nn.ModuleList()

    def score_layer(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        return self.routers[layer_idx](x.detach()).squeeze(-1).float()

    def router_aux_loss(
        self,
        router_scores: list[tuple[int, torch.Tensor]],
        loss_tok_detached: torch.Tensor,
        mod_cap: float,
    ) -> torch.Tensor:
        if not router_scores:
            return loss_tok_detached.new_zeros(())
        lt = loss_tok_detached.float()
        q_thr = torch.quantile(lt, max(0.0, min(1.0, 1.0 - mod_cap)), dim=1, keepdim=True)
        tgt = (lt >= q_thr).float()
        tot = lt.new_zeros(())
        for _, s in router_scores:
            tot = tot + F.binary_cross_entropy_with_logits(s.float(), tgt)
        return 0.05 * (tot / len(router_scores))

    def fast_mtp_loss(
        self,
        h_final: torch.Tensor,
        targets: torch.Tensor,
        emb_weight: torch.Tensor,
        max_unique: int = 512,
    ) -> tuple[torch.Tensor, int]:
        u_ids = torch.unique(targets.reshape(-1))
        if u_ids.numel() > max_unique:
            perm = torch.randperm(u_ids.numel(), device=u_ids.device)[:max_unique]
            u_ids = u_ids[perm]
        u_ids, _ = torch.sort(u_ids)
        actual_u = int(u_ids.numel())
        if actual_u == 0:
            return h_final.new_zeros(()), 0

        w_sub = emb_weight[u_ids]
        tot = h_final.new_zeros(())
        n_used = 0
        for head, k in zip(self.mtp_heads, (2, 3)):
            if h_final.size(1) <= k:
                continue
            t_k = targets[:, k:].contiguous()
            idx = torch.searchsorted(u_ids, t_k).clamp(max=actual_u - 1)
            mask = u_ids[idx] == t_k
            if not mask.any():
                continue
            mapped = torch.where(mask, idx, torch.full_like(idx, -100))
            p_k = head(h_final[:, :-k])
            lg_k = F.linear(p_k, w_sub).float()
            tot = tot + F.cross_entropy(lg_k.view(-1, actual_u), mapped.reshape(-1), ignore_index=-100)
            n_used += 1
        return (tot / max(1, n_used)), actual_u

    def latent_jepa_loss(
        self,
        h_final: torch.Tensor,
        n_samples: int = 128,
        temp: float = 0.1,
    ) -> tuple[torch.Tensor, int]:
        D = h_final.size(-1)
        tot = h_final.new_zeros(())
        n_used = 0
        actual_m = 0
        for head, k in zip(self.jepa_heads, (2, 4)):
            if h_final.size(1) <= k:
                continue
            src = h_final[:, :-k].reshape(-1, D)
            tgt = h_final[:, k:].detach().reshape(-1, D)
            n_avail = src.size(0)
            m = min(n_samples, n_avail)
            if m < 2:
                continue
            perm = torch.randperm(n_avail, device=src.device)[:m]
            q = F.normalize(head(src[perm]).float(), dim=-1)
            k_tgt = F.normalize(tgt[perm].float(), dim=-1)
            labels = torch.arange(m, device=src.device)
            tot = tot + F.cross_entropy((q @ k_tgt.T) / temp, labels)
            n_used += 1
            actual_m = max(actual_m, m)
        return (tot / max(1, n_used)), actual_m


def v3_step_flops_fwd_per_token(
    c: ModelCfg,
    seq: int,
    n_layer: int | None = None,
    mod_type: str = "",
    mod_cap: float = 1.0,
    fast_mtp: bool = False,
    mtp_u: int = 0,
    latent_jepa: bool = False,
    jepa_m: int = 0,
    vocab_eff: int = 0,
) -> float:
    """Exact forward FLOPs/token for Dense + optional MoD skipping + sampled head + MTP/JEPA heads."""
    L = n_layer if n_layer is not None else c.n_layer
    mlp_params = (3 * c.d * swiglu_hidden(c.d)) if c.mlp_type == "swiglu" else (8 * c.d * c.d)
    attn_params = attn_param_count(c)
    d = c.d

    if mod_type in ("mod_mlp", "mod_block") and mod_cap < 0.999 and L > 2:
        n_routed = L - 2
    else:
        n_routed = 0
    n_dense = L - n_routed

    tot = float(n_dense) * (2.0 * (attn_params + mlp_params) + 2.0 * seq * d)
    if n_routed > 0:
        if mod_type == "mod_mlp":
            per_routed = 2.0 * attn_params + 2.0 * seq * d + mod_cap * 2.0 * mlp_params + 2.0 * d
        else:
            per_routed = mod_cap * 2.0 * (attn_params + mlp_params) + (mod_cap * mod_cap) * 2.0 * seq * d + 2.0 * d
        tot += float(n_routed) * per_routed

    v_out = vocab_eff if (0 < vocab_eff < c.vocab) else c.vocab
    tot += 2.0 * d * v_out
    if fast_mtp and mtp_u > 0:
        tot += 2.0 * (2.0 * d * d + 2.0 * d * mtp_u)
    if latent_jepa and jepa_m > 0:
        tot += 2.0 * (2.0 * d * d + 2.0 * jepa_m * d / max(1, seq))
    return float(tot)
