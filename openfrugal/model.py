"""
Dense Transformer model for OpenFrugal-Dense v1.

Supports GELU, ReLU^2, and SwiGLU MLPs (parameter-matched across MLP types),
RoPE, optional QK-Norm, optional gradient checkpointing, exact FLOP counting,
and strict state_dict / parameter-count parity checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .v4_memory import chunked_cross_entropy


def _detect_sdpa_gqa() -> bool:
    try:
        z = torch.zeros(1, 2, 1, 4)
        zk = torch.zeros(1, 1, 1, 4)
        F.scaled_dot_product_attention(z, zk, zk, is_causal=True, enable_gqa=True)
        return True
    except TypeError:
        return False


_SDPA_HAS_ENABLE_GQA = _detect_sdpa_gqa()


@dataclass
class ModelCfg:
    vocab: int = 16384
    d: int = 256
    n_layer: int = 6
    n_head: int = 4
    n_kv_head: int = 0  # 0 => MHA (n_kv_head == n_head); 0 < n_kv_head < n_head => GQA
    seq: int = 512
    mlp_type: str = "relu2"  # "gelu", "relu2", "swiglu"
    use_qk_norm: bool = True
    use_learned_rmsnorm: bool = False
    tie_embeddings: bool = True
    use_grad_ckpt: bool = False


def swiglu_hidden(d: int) -> int:
    return int(round((8.0 * d / 3.0) / 64.0) * 64)


_ROPE_CACHE: dict[tuple[int, int, float, torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def rope(x: torch.Tensor, base: float = 10000.0, pos: torch.Tensor | None = None) -> torch.Tensor:
    _, _, T, D = x.shape
    half = D // 2
    if pos is None:
        key = (T, half, float(base), x.device, x.dtype)
        cached = _ROPE_CACHE.get(key)
        if cached is None:
            freqs = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
            ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
            cached = (ang.cos().to(x.dtype), ang.sin().to(x.dtype))
            _ROPE_CACHE[key] = cached
        cos, sin = cached
    else:
        freqs = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
        ang = (pos.float().unsqueeze(-1) * freqs).unsqueeze(1)  # (B, 1, K, half)
        cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


def attn_param_count(c: ModelCfg) -> int:
    """Return total attention projection parameters per layer (MHA or GQA)."""
    if 0 < c.n_kv_head < c.n_head:
        d_head = c.d // c.n_head
        d_kv = c.n_kv_head * d_head
        return 2 * c.d * c.d + 2 * c.d * d_kv
    return 4 * c.d * c.d


class Block(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        self.c = c
        self.d = c.d
        self.nh = c.n_head
        self.n_kv = c.n_kv_head if (0 < c.n_kv_head < c.n_head) else 0
        self.is_gqa = self.n_kv > 0
        self.use_qk_norm = c.use_qk_norm
        self.mlp_type = c.mlp_type

        if c.use_learned_rmsnorm:
            self.norm_attn_w = nn.Parameter(torch.ones(c.d))
            self.norm_mlp_w = nn.Parameter(torch.ones(c.d))
        else:
            self.norm_attn_w = None
            self.norm_mlp_w = None

        if self.is_gqa:
            assert c.d % c.n_head == 0 and c.n_head % self.n_kv == 0, (
                f"Invalid GQA config: d={c.d}, n_head={c.n_head}, n_kv_head={c.n_kv_head}"
            )
            d_kv = self.n_kv * (c.d // c.n_head)
            self.q_proj = nn.Linear(c.d, c.d, bias=False)
            self.k_proj = nn.Linear(c.d, d_kv, bias=False)
            self.v_proj = nn.Linear(c.d, d_kv, bias=False)
            nn.init.normal_(self.q_proj.weight, std=c.d ** -0.5)
            nn.init.normal_(self.k_proj.weight, std=c.d ** -0.5)
            nn.init.normal_(self.v_proj.weight, std=c.d ** -0.5)
        else:
            self.qkv = nn.Linear(c.d, 3 * c.d, bias=False)
            nn.init.normal_(self.qkv.weight, std=c.d ** -0.5)

        self.o = nn.Linear(c.d, c.d, bias=False)
        nn.init.zeros_(self.o.weight)

        if c.mlp_type == "swiglu":
            h_ff = swiglu_hidden(c.d)
            self.w_gate = nn.Linear(c.d, h_ff, bias=False)
            self.w_up = nn.Linear(c.d, h_ff, bias=False)
            self.w_down = nn.Linear(h_ff, c.d, bias=False)
            nn.init.normal_(self.w_gate.weight, std=c.d ** -0.5)
            nn.init.normal_(self.w_up.weight, std=c.d ** -0.5)
            nn.init.zeros_(self.w_down.weight)
        elif c.mlp_type in ("gelu", "relu2"):
            self.fc = nn.Linear(c.d, 4 * c.d, bias=False)
            self.proj = nn.Linear(4 * c.d, c.d, bias=False)
            nn.init.normal_(self.fc.weight, std=c.d ** -0.5)
            nn.init.zeros_(self.proj.weight)
        else:
            raise ValueError(f"Unknown mlp_type: {c.mlp_type}")

    def forward_attn(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        dh = D // self.nh
        h = F.rms_norm(x, (D,), self.norm_attn_w)
        if self.is_gqa:
            q = self.q_proj(h).view(B, T, self.nh, dh).transpose(1, 2)
            k = self.k_proj(h).view(B, T, self.n_kv, dh).transpose(1, 2)
            v = self.v_proj(h).view(B, T, self.n_kv, dh).transpose(1, 2)
        else:
            q, k, v = self.qkv(h).view(B, T, 3, self.nh, dh).permute(2, 0, 3, 1, 4)
        if self.use_qk_norm:
            q = F.rms_norm(q, (q.size(-1),))
            k = F.rms_norm(k, (k.size(-1),))
        q, k = rope(q, pos=pos), rope(k, pos=pos)
        if self.is_gqa:
            if _SDPA_HAS_ENABLE_GQA:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                rep = self.nh // self.n_kv
                a = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True
                )
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(a.transpose(1, 2).reshape(B, T, D))

    def forward_mlp(self, x: torch.Tensor) -> torch.Tensor:
        D = x.size(-1)
        h = F.rms_norm(x, (D,), self.norm_mlp_w)
        if self.mlp_type == "swiglu":
            return self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        if self.mlp_type == "relu2":
            return self.proj(F.relu(self.fc(h)).square())
        return self.proj(F.gelu(self.fc(h)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.forward_attn(x)
        return x + self.forward_mlp(x)


class GPT(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        if c.use_learned_rmsnorm:
            self.norm_f_w = nn.Parameter(torch.ones(c.d))
        else:
            self.norm_f_w = None
        if not c.tie_embeddings:
            self.lm_head = nn.Linear(c.d, c.vocab, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)
        else:
            self.lm_head = None

    def output_weight(self) -> torch.Tensor:
        return self.emb.weight if self.lm_head is None else self.lm_head.weight

    def hidden(self, x_emb: torch.Tensor, freeze_lower_half: bool = False) -> torch.Tensor:
        half = len(self.blocks) // 2
        if freeze_lower_half and half > 0:
            with torch.no_grad():
                for idx in range(half):
                    x_emb = self.blocks[idx](x_emb)
            x_emb = x_emb.detach()
            start = half
        else:
            start = 0

        for idx in range(start, len(self.blocks)):
            b = self.blocks[idx]
            if self.training and self.c.use_grad_ckpt:
                x_emb = checkpoint(b, x_emb, use_reentrant=False)
            else:
                x_emb = b(x_emb)
        return F.rms_norm(x_emb, (x_emb.size(-1),), self.norm_f_w)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.output_weight())

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        reduction: str = "mean",
        freeze_lower_half: bool = False,
        z_loss_coeff: float = 0.0,
        chunked_ce: bool = False,
        ce_chunk_size: int = 512,
    ):
        h = self.hidden(self.emb(idx), freeze_lower_half=freeze_lower_half)
        if targets is None:
            return self.logits(h).float()
        if chunked_ce:
            return chunked_cross_entropy(
                h,
                targets,
                self.output_weight(),
                chunk_size=ce_chunk_size,
                z_loss_coeff=z_loss_coeff,
                reduction=reduction,
            )
        lg = self.logits(h).float()
        ce = F.cross_entropy(lg.view(-1, lg.size(-1)), targets.reshape(-1), reduction=reduction)
        if z_loss_coeff > 0.0 and reduction == "mean":
            lse = torch.logsumexp(lg.view(-1, lg.size(-1)), dim=-1)
            return ce + z_loss_coeff * (lse * lse).mean()
        return ce

    def forward_hidden_v3(
        self,
        idx: torch.Tensor,
        v3_mod=None,
        mod_cap: float = 1.0,
    ):
        """Train-only hidden backbone forward supporting interior MoD routing."""
        x = self.emb(idx)
        _B, T, D = x.shape
        L = len(self.blocks)
        router_scores = []
        use_mod = (
            self.training
            and v3_mod is not None
            and getattr(v3_mod, "mod_type", "") in ("mod_mlp", "mod_block")
            and mod_cap < 0.999
            and L > 2
        )
        for l_idx, blk in enumerate(self.blocks):
            if use_mod and (0 < l_idx < L - 1):
                s = v3_mod.score_layer(l_idx, x)
                router_scores.append((l_idx, s))
                k = max(1, int(round(mod_cap * T)))
                top_idx = torch.topk(s, k, dim=1).indices
                sorted_idx, _ = torch.sort(top_idx, dim=1)
                s_k = torch.gather(s, 1, sorted_idx)
                gate = torch.sigmoid(s_k).unsqueeze(-1).to(x.dtype)
                idx_exp = sorted_idx.unsqueeze(-1).expand(-1, -1, D)
                if v3_mod.mod_type == "mod_mlp":
                    x = x + blk.forward_attn(x)
                    x_k = torch.gather(x, 1, idx_exp)
                    delta_k = blk.forward_mlp(x_k) * gate
                    x = x.scatter_add(1, idx_exp, delta_k)
                else:
                    x_k = torch.gather(x, 1, idx_exp)
                    da = blk.forward_attn(x_k, pos=sorted_idx)
                    y_k = x_k + da
                    delta_k = (da + blk.forward_mlp(y_k)) * gate
                    x = x.scatter_add(1, idx_exp, delta_k)
            else:
                if self.training and self.c.use_grad_ckpt:
                    x = checkpoint(blk, x, use_reentrant=False)
                else:
                    x = blk(x)

        h_final = F.rms_norm(x, (D,), self.norm_f_w)
        return h_final, router_scores

    def forward_v3(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor,
        v3_mod=None,
        mod_cap: float = 1.0,
        chunked_ce: bool = False,
        ce_chunk_size: int = 512,
    ):
        """Train-only forward supporting interior MoD routing and latent/MTP hidden return."""
        h_final, router_scores = self.forward_hidden_v3(idx, v3_mod=v3_mod, mod_cap=mod_cap)
        if chunked_ce:
            loss_tok = chunked_cross_entropy(
                h_final,
                targets,
                self.output_weight(),
                chunk_size=ce_chunk_size,
                z_loss_coeff=0.0,
                reduction="none",
            )
            return h_final, None, loss_tok, router_scores
        B, T = idx.shape
        lg = self.logits(h_final).float()
        loss_tok = F.cross_entropy(
            lg.view(-1, lg.size(-1)), targets.reshape(-1), reduction="none"
        ).view(B, T)
        return h_final, lg, loss_tok, router_scores

    def n_params_nonemb(self) -> int:
        return sum(
            p.numel()
            for n, p in self.named_parameters()
            if not n.startswith("emb.") and not n.startswith("lm_head.")
        )

    def n_params_total(self) -> int:
        return sum(p.numel() for p in self.parameters())


def flops_fwd_per_token(c: ModelCfg, seq: int, n_layer: int | None = None) -> float:
    """Exact forward FLOPs/token: 2*layer_matmuls + causal attention + output lm_head."""
    L = n_layer if n_layer is not None else c.n_layer
    mlp_params = (3 * c.d * swiglu_hidden(c.d)) if c.mlp_type == "swiglu" else (8 * c.d * c.d)
    attn_params = attn_param_count(c)
    mat = L * (attn_params + mlp_params)
    attn = L * 2 * seq * c.d
    head = c.d * c.vocab
    return float(2 * mat + attn + 2 * head)


def assert_state_dict_parity(model: GPT, ref_cfg: ModelCfg) -> bool:
    with torch.device("meta"):
        ref = GPT(ref_cfg)
    m_sd = model.state_dict()
    r_sd = ref.state_dict()
    ok = (
        list(m_sd.keys()) == list(r_sd.keys())
        and all(m_sd[k].shape == r_sd[k].shape for k in r_sd.keys())
        and model.n_params_nonemb() == ref.n_params_nonemb()
        and model.n_params_total() == ref.n_params_total()
    )
    if not ok:
        raise AssertionError("Model state_dict or parameter count differs from reference config!")
    return True
