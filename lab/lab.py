"""
Frugal Pretraining Lab — honest test bench for pretraining-cost ideas.

Constraint enforced programmatically: every method produces a final deployed
model with the EXACT same architecture, state_dict keys, tensor shapes, and
parameter count as the baseline (0% extra inference memory or compute).

All FLOPs are counted honestly (including train-time factorization matmuls,
Muon Newton-Schulz iterations, proxy inference + training, router/auxiliary
heads, and patch output projections).

Data: byte-level TinyStories (vocab=256).
  - First 20 MB of tinystories_train300m.txt -> proxy_train (ONLY for rholoss ref)
  - Remaining 280 MB                       -> main_train (used by every run)
  - tinystories_valid.txt (22.5 MB)        -> val (never touched for training)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")

METHODS = {
    "baseline",
    "muon",
    "patch_prog",
    "patch2",
    "slw",
    "grow",
    "layerdrop",
    "deepsup",
    "factor",
    "extrap",
    "ema",
    "selbp",
    "rholoss",
    "moe_collapse",
    # Round-2 new formula primitives
    "normuon",
    "cwd",
    "split_qkv",
    "ns3",
    "grow_smooth",
    "multirate",
    "mtp_drop",
    "ent_reweight",
    "hybrid_patch",
    "moe_kd",
}


# ----------------------------------------------------------------------------- data
def _bytes(path: str, cache: str) -> np.ndarray:
    if os.path.exists(cache):
        return np.load(cache)
    with open(path, "rb") as f:
        arr = np.frombuffer(f.read(), dtype=np.uint8).copy()
    np.save(cache, arr)
    return arr


def load_bytes():
    """Return (proxy_train, main_train, val) as uint8 CPU tensors."""
    d = os.path.join(HERE, "..", "data")
    tr = _bytes(os.path.join(d, "tinystories_train300m.txt"), os.path.join(d, "train.npy"))
    va = _bytes(os.path.join(d, "tinystories_valid.txt"), os.path.join(d, "val.npy"))
    tr_t = torch.from_numpy(np.array(tr, dtype=np.uint8, copy=True))
    va_t = torch.from_numpy(np.array(va, dtype=np.uint8, copy=True))
    return tr_t[:20_000_000], tr_t[20_000_000:], va_t


class Loader:
    def __init__(self, data: torch.Tensor, seed: int, device: torch.device):
        self.data, self.device = data, device
        self.g = torch.Generator().manual_seed(seed)

    def batch(self, bsz: int, seq: int) -> torch.Tensor:
        ix = torch.randint(0, len(self.data) - seq - 1, (bsz,), generator=self.g)
        offsets = torch.arange(seq + 1, dtype=torch.long)
        x = self.data[ix[:, None] + offsets[None, :]].long()
        return x.to(self.device, non_blocking=True)


# ----------------------------------------------------------------------------- model
@dataclass
class ModelCfg:
    vocab: int = 256
    d: int = 256
    n_layer: int = 6
    n_head: int = 4
    seq: int = 256
    factorized: bool = False
    moe: bool = False
    n_experts: int = 4


class Linear(nn.Module):
    """Plain linear or full-rank factorized A@B (with inner rank min(i,o)) that merges to W."""

    def __init__(self, i: int, o: int, factorized: bool = False, zero_init: bool = False):
        super().__init__()
        self.i = i
        self.o = o
        self.factorized = factorized
        self.r = min(i, o)
        if factorized:
            if o >= i:
                A = torch.zeros(o, self.r) if zero_init else torch.randn(o, self.r) / math.sqrt(i)
                B = torch.eye(self.r)
            else:
                A = torch.eye(o)
                B = torch.zeros(self.r, i) if zero_init else torch.randn(self.r, i) / math.sqrt(i)
            self.A = nn.Parameter(A)
            self.B = nn.Parameter(B)
        else:
            W = torch.zeros(o, i) if zero_init else torch.randn(o, i) / math.sqrt(i)
            self.W = nn.Parameter(W)

    def weight(self) -> torch.Tensor:
        return self.A @ self.B if self.factorized else self.W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight())

    def factor_step_flops(self, fwd_only: bool = False) -> float:
        if not self.factorized:
            return 0.0
        # Forward A@B: 2*o*r*i; backward dA, dB: 4*o*r*i
        mult = 2.0 if fwd_only else 6.0
        return mult * self.o * self.r * self.i

    def scale_weight(self, alpha: float):
        with torch.no_grad():
            if self.factorized:
                self.A.mul_(alpha)
            else:
                self.W.mul_(alpha)

    def add_noise(self, eps: torch.Tensor):
        with torch.no_grad():
            if self.factorized:
                if self.o >= self.i:
                    self.A.add_(eps[:, :self.r])
                else:
                    self.B.add_(eps[:self.r, :])
            else:
                self.W.add_(eps)

    def merge(self):
        if self.factorized:
            with torch.no_grad():
                W = (self.A.float() @ self.B.float()).to(self.A.dtype).detach()
            del self.A, self.B
            self.W = nn.Parameter(W)
            self.factorized = False


def rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    B, H, T, D = x.shape
    half = D // 2
    freqs = 1.0 / (base ** (torch.arange(half, device=x.device, dtype=torch.float32) / half))
    ang = torch.arange(T, device=x.device, dtype=torch.float32)[:, None] * freqs[None]
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Block(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        self.d = c.d
        self.nh = c.n_head
        self.moe = c.moe
        self.E = c.n_experts
        self.qkv = Linear(c.d, 3 * c.d, c.factorized)
        self.o = Linear(c.d, c.d, c.factorized, zero_init=True)
        if c.moe:
            w1_0 = torch.randn(4 * c.d, c.d) / math.sqrt(c.d)
            w1 = w1_0.unsqueeze(0).expand(self.E, -1, -1).clone() + torch.randn(self.E, 4 * c.d, c.d) * 1e-3
            w2 = torch.randn(self.E, c.d, 4 * c.d) * 1e-3
            self.W1 = nn.Parameter(w1)
            self.W2 = nn.Parameter(w2)
            self.gate = nn.Linear(c.d, self.E, bias=False)
            self.register_buffer("route_bias", torch.zeros(self.E))
            self.register_buffer("usage", torch.full((self.E,), 1.0 / self.E))
        else:
            self.fc = Linear(c.d, 4 * c.d, c.factorized)
            self.proj = Linear(4 * c.d, c.d, c.factorized, zero_init=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = F.rms_norm(x, (D,))
        q, k, v = self.qkv(h).view(B, T, 3, self.nh, D // self.nh).permute(2, 0, 3, 1, 4)
        q, k = F.rms_norm(q, (q.size(-1),)), F.rms_norm(k, (k.size(-1),))
        q, k = rope(q), rope(k)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        h = F.rms_norm(x, (D,))
        if not self.moe:
            return x + self.proj(F.relu(self.fc(h)).square())
        return x + self._moe_mlp(h, B, T, D)

    def _moe_mlp(self, h: torch.Tensor, B: int, T: int, D: int) -> torch.Tensor:
        N = B * T
        hf = h.reshape(N, D)
        s = self.gate(hf).float()
        top_e = (s + self.route_bias).argmax(-1)
        g = s.softmax(-1).gather(-1, top_e[:, None])
        scale = (g / (g.detach() + 1e-8)).to(hf.dtype)
        out = torch.zeros(N, D, device=hf.device, dtype=hf.dtype)
        counts = torch.bincount(top_e, minlength=self.E).float()
        for e in range(self.E):
            mask = top_e == e
            if mask.any():
                he = hf[mask]
                ye = F.linear(F.relu(F.linear(he, self.W1[e])).square(), self.W2[e])
                out[mask] = (ye * scale[mask]).to(out.dtype)
        if self.training:
            with torch.no_grad():
                load = counts / max(1, N)
                self.route_bias.add_(0.01 * torch.sign(1.0 / self.E - load))
                self.usage.mul_(0.99).add_(load, alpha=0.01)
        return out.view(B, T, D)

    def factor_step_flops(self, fwd_only: bool = False) -> float:
        tot = self.qkv.factor_step_flops(fwd_only) + self.o.factor_step_flops(fwd_only)
        if not self.moe:
            tot += self.fc.factor_step_flops(fwd_only) + self.proj.factor_step_flops(fwd_only)
        return tot

    def moe_attract_loss(self) -> torch.Tensor:
        if not self.moe:
            return torch.tensor(0.0, device=self.qkv.weight().device)
        w_u = (self.usage / (self.usage.sum() + 1e-8)).detach()
        w1_bar = (w_u[:, None, None] * self.W1).sum(0).detach()
        w2_bar = (w_u[:, None, None] * self.W2).sum(0).detach()
        return (self.W1 - w1_bar).square().mean() + (self.W2 - w2_bar).square().mean()

    def collapse_moe(self):
        if not self.moe:
            return
        with torch.no_grad():
            w_u = (self.usage / (self.usage.sum() + 1e-8)).detach()
            w1_bar = (w_u[:, None, None] * self.W1.detach()).sum(0).clone()
            w2_bar = (w_u[:, None, None] * self.W2.detach()).sum(0).clone()
        dev = self.W1.device
        dt = self.W1.dtype
        self.fc = Linear(self.d, 4 * self.d, factorized=False).to(device=dev, dtype=dt)
        self.proj = Linear(4 * self.d, self.d, factorized=False).to(device=dev, dtype=dt)
        with torch.no_grad():
            self.fc.W.copy_(w1_bar)
            self.proj.W.copy_(w2_bar)
        del self.W1, self.W2, self.gate
        del self._buffers["route_bias"]
        del self._buffers["usage"]
        self.moe = False


class GPT(nn.Module):
    def __init__(self, c: ModelCfg, patch_k_max: int = 0, mtp_k: int = 0):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.5)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        if patch_k_max > 1:
            self.patch_in_pos = nn.Parameter(torch.randn(patch_k_max, c.d) * 0.02)
            projs = []
            for _ in range(patch_k_max):
                lin = nn.Linear(c.d, c.d, bias=False)
                nn.init.eye_(lin.weight)
                projs.append(lin)
            self.patch_out_proj = nn.ModuleList(projs)
        if mtp_k > 0:
            mprojs = []
            for _ in range(mtp_k):
                lin = nn.Linear(c.d, c.d, bias=False)
                nn.init.eye_(lin.weight)
                mprojs.append(lin)
            self.mtp_proj = nn.ModuleList(mprojs)

    def hidden(self, x_emb: torch.Tensor, keep_mask: list[bool] | None = None,
               return_mid: bool = False, freeze_lower_half: bool = False):
        mid_idx = len(self.blocks) // 2 - 1
        half = len(self.blocks) // 2
        h_mid = None
        if freeze_lower_half and half > 0:
            with torch.no_grad():
                for idx in range(half):
                    if keep_mask is None or keep_mask[idx]:
                        x_emb = self.blocks[idx](x_emb)
                    if return_mid and idx == mid_idx:
                        h_mid = F.rms_norm(x_emb, (x_emb.size(-1),))
            x_emb = x_emb.detach()
            if h_mid is not None:
                h_mid = h_mid.detach()
            start_idx = half
        else:
            start_idx = 0

        for idx in range(start_idx, len(self.blocks)):
            if keep_mask is None or keep_mask[idx]:
                x_emb = self.blocks[idx](x_emb)
            if return_mid and idx == mid_idx:
                h_mid = F.rms_norm(x_emb, (x_emb.size(-1),))
        h = F.rms_norm(x_emb, (x_emb.size(-1),))
        if return_mid:
            return h, h_mid
        return h

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.emb.weight) * (self.c.d ** -0.5) * 4.0

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, reduction: str = "mean",
                keep_mask: list[bool] | None = None, return_mid: bool = False,
                freeze_lower_half: bool = False):
        out = self.hidden(
            self.emb(idx),
            keep_mask=keep_mask,
            return_mid=return_mid,
            freeze_lower_half=freeze_lower_half,
        )
        if return_mid:
            h, h_mid = out
        else:
            h, h_mid = out, None
        lg = self.logits(h).float()
        if targets is None:
            return lg
        loss = F.cross_entropy(lg.view(-1, lg.size(-1)), targets.reshape(-1), reduction=reduction)
        if return_mid:
            lg_mid = self.logits(h_mid).float()
            aux_loss = F.cross_entropy(lg_mid.view(-1, lg_mid.size(-1)), targets.reshape(-1), reduction="mean")
            return loss, aux_loss
        return loss

    def strip_patch_modules(self):
        if hasattr(self, "patch_in_pos"):
            delattr(self, "patch_in_pos")
        if hasattr(self, "patch_out_proj"):
            delattr(self, "patch_out_proj")

    def strip_mtp_modules(self):
        if hasattr(self, "mtp_proj"):
            delattr(self, "mtp_proj")

    def n_params_nonemb(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("emb"))

    def merge(self) -> float | None:
        any_fac = any(isinstance(m, Linear) and m.factorized for m in self.modules())
        if not any_fac:
            return None
        was_training = self.training
        self.eval()
        dev = self.emb.weight.device
        x_test = torch.randint(0, self.c.vocab, (2, 16), device=dev)
        with torch.no_grad():
            before = self.forward(x_test).float()
        for m in self.modules():
            if isinstance(m, Linear):
                m.merge()
        with torch.no_grad():
            after = self.forward(x_test).float()
        diff = (before - after).abs().max().item()
        if was_training:
            self.train()
        return diff


def flops_fwd_per_token(c: ModelCfg, seq: int, n_layer: int | None = None) -> float:
    """Forward FLOPs per token: 2*params(matmul) + causal attention + lm head."""
    L = n_layer if n_layer is not None else c.n_layer
    mat = L * 12 * c.d * c.d
    attn = L * 2 * seq * c.d
    head = c.d * c.vocab
    return float(2 * mat + attn + 2 * head)


# ----------------------------------------------------------------------------- optim
def zeropower_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if G.is_cuda else G.float()
    X = X / (X.norm() + 1e-7)
    tr = X.size(0) > X.size(1)
    if tr:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    if tr:
        X = X.T
    return X.to(G.dtype)


def ns_flops_for_param(p: torch.Tensor, ns_steps: int = 5, split_chunks: int = 1) -> float:
    if p.ndim == 2:
        r, c = p.shape
        if split_chunks > 1 and r % split_chunks == 0:
            r_c = r // split_chunks
            m, n = min(r_c, c), max(r_c, c)
            return float(split_chunks * ns_steps * (4 * m * m * n + 2 * m * m * m))
        m, n = min(r, c), max(r, c)
        return float(ns_steps * (4 * m * m * n + 2 * m * m * m))
    if p.ndim == 3:
        e, r, c = p.shape
        m, n = min(r, c), max(r, c)
        return float(e * ns_steps * (4 * m * m * n + 2 * m * m * m))
    return 0.0


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        wd: float = 0.05,
        ns_steps: int = 5,
        normuon: bool = False,
        cwd: bool = False,
        split_chunks: int = 1,
        beta2: float = 0.95,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                wd=wd,
                ns_steps=ns_steps,
                normuon=normuon,
                cwd=cwd,
                split_chunks=split_chunks,
                beta2=beta2,
            ),
        )

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            ns_steps = g["ns_steps"]
            split_chunks = g["split_chunks"]
            use_normuon = g["normuon"]
            use_cwd = g["cwd"]
            beta2 = g["beta2"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                step_i = st.get("step", 0) + 1
                st["step"] = step_i
                buf = st.setdefault("buf", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad.add(buf, alpha=g["momentum"])
                if upd.ndim == 3:
                    orth = torch.stack([zeropower_ns(upd[e], steps=ns_steps) for e in range(upd.size(0))], dim=0)
                    scale = max(1.0, p.size(1) / p.size(2)) ** 0.5
                elif split_chunks > 1 and upd.size(0) % split_chunks == 0:
                    chunks = upd.chunk(split_chunks, dim=0)
                    orth = torch.cat([zeropower_ns(c, steps=ns_steps) for c in chunks], dim=0)
                    c_rows = p.size(0) // split_chunks
                    scale = max(1.0, c_rows / p.size(1)) ** 0.5
                else:
                    orth = zeropower_ns(upd, steps=ns_steps)
                    scale = max(1.0, p.size(0) / p.size(1)) ** 0.5

                if use_normuon:
                    rv = st.setdefault("rv", torch.zeros(orth.shape[:-1] + (1,), device=p.device, dtype=torch.float32))
                    rv.mul_(beta2).add_(orth.float().square().mean(dim=-1, keepdim=True), alpha=1.0 - beta2)
                    rv_hat = rv / (1.0 - (beta2 ** step_i))
                    o_f = orth.float()
                    o_scaled = o_f / (rv_hat.sqrt() + 1e-6)
                    orth = (o_scaled * (o_f.norm() / (o_scaled.norm() + 1e-8))).to(p.dtype)

                if g["wd"]:
                    if use_cwd:
                        mask = (orth * p > 0).to(p.dtype)
                        p.addcmul_(p, mask, value=-g["lr"] * g["wd"])
                    else:
                        p.mul_(1.0 - g["lr"] * g["wd"])
                p.add_(orth, alpha=-g["lr"] * scale)


def make_opts(model: GPT, cfg):
    methods = {m.strip() for m in cfg.method.split(",") if m.strip()}
    ns_steps = 3 if "ns3" in methods else 5
    use_normuon = "normuon" in methods
    use_cwd = "cwd" in methods
    use_split_qkv = "split_qkv" in methods

    muon_qkv = []
    muon_other = []
    adam_decay = []
    adam_nodecay = []
    for n, p in model.named_parameters():
        if n == "emb.weight" or n == "patch_in_pos":
            adam_nodecay.append(p)
        elif n.endswith(".gate.weight"):
            adam_decay.append(p)
        elif p.ndim in (2, 3):
            if use_split_qkv and ".qkv." in n and p.ndim == 2 and p.size(0) % 3 == 0:
                muon_qkv.append(p)
            else:
                muon_other.append(p)
        else:
            adam_nodecay.append(p)

    if cfg.optimizer == "muon":
        opts = []
        muon_groups = []
        if muon_other:
            muon_groups.append({"params": muon_other, "split_chunks": 1})
        if muon_qkv:
            muon_groups.append({"params": muon_qkv, "split_chunks": 3})
        if muon_groups:
            opts.append(
                Muon(
                    muon_groups,
                    lr=cfg.muon_lr,
                    wd=cfg.muon_wd,
                    ns_steps=ns_steps,
                    normuon=use_normuon,
                    cwd=use_cwd,
                )
            )
        adam_groups = []
        if adam_decay:
            adam_groups.append({"params": adam_decay, "weight_decay": 0.1})
        if adam_nodecay:
            adam_groups.append({"params": adam_nodecay, "weight_decay": 0.0})
        if adam_groups:
            opts.append(torch.optim.AdamW(adam_groups, lr=cfg.lr, betas=(0.9, 0.95)))
        return opts

    groups = []
    all_decay = muon_other + muon_qkv + adam_decay
    if all_decay:
        groups.append({"params": all_decay, "weight_decay": 0.1})
    if adam_nodecay:
        groups.append({"params": adam_nodecay, "weight_decay": 0.0})
    return [torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95))]


def drop_dead_params(opts, model: nn.Module):
    live = {id(p) for p in model.parameters()}
    for o in opts:
        for g in o.param_groups:
            g["params"] = [p for p in g["params"] if id(p) in live]
        o.param_groups = [g for g in o.param_groups if g["params"]]
        for p in list(o.state.keys()):
            if id(p) not in live:
                del o.state[p]


def copy_surviving_opt_state(old_opts, new_opts, id_map: dict[int, list[tuple[torch.nn.Parameter, bool]]]):
    """Copy optimizer states from old_opts to new_opts according to id_map[id(p_old)] -> [(p_new, is_halved)]."""
    live_new = {id(p) for o in new_opts for g in o.param_groups for p in g["params"]}
    param_to_new_opt = {}
    for o in new_opts:
        for g in o.param_groups:
            for p in g["params"]:
                param_to_new_opt[id(p)] = o

    for oo in old_opts:
        for p_old, st_old in oo.state.items():
            targets = id_map.get(id(p_old))
            if targets is None:
                # Check if same parameter survived directly (e.g. emb.weight)
                if id(p_old) in live_new:
                    targets = [(p_old, False)]
                else:
                    continue
            for p_new, is_halved in targets:
                no = param_to_new_opt.get(id(p_new))
                if no is None:
                    continue
                new_st = {}
                for k, v in st_old.items():
                    if torch.is_tensor(v):
                        vc = v.clone()
                        if is_halved:
                            if k in ("buf", "exp_avg"):
                                vc.mul_(0.5)
                            elif k in ("rv", "exp_avg_sq"):
                                vc.mul_(0.25)
                        new_st[k] = vc
                    else:
                        new_st[k] = v
                no.state[p_new] = new_st


# ----------------------------------------------------------------------------- train
@dataclass
class RunCfg:
    name: str = "baseline"
    method: str = "baseline"
    seed: int = 0
    flops: float = 2e14
    batch_tokens: int = 16384
    lr: float = 3e-3
    muon_lr: float = 0.02
    muon_wd: float = 0.05
    optimizer: str = "adamw"
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.30
    eval_every_flops: float = 0.0  # 0 => flops / 16
    eval_tokens: int = 262144
    # method knobs
    slw_frac: float = 0.25
    slw_min: int = 32
    grow_frac: float = 0.25
    grow_smooth_frac: float = 0.35
    ld_max: float = 0.50
    sb_keep: float = 0.50
    sb_pool: int = 2
    extrap_every: int = 40
    extrap_mu: float = 0.5
    extrap_lr: float = 1.0
    model: dict = field(default_factory=lambda: asdict(ModelCfg()))


def lr_at(frac: float, cfg: RunCfg) -> float:
    if frac < cfg.warmup_frac:
        return max(1e-3, frac / cfg.warmup_frac)
    if frac > 1.0 - cfg.cooldown_frac:
        return max(0.0, (1.0 - frac) / cfg.cooldown_frac)
    return 1.0


@torch.no_grad()
def evaluate(model: GPT, val: torch.Tensor, cfg: RunCfg, device: torch.device) -> tuple[float, float]:
    model.eval()
    g = Loader(val, seed=1234, device=device)
    seq = model.c.seq
    bsz_eval = 32
    n = max(1, cfg.eval_tokens // seq // bsz_eval)
    chunks = []
    for _ in range(n):
        x = g.batch(bsz_eval, seq)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss_tok = model(x[:, :-1], x[:, 1:], reduction="none")
        per_seq_bpb = loss_tok.view(bsz_eval, seq).mean(1) / math.log(2)
        chunks.append(per_seq_bpb.float().cpu())
    model.train()
    all_bpb = torch.cat(chunks, dim=0)
    return all_bpb.mean().item(), torch.quantile(all_bpb, 0.90).item()


def grow_depth(model: GPT, cfg: RunCfg):
    new_blocks = nn.ModuleList(
        [copy.deepcopy(b) for b in model.blocks] + [copy.deepcopy(b) for b in model.blocks]
    )
    model.blocks = new_blocks
    model.c.n_layer = len(new_blocks)
    return make_opts(model, cfg)


def grow_depth_smooth(model: GPT, old_opts, cfg: RunCfg, seed: int):
    """2nd-order function-preserving interleaved split with optimizer-state inheritance."""
    g = torch.Generator().manual_seed(seed + 4242)
    new_blocks = []
    id_map: dict[int, list[tuple[torch.nn.Parameter, bool]]] = {}
    for b in model.blocks:
        ba = copy.deepcopy(b)
        bb = copy.deepcopy(b)
        for half_b in (ba, bb):
            half_b.o.scale_weight(0.5)
            if half_b.moe:
                with torch.no_grad():
                    half_b.W2.mul_(0.5)
            else:
                half_b.proj.scale_weight(0.5)

        entry_pairs = [(ba.qkv, bb.qkv)] + ([] if b.moe else [(ba.fc, bb.fc)])
        for lin_a, lin_b in entry_pairs:
            w = lin_a.A if lin_a.factorized else lin_a.W
            eps = torch.randn(w.shape, generator=g, dtype=torch.float32).to(device=w.device, dtype=w.dtype) * 1e-3
            lin_a.add_noise(eps)
            lin_b.add_noise(-eps)
        if b.moe:
            eps = torch.randn(ba.W1.shape, generator=g, dtype=torch.float32).to(
                device=ba.W1.device, dtype=ba.W1.dtype
            ) * 1e-3
            with torch.no_grad():
                ba.W1.add_(eps)
                bb.W1.sub_(eps)

        for (name_old, p_old), (_, pa), (_, pb) in zip(
            b.named_parameters(), ba.named_parameters(), bb.named_parameters()
        ):
            is_halved = name_old.startswith("o.") or name_old.startswith("proj.") or name_old == "W2"
            id_map[id(p_old)] = [(pa, is_halved), (pb, is_halved)]
        new_blocks.extend([ba, bb])

    model.blocks = nn.ModuleList(new_blocks)
    model.c.n_layer = len(new_blocks)
    new_opts = make_opts(model, cfg)
    copy_surviving_opt_state(old_opts, new_opts, id_map)
    return new_opts


def _patch_loss(
    model: GPT,
    x: torch.Tensor,
    K: int,
    keep_mask: list[bool] | None,
    use_deepsup: bool,
    freeze_lower_half: bool = False,
):
    """Order-preserving patch prediction: patch i predicts K tokens of patch i+1 via k-specific heads."""
    B, Tp1 = x.shape
    T = Tp1 - 1
    P = T // K
    inp = x[:, :P * K]
    e = (model.emb(inp).view(B, P, K, -1) + model.patch_in_pos[:K]).mean(2)
    out = model.hidden(e, keep_mask=keep_mask, return_mid=use_deepsup, freeze_lower_half=freeze_lower_half)
    if use_deepsup:
        h, h_mid = out
    else:
        h, h_mid = out, None
    h_pred = h[:, :-1]
    tgt = inp.view(B, P, K)[:, 1:]
    loss = 0.0
    for k in range(K):
        lg = model.logits(model.patch_out_proj[k](h_pred)).float()
        loss = loss + F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt[:, :, k].reshape(-1))
    loss = loss / K
    if not use_deepsup:
        return loss, None
    hm_pred = h_mid[:, :-1]
    aux = 0.0
    for k in range(K):
        lg_m = model.logits(model.patch_out_proj[k](hm_pred)).float()
        aux = aux + F.cross_entropy(lg_m.reshape(-1, lg_m.size(-1)), tgt[:, :, k].reshape(-1))
    return loss, aux / K


def _score_proxy(proxy: GPT, x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Return per-sequence mean NLL for x of shape (pool, T+1), chunked if T > seq_len."""
    pool, Tp1 = x.shape
    T = Tp1 - 1
    if T <= seq_len:
        return proxy(x[:, :-1], x[:, 1:], reduction="none").view(pool, T).mean(1)
    K = T // seq_len
    tot = torch.zeros(pool, device=x.device, dtype=torch.float32)
    for k in range(K):
        sub = x[:, k * seq_len:(k + 1) * seq_len + 1]
        tot += proxy(sub[:, :-1], sub[:, 1:], reduction="none").view(pool, seq_len).mean(1)
    return tot / K


def _train_proxy_step(proxy: GPT, opt: torch.optim.Optimizer, x: torch.Tensor, seq_len: int, device: torch.device):
    T = x.shape[1] - 1
    sub = x if T <= seq_len else x[:, :seq_len + 1]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        loss = proxy(sub[:, :-1], sub[:, 1:])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(proxy.parameters(), 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)


def run(cfg: RunCfg):
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    methods = {m.strip() for m in cfg.method.split(",") if m.strip()}
    assert methods <= METHODS, f"Unknown methods: {methods - METHODS}"
    assert len(methods & {"patch_prog", "patch2", "hybrid_patch"}) <= 1, "Pick one patch mode"
    assert len(methods & {"grow", "grow_smooth"}) <= 1, "Pick one grow mode"
    assert len(methods & {"moe_collapse", "moe_kd"}) <= 1, "Pick one moe mode"
    assert len(methods & {"selbp", "rholoss"}) <= 1, "Pick one selection mode"

    if cfg.eval_every_flops <= 0:
        cfg.eval_every_flops = cfg.flops / 16.0
    if "muon" in methods:
        cfg.optimizer = "muon"

    base_mc = ModelCfg(**cfg.model)
    mc = ModelCfg(**cfg.model)
    full_layers = mc.n_layer
    use_grow_smooth = "grow_smooth" in methods
    use_grow_naive = "grow" in methods
    use_moe_kd = "moe_kd" in methods
    use_moe_collapse = "moe_collapse" in methods
    use_multirate = "multirate" in methods
    use_ent_reweight = "ent_reweight" in methods

    if "factor" in methods:
        mc.factorized = True
    if use_moe_collapse or use_moe_kd:
        mc.moe = True
    if use_grow_naive or use_grow_smooth:
        mc.n_layer = full_layers // 2

    if "patch_prog" in methods:
        patch_mode, patch_k_max = "patch_prog", 4
    elif "patch2" in methods:
        patch_mode, patch_k_max = "patch2", 2
    elif "hybrid_patch" in methods:
        patch_mode, patch_k_max = "hybrid_patch", 2
    else:
        patch_mode, patch_k_max = None, 0

    mtp_k = 2 if "mtp_drop" in methods else 0

    model = GPT(mc, patch_k_max=patch_k_max, mtp_k=mtp_k).to(device)
    opts = make_opts(model, cfg)

    proxy_train, main_train, val = load_bytes()
    loader = Loader(main_train, cfg.seed, device)
    ld_rng = torch.Generator().manual_seed(cfg.seed + 777)

    used = 0.0
    proxy_flops = 0.0
    kd_teacher_flops = 0.0
    bytes_seen = 0
    eval_wall = 0.0

    # RHO-LOSS setup: train ref_proxy on proxy_train for 3% of budget
    ref_proxy = None
    shadow_proxy = None
    shadow_opt = None
    proxy_mc = None
    if "rholoss" in methods:
        proxy_mc = ModelCfg(vocab=mc.vocab, d=64, n_layer=2, n_head=2, seq=mc.seq)
        ref_proxy = GPT(proxy_mc).to(device)
        ref_opt = torch.optim.AdamW(ref_proxy.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05)
        ref_loader = Loader(proxy_train, cfg.seed + 99, device)
        ref_budget = 0.03 * cfg.flops
        ref_bsz = 8192 // proxy_mc.seq
        fpt_p = flops_fwd_per_token(proxy_mc, proxy_mc.seq)
        ref_step_flops = 3.0 * fpt_p * ref_bsz * proxy_mc.seq
        while proxy_flops < ref_budget:
            xb = ref_loader.batch(ref_bsz, proxy_mc.seq)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                rloss = ref_proxy(xb[:, :-1], xb[:, 1:])
            rloss.backward()
            torch.nn.utils.clip_grad_norm_(ref_proxy.parameters(), 1.0)
            ref_opt.step()
            ref_opt.zero_grad(set_to_none=True)
            proxy_flops += ref_step_flops
            used += ref_step_flops
        ref_proxy.eval()
        for p in ref_proxy.parameters():
            p.requires_grad_(False)
        shadow_proxy = GPT(proxy_mc).to(device)
        shadow_opt = torch.optim.AdamW(shadow_proxy.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05)

    # EMA state
    use_ema = "ema" in methods
    ema_state = None
    ema_weight = 0.0
    ema_step = 0
    if use_ema:
        ema_state = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in model.state_dict().items()
                     if v.dtype.is_floating_point}

    # Extrap (single-worker DiLoCo outer Nesterov momentum) state
    use_extrap = "extrap" in methods
    slow_params = [p.detach().clone() for p in model.parameters()] if use_extrap else None
    outer_v = [torch.zeros_like(p) for p in model.parameters()] if use_extrap else None

    def reset_ema():
        nonlocal ema_state, ema_weight, ema_step
        if use_ema:
            ema_state = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in model.state_dict().items()
                         if v.dtype.is_floating_point}
            ema_weight = 0.0
            ema_step = 0

    def reset_extrap():
        nonlocal slow_params, outer_v
        if use_extrap:
            slow_params = [p.detach().clone() for p in model.parameters()]
            outer_v = [torch.zeros_like(p) for p in model.parameters()]

    def eval_model() -> tuple[float, float]:
        nonlocal eval_wall
        if device.type == "cuda":
            torch.cuda.synchronize()
        te = time.time()
        if use_ema and ema_weight > 0.0:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            new_sd = {
                k: ((ema_state[k] / ema_weight).to(v.dtype) if k in ema_state else v)
                for k, v in backup.items()
            }
            model.load_state_dict(new_sd)
            res = evaluate(model, val, cfg, device)
            model.load_state_dict(backup)
        else:
            res = evaluate(model, val, cfg, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        eval_wall += time.time() - te
        return res

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    next_eval = used
    step = 0
    curve = []
    grown = not (use_grow_naive or use_grow_smooth)
    patch_active = patch_mode is not None
    moe_active = use_moe_collapse or use_moe_kd
    mtp_active = mtp_k > 0
    kd_teacher = None
    rewarm_start = -1.0
    rewarm_len = 0.0
    rewarm_min = 0.1

    grow_before_bpb = None
    grow_after_bpb = None
    patch_switch_before_bpb = None
    mtp_drop_before_bpb = None
    collapse_before_bpb = None
    collapse_after_bpb = None
    kd_end_bpb = None

    while used < cfg.flops:
        frac = used / cfg.flops

        # 1. Structural transitions
        if not grown:
            if use_grow_naive and frac >= cfg.grow_frac:
                grow_before_bpb = eval_model()[0]
                opts = grow_depth(model, cfg)
                grown = True
                grow_after_bpb = eval_model()[0]
                reset_ema()
                reset_extrap()
                rewarm_start = used
                rewarm_len = 0.03
                rewarm_min = 0.1
            elif use_grow_smooth and frac >= cfg.grow_smooth_frac:
                grow_before_bpb = eval_model()[0]
                opts = grow_depth_smooth(model, opts, cfg, cfg.seed)
                grown = True
                grow_after_bpb = eval_model()[0]
                reset_ema()
                reset_extrap()
                rewarm_start = used
                rewarm_len = 0.01
                rewarm_min = 0.5

        K_now = 1
        if patch_active:
            if patch_mode == "patch_prog":
                K_now = 4 if frac < 0.35 else (2 if frac < 0.60 else 1)
                done_patch = K_now == 1
            elif patch_mode == "patch2":
                K_now = 2 if frac < 0.55 else 1
                done_patch = K_now == 1
            else:  # hybrid_patch
                done_patch = frac >= 0.55
                K_now = 1 if done_patch else (2 if (step % 4 != 0) else 1)

            if done_patch:
                patch_switch_before_bpb = eval_model()[0]
                model.strip_patch_modules()
                patch_active = False
                if patch_mode == "hybrid_patch":
                    drop_dead_params(opts, model)
                    rewarm_min = 0.5
                    rewarm_len = 0.01
                else:
                    opts = make_opts(model, cfg)
                    rewarm_min = 0.1
                    rewarm_len = 0.02
                if use_ema:
                    valid_keys = set(model.state_dict().keys())
                    ema_state = {k: v for k, v in ema_state.items() if k in valid_keys}
                reset_extrap()
                rewarm_start = used

        if moe_active and frac >= 0.70:
            collapse_before_bpb = eval_model()[0]
            if use_moe_kd:
                kd_teacher = copy.deepcopy(model).eval()
                for p in kd_teacher.parameters():
                    p.requires_grad_(False)
            for b in model.blocks:
                b.collapse_moe()
            moe_active = False
            collapse_after_bpb = eval_model()[0]
            old_opts = opts
            opts = make_opts(model, cfg)
            if use_moe_kd:
                copy_surviving_opt_state(old_opts, opts, {})
                rewarm_min = 0.2
            else:
                rewarm_min = 0.1
            reset_ema()
            reset_extrap()
            rewarm_start = used
            rewarm_len = 0.02

        if kd_teacher is not None and frac >= 0.85:
            kd_end_bpb = eval_model()[0]
            del kd_teacher
            kd_teacher = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if mtp_active and frac >= 1.0 - cfg.cooldown_frac:
            mtp_drop_before_bpb = eval_model()[0]
            model.strip_mtp_modules()
            mtp_active = False
            drop_dead_params(opts, model)
            if use_ema:
                valid_keys = set(model.state_dict().keys())
                ema_state = {k: v for k, v in ema_state.items() if k in valid_keys}
            reset_extrap()

        # 2. Periodic evaluation
        if used >= next_eval:
            mbpb, pbpb = eval_model()
            if device.type == "cuda":
                torch.cuda.synchronize()
            curve.append([used, time.time() - t0 - eval_wall, mbpb, pbpb])
            while next_eval <= used:
                next_eval += cfg.eval_every_flops

        # 3. Learning rate schedule + post-transition re-warmup
        lr_mult = lr_at(frac, cfg)
        if rewarm_len > 0.0 and used >= rewarm_start:
            rw_prog = (used - rewarm_start) / (rewarm_len * cfg.flops)
            if rw_prog < 1.0:
                lr_mult *= (rewarm_min + (1.0 - rewarm_min) * rw_prog)
        for o in opts:
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * lr_mult

        # 4. Sequence length / batch / layerdrop / multirate masks
        seq = mc.seq
        if "slw" in methods and frac < cfg.slw_frac:
            s = cfg.slw_min + (mc.seq - cfg.slw_min) * (frac / cfg.slw_frac)
            seq = int(2 ** round(math.log2(max(cfg.slw_min, s))))
        bsz = max(1, cfg.batch_tokens // seq)

        n_blocks_total = len(model.blocks)
        keep_mask = None
        if "layerdrop" in methods and frac < 1.0 - cfg.cooldown_frac:
            p_drop = cfg.ld_max * (1.0 - frac / (1.0 - cfg.cooldown_frac))
            keep_mask = [torch.rand((), generator=ld_rng).item() >= p_drop for _ in range(n_blocks_total)]
            if not any(keep_mask):
                keep_mask[0] = True

        half_blocks = n_blocks_total // 2
        freeze_lower = (
            use_multirate
            and (0.25 <= frac < 1.0 - cfg.cooldown_frac)
            and (step % 3 != 0)
            and half_blocks > 0
        )

        if keep_mask is None:
            n_low = half_blocks
            n_up = n_blocks_total - half_blocks
        else:
            n_low = sum(keep_mask[:half_blocks])
            n_up = sum(keep_mask[half_blocks:])

        use_deepsup = ("deepsup" in methods) and (frac < 1.0 - cfg.cooldown_frac) and (n_blocks_total >= 2)

        # Factorized matmul FLOPs only for executed blocks
        factor_flops = 0.0
        if mc.factorized:
            for idx, b in enumerate(model.blocks):
                if keep_mask is None or keep_mask[idx]:
                    fwd_only = freeze_lower and (idx < half_blocks)
                    factor_flops += b.factor_step_flops(fwd_only=fwd_only)

        router_flops_per_tok = (2.0 * mc.d * mc.n_experts) if moe_active else 0.0
        block_fpt = 24.0 * mc.d * mc.d + 2.0 * seq * mc.d + router_flops_per_tok
        head_fpt = 2.0 * mc.d * mc.vocab

        def backbone_flops(n_seq_toks: int) -> float:
            if freeze_lower:
                return (1.0 * n_low * block_fpt + 3.0 * (n_up * block_fpt + head_fpt)) * n_seq_toks
            return 3.0 * ((n_low + n_up) * block_fpt + head_fpt) * n_seq_toks

        # 5. Forward + loss + exact FLOP accounting
        step_flops = factor_flops
        if K_now > 1:
            if "rholoss" in methods:
                pool = bsz * 2
                xp = loader.batch(pool, seq * K_now)
                bytes_seen += int(pool * seq * K_now)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        red = _score_proxy(shadow_proxy, xp, mc.seq) - _score_proxy(ref_proxy, xp, mc.seq)
                keep_ix = red.topk(bsz).indices
                x = xp[keep_ix]
                _train_proxy_step(shadow_proxy, shadow_opt, x, mc.seq, device)
                fpt_p = flops_fwd_per_token(proxy_mc, mc.seq)
                pf = 2.0 * fpt_p * pool * (seq * K_now) + 3.0 * fpt_p * bsz * min(seq * K_now, mc.seq)
                proxy_flops += pf
                step_flops += pf
            elif "selbp" in methods:
                pool = bsz * cfg.sb_pool
                xp = loader.batch(pool, seq * K_now)
                bytes_seen += int(pool * seq * K_now)
                x = xp[:bsz]
                step_flops += ((n_low + n_up) * block_fpt + head_fpt) * pool * seq
            else:
                x = loader.batch(bsz, seq * K_now)
                bytes_seen += int(bsz * seq * K_now)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, aux = _patch_loss(model, x, K_now, keep_mask, use_deepsup, freeze_lower_half=freeze_lower)
                if aux is not None:
                    loss = loss + 0.3 * (1.0 - frac) * aux
                    step_flops += 3.0 * bsz * max(1, seq - 1) * K_now * (2.0 * mc.d * mc.d + 2.0 * mc.d * mc.vocab)
            step_flops += backbone_flops(bsz * seq)
            step_flops += 3.0 * bsz * max(1, seq - 1) * K_now * (2.0 * mc.d * mc.d + 2.0 * mc.d * mc.vocab)
        else:
            if "rholoss" in methods:
                pool = bsz * 2
                xp = loader.batch(pool, seq)
                bytes_seen += int(pool * seq)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        red = _score_proxy(shadow_proxy, xp, mc.seq) - _score_proxy(ref_proxy, xp, mc.seq)
                keep_ix = red.topk(bsz).indices
                x = xp[keep_ix]
                _train_proxy_step(shadow_proxy, shadow_opt, x, mc.seq, device)
                fpt_p = flops_fwd_per_token(proxy_mc, seq)
                pf = 2.0 * fpt_p * pool * seq + 3.0 * fpt_p * bsz * seq
                proxy_flops += pf
                step_flops += pf
            elif "selbp" in methods:
                pool = bsz * cfg.sb_pool
                xp = loader.batch(pool, seq)
                bytes_seen += int(pool * seq)
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        per = model(xp[:, :-1], xp[:, 1:], reduction="none", keep_mask=keep_mask).view(pool, seq).mean(1)
                n_keep = max(1, int(pool * cfg.sb_keep))
                keep_ix = per.topk(n_keep).indices
                x = xp[keep_ix]
                step_flops += ((n_low + n_up) * block_fpt + head_fpt) * pool * seq
            else:
                x = loader.batch(bsz, seq)
                bytes_seen += int(bsz * seq)

            n_train_seqs = len(x)
            step_flops += backbone_flops(n_train_seqs * seq)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_h = model.hidden(
                    model.emb(x[:, :-1]),
                    keep_mask=keep_mask,
                    return_mid=use_deepsup,
                    freeze_lower_half=freeze_lower,
                )
                h, h_mid = out_h if use_deepsup else (out_h, None)
                s_lg = model.logits(h).float()

            V = s_lg.size(-1)
            ce_tok = F.cross_entropy(s_lg.reshape(-1, V), x[:, 1:].reshape(-1), reduction="none")
            if use_ent_reweight and frac < 1.0 - cfg.cooldown_frac:
                with torch.no_grad():
                    lp = F.log_softmax(s_lg.reshape(-1, V), dim=-1)
                    H = -(lp.exp() * lp).sum(-1)
                    gamma = 0.5 * (1.0 - frac / (1.0 - cfg.cooldown_frac))
                    w = H.clamp_min(1e-4).pow(gamma).clamp(0.3, 2.5)
                    w = w / (w.mean() + 1e-8)
                ce_loss = (w * ce_tok).mean()
                step_flops += 4.0 * mc.vocab * n_train_seqs * seq
            else:
                ce_loss = ce_tok.mean()

            if kd_teacher is not None:
                with torch.no_grad():
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        t_lg = kd_teacher(x[:, :-1]).float()
                tau = 1.5
                pt = F.softmax(t_lg / tau, dim=-1)
                log_ps = F.log_softmax(s_lg / tau, dim=-1)
                kd = (pt * (pt.clamp_min(1e-9).log() - log_ps)).sum(-1).mean() * (tau * tau)
                loss = 0.7 * kd + 0.3 * ce_loss
                kf = 1.0 * (flops_fwd_per_token(mc, seq) + 2.0 * mc.d * mc.n_experts) * n_train_seqs * seq
                kd_teacher_flops += kf
                step_flops += kf
            else:
                loss = ce_loss

            if use_deepsup:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg_mid = model.logits(h_mid).float()
                aux = F.cross_entropy(lg_mid.reshape(-1, lg_mid.size(-1)), x[:, 1:].reshape(-1), reduction="mean")
                loss = loss + 0.3 * (1.0 - frac) * aux
                step_flops += 3.0 * n_train_seqs * seq * head_fpt

            if mtp_active and frac < 1.0 - cfg.cooldown_frac and seq >= 4:
                dec = max(0.0, 1.0 - frac / (1.0 - cfg.cooldown_frac))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg2 = model.logits(model.mtp_proj[0](h[:, :-1])).float()
                    lg3 = model.logits(model.mtp_proj[1](h[:, :-2])).float()
                l2 = F.cross_entropy(lg2.reshape(-1, lg2.size(-1)), x[:, 2:].reshape(-1))
                l3 = F.cross_entropy(lg3.reshape(-1, lg3.size(-1)), x[:, 3:].reshape(-1))
                loss = loss + 0.25 * dec * l2 + 0.15 * dec * l3
                step_flops += 3.0 * n_train_seqs * ((seq - 1) + (seq - 2)) * (2.0 * mc.d * mc.d + head_fpt)

        # 6. MoE attraction penalty (0.50 <= frac < 0.70)
        if moe_active and 0.50 <= frac < 0.70:
            coeff = 0.5 * (frac - 0.50) / 0.20
            attract = sum(b.moe_attract_loss() for b in model.blocks)
            loss = loss + coeff * attract

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # Muon Newton-Schulz overhead (only for params receiving gradients)
        if cfg.optimizer == "muon":
            for o in opts:
                if isinstance(o, Muon):
                    for g in o.param_groups:
                        ns_s = g["ns_steps"]
                        sc = g["split_chunks"]
                        for p in g["params"]:
                            if p.grad is not None:
                                step_flops += ns_flops_for_param(p, ns_steps=ns_s, split_chunks=sc)

        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

        # 7. EMA update (bias-corrected dynamic decay)
        if use_ema:
            with torch.no_grad():
                d = min(0.985, (1.0 + ema_step) / (10.0 + ema_step))
                ema_weight = ema_weight * d + (1.0 - d)
                for k, v in model.state_dict().items():
                    if k in ema_state:
                        ema_state[k].mul_(d).add_(v.float(), alpha=1.0 - d)
                ema_step += 1

        # 8. Single-worker DiLoCo outer Nesterov momentum
        if use_extrap and step > 0 and step % cfg.extrap_every == 0 and frac < 1.0 - cfg.cooldown_frac:
            with torch.no_grad():
                for p, s, v in zip(model.parameters(), slow_params, outer_v):
                    delta = p.data - s
                    v.mul_(cfg.extrap_mu).add_(delta)
                    s.add_(v, alpha=cfg.extrap_lr)
                    p.data.copy_(s).add_(v, alpha=cfg.extrap_mu)

        used += step_flops
        step += 1

    # Ensure zero train-only residue remains
    model.strip_patch_modules()
    model.strip_mtp_modules()
    if kd_teacher is not None:
        del kd_teacher
        kd_teacher = None
    for b in model.blocks:
        if b.moe:
            b.collapse_moe()
    merge_max_abs_diff = model.merge()
    if merge_max_abs_diff is not None:
        assert merge_max_abs_diff < 1e-3, f"Lossless merge drift too high: {merge_max_abs_diff}"

    # Verify exact architecture & parameter-count match vs baseline
    with torch.device("meta"):
        base_ref = GPT(base_mc)
    m_sd = model.state_dict()
    b_sd = base_ref.state_dict()
    state_dict_match = (
        list(m_sd.keys()) == list(b_sd.keys())
        and all(m_sd[k].shape == b_sd[k].shape for k in b_sd.keys())
        and model.n_params_nonemb() == base_ref.n_params_nonemb()
    )
    assert state_dict_match, "Final deployed model differs from baseline architecture/shapes!"

    final_bpb, final_p90_bpb = eval_model()
    if device.type == "cuda":
        torch.cuda.synchronize()
    total_seconds = time.time() - t0
    train_seconds = total_seconds - eval_wall
    curve.append([used, train_seconds, final_bpb, final_p90_bpb])
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0

    out = dict(
        cfg=asdict(cfg),
        curve=curve,
        final_bpb=final_bpb,
        final_p90_bpb=final_p90_bpb,
        steps=step,
        train_seconds=train_seconds,
        total_seconds=total_seconds,
        peak_train_vram_mb=peak_vram_mb,
        bytes_seen=bytes_seen,
        params_nonemb=model.n_params_nonemb(),
        n_layer_final=len(model.blocks),
        state_dict_match=state_dict_match,
        merge_max_abs_diff=merge_max_abs_diff,
        proxy_flops_frac=(proxy_flops / used) if proxy_flops > 0 else 0.0,
        kd_teacher_flops_frac=(kd_teacher_flops / used) if kd_teacher_flops > 0 else 0.0,
        grow_before_bpb=grow_before_bpb,
        grow_after_bpb=grow_after_bpb,
        patch_switch_before_bpb=patch_switch_before_bpb,
        mtp_drop_before_bpb=mtp_drop_before_bpb,
        collapse_before_bpb=collapse_before_bpb,
        collapse_after_bpb=collapse_after_bpb,
        kd_end_bpb=kd_end_bpb,
    )
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{cfg.name}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(
        f"[{cfg.name}] bpb={final_bpb:.4f} p90={final_p90_bpb:.4f} | {step} steps | "
        f"train={train_seconds:.1f}s | vram={peak_vram_mb:.0f}MB | match={state_dict_match}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in asdict(RunCfg()).items():
        if k == "model":
            continue
        ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--model_json", type=str, default="")
    a = ap.parse_args()
    d = {k: v for k, v in vars(a).items() if k != "model_json"}
    cfg = RunCfg(**d)
    if a.model_json:
        cfg.model = {**cfg.model, **json.loads(a.model_json)}
    run(cfg)
