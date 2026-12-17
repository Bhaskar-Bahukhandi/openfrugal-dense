"""
Optimizers, learning-rate schedules, and DiLoCo wrapper for OpenFrugal-Dense v1.

Includes:
  - Polar Express matrix sign orthogonalization (Amsel et al., ICLR 2026)
  - Jordan Newton-Schulz orthogonalization (for direct A/B comparison)
  - PolarNorMuon (split-QKV + Frobenius-preserved row-RMS + Cautious Weight Decay)
  - CautiousAdamW (Liang et al., 2024)
  - DiLoCoWrapper (outer Nesterov momentum over H inner steps)
  - Cosine and Warmup-Stable-Decay (WSD) schedules + muP-style width transfer
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn

from .v4_memory import add_bf16_sr_
from .v5_memory import clone_state_value, get_state_tensor, set_state_tensor

# Amsel et al. (ICLR 2026) precomputed minimax degree-5 coefficients
_POLAR_RAW = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]
_SAFETY = 1.01
POLAR_COEFFS = [
    (a / _SAFETY, b / (_SAFETY ** 3), c / (_SAFETY ** 5)) for (a, b, c) in _POLAR_RAW[:-1]
] + [_POLAR_RAW[-1]]


def _use_cuda_bf16(t: torch.Tensor) -> bool:
    return t.is_cuda and torch.cuda.get_device_capability(t.device)[0] >= 8


def polar_express(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    X = G.bfloat16() if _use_cuda_bf16(G) else G.float()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    for a, b, c in POLAR_COEFFS[:steps]:
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    if tr:
        X = X.mT
    return X.to(G.dtype)


def jordan_ns(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16() if _use_cuda_bf16(G) else G.float()
    tr = X.size(-2) > X.size(-1)
    if tr:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * (A @ A)) @ X
    if tr:
        X = X.mT
    return X.to(G.dtype)


def ns_flops_for_param(p: torch.Tensor, ns_steps: int = 5, split_chunks: int = 1) -> float:
    if p.ndim != 2:
        return 0.0
    r, c = p.shape
    if split_chunks > 1 and r % split_chunks == 0:
        r_c = r // split_chunks
        m, n = min(r_c, c), max(r_c, c)
        return float(split_chunks * ns_steps * (4 * m * m * n + 2 * m * m * m))
    m, n = min(r, c), max(r, c)
    return float(ns_steps * (4 * m * m * n + 2 * m * m * m))


class PolarNorMuon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        wd: float = 0.05,
        orth_mode: str = "polar",
        ns_steps: int = 5,
        normuon: bool = True,
        cwd: bool = True,
        split_chunks: int = 1,
        beta2: float = 0.95,
        bf16_sr: bool = False,
        state_8bit: bool = False,
        state_bits: int = 0,
        cpu_offload: bool = False,
        batched_orth: bool = True,
        ademamix_alpha: float = 0.0,
        ademamix_beta3: float = 0.9999,
        ademamix_t_alpha: int = 0,
    ):
        eff_bits = state_bits if state_bits in (4, 8, 32) else (8 if state_8bit else 32)
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                wd=wd,
                orth_mode=orth_mode,
                ns_steps=ns_steps,
                normuon=normuon,
                cwd=cwd,
                split_chunks=split_chunks,
                beta2=beta2,
                bf16_sr=bf16_sr,
                state_8bit=(eff_bits == 8),
                state_bits=eff_bits,
                cpu_offload=cpu_offload,
                batched_orth=batched_orth,
                ademamix_alpha=float(ademamix_alpha),
                ademamix_beta3=float(ademamix_beta3),
                ademamix_t_alpha=int(ademamix_t_alpha),
            ),
        )
        self._p2g: dict[int, dict] = {}
        self._rebuild_p2g()

    def _rebuild_p2g(self) -> None:
        self._p2g = {id(p): g for g in self.param_groups for p in g["params"]}

    def _group_for(self, p: torch.Tensor) -> dict:
        g = self._p2g.get(id(p))
        if g is None:
            self._rebuild_p2g()
            g = self._p2g[id(p)]
        return g

    def _update_buf_and_upd(
        self, p: torch.Tensor, st: dict, step_i: int, g: dict
    ) -> torch.Tensor:
        mom = g["momentum"]
        state_bits = g.get("state_bits", 32)
        cpu_offload = g.get("cpu_offload", False)
        alpha = g.get("ademamix_alpha", 0.0)
        beta3 = g.get("ademamix_beta3", 0.9999)
        t_alpha = g.get("ademamix_t_alpha", 0)

        if state_bits in (4, 8) or cpu_offload:
            buf = get_state_tensor(
                st, "buf", p.device, default_shape=p.shape, default_dtype=torch.float32
            )
            grad_f = p.grad.float()
            buf.mul_(mom).add_(grad_f)
            upd = grad_f.add(buf, alpha=mom)
            set_state_tensor(
                st,
                "buf",
                buf,
                state_bits=state_bits,
                mode="signed",
                cpu_offload=cpu_offload,
            )
            del buf
        else:
            grad_f = p.grad
            buf = st.setdefault("buf", torch.zeros_like(p))
            buf.mul_(mom).add_(grad_f)
            upd = grad_f.add(buf, alpha=mom)

        if alpha > 0.0:
            if state_bits in (4, 8) or cpu_offload:
                buf_slow = get_state_tensor(
                    st, "buf_slow", p.device, default_shape=p.shape, default_dtype=torch.float32
                )
                gf = p.grad.float()
            else:
                buf_slow = st.setdefault("buf_slow", torch.zeros_like(p, dtype=torch.float32))
                gf = p.grad.float()
            buf_slow.mul_(beta3).add_(gf, alpha=1.0 - beta3)
            alpha_t = alpha * min(1.0, step_i / max(1, t_alpha)) if t_alpha > 0 else alpha
            slow_scale = alpha_t / max(1e-6, 1.0 - mom)
            upd = upd.float().add(buf_slow, alpha=slow_scale)
            if state_bits in (4, 8) or cpu_offload:
                slow_bits = 8 if state_bits == 4 else state_bits
                set_state_tensor(
                    st,
                    "buf_slow",
                    buf_slow,
                    state_bits=slow_bits,
                    mode="signed",
                    cpu_offload=cpu_offload,
                )
                del buf_slow
            del gf

        if _use_cuda_bf16(p):
            upd = upd.bfloat16()
        return upd

    def _apply_orth_to_param(
        self, p: torch.Tensor, st: dict, step_i: int, orth: torch.Tensor, g: dict
    ) -> None:
        use_normuon = g["normuon"]
        use_cwd = g["cwd"]
        beta2 = g["beta2"]
        lr = g["lr"]
        wd = g["wd"]
        bf16_sr = g.get("bf16_sr", False)

        if use_normuon:
            rv = st.setdefault(
                "rv", torch.zeros(orth.shape[:-1] + (1,), device=p.device, dtype=torch.float32)
            )
            o_f = orth.float()
            rv.mul_(beta2).add_(o_f.square().mean(dim=-1, keepdim=True), alpha=1.0 - beta2)
            rv_hat = rv / (1.0 - (beta2 ** step_i))
            o_scaled = o_f / (rv_hat.sqrt() + 1e-6)
            orth_f = o_scaled * (o_f.norm() / (o_scaled.norm() + 1e-8))
        else:
            orth_f = orth.float() if (bf16_sr and p.dtype == torch.bfloat16) else orth

        if bf16_sr and p.dtype == torch.bfloat16:
            sc_b = g["split_chunks"]
            r, c = p.shape
            r_c = (r // sc_b) if (sc_b > 1 and r % sc_b == 0) else r
            scale = max(1.0, r_c / c) ** 0.5
            delta = orth_f.mul(-lr * scale) if (not use_normuon) else orth_f * (-lr * scale)
            if wd:
                p_f = p.float()
                if use_cwd:
                    wmask = orth_f * p_f > 0
                    delta.addcmul_(p_f, wmask.to(torch.float32), value=-lr * wd)
                    del wmask
                else:
                    delta.add_(p_f, alpha=-lr * wd)
                del p_f
            add_bf16_sr_(p, delta)
            del delta
        else:
            sc_b = g["split_chunks"]
            r, c = p.shape
            r_c = (r // sc_b) if (sc_b > 1 and r % sc_b == 0) else r
            scale = max(1.0, r_c / c) ** 0.5
            orth_p = orth_f.to(p.dtype)
            if wd:
                if use_cwd:
                    mask = (orth_p * p > 0).to(p.dtype)
                    p.addcmul_(p, mask, value=-lr * wd)
                else:
                    p.mul_(1.0 - lr * wd)
            p.add_(orth_p, alpha=-lr * scale)

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> float:
        """Step a single parameter immediately (used by fused backward hooks) and return NS FLOPs."""
        if p.grad is None:
            return 0.0
        g = self._group_for(p)
        st = self.state[p]
        step_i = st.get("step", 0) + 1
        st["step"] = step_i
        upd = self._update_buf_and_upd(p, st, step_i, g)

        orth_fn = polar_express if g["orth_mode"] == "polar" else jordan_ns
        ns_steps = g["ns_steps"]
        sc_b = g["split_chunks"]
        r, c = p.shape
        use_split = sc_b > 1 and r % sc_b == 0
        if use_split:
            orth = orth_fn(upd.view(sc_b, r // sc_b, c), steps=ns_steps).view(r, c)
        else:
            orth = orth_fn(upd, steps=ns_steps)
        del upd
        self._apply_orth_to_param(p, st, step_i, orth, g)
        return ns_flops_for_param(p, ns_steps=ns_steps, split_chunks=sc_b)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            orth_fn = polar_express if g["orth_mode"] == "polar" else jordan_ns
            ns_steps = g["ns_steps"]
            split_chunks = g["split_chunks"]
            cpu_offload = g.get("cpu_offload", False)
            batched_orth = g.get("batched_orth", True)

            def _apply_bucket(items_b, sc_b: int):
                r, c = items_b[0][0].shape
                use_split = sc_b > 1 and r % sc_b == 0
                r_c = (r // sc_b) if use_split else r

                if (not cpu_offload) and batched_orth and len(items_b) > 1:
                    upds = torch.stack([it[3] for it in items_b], dim=0)
                    if use_split:
                        orth_list = list(
                            orth_fn(upds.view(len(items_b) * sc_b, r_c, c), steps=ns_steps)
                            .view(len(items_b), r, c)
                            .unbind(dim=0)
                        )
                    else:
                        orth_list = list(orth_fn(upds, steps=ns_steps).unbind(dim=0))
                    del upds
                else:
                    orth_list = []
                    for _, _, _, upd in items_b:
                        if use_split:
                            o = orth_fn(upd.view(sc_b, r_c, c), steps=ns_steps).view(r, c)
                        else:
                            o = orth_fn(upd, steps=ns_steps)
                        orth_list.append(o)

                for (p, st, step_i, _), orth in zip(items_b, orth_list):
                    self._apply_orth_to_param(p, st, step_i, orth, g)

            buckets: dict[tuple[tuple[int, ...], int], list[tuple[torch.nn.Parameter, dict, int, torch.Tensor]]] = {}
            max_bucket_elems = 8_388_608  # <= 16 MB BF16 buffer for batched orthogonalization
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                step_i = st.get("step", 0) + 1
                st["step"] = step_i
                upd = self._update_buf_and_upd(p, st, step_i, g)

                if cpu_offload or not batched_orth:
                    _apply_bucket([(p, st, step_i, upd)], split_chunks)
                    continue

                bkey = (tuple(p.shape), split_chunks)
                b_list = buckets.setdefault(bkey, [])
                b_list.append((p, st, step_i, upd))
                if len(b_list) * p.numel() >= max_bucket_elems:
                    _apply_bucket(b_list, split_chunks)
                    b_list.clear()

            for (_, sc), items_b in buckets.items():
                if items_b:
                    _apply_bucket(items_b, sc)
                    items_b.clear()


class CautiousAdamW(torch.optim.Optimizer):
    """C-AdamW (Liang et al., 2024) with cautious update alignment & optional CWD / 4-bit / 8-bit / BF16-SR / AdEMAMix."""

    def __init__(
        self,
        params,
        lr: float = 3e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        cwd: bool = True,
        bf16_sr: bool = False,
        state_8bit: bool = False,
        state_bits: int = 0,
        cpu_offload: bool = False,
        ademamix_alpha: float = 0.0,
        ademamix_beta3: float = 0.9999,
        ademamix_t_alpha: int = 0,
    ):
        eff_bits = state_bits if state_bits in (4, 8, 32) else (8 if state_8bit else 32)
        super().__init__(
            params,
            dict(
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                cwd=cwd,
                bf16_sr=bf16_sr,
                state_8bit=(eff_bits == 8),
                state_bits=eff_bits,
                cpu_offload=cpu_offload,
                ademamix_alpha=float(ademamix_alpha),
                ademamix_beta3=float(ademamix_beta3),
                ademamix_t_alpha=int(ademamix_t_alpha),
            ),
        )
        self._p2g: dict[int, dict] = {}
        self._rebuild_p2g()

    def _rebuild_p2g(self) -> None:
        self._p2g = {id(p): g for g in self.param_groups for p in g["params"]}

    def _group_for(self, p: torch.Tensor) -> dict:
        g = self._p2g.get(id(p))
        if g is None:
            self._rebuild_p2g()
            g = self._p2g[id(p)]
        return g

    def _step_one(self, p: torch.Tensor, g: dict) -> None:
        if p.grad is None:
            return
        beta1, beta2 = g["betas"]
        lr = g["lr"]
        eps = g["eps"]
        wd = g["weight_decay"]
        use_cwd = g["cwd"]
        bf16_sr = g.get("bf16_sr", False)
        state_bits = g.get("state_bits", 32)
        cpu_offload = g.get("cpu_offload", False)
        alpha = g.get("ademamix_alpha", 0.0)
        beta3 = g.get("ademamix_beta3", 0.9999)
        t_alpha = g.get("ademamix_t_alpha", 0)

        st = self.state[p]
        step_i = st.get("step", 0) + 1
        st["step"] = step_i

        quant_or_offload = state_bits in (4, 8) or cpu_offload
        use_fp32_math = quant_or_offload or (bf16_sr and p.dtype == torch.bfloat16)
        if quant_or_offload:
            grad = p.grad.float()
            exp_avg = get_state_tensor(
                st, "exp_avg", p.device, default_shape=p.shape, default_dtype=torch.float32
            )
            exp_avg_sq = get_state_tensor(
                st, "exp_avg_sq", p.device, default_shape=p.shape, default_dtype=torch.float32
            )
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            set_state_tensor(
                st, "exp_avg", exp_avg, state_bits=state_bits, mode="signed", cpu_offload=cpu_offload
            )
            set_state_tensor(
                st,
                "exp_avg_sq",
                exp_avg_sq,
                state_bits=state_bits,
                mode=("unsigned" if state_bits == 4 else "sqrt_nonneg"),
                cpu_offload=cpu_offload,
            )
        elif use_fp32_math:
            grad = p.grad.float()
            exp_avg = st.setdefault("exp_avg", torch.zeros_like(p, dtype=torch.float32))
            exp_avg_sq = st.setdefault("exp_avg_sq", torch.zeros_like(p, dtype=torch.float32))
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
        else:
            grad = p.grad
            exp_avg = st.setdefault("exp_avg", torch.zeros_like(p))
            exp_avg_sq = st.setdefault("exp_avg_sq", torch.zeros_like(p))
            exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

        bc1 = 1.0 - (beta1 ** step_i)
        bc2 = 1.0 - (beta2 ** step_i)
        denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)

        num = exp_avg / bc1
        if alpha > 0.0:
            if quant_or_offload:
                exp_slow = get_state_tensor(
                    st, "exp_avg_slow", p.device, default_shape=p.shape, default_dtype=torch.float32
                )
            else:
                exp_slow = st.setdefault("exp_avg_slow", torch.zeros_like(p, dtype=torch.float32))
            exp_slow.mul_(beta3).add_(grad.float(), alpha=1.0 - beta3)
            alpha_t = alpha * min(1.0, step_i / max(1, t_alpha)) if t_alpha > 0 else alpha
            num = num.float() + alpha_t * exp_slow
            if quant_or_offload:
                set_state_tensor(
                    st,
                    "exp_avg_slow",
                    exp_slow,
                    state_bits=state_bits,
                    mode="signed",
                    cpu_offload=cpu_offload,
                )
                del exp_slow

        u = num.div_(denom)
        del denom
        mask = u * grad.to(u.dtype) > 0
        align_mean = float(mask.float().mean().clamp_min(0.25).item())
        u.mul_(mask.to(u.dtype).div_(align_mean))
        del mask, grad

        if bf16_sr and p.dtype == torch.bfloat16:
            delta = u.float().mul_(-lr)
            del u
            if wd:
                p_f = p.float()
                if use_cwd:
                    wmask = (delta * p_f < 0).to(torch.float32)
                    delta.addcmul_(p_f, wmask, value=-lr * wd)
                    del wmask
                else:
                    delta.add_(p_f, alpha=-lr * wd)
                del p_f
            add_bf16_sr_(p, delta)
            del delta
        else:
            u_p = u.to(p.dtype)
            del u
            if wd:
                if use_cwd:
                    wmask = (u_p * p > 0).to(p.dtype)
                    p.addcmul_(p, wmask, value=-lr * wd)
                    del wmask
                else:
                    p.mul_(1.0 - lr * wd)
            p.add_(u_p, alpha=-lr)
            del u_p

    @torch.no_grad()
    def step_param(self, p: torch.Tensor) -> float:
        """Step a single parameter immediately (used by fused backward hooks)."""
        self._step_one(p, self._group_for(p))
        return 0.0

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                self._step_one(p, g)


class DiLoCoWrapper:
    """Outer Nesterov momentum wrapper over H inner steps (Douillard et al., 2023)."""

    def __init__(self, params: Iterable[torch.nn.Parameter], outer_lr: float = 0.7, outer_momentum: float = 0.9):
        self.params = list(params)
        self.outer_lr = outer_lr
        self.outer_momentum = outer_momentum
        self.slow = [p.detach().clone() for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def outer_step(self, worker_deltas: list[torch.Tensor] | None = None):
        """Apply outer Nesterov update. In multi-worker deployment, pass mean(slow - worker_p)."""
        for idx, (p, s, v) in enumerate(zip(self.params, self.slow, self.v)):
            delta = (s - p.data) if worker_deltas is None else worker_deltas[idx]
            v.mul_(self.outer_momentum).add_(delta)
            s.sub_(v, alpha=self.outer_lr)
            p.data.copy_(s)


def build_optimizers(
    model: nn.Module,
    opt_type: str = "polar",  # "adamw", "jordan", "polar"
    lr: float = 3e-3,
    muon_lr: float = 0.03,
    muon_wd: float = 0.05,
    adam_wd: float = 0.1,
    use_cautious_adam: bool = True,
    normuon: bool = True,
    cwd: bool = True,
    split_qkv: bool = True,
    ns_steps: int = 5,
    bf16_sr: bool = False,
    state_8bit: bool = False,
    state_bits: int = 0,
    cpu_offload: bool = False,
    batched_orth: bool = True,
    ademamix_alpha: float = 0.0,
    ademamix_beta3: float = 0.9999,
    ademamix_t_alpha: int = 0,
):
    eff_bits = state_bits if state_bits in (4, 8, 32) else (8 if state_8bit else 32)
    muon_qkv = []
    muon_other = []
    emb_params = []
    for n, p in model.named_parameters():
        if n in ("emb.weight", "lm_head.weight"):
            emb_params.append(p)
        elif p.ndim == 2:
            if split_qkv and ".qkv." in n and p.size(0) % 3 == 0:
                muon_qkv.append(p)
            else:
                muon_other.append(p)
        else:
            emb_params.append(p)

    if opt_type == "adamw":
        groups = []
        mats = muon_qkv + muon_other
        if mats:
            groups.append({"params": mats, "weight_decay": adam_wd})
        if emb_params:
            groups.append({"params": emb_params, "weight_decay": 0.0})
        return [torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))]

    opts = []
    muon_groups = []
    if muon_other:
        muon_groups.append({"params": muon_other, "split_chunks": 1})
    if muon_qkv:
        muon_groups.append({"params": muon_qkv, "split_chunks": 3})
    if muon_groups:
        opts.append(
            PolarNorMuon(
                muon_groups,
                lr=muon_lr,
                wd=muon_wd,
                orth_mode=("polar" if opt_type == "polar" else "jordan"),
                ns_steps=ns_steps,
                normuon=normuon,
                cwd=cwd,
                bf16_sr=bf16_sr,
                state_8bit=(eff_bits == 8),
                state_bits=eff_bits,
                cpu_offload=cpu_offload,
                batched_orth=batched_orth,
                ademamix_alpha=ademamix_alpha,
                ademamix_beta3=ademamix_beta3,
                ademamix_t_alpha=ademamix_t_alpha,
            )
        )
    if emb_params:
        # Sparse embeddings / 1D params keep 8-bit state when eff_bits==4 (preventing second-moment
        # quantization collapse on rare tokens) and disable AdEMAMix slow EMA to match beta2=0.95.
        emb_bits = 8 if eff_bits == 4 else eff_bits
        if use_cautious_adam:
            opts.append(
                CautiousAdamW(
                    emb_params,
                    lr=lr,
                    betas=(0.9, 0.95),
                    weight_decay=0.0,
                    cwd=False,
                    bf16_sr=bf16_sr,
                    state_8bit=(emb_bits == 8),
                    state_bits=emb_bits,
                    cpu_offload=cpu_offload,
                    ademamix_alpha=0.0,
                    ademamix_beta3=ademamix_beta3,
                    ademamix_t_alpha=ademamix_t_alpha,
                )
            )
        else:
            opts.append(torch.optim.AdamW(emb_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0))
    return opts


def copy_opt_state_on_insert(old_opts, new_opts, live_params: set[int]):
    """Copy optimizer states for surviving parameter objects (e.g. after grow_zero_id)."""
    p_to_opt = {}
    for o in new_opts:
        for g in o.param_groups:
            for p in g["params"]:
                p_to_opt[id(p)] = o
    for oo in old_opts:
        for p_old, st_old in oo.state.items():
            if id(p_old) not in live_params:
                continue
            no = p_to_opt.get(id(p_old))
            if no is None:
                continue
            no.state[p_old] = {
                k: clone_state_value(v) for k, v in st_old.items()
            }


def lr_multiplier(
    frac: float,
    schedule: str = "wsd",
    warmup_frac: float = 0.02,
    cooldown_frac: float = 0.25,
    cosine_min_mult: float = 0.1,
) -> float:
    if frac < warmup_frac:
        return max(1e-3, frac / max(1e-6, warmup_frac))
    if schedule == "cosine":
        p = min(1.0, max(0.0, (frac - warmup_frac) / max(1e-6, 1.0 - warmup_frac)))
        return cosine_min_mult + 0.5 * (1.0 - cosine_min_mult) * (1.0 + math.cos(math.pi * p))
    # WSD: stable plateau then linear cooldown to 0
    if frac > 1.0 - cooldown_frac:
        return max(0.0, (1.0 - frac) / max(1e-6, cooldown_frac))
    return 1.0


def transfer_lrs(base_lr: float, base_muon_lr: float, d_base: int = 256, d_target: int = 256) -> tuple[float, float]:
    ratio = float(d_base) / float(d_target)
    return base_lr * ratio, base_muon_lr * math.sqrt(ratio)
