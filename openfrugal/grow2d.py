"""
2D Joint Function-Preserving Width+Depth Growth & Optimizer Momentum Transport
for OpenFrugal v2.

Implements three weight-tied RMSNorm 2x width-expansion operators
(d -> 2d, n_head -> 2*n_head, preserving d_head invariant):
  1. "subspace_zero"     : [x/sqrt(2), 0] orthogonal subspace embedding
  2. "hyperclone_antisym": [x/2, x/2] symmetric clone with exact-canceling
                           antisymmetric symmetry-breaking perturbations D1, D2, G1, G2
  3. "hadamard_zero"     : Walsh-Hadamard orthogonally-conjugated Subspace-Zero

Each mode also transports PolarNorMuon (2D momentum buffer + NorMuon row-RMS)
and CautiousAdamW/AdamW (1st + 2nd moment) states across width and depth growth,
and scales stage learning rates via muP-style width transfer.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .model import Block, GPT, ModelCfg, swiglu_hidden
from .optim import PolarNorMuon, build_optimizers, transfer_lrs
from .v5_memory import get_state_tensor, set_state_tensor


def _randn_std(shape: tuple[int, ...], std: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.randn(shape, device=device, dtype=torch.float32).mul_(std).to(dtype)


def _expand_in_2d(
    w: torch.Tensor,
    mode: str,
    sym_noise: float,
    out_rows: int | None = None,
) -> torch.Tensor:
    """Expand an input-projection 2D weight (r, c) -> (out_rows or 2r, 2c)."""
    r, c = w.shape
    r_new = out_rows if out_rows is not None else 2 * r
    c_new = 2 * c
    out = torch.zeros(r_new, c_new, device=w.device, dtype=w.dtype)
    fan_std = (2.0 * c) ** -0.5

    if mode == "subspace_zero":
        out[:r, :c] = w / math.sqrt(2.0)
        out[:r, c:] = _randn_std((r, c), fan_std, w.device, w.dtype)
        out[r:, :c] = _randn_std((r_new - r, c), fan_std, w.device, w.dtype)
        out[r:, c:] = _randn_std((r_new - r, c), fan_std, w.device, w.dtype)
        return out

    if mode == "hyperclone_antisym":
        w_std = float(w.float().std().item()) if w.numel() > 1 else 0.0
        noise_std = sym_noise * max(w_std, fan_std)
        d1 = _randn_std((r, c), noise_std, w.device, w.dtype)
        half = w * 0.5
        out[:r, :c] = half + d1
        out[:r, c:] = half - d1
        rows_lo = min(r, r_new - r)
        d2 = _randn_std((rows_lo, c), noise_std, w.device, w.dtype)
        out[r:r + rows_lo, :c] = half[:rows_lo] + d2
        out[r:r + rows_lo, c:] = half[:rows_lo] - d2
        if r_new > 2 * r:
            out[2 * r:, :c] = _randn_std((r_new - 2 * r, c), fan_std, w.device, w.dtype)
            out[2 * r:, c:] = _randn_std((r_new - 2 * r, c), fan_std, w.device, w.dtype)
        return out

    if mode == "hadamard_zero":
        r12 = _randn_std((r, c), fan_std, w.device, w.dtype) / math.sqrt(2.0)
        half = w * 0.5
        out[:r, :c] = half + r12
        out[:r, c:] = half - r12
        r21 = _randn_std((r_new - r, c), fan_std, w.device, w.dtype)
        r22 = _randn_std((r_new - r, c), fan_std, w.device, w.dtype)
        out[r:, :c] = (r21 + r22) / math.sqrt(2.0)
        out[r:, c:] = (r21 - r22) / math.sqrt(2.0)
        return out

    raise ValueError(f"Unknown grow2d mode: {mode}")


def _expand_out_2d(
    w: torch.Tensor,
    mode: str,
    sym_noise: float,
    in_cols: int | None = None,
) -> torch.Tensor:
    """Expand a residual-exit 2D weight (r, c) -> (2r, in_cols or 2c)."""
    r, c = w.shape
    r_new = 2 * r
    c_new = in_cols if in_cols is not None else 2 * c
    out = torch.zeros(r_new, c_new, device=w.device, dtype=w.dtype)
    fan_std = (2.0 * c) ** -0.5

    if mode == "subspace_zero":
        out[:r, :c] = w / math.sqrt(2.0)
        return out

    if mode == "hyperclone_antisym":
        w_std = float(w.float().std().item()) if w.numel() > 1 else 0.0
        noise_std = sym_noise * max(w_std, fan_std)
        cols_hi = min(c, c_new - c)
        q = w * 0.25
        g1 = _randn_std((r, cols_hi), noise_std, w.device, w.dtype)
        g2 = _randn_std((r, cols_hi), noise_std, w.device, w.dtype)
        out[:r, :cols_hi] = q[:, :cols_hi] + g1
        out[:r, c:c + cols_hi] = q[:, :cols_hi] - g1
        out[r:, :cols_hi] = q[:, :cols_hi] + g2
        out[r:, c:c + cols_hi] = q[:, :cols_hi] - g2
        if cols_hi < c:
            out[:r, cols_hi:c] = w[:, cols_hi:] * 0.5
            out[r:, cols_hi:c] = w[:, cols_hi:] * 0.5
        return out

    if mode == "hadamard_zero":
        half = w * 0.5
        out[:r, :c] = half
        out[r:, :c] = half
        return out

    raise ValueError(f"Unknown grow2d mode: {mode}")


def _expand_qkv_2d(w: torch.Tensor, mode: str, sym_noise: float) -> torch.Tensor:
    qs = w.chunk(3, dim=0)
    return torch.cat([_expand_in_2d(q, mode, sym_noise) for q in qs], dim=0)


def _expand_buf_2d(buf: torch.Tensor, mode: str, role: str, target_shape: tuple[int, int]) -> torch.Tensor:
    """Expand PolarNorMuon 2D momentum buffer according to matrix role ('in', 'out', or 'qkv')."""
    if role == "qkv":
        chunks = buf.chunk(3, dim=0)
        r_each = target_shape[0] // 3
        return torch.cat([_expand_buf_2d(c, mode, "in", (r_each, target_shape[1])) for c in chunks], dim=0)

    r, c = buf.shape
    rt, ct = target_shape
    out = torch.zeros(rt, ct, device=buf.device, dtype=buf.dtype)

    if mode == "subspace_zero":
        out[:r, :c] = buf / math.sqrt(2.0)
        return out

    if mode == "hyperclone_antisym":
        cols_hi = min(c, ct - c)
        rows_lo = min(r, rt - r)
        div = 4.0 if role == "out" else 2.0
        scaled = buf / div
        # HyperClone residual symmetry scales by 1/2 (emb->in) or 1/4 (out) before matching grad;
        # use [b/2, b/2; b/2, b/2] per plan for PolarNorMuon buffer.
        b2 = buf * 0.5
        out[:r, :cols_hi] = b2[:, :cols_hi]
        out[:r, c:c + cols_hi] = b2[:, :cols_hi]
        out[r:r + rows_lo, :cols_hi] = b2[:rows_lo, :cols_hi]
        out[r:r + rows_lo, c:c + cols_hi] = b2[:rows_lo, :cols_hi]
        return out

    if mode == "hadamard_zero":
        b2 = buf * 0.5
        if role == "in":
            out[:r, :c] = b2
            out[:r, c:2 * c] = b2
        else:
            out[:r, :c] = b2
            out[r:2 * r, :c] = b2
        return out

    raise ValueError(f"Unknown grow2d mode: {mode}")


def _expand_rv(rv: torch.Tensor, mode: str, role: str, target_rows: int) -> torch.Tensor:
    """Expand NorMuon row-RMS second-moment vector (r, 1) -> (target_rows, 1)."""
    if role == "qkv":
        chunks = rv.chunk(3, dim=0)
        r_each = target_rows // 3
        return torch.cat([_expand_rv(c, mode, "in", r_each) for c in chunks], dim=0)

    r = rv.size(0)
    out = torch.zeros(target_rows, 1, device=rv.device, dtype=rv.dtype)
    med = rv.median()

    if mode == "subspace_zero":
        out[:r] = rv * 0.5
        if target_rows > r:
            out[r:] = med * 0.5
        return out

    if mode == "hyperclone_antisym":
        out[:r] = rv
        rows_lo = min(r, target_rows - r)
        out[r:r + rows_lo] = rv[:rows_lo]
        if target_rows > r + rows_lo:
            out[r + rows_lo:] = med
        return out

    if mode == "hadamard_zero":
        out[:r] = rv * 0.5
        if role == "in":
            if target_rows > r:
                out[r:] = med * 0.5
        else:
            rows_lo = min(r, target_rows - r)
            out[r:r + rows_lo] = rv[:rows_lo] * 0.5
        return out

    raise ValueError(f"Unknown grow2d mode: {mode}")


def _expand_emb_moment(ea: torch.Tensor, eas: torch.Tensor, mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand CautiousAdamW / AdamW embedding first and second moments (V, d) -> (V, 2d)."""
    v, d = ea.shape
    nea = torch.zeros(v, 2 * d, device=ea.device, dtype=ea.dtype)
    neas = torch.zeros(v, 2 * d, device=eas.device, dtype=eas.dtype)
    if mode == "subspace_zero":
        nea[:, :d] = ea / math.sqrt(2.0)
        neas[:, :d] = eas * 0.5
        neas[:, d:] = eas.median() * 0.5
        return nea, neas
    if mode in ("hyperclone_antisym", "hadamard_zero"):
        nea[:, :d] = ea * 0.5
        nea[:, d:] = ea * 0.5
        neas[:, :d] = eas * 0.25
        neas[:, d:] = eas * 0.25
        return nea, neas
    raise ValueError(f"Unknown grow2d mode: {mode}")


def _param_role(name: str) -> str:
    if ".qkv." in name:
        return "qkv"
    if ".o." in name or ".proj." in name or ".w_down." in name:
        return "out"
    return "in"


@torch.no_grad()
def expand_width_2x(
    model: GPT,
    old_opts: list,
    cfg,
    ref_d: int,
    mode: str = "subspace_zero",
    transport_opt: bool = True,
    dynamic_lr: bool = True,
    sym_noise: float = 0.05,
) -> list:
    """
    Exact function-preserving 2x width expansion:
      d -> 2*d, n_head -> 2*n_head (d_head invariant), L unchanged.
    """
    old_mc = model.c
    new_nkv = old_mc.n_kv_head * 2 if old_mc.n_kv_head > 0 else 0
    new_mc = ModelCfg(
        vocab=old_mc.vocab,
        d=old_mc.d * 2,
        n_layer=old_mc.n_layer,
        n_head=old_mc.n_head * 2,
        n_kv_head=new_nkv,
        seq=old_mc.seq,
        mlp_type=old_mc.mlp_type,
        use_qk_norm=old_mc.use_qk_norm,
        use_learned_rmsnorm=old_mc.use_learned_rmsnorm,
        tie_embeddings=old_mc.tie_embeddings,
        use_grad_ckpt=old_mc.use_grad_ckpt,
    )
    device = model.emb.weight.device
    dtype = model.emb.weight.dtype

    # Snapshot old optimizer states keyed by parameter name BEFORE replacing modules
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    old_state_by_name: dict[str, dict] = {}
    if transport_opt:
        for opt in old_opts:
            for p, st in opt.state.items():
                nm = id_to_name.get(id(p))
                if nm is not None:
                    old_state_by_name[nm] = st

    # Build expanded model directly on target device/dtype
    new_emb = nn.Embedding(new_mc.vocab, new_mc.d, device=device, dtype=dtype)
    d = old_mc.d
    if mode == "subspace_zero":
        new_emb.weight[:, :d] = model.emb.weight / math.sqrt(2.0)
        new_emb.weight[:, d:].zero_()
    elif mode in ("hyperclone_antisym", "hadamard_zero"):
        half_e = model.emb.weight * 0.5
        new_emb.weight[:, :d] = half_e
        new_emb.weight[:, d:] = half_e
    else:
        raise ValueError(f"Unknown grow2d mode: {mode}")

    if model.lm_head is not None:
        new_lm_head = nn.Linear(new_mc.d, new_mc.vocab, bias=False, device=device, dtype=dtype)
        if mode == "subspace_zero":
            new_lm_head.weight[:, :d] = model.lm_head.weight / math.sqrt(2.0)
            new_lm_head.weight[:, d:].zero_()
        else:
            half_l = model.lm_head.weight * 0.5
            new_lm_head.weight[:, :d] = half_l
            new_lm_head.weight[:, d:] = half_l
    else:
        new_lm_head = None

    if model.norm_f_w is not None:
        new_norm_f_w = nn.Parameter(torch.cat([model.norm_f_w.data, model.norm_f_w.data], dim=0))
    else:
        new_norm_f_w = None

    new_blocks = nn.ModuleList()
    for blk in model.blocks:
        nb = Block(new_mc).to(device=device, dtype=dtype)
        if nb.is_gqa:
            nb.q_proj.weight.copy_(_expand_in_2d(blk.q_proj.weight, mode, sym_noise))
            nb.k_proj.weight.copy_(_expand_in_2d(blk.k_proj.weight, mode, sym_noise))
            nb.v_proj.weight.copy_(_expand_in_2d(blk.v_proj.weight, mode, sym_noise))
        else:
            nb.qkv.weight.copy_(_expand_qkv_2d(blk.qkv.weight, mode, sym_noise))
        nb.o.weight.copy_(_expand_out_2d(blk.o.weight, mode, sym_noise))
        if nb.norm_attn_w is not None and blk.norm_attn_w is not None:
            nb.norm_attn_w.data.copy_(torch.cat([blk.norm_attn_w.data, blk.norm_attn_w.data], dim=0))
        if nb.norm_mlp_w is not None and blk.norm_mlp_w is not None:
            nb.norm_mlp_w.data.copy_(torch.cat([blk.norm_mlp_w.data, blk.norm_mlp_w.data], dim=0))
        if new_mc.mlp_type == "swiglu":
            h_new = swiglu_hidden(new_mc.d)
            nb.w_gate.weight.copy_(_expand_in_2d(blk.w_gate.weight, mode, sym_noise, out_rows=h_new))
            nb.w_up.weight.copy_(_expand_in_2d(blk.w_up.weight, mode, sym_noise, out_rows=h_new))
            nb.w_down.weight.copy_(_expand_out_2d(blk.w_down.weight, mode, sym_noise, in_cols=h_new))
        else:
            nb.fc.weight.copy_(_expand_in_2d(blk.fc.weight, mode, sym_noise))
            nb.proj.weight.copy_(_expand_out_2d(blk.proj.weight, mode, sym_noise))
        new_blocks.append(nb)

    model.c = new_mc
    model.emb = new_emb
    model.lm_head = new_lm_head
    model.norm_f_w = new_norm_f_w
    model.blocks = new_blocks

    if dynamic_lr:
        lr_stage, _ = transfer_lrs(cfg.lr, cfg.muon_lr, ref_d, new_mc.d)
        _, muon_lr_stage = transfer_lrs(cfg.lr, cfg.muon_lr, ref_d, new_mc.d)
    else:
        lr_stage, muon_lr_stage = cfg.lr, cfg.muon_lr

    bf16_sr = bool(getattr(cfg, "bf16_sr", False))
    state_8bit = bool(getattr(cfg, "opt_state_8bit", False))
    req_bits = int(getattr(cfg, "opt_state_bits", 0))
    state_bits = req_bits if req_bits in (4, 8, 32) else (8 if state_8bit else 32)
    cpu_offload = bool(getattr(cfg, "opt_cpu_offload", False))
    ademamix_alpha = float(getattr(cfg, "ademamix_alpha", 0.0))
    ademamix_beta3 = float(getattr(cfg, "ademamix_beta3", 0.9999))
    ademamix_t_alpha = int(getattr(cfg, "ademamix_t_alpha", 0))

    new_opts = build_optimizers(
        model,
        opt_type=cfg.opt_type,
        lr=lr_stage,
        muon_lr=muon_lr_stage,
        muon_wd=cfg.muon_wd,
        adam_wd=cfg.adam_wd,
        use_cautious_adam=cfg.use_cautious_adam,
        normuon=cfg.normuon,
        cwd=cfg.cwd,
        split_qkv=cfg.split_qkv,
        ns_steps=cfg.ns_steps,
        bf16_sr=bf16_sr,
        state_8bit=(state_bits == 8),
        state_bits=state_bits,
        cpu_offload=cpu_offload,
        ademamix_alpha=ademamix_alpha,
        ademamix_beta3=ademamix_beta3,
        ademamix_t_alpha=ademamix_t_alpha,
    )

    if transport_opt and old_state_by_name:
        p_to_opt = {}
        for o in new_opts:
            for g in o.param_groups:
                for p in g["params"]:
                    p_to_opt[id(p)] = o

        for nm, p_new in model.named_parameters():
            st_old = old_state_by_name.get(nm)
            if not st_old:
                continue
            target_opt = p_to_opt.get(id(p_new))
            if target_opt is None:
                continue

            new_st: dict = {}
            if "step" in st_old:
                s_old = st_old["step"]
                new_st["step"] = s_old.clone() if torch.is_tensor(s_old) else int(s_old)

            mode_2nd = "unsigned" if state_bits == 4 else "sqrt_nonneg"
            if nm in ("emb.weight", "lm_head.weight"):
                if "exp_avg" in st_old and "exp_avg_sq" in st_old:
                    ea_old = get_state_tensor(st_old, "exp_avg", device)
                    eas_old = get_state_tensor(st_old, "exp_avg_sq", device)
                    nea, neas = _expand_emb_moment(ea_old, eas_old, mode)
                    target_dt = torch.float32 if (state_bits in (4, 8) or cpu_offload or bf16_sr) else p_new.dtype
                    set_state_tensor(
                        new_st,
                        "exp_avg",
                        nea.to(target_dt),
                        state_bits=state_bits,
                        mode="signed",
                        cpu_offload=cpu_offload,
                    )
                    set_state_tensor(
                        new_st,
                        "exp_avg_sq",
                        neas.to(target_dt),
                        state_bits=state_bits,
                        mode=mode_2nd,
                        cpu_offload=cpu_offload,
                    )
                if "exp_avg_slow" in st_old:
                    es_old = get_state_tensor(st_old, "exp_avg_slow", device)
                    nes, _ = _expand_emb_moment(es_old, es_old.abs(), mode)
                    set_state_tensor(
                        new_st,
                        "exp_avg_slow",
                        nes.float(),
                        state_bits=state_bits,
                        mode="signed",
                        cpu_offload=cpu_offload,
                    )
            elif p_new.ndim == 1:
                if "exp_avg" in st_old and "exp_avg_sq" in st_old:
                    ea_old = get_state_tensor(st_old, "exp_avg", device)
                    eas_old = get_state_tensor(st_old, "exp_avg_sq", device)
                    nea = torch.cat([ea_old * 0.5, ea_old * 0.5], dim=0)
                    neas = torch.cat([eas_old * 0.25, eas_old * 0.25], dim=0)
                    target_dt = torch.float32 if (state_bits in (4, 8) or cpu_offload or bf16_sr) else p_new.dtype
                    set_state_tensor(
                        new_st, "exp_avg", nea.to(target_dt), state_bits=state_bits, mode="signed", cpu_offload=cpu_offload
                    )
                    set_state_tensor(
                        new_st, "exp_avg_sq", neas.to(target_dt), state_bits=state_bits, mode=mode_2nd, cpu_offload=cpu_offload
                    )
            elif isinstance(target_opt, PolarNorMuon):
                role = _param_role(nm)
                if "buf" in st_old:
                    buf_old = get_state_tensor(st_old, "buf", device)
                    nbuf = _expand_buf_2d(buf_old, mode, role, (p_new.size(0), p_new.size(1)))
                    target_dt = torch.float32 if (state_bits in (4, 8) or cpu_offload) else p_new.dtype
                    set_state_tensor(
                        new_st,
                        "buf",
                        nbuf.to(target_dt),
                        state_bits=state_bits,
                        mode="signed",
                        cpu_offload=cpu_offload,
                    )
                if "buf_slow" in st_old:
                    bs_old = get_state_tensor(st_old, "buf_slow", device)
                    nbs = _expand_buf_2d(bs_old, mode, role, (p_new.size(0), p_new.size(1)))
                    set_state_tensor(
                        new_st,
                        "buf_slow",
                        nbs.float(),
                        state_bits=(8 if state_bits == 4 else state_bits),
                        mode="signed",
                        cpu_offload=cpu_offload,
                    )
                if "rv" in st_old:
                    new_st["rv"] = _expand_rv(st_old["rv"], mode, role, p_new.size(0))
            else:
                # Fallback AdamW on 2D matrices: zero-safe or subspace copy
                if "exp_avg" in st_old and "exp_avg_sq" in st_old:
                    ea = get_state_tensor(st_old, "exp_avg", device)
                    eas = get_state_tensor(st_old, "exp_avg_sq", device)
                    role = _param_role(nm)
                    nea = _expand_buf_2d(ea, mode, role, (p_new.size(0), p_new.size(1)))
                    r_old, c_old = ea.shape
                    neas = torch.full(p_new.shape, float(eas.median().item()), device=device, dtype=eas.dtype)
                    neas[:r_old, :c_old] = eas
                    target_dt = torch.float32 if (state_bits in (4, 8) or cpu_offload or bf16_sr) else p_new.dtype
                    set_state_tensor(
                        new_st, "exp_avg", nea.to(target_dt), state_bits=state_bits, mode="signed", cpu_offload=cpu_offload
                    )
                    set_state_tensor(
                        new_st,
                        "exp_avg_sq",
                        neas.to(target_dt),
                        state_bits=state_bits,
                        mode=mode_2nd,
                        cpu_offload=cpu_offload,
                    )

            target_opt.state[p_new] = new_st

    old_state_by_name.clear()
    for oo in old_opts:
        oo.state.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return new_opts


def transition_to_stage(
    model: GPT,
    old_opts: list,
    cfg,
    ref_mc: ModelCfg,
    target_d: int,
    target_n_layer: int,
    target_n_head: int,
    target_n_kv_head: int | None = None,
) -> list:
    """
    Advance model width and/or depth smoothly to (target_d, target_n_layer, target_n_head[, target_n_kv_head])
    via exact 2x width expansion(s) and zero-identity depth stacking(s).
    """
    from .train import apply_grow_zero_id

    opts = old_opts
    while model.c.d < target_d:
        assert model.c.d * 2 <= target_d, f"Target width {target_d} not power-of-2 multiple of {model.c.d}"
        opts = expand_width_2x(
            model,
            opts,
            cfg,
            ref_d=ref_mc.d,
            mode=cfg.grow2d_mode,
            transport_opt=cfg.grow2d_transport,
            dynamic_lr=cfg.grow2d_dynamic_lr,
            sym_noise=cfg.grow2d_sym_noise,
        )

    assert model.c.n_head == target_n_head, f"Head mismatch after width growth: {model.c.n_head} != {target_n_head}"
    if target_n_kv_head is not None and model.c.n_kv_head > 0:
        assert model.c.n_kv_head == target_n_kv_head, (
            f"KV head mismatch after width growth: {model.c.n_kv_head} != {target_n_kv_head}"
        )

    while model.c.n_layer < target_n_layer:
        assert model.c.n_layer * 2 <= target_n_layer, (
            f"Target n_layer {target_n_layer} not power-of-2 multiple of {model.c.n_layer}"
        )
        if cfg.grow2d_dynamic_lr:
            lr_stage, _ = transfer_lrs(cfg.lr, cfg.muon_lr, ref_mc.d, model.c.d)
            _, muon_lr_stage = transfer_lrs(cfg.lr, cfg.muon_lr, ref_mc.d, model.c.d)
        else:
            lr_stage, muon_lr_stage = cfg.lr, cfg.muon_lr
        opts = apply_grow_zero_id(
            model,
            opts,
            cfg,
            lr_override=lr_stage,
            muon_lr_override=muon_lr_stage,
            transport_opt=cfg.grow2d_transport,
        )

    return opts
