"""
Training engine for OpenFrugal-Dense v1.

Supports:
  - Memory-mapped uint16 token shards with deterministic seeded loading
  - Micro-batch gradient accumulation (keeps RTX 2050 VRAM < 2.5 GB at 33.6M)
  - PolarNorMuon / Jordan NS / CautiousAdamW / standard AdamW
  - WSD & Cosine LR schedules + Sequence Length Warmup (SLW)
  - Exact function-preserving zero-init depth insertion (grow_zero_id)
  - Online RHO-LOSS reducible-loss batch selection with full FLOP accounting
  - Staged WSD annealing mixture (anneal_mix)
  - Exact 5-domain bits-per-byte evaluation + checkpoint export

Usage:
  python -m openfrugal.train --name s_base --corpus raw_web --tokenizer std_bpe_16k
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DATA_DIR, RAW_DIR, SHARD_DIR, load_tokenizer
from .grow2d import transition_to_stage
from .model import GPT, ModelCfg, assert_state_dict_parity, flops_fwd_per_token
from .optim import (
    build_optimizers,
    copy_opt_state_on_insert,
    lr_multiplier,
    ns_flops_for_param,
    PolarNorMuon,
    transfer_lrs,
)
from .v3_modules import (
    V3AuxModules,
    effective_aux_weight,
    effective_mod_cap,
    goldilocks_loss,
    v3_step_flops_fwd_per_token,
)
from .sampled_head import UnbiasedSampledHead, compute_freq_order, sampled_head_schedule
from .v5_memory import FusedBackwardManager, LAWAWeightAverager, get_process_rss_mb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_DIR = os.path.join(ROOT, "results", "openfrugal")
CKPT_DIR = os.path.join(RESULTS_DIR, "ckpts")

VAL_DOMAINS = ("web", "edu", "wiki", "code", "stories")


class ShardLoader:
    """Memory-mapped uint16 shard loader with deterministic random sequence sampling."""

    def __init__(self, bin_path: str, seed: int, device: torch.device):
        self.arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        self.n = len(self.arr)
        self.device = device
        self.rng = np.random.default_rng(seed)

    def batch(self, bsz: int, seq: int) -> torch.Tensor:
        ix = self.rng.integers(0, self.n - seq - 1, size=bsz)
        offsets = np.arange(seq + 1, dtype=np.int64)
        idx_mat = ix[:, None] + offsets[None, :]
        x_np = np.asarray(self.arr[idx_mat], dtype=np.int64)
        return torch.from_numpy(x_np).to(self.device, non_blocking=True)


def get_val_shard(tok_name: str, domain: str) -> np.ndarray:
    """Cache and load tokenized uint16 validation array for one of the 5 held-out domains."""
    out_bin = os.path.join(SHARD_DIR, tok_name, f"val_{domain}.bin")
    if os.path.exists(out_bin):
        return np.memmap(out_bin, dtype=np.uint16, mode="r")
    src = os.path.join(RAW_DIR, f"val_{domain}.txt")
    with open(src, "r", encoding="utf-8") as fh:
        txt = fh.read()
    tok = load_tokenizer(tok_name)
    ids = np.array(tok.encode(txt), dtype=np.uint16)
    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as dst:
        dst.write(ids.tobytes())
    return np.memmap(out_bin, dtype=np.uint16, mode="r")


@torch.no_grad()
def evaluate_domain_bpb(
    model: GPT,
    val_ids: np.ndarray,
    token_byte_lengths: np.ndarray,
    seq: int,
    device: torch.device,
    max_tokens: int = 262_144,
    amp_dtype: torch.dtype = torch.bfloat16,
    use_amp: bool = True,
) -> tuple[float, float, list[float]]:
    """Return (mean_bpb, p90_bpb, per_chunk_bpb_list) on contiguous non-overlapping chunks."""
    model.eval()
    n_chunks = min(max_tokens // seq, (len(val_ids) - 1) // seq)
    assert n_chunks >= 1
    use_chunked = model.n_params_total() > 80_000_000
    bsz_eval = 4 if use_chunked else 16
    tot_nats = 0.0
    tot_bytes = 0
    chunk_bpbs: list[float] = []
    ln2 = math.log(2.0)

    for start in range(0, n_chunks, bsz_eval):
        end = min(n_chunks, start + bsz_eval)
        c_list = []
        for ci in range(start, end):
            off = ci * seq
            c_list.append(np.asarray(val_ids[off:off + seq + 1], dtype=np.int64))
        x_np = np.stack(c_list, axis=0)
        x = torch.from_numpy(x_np).to(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            loss_tok = model(x[:, :-1], x[:, 1:], reduction="none", chunked_ce=use_chunked)
        loss_mat = loss_tok.view(end - start, seq).float().cpu().numpy()
        tgt_bytes_mat = token_byte_lengths[x_np[:, 1:]]
        chunk_nats = loss_mat.sum(axis=1)
        chunk_bytes = tgt_bytes_mat.sum(axis=1)
        for cn, cb in zip(chunk_nats, chunk_bytes):
            tot_nats += float(cn)
            tot_bytes += int(cb)
            chunk_bpbs.append(float(cn) / (max(1, int(cb)) * ln2))

    model.train()
    mean_bpb = tot_nats / (max(1, tot_bytes) * ln2)
    p90_bpb = float(np.quantile(chunk_bpbs, 0.90))
    return mean_bpb, p90_bpb, chunk_bpbs


def apply_grow_zero_id(
    model: GPT,
    old_opts,
    cfg: "TrainCfg",
    lr_override: float | None = None,
    muon_lr_override: float | None = None,
    transport_opt: bool = True,
) -> list:
    """Exact function-preserving depth growth: interleave zero-residual-exit clones."""
    new_blocks = []
    surviving_ids = {id(model.emb.weight)}
    if getattr(model, "lm_head", None) is not None:
        surviving_ids.add(id(model.lm_head.weight))
    if getattr(model, "norm_f_w", None) is not None:
        surviving_ids.add(id(model.norm_f_w))
    for b in model.blocks:
        for p in b.parameters():
            surviving_ids.add(id(p))
        nb = copy.deepcopy(b)
        with torch.no_grad():
            nb.o.weight.zero_()
            if nb.mlp_type == "swiglu":
                nb.w_down.weight.zero_()
            else:
                nb.proj.weight.zero_()
        new_blocks.extend([b, nb])
    model.blocks = nn.ModuleList(new_blocks)
    model.c.n_layer = len(new_blocks)
    new_opts = build_optimizers(
        model,
        opt_type=cfg.opt_type,
        lr=(cfg.lr if lr_override is None else lr_override),
        muon_lr=(cfg.muon_lr if muon_lr_override is None else muon_lr_override),
        muon_wd=cfg.muon_wd,
        adam_wd=cfg.adam_wd,
        use_cautious_adam=cfg.use_cautious_adam,
        normuon=cfg.normuon,
        cwd=cfg.cwd,
        split_qkv=cfg.split_qkv,
        ns_steps=cfg.ns_steps,
        bf16_sr=getattr(cfg, "bf16_sr", False),
        state_8bit=getattr(cfg, "opt_state_8bit", False),
        state_bits=getattr(cfg, "opt_state_bits", 0),
        cpu_offload=getattr(cfg, "opt_cpu_offload", False),
        ademamix_alpha=getattr(cfg, "ademamix_alpha", 0.0),
        ademamix_beta3=getattr(cfg, "ademamix_beta3", 0.9999),
        ademamix_t_alpha=getattr(cfg, "ademamix_t_alpha", 0),
    )
    if transport_opt:
        copy_opt_state_on_insert(old_opts, new_opts, surviving_ids)
    return new_opts


@dataclass
class TrainCfg:
    name: str = "baseline_2023"
    corpus: str = "raw_web"
    mix_corpus: str = ""
    mix_corpus_prob: float = 0.0
    anneal_corpus: str = ""
    tokenizer: str = "std_bpe_16k"
    seed: int = 0
    flops: float = 5.0e14
    batch_tokens: int = 16384
    micro_tokens: int = 2048
    lr: float = 3e-3
    muon_lr: float = 0.03
    muon_wd: float = 0.05
    adam_wd: float = 0.1
    opt_type: str = "adamw"  # "adamw", "jordan", "polar"
    use_cautious_adam: bool = False
    normuon: bool = True
    cwd: bool = True
    split_qkv: bool = True
    ns_steps: int = 5
    schedule: str = "cosine"  # "cosine", "wsd"
    warmup_frac: float = 0.02
    cooldown_frac: float = 0.25
    slw: bool = False
    slw_frac: float = 0.25
    slw_min: int = 64
    grow_zero_id: bool = False
    grow_frac: float = 0.30
    grow2d_mode: str = ""  # "", "subspace_zero", "hyperclone_antisym", "hadamard_zero"
    grow2d_stages_json: str = ""  # JSON list of {"until_frac":..., "d":..., "n_layer":..., "n_head":...}
    grow2d_transport: bool = True
    grow2d_dynamic_lr: bool = True
    grow2d_sym_noise: float = 0.05
    grow2d_rewarm_frac: float = 0.02
    v3_mod_type: str = ""  # "", "mod_mlp", "mod_block"
    v3_mod_cap: float = 0.50
    v3_mod_anneal_start: float = 0.72
    v3_mod_anneal_end: float = 0.85
    v3_fast_mtp: bool = False
    v3_mtp_weight: float = 0.15
    v3_latent_jepa: bool = False
    v3_jepa_weight: float = 0.08
    v3_goldilocks: bool = False
    v3_head_mode: str = ""  # "", "k1024_70", "k512_70", "grad_70", "k1024_80"
    rholoss: bool = False
    rho_ref_frac: float = 0.02
    z_loss_coeff: float = 0.0
    precision: str = "bf16"  # "bf16", "fp16", "fp32", "fp8_te"
    use_compile: bool = False
    bf16_weights: bool = False
    bf16_sr: bool = False
    opt_state_8bit: bool = False
    opt_state_bits: int = 0
    opt_cpu_offload: bool = False
    fused_backward: bool = False
    ademamix_alpha: float = 0.0
    ademamix_beta3: float = 0.9999
    ademamix_t_alpha: int = 500
    use_lawa: bool = False
    lawa_start_frac: float = 0.70
    lawa_every_steps: int = 20
    anneal_mix_prob: float = 1.0
    stage01_batch_tokens: int = 0
    stage01_batch_end_frac: float = 0.65
    use_chunked_ce: bool = False
    ce_chunk_size: int = 1024
    grad_ckpt_min_params: int = 0
    eval_every_flops: float = 0.0  # 0 => flops / 10
    save_ckpt: bool = True
    model: dict = field(default_factory=lambda: asdict(ModelCfg()))


def _score_proxy_micro(proxy: GPT, x: torch.Tensor, micro_bsz: int, use_amp: bool, amp_dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    out = []
    seq = x.shape[1] - 1
    for i in range(0, len(x), micro_bsz):
        sub = x[i:i + micro_bsz]
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            loss_tok = proxy(sub[:, :-1], sub[:, 1:], reduction="none")
        out.append(loss_tok.view(len(sub), seq).mean(1).float())
    return torch.cat(out, dim=0)


def run_train(cfg: TrainCfg, force: bool = False) -> dict:
    out_json = os.path.join(RESULTS_DIR, f"{cfg.name}.json")
    ckpt_path = os.path.join(CKPT_DIR, f"{cfg.name}.pt")
    if not force and os.path.exists(out_json) and (not cfg.save_ckpt or os.path.exists(ckpt_path)):
        with open(out_json, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        print(f"[{cfg.name}] cached val_web={d['val_bpb']['web']:.4f} val_edu={d['val_bpb']['edu']:.4f}", flush=True)
        return d

    if cfg.precision == "fp8_te":
        import transformer_engine.pytorch as _te  # noqa: F401  (available on Hopper/Blackwell)

    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.precision != "fp32"
    amp_dtype = torch.float16 if cfg.precision == "fp16" else torch.bfloat16
    use_scaler = cfg.precision == "fp16" and device.type == "cuda" and (not cfg.bf16_weights) and (not cfg.fused_backward)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    if cfg.eval_every_flops <= 0:
        cfg.eval_every_flops = cfg.flops / 10.0

    ref_mc = ModelCfg(**cfg.model)
    mc = ModelCfg(**cfg.model)
    full_layers = mc.n_layer
    use_grow2d = bool(cfg.grow2d_mode and cfg.grow2d_stages_json)
    stages = json.loads(cfg.grow2d_stages_json) if use_grow2d else []
    stage_idx = 0
    grow_events = []

    if use_grow2d:
        mc.d = int(stages[0]["d"])
        mc.n_layer = int(stages[0]["n_layer"])
        mc.n_head = int(stages[0]["n_head"])
        if "n_kv_head" in stages[0]:
            mc.n_kv_head = int(stages[0]["n_kv_head"])
        elif mc.n_kv_head > 0 and ref_mc.d > mc.d:
            scale_d = ref_mc.d // mc.d
            mc.n_kv_head = max(1, ref_mc.n_kv_head // scale_d)
        if cfg.grow2d_dynamic_lr:
            init_lr, _ = transfer_lrs(cfg.lr, cfg.muon_lr, ref_mc.d, mc.d)
            _, init_muon_lr = transfer_lrs(cfg.lr, cfg.muon_lr, ref_mc.d, mc.d)
        else:
            init_lr, init_muon_lr = cfg.lr, cfg.muon_lr
    else:
        init_lr, init_muon_lr = cfg.lr, cfg.muon_lr
        if cfg.grow_zero_id:
            assert full_layers % 2 == 0
            mc.n_layer = full_layers // 2

    model = GPT(mc).to(device=device, dtype=(torch.bfloat16 if (cfg.bf16_weights or cfg.bf16_sr) else torch.float32))
    if cfg.grad_ckpt_min_params > 0:
        model.c.use_grad_ckpt = (model.n_params_total() >= cfg.grad_ckpt_min_params)
    use_v3 = bool(
        cfg.v3_mod_type or cfg.v3_fast_mtp or cfg.v3_latent_jepa or cfg.v3_goldilocks or cfg.v3_head_mode
    )

    def _build_v3_aux(d_val: int, l_val: int):
        if not use_v3:
            return None, None
        m = V3AuxModules(
            d_val,
            l_val,
            mod_type=cfg.v3_mod_type,
            fast_mtp=cfg.v3_fast_mtp,
            latent_jepa=cfg.v3_latent_jepa,
        ).to(device)
        ps = list(m.parameters())
        aopt = torch.optim.AdamW(ps, lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0) if ps else None
        return m, aopt

    v3_mod, aux_opt = _build_v3_aux(mc.d, mc.n_layer)
    opts = build_optimizers(
        model,
        opt_type=cfg.opt_type,
        lr=init_lr,
        muon_lr=init_muon_lr,
        muon_wd=cfg.muon_wd,
        adam_wd=cfg.adam_wd,
        use_cautious_adam=cfg.use_cautious_adam,
        normuon=cfg.normuon,
        cwd=cfg.cwd,
        split_qkv=cfg.split_qkv,
        ns_steps=cfg.ns_steps,
        bf16_sr=cfg.bf16_sr,
        state_8bit=cfg.opt_state_8bit,
        state_bits=cfg.opt_state_bits,
        cpu_offload=cfg.opt_cpu_offload,
        ademamix_alpha=cfg.ademamix_alpha,
        ademamix_beta3=cfg.ademamix_beta3,
        ademamix_t_alpha=cfg.ademamix_t_alpha,
    )
    fused_mgr = (
        FusedBackwardManager(opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total())
        if cfg.fused_backward
        else None
    )

    tok = load_tokenizer(cfg.tokenizer)
    tok_blens = tok.token_byte_lengths

    train_bin = os.path.join(SHARD_DIR, cfg.tokenizer, f"{cfg.corpus}.bin")
    train_loader = ShardLoader(train_bin, seed=cfg.seed, device=device)
    mix_loader = None
    if cfg.mix_corpus and cfg.mix_corpus_prob > 0.0:
        mix_bin = os.path.join(SHARD_DIR, cfg.tokenizer, f"{cfg.mix_corpus}.bin")
        mix_loader = ShardLoader(mix_bin, seed=cfg.seed + 333, device=device)
    sampled_head = (
        UnbiasedSampledHead(compute_freq_order(train_loader.arr, mc.vocab), mc.vocab, device)
        if cfg.v3_head_mode
        else None
    )
    anneal_loader = None
    if cfg.anneal_corpus:
        anneal_bin = os.path.join(SHARD_DIR, cfg.tokenizer, f"{cfg.anneal_corpus}.bin")
        anneal_loader = ShardLoader(anneal_bin, seed=cfg.seed + 555, device=device)

    val_arrays = {dom: get_val_shard(cfg.tokenizer, dom) for dom in VAL_DOMAINS}

    used = 0.0
    proxy_flops = 0.0
    tokens_seen = 0
    eval_wall = 0.0

    # RHO-LOSS setup: pretrain tiny reference proxy on edu_seed.bin
    ref_proxy = None
    shadow_proxy = None
    shadow_opt = None
    proxy_mc = None
    if cfg.rholoss:
        proxy_mc = ModelCfg(vocab=mc.vocab, d=128, n_layer=2, n_head=2, seq=mc.seq, mlp_type="relu2", use_qk_norm=True)
        ref_proxy = GPT(proxy_mc).to(device)
        ref_opt = torch.optim.AdamW(ref_proxy.parameters(), lr=1e-2, betas=(0.9, 0.95), weight_decay=0.05)
        ref_bin = os.path.join(SHARD_DIR, cfg.tokenizer, "edu_seed.bin")
        ref_loader = ShardLoader(ref_bin, seed=cfg.seed + 99, device=device)
        ref_budget = cfg.rho_ref_frac * cfg.flops
        ref_bsz = max(1, 8192 // proxy_mc.seq)
        fpt_p = flops_fwd_per_token(proxy_mc, proxy_mc.seq)
        ref_step_flops = 3.0 * fpt_p * ref_bsz * proxy_mc.seq
        while proxy_flops < ref_budget:
            xb = ref_loader.batch(ref_bsz, proxy_mc.seq)
            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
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

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    t0 = time.time()
    next_eval = used
    step = 0
    curve = []
    grown = True if use_grow2d else (not cfg.grow_zero_id)
    grow_before_bpb = None
    grow_after_bpb = None
    rewarm_start = -1.0
    rewarm_len = 0.0
    lawa = None
    lawa_used = False
    mix_rng = random.Random(cfg.seed + 777)

    def quick_eval() -> dict[str, float]:
        nonlocal eval_wall
        if device.type == "cuda":
            torch.cuda.synchronize()
        te = time.time()
        res = {}
        for dom in ("web", "edu"):
            mb, _, _ = evaluate_domain_bpb(
                model, val_arrays[dom], tok_blens, model.c.seq, device,
                max_tokens=131_072, amp_dtype=amp_dtype, use_amp=use_amp,
            )
            res[dom] = mb
        if device.type == "cuda":
            torch.cuda.synchronize()
        eval_wall += time.time() - te
        return res

    while used < cfg.flops:
        frac = used / cfg.flops

        # 1a. Multi-stage 2D joint width+depth growth
        if use_grow2d and (stage_idx + 1 < len(stages)) and frac >= stages[stage_idx]["until_frac"]:
            nxt = stages[stage_idx + 1]
            b_before = quick_eval()["web"]
            if fused_mgr is not None:
                fused_mgr.remove()
            opts = transition_to_stage(
                model,
                opts,
                cfg,
                ref_mc,
                int(nxt["d"]),
                int(nxt["n_layer"]),
                int(nxt["n_head"]),
                target_n_kv_head=(int(nxt["n_kv_head"]) if "n_kv_head" in nxt else None),
            )
            if cfg.fused_backward:
                fused_mgr = FusedBackwardManager(
                    opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total()
                )
            if cfg.grad_ckpt_min_params > 0:
                model.c.use_grad_ckpt = (model.n_params_total() >= cfg.grad_ckpt_min_params)
            mc = model.c
            if use_v3:
                v3_mod, aux_opt = _build_v3_aux(mc.d, mc.n_layer)
            b_after = quick_eval()["web"]
            id_tol = 1.5e-2 if model.emb.weight.dtype == torch.bfloat16 else 5e-3
            assert abs(b_after - b_before) < id_tol, (
                f"grow2d not identity! stage={stage_idx + 1} {b_before:.5f} -> {b_after:.5f}"
            )
            print(
                f"[{cfg.name}] grow2d stage={stage_idx + 1} web={b_before:.4f}->{b_after:.4f} frac={frac:.2f} step={step}",
                flush=True,
            )
            grow_events.append({
                "stage": stage_idx + 1,
                "frac": float(frac),
                "d": int(nxt["d"]),
                "n_layer": int(nxt["n_layer"]),
                "n_head": int(nxt["n_head"]),
                "web_before": float(b_before),
                "web_after": float(b_after),
            })
            rewarm_start = used
            rewarm_len = cfg.grow2d_rewarm_frac
            stage_idx += 1

        # 1b. Zero-init exact identity depth growth (v1)
        if not grown and frac >= cfg.grow_frac:
            grow_before_bpb = quick_eval()["web"]
            if fused_mgr is not None:
                fused_mgr.remove()
            opts = apply_grow_zero_id(model, opts, cfg)
            if cfg.fused_backward:
                fused_mgr = FusedBackwardManager(
                    opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total()
                )
            if cfg.grad_ckpt_min_params > 0:
                model.c.use_grad_ckpt = (model.n_params_total() >= cfg.grad_ckpt_min_params)
            grown = True
            if use_v3:
                v3_mod, aux_opt = _build_v3_aux(model.c.d, model.c.n_layer)
            grow_after_bpb = quick_eval()["web"]
            assert abs(grow_after_bpb - grow_before_bpb) < 2e-3, (
                f"grow_zero_id not identity! {grow_before_bpb:.5f} -> {grow_after_bpb:.5f}"
            )
            rewarm_start = used
            rewarm_len = 0.01

        # 2. Periodic evaluation
        if used >= next_eval:
            ev = quick_eval()
            if device.type == "cuda":
                torch.cuda.synchronize()
            curve.append([used, time.time() - t0 - eval_wall, ev["web"], ev["edu"]])
            while next_eval <= used:
                next_eval += cfg.eval_every_flops

        # 3. Learning rate schedule + gentle re-warmup
        lm = lr_multiplier(frac, cfg.schedule, cfg.warmup_frac, cfg.cooldown_frac)
        if rewarm_len > 0.0 and used >= rewarm_start:
            rw = (used - rewarm_start) / (rewarm_len * cfg.flops)
            if rw < 1.0:
                lm *= (0.5 + 0.5 * rw)
        for o in opts:
            for g in o.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * lm
        if aux_opt is not None:
            for g in aux_opt.param_groups:
                g.setdefault("base_lr", g["lr"])
                g["lr"] = g["base_lr"] * lm

        # 4. Sequence length / batch / micro-batch grad accum
        seq = mc.seq
        if cfg.slw and frac < cfg.slw_frac:
            s = cfg.slw_min + (mc.seq - cfg.slw_min) * (frac / cfg.slw_frac)
            seq = int(2 ** round(math.log2(max(cfg.slw_min, s))))
        eff_batch_tokens = (
            cfg.stage01_batch_tokens
            if (cfg.stage01_batch_tokens > 0 and frac < cfg.stage01_batch_end_frac)
            else cfg.batch_tokens
        )
        bsz = max(1, eff_batch_tokens // seq)
        micro_bsz = max(1, min(bsz, cfg.micro_tokens // seq))
        # Ensure clean division if possible
        while bsz % micro_bsz != 0 and micro_bsz > 1:
            micro_bsz -= 1

        def _main_loader():
            if mix_loader is not None and mix_rng.random() < cfg.mix_corpus_prob:
                return mix_loader
            return train_loader

        use_anneal = (anneal_loader is not None) and (frac >= 1.0 - cfg.cooldown_frac)
        if use_anneal:
            if cfg.anneal_mix_prob >= 1.0:
                active_loader = anneal_loader
            elif cfg.anneal_mix_prob <= 0.0:
                active_loader = _main_loader()
            else:
                active_loader = anneal_loader if (mix_rng.random() < cfg.anneal_mix_prob) else _main_loader()
        else:
            active_loader = _main_loader()

        if cfg.rholoss:
            pool = bsz * 2
            xp = active_loader.batch(pool, seq)
            with torch.no_grad():
                red = (
                    _score_proxy_micro(shadow_proxy, xp, micro_bsz * 2, use_amp, amp_dtype, device)
                    - _score_proxy_micro(ref_proxy, xp, micro_bsz * 2, use_amp, amp_dtype, device)
                )
            keep_ix = red.topk(bsz).indices
            x = xp[keep_ix]
            # Update online shadow proxy in micro-batches
            for ms in range(0, bsz, micro_bsz):
                xm = x[ms:ms + micro_bsz]
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                    sloss = shadow_proxy(xm[:, :-1], xm[:, 1:]) * (len(xm) / bsz)
                sloss.backward()
            torch.nn.utils.clip_grad_norm_(shadow_proxy.parameters(), 1.0)
            shadow_opt.step()
            shadow_opt.zero_grad(set_to_none=True)

            fpt_p = flops_fwd_per_token(proxy_mc, seq)
            pf = 2.0 * fpt_p * pool * seq + 3.0 * fpt_p * bsz * seq
            proxy_flops += pf
            step_flops = pf
        else:
            x = active_loader.batch(bsz, seq)
            step_flops = 0.0

        tokens_seen += bsz * seq
        n_micro = (bsz + micro_bsz - 1) // micro_bsz
        if fused_mgr is not None:
            fused_mgr.begin_step(accum_steps=n_micro)
        if use_v3:
            cap_now = effective_mod_cap(frac, cfg.v3_mod_cap, cfg.v3_mod_anneal_start, cfg.v3_mod_anneal_end) if cfg.v3_mod_type else 1.0
            w_mtp = effective_aux_weight(frac, cfg.v3_mtp_weight, 0.80, 0.90) if cfg.v3_fast_mtp else 0.0
            w_jepa = effective_aux_weight(frac, cfg.v3_jepa_weight, 0.80, 0.90) if cfg.v3_latent_jepa else 0.0
            k_head, k_neg = sampled_head_schedule(frac, cfg.v3_head_mode) if sampled_head is not None else (0, 0)
            max_mtp_u = 0
            max_jepa_m = 0
            max_v_eff = 0
            for ms in range(0, bsz, micro_bsz):
                xm = x[ms:ms + micro_bsz]
                scale_w = len(xm) / bsz
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                    if k_head > 0:
                        h_final, r_scores = model.forward_hidden_v3(
                            xm[:, :-1], v3_mod=v3_mod, mod_cap=cap_now
                        )
                        loss_tok, v_eff = sampled_head.forward_loss(
                            h_final, xm[:, 1:], model.output_weight(), k_head, k_neg
                        )
                        max_v_eff = max(max_v_eff, v_eff)
                    else:
                        h_final, _lg, loss_tok, r_scores = model.forward_v3(
                            xm[:, :-1], xm[:, 1:], v3_mod=v3_mod, mod_cap=cap_now,
                            chunked_ce=cfg.use_chunked_ce, ce_chunk_size=cfg.ce_chunk_size,
                        )
                        max_v_eff = model.c.vocab
                    if cfg.v3_goldilocks:
                        loss = goldilocks_loss(loss_tok, frac, anneal_start=0.75)
                    else:
                        loss = loss_tok.float().mean()
                    if r_scores:
                        loss = loss + v3_mod.router_aux_loss(r_scores, loss_tok.detach(), cap_now)
                    if w_mtp > 0.0:
                        m_loss, u_cnt = v3_mod.fast_mtp_loss(h_final, xm[:, 1:], model.output_weight())
                        max_mtp_u = max(max_mtp_u, u_cnt)
                        loss = loss + w_mtp * m_loss
                    if w_jepa > 0.0:
                        j_loss, m_cnt = v3_mod.latent_jepa_loss(h_final)
                        max_jepa_m = max(max_jepa_m, m_cnt)
                        loss = loss + w_jepa * j_loss
                    loss = loss * scale_w
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if fused_mgr is not None:
                    fused_mgr.end_micro_step()
            fpt = v3_step_flops_fwd_per_token(
                model.c,
                seq,
                len(model.blocks),
                mod_type=cfg.v3_mod_type,
                mod_cap=cap_now,
                fast_mtp=(w_mtp > 0.0),
                mtp_u=max_mtp_u,
                latent_jepa=(w_jepa > 0.0),
                jepa_m=max_jepa_m,
                vocab_eff=max_v_eff,
            )
            step_flops += 3.0 * fpt * bsz * seq
        else:
            fpt = flops_fwd_per_token(model.c, seq, len(model.blocks))
            step_flops += 3.0 * fpt * bsz * seq

            # Micro-batch gradient accumulation
            for ms in range(0, bsz, micro_bsz):
                xm = x[ms:ms + micro_bsz]
                scale_w = len(xm) / bsz
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                    loss = model(
                        xm[:, :-1], xm[:, 1:], z_loss_coeff=cfg.z_loss_coeff,
                        chunked_ce=cfg.use_chunked_ce, ce_chunk_size=cfg.ce_chunk_size,
                    ) * scale_w
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if fused_mgr is not None:
                    fused_mgr.end_micro_step()

        if fused_mgr is not None:
            fused_mgr.end_step()
            step_flops += fused_mgr.last_ns_flops
            if aux_opt is not None and v3_mod is not None:
                torch.nn.utils.clip_grad_norm_(v3_mod.parameters(), 1.0)
                aux_opt.step()
                aux_opt.zero_grad(set_to_none=True)
        else:
            scaler_on = scaler is not None and scaler.is_enabled()
            if scaler_on:
                for o in opts:
                    scaler.unscale_(o)
                if aux_opt is not None:
                    scaler.unscale_(aux_opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            aux_finite = True
            if aux_opt is not None and v3_mod is not None:
                aux_norm = torch.nn.utils.clip_grad_norm_(v3_mod.parameters(), 1.0)
                aux_finite = bool(torch.isfinite(aux_norm).item())
            # Guard multi-optimizer FP16 steps: clip_grad_norm_ propagates any single NaN/Inf norm to all grads.
            grads_finite = bool(torch.isfinite(grad_norm).item()) and aux_finite

            if grads_finite and cfg.opt_type != "adamw":
                for o in opts:
                    if isinstance(o, PolarNorMuon):
                        for g in o.param_groups:
                            ns_s = g["ns_steps"]
                            sc = g["split_chunks"]
                            for p in g["params"]:
                                if p.grad is not None:
                                    step_flops += ns_flops_for_param(p, ns_steps=ns_s, split_chunks=sc)

            if grads_finite:
                for o in opts:
                    if scaler_on:
                        scaler.step(o)
                    else:
                        o.step()
                if aux_opt is not None:
                    if scaler_on:
                        scaler.step(aux_opt)
                    else:
                        aux_opt.step()

            for o in opts:
                o.zero_grad(set_to_none=True)
            if aux_opt is not None:
                aux_opt.zero_grad(set_to_none=True)
            if scaler_on:
                scaler.update()

        used += step_flops
        step += 1
        if cfg.use_lawa and (used / cfg.flops) >= cfg.lawa_start_frac:
            if lawa is None:
                lawa = LAWAWeightAverager(model)
            elif step % max(1, cfg.lawa_every_steps) == 0:
                lawa.update(model)

    if fused_mgr is not None:
        fused_mgr.remove()

    if lawa is not None:
        lawa.update(model)
        if lawa.count >= 2:
            def _lawa_score() -> float:
                tot = 0.0
                for dom in ("web", "edu", "code"):
                    mb, _, _ = evaluate_domain_bpb(
                        model, val_arrays[dom], tok_blens, model.c.seq, device,
                        max_tokens=131_072, amp_dtype=amp_dtype, use_amp=use_amp,
                    )
                    tot += mb
                return tot / 3.0

            cur_mean = _lawa_score()
            backup = lawa.load_averaged_into(model)
            avg_mean = _lawa_score()
            if avg_mean <= cur_mean:
                lawa_used = True
            else:
                lawa.restore_backup(model, backup)
            del backup

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_seconds = time.time() - t0
    train_seconds = total_seconds - eval_wall
    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else 0.0
    peak_rss_mb = get_process_rss_mb()

    # Verify parameter / state_dict parity vs reference architecture
    state_dict_match = assert_state_dict_parity(model, ref_mc)

    # Full 5-domain evaluation
    val_bpb = {}
    val_p90 = {}
    for dom in VAL_DOMAINS:
        mb, pb, _ = evaluate_domain_bpb(
            model, val_arrays[dom], tok_blens, mc.seq, device,
            max_tokens=262_144, amp_dtype=amp_dtype, use_amp=use_amp,
        )
        val_bpb[dom] = mb
        val_p90[dom] = pb

    mean_5dom = float(sum(val_bpb.values()) / len(VAL_DOMAINS))
    curve.append([used, train_seconds, val_bpb["web"], val_bpb["edu"]])

    if cfg.save_ckpt:
        os.makedirs(CKPT_DIR, exist_ok=True)
        torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_path)

    out = dict(
        cfg=asdict(cfg),
        curve=curve,
        val_bpb=val_bpb,
        val_p90=val_p90,
        mean_5dom_bpb=mean_5dom,
        steps=step,
        used_flops=used,
        tokens_seen=tokens_seen,
        train_seconds=train_seconds,
        total_seconds=total_seconds,
        peak_vram_mb=peak_vram_mb,
        peak_rss_mb=peak_rss_mb,
        lawa_used=lawa_used,
        params_nonemb=model.n_params_nonemb(),
        params_total=model.n_params_total(),
        state_dict_match=state_dict_match,
        proxy_flops_frac=(proxy_flops / used) if proxy_flops > 0 else 0.0,
        grow_before_bpb=grow_before_bpb,
        grow_after_bpb=grow_after_bpb,
        grow_events=grow_events,
    )
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(
        f"[{cfg.name}] web={val_bpb['web']:.4f} edu={val_bpb['edu']:.4f} mean5={mean_5dom:.4f} | "
        f"{step} steps | train={train_seconds:.1f}s | vram={peak_vram_mb:.0f}MB | params={model.n_params_total()/1e6:.2f}M",
        flush=True,
    )
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k, v in asdict(TrainCfg()).items():
        if k == "model":
            continue
        if isinstance(v, bool):
            ap.add_argument(f"--{k}", action=argparse.BooleanOptionalAction, default=v)
        else:
            ap.add_argument(f"--{k}", type=type(v), default=v)
    ap.add_argument("--model_json", type=str, default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    d = {k: v for k, v in vars(a).items() if k not in ("model_json", "force")}
    cfg = TrainCfg(**d)
    if a.model_json:
        cfg.model = {**cfg.model, **json.loads(a.model_json)}
    run_train(cfg, force=a.force)
