"""Unit and integration tests for OpenFrugal-Dense v4 VRAM & speed primitives."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from openfrugal.grow2d import transition_to_stage
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity, rope
from openfrugal.optim import PolarNorMuon, build_optimizers
from openfrugal.sampled_head import UnbiasedSampledHead
from openfrugal.v4_memory import (
    QuantizedState8bit,
    add_bf16_sr_,
    chunked_cross_entropy,
    dequantize_state_8bit,
    fp32_to_bf16_sr,
    quantize_state_8bit,
)


def test_bf16_sr_unbiased_and_small_updates():
    torch.manual_seed(42)
    val = torch.full((2000,), 1.001234, dtype=torch.float32)
    sr = fp32_to_bf16_sr(val).float()
    err = abs(sr.mean().item() - 1.001234)
    assert err < 5e-4, f"Stochastic rounding biased: mean err={err:.6f}"

    # Verify tiny 1e-4 accumulation (where plain BF16 RTN stalls completely at 1.0)
    w_sr = torch.ones((128,), dtype=torch.bfloat16)
    w_rtn = torch.ones((128,), dtype=torch.bfloat16)
    delta = torch.full((128,), 1e-4, dtype=torch.float32)
    for _ in range(1000):
        add_bf16_sr_(w_sr, delta)
        w_rtn.copy_((w_rtn.float() + delta).to(torch.bfloat16))

    assert abs(w_sr.float().mean().item() - 1.10) < 0.015, f"SR failed accumulation: {w_sr.float().mean().item()}"
    assert w_rtn.float().mean().item() == 1.0, "Expected RTN baseline to stall at 1.0"


def test_chunked_ce_exact_forward_and_grads():
    torch.manual_seed(11)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T, D, V = 4, 32, 64, 512
    h_ref = torch.randn(B, T, D, device=device, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(V, D, device=device, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, V, (B, T), device=device)

    for reduction, zc in [("mean", 0.0), ("mean", 1e-4), ("none", 0.0)]:
        h1 = h_ref.detach().clone().requires_grad_(True)
        w1 = w_ref.detach().clone().requires_grad_(True)
        lg = F.linear(h1, w1).float()
        l1 = F.cross_entropy(lg.view(-1, V), targets.reshape(-1), reduction=reduction)
        if reduction == "none":
            l1 = l1.view(B, T)
        if zc > 0.0 and reduction == "mean":
            lse = torch.logsumexp(lg.view(-1, V), dim=-1)
            l1 = l1 + zc * (lse * lse).mean()
        grad_out = torch.ones_like(l1) if reduction == "mean" else torch.linspace(0.5, 1.5, B * T, device=device).view(B, T)
        l1.backward(grad_out)

        h2 = h_ref.detach().clone().requires_grad_(True)
        w2 = w_ref.detach().clone().requires_grad_(True)
        l2 = chunked_cross_entropy(h2, targets, w2, chunk_size=37, z_loss_coeff=zc, reduction=reduction)
        l2.backward(grad_out)

        assert (l1 - l2).abs().max().item() < 1e-5
        assert (h1.grad - h2.grad).abs().max().item() < 1e-4
        assert (w1.grad - w2.grad).abs().max().item() < 1e-4

    if device.type == "cuda":
        N, D_big, V_big = 2048, 512, 16384
        h_big = torch.randn(N, D_big, device=device, dtype=torch.bfloat16, requires_grad=True)
        w_big = torch.randn(V_big, D_big, device=device, dtype=torch.bfloat16, requires_grad=True)
        t_big = torch.randint(0, V_big, (N,), device=device)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base0 = torch.cuda.memory_allocated()
        lg_full = F.linear(h_big, w_big).float()
        loss_full = F.cross_entropy(lg_full, t_big)
        loss_full.backward()
        peak_std = torch.cuda.max_memory_allocated() - base0
        h_big.grad = None
        w_big.grad = None
        del lg_full, loss_full
        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        base1 = torch.cuda.memory_allocated()
        loss_ck = chunked_cross_entropy(h_big, t_big, w_big, chunk_size=512)
        loss_ck.backward()
        peak_ck = torch.cuda.max_memory_allocated() - base1
        assert peak_ck < peak_std * 0.55, f"Expected chunked CE to slash VRAM: ck={peak_ck} vs std={peak_std}"


def test_quant8bit_roundtrip_and_grow2d_transport():
    torch.manual_seed(9)
    x_s = torch.randn(64, 128) * 0.3
    q_s = quantize_state_8bit(x_s, mode="signed", block_size=256, cpu_offload=False)
    rec_s = dequantize_state_8bit(q_s, torch.device("cpu"))
    rel_s = ((rec_s - x_s).norm() / x_s.norm()).item()
    assert rel_s < 0.015, f"Signed INT8 relative error too high: {rel_s:.5f}"

    x_v = (torch.rand(64, 128) * 0.5).square() + 1e-6
    q_v = quantize_state_8bit(x_v, mode="sqrt_nonneg", block_size=256, cpu_offload=False)
    rec_v = dequantize_state_8bit(q_v, torch.device("cpu"))
    rel_v = ((rec_v - x_v).norm() / x_v.norm()).item()
    assert rel_v < 0.015, f"Sqrt UINT8 relative error too high: {rel_v:.5f}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for cpu_off in (False, True):
        ref_mc = ModelCfg(vocab=256, d=64, n_layer=4, n_head=4, seq=16, mlp_type="gelu", use_qk_norm=False)
        s0_mc = ModelCfg(vocab=256, d=32, n_layer=2, n_head=2, seq=16, mlp_type="gelu", use_qk_norm=False)
        model = GPT(s0_mc).to(device=device, dtype=torch.bfloat16)
        cfg = SimpleNamespace(
            opt_type="polar",
            lr=1e-3,
            muon_lr=0.02,
            muon_wd=0.05,
            adam_wd=0.1,
            use_cautious_adam=True,
            normuon=True,
            cwd=True,
            split_qkv=True,
            ns_steps=5,
            bf16_sr=True,
            opt_state_8bit=True,
            opt_cpu_offload=cpu_off,
            grow2d_mode="hadamard_zero",
            grow2d_transport=True,
            grow2d_dynamic_lr=True,
            grow2d_sym_noise=0.05,
            grow_zero_id=False,
        )
        opts = build_optimizers(
            model,
            opt_type="polar",
            lr=cfg.lr,
            muon_lr=cfg.muon_lr,
            use_cautious_adam=True,
            bf16_sr=True,
            state_8bit=True,
            cpu_offload=cpu_off,
        )
        x = torch.randint(0, s0_mc.vocab, (2, s0_mc.seq), device=device)
        t = torch.randint(0, s0_mc.vocab, (2, s0_mc.seq), device=device)
        for _ in range(3):
            loss = model(x, t, chunked_ce=True, ce_chunk_size=16)
            loss.backward()
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

        # Verify 8-bit containers stored properly
        for o in opts:
            for st in o.state.values():
                for k in ("buf", "exp_avg", "exp_avg_sq"):
                    if k in st:
                        assert isinstance(st[k], QuantizedState8bit)
                        if cpu_off:
                            assert st[k].q.device.type == "cpu"

        model.eval()
        with torch.no_grad():
            lg_before = model(x)
        model.train()

        opts = transition_to_stage(model, opts, cfg, ref_mc, target_d=64, target_n_layer=4, target_n_head=4)
        model.eval()
        with torch.no_grad():
            lg_after = model(x)
        diff = (lg_before - lg_after).abs().max().item()
        assert diff < 1.5e-2, f"BF16+8bit grow2d identity diff too large: {diff}"

        model.train()
        loss2 = model(x, t, chunked_ce=True, ce_chunk_size=16)
        loss2.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)
        assert assert_state_dict_parity(model, ref_mc)


def test_batched_polar_normuon_and_rope_cache_parity():
    torch.manual_seed(17)
    mc = ModelCfg(vocab=128, d=64, n_layer=4, n_head=4, seq=16, mlp_type="gelu", use_qk_norm=False)
    m_batch = GPT(mc)
    m_single = GPT(mc)
    m_single.load_state_dict(m_batch.state_dict())

    opt_b = build_optimizers(m_batch, opt_type="polar", lr=1e-3, muon_lr=0.02, batched_orth=True)
    opt_s = build_optimizers(m_single, opt_type="polar", lr=1e-3, muon_lr=0.02, batched_orth=False)

    x = torch.randint(0, mc.vocab, (2, mc.seq))
    t = torch.randint(0, mc.vocab, (2, mc.seq))
    for _ in range(3):
        m_batch(x, t).backward()
        m_single(x, t).backward()
        for o in opt_b:
            o.step()
            o.zero_grad(set_to_none=True)
        for o in opt_s:
            o.step()
            o.zero_grad(set_to_none=True)

    max_diff = max((p1 - p2).abs().max().item() for p1, p2 in zip(m_batch.parameters(), m_single.parameters()))
    assert max_diff < 1e-4, f"Batched PolarNorMuon diverged: max_diff={max_diff}"

    # Verify cached RoPE matches explicit position tensor bit-for-bit
    q = torch.randn(2, 4, 16, 16)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)
    r_cached = rope(q, pos=None)
    r_cached2 = rope(q, pos=None)
    r_explicit = rope(q, pos=pos)
    assert (r_cached - r_cached2).abs().max().item() == 0.0
    assert (r_cached - r_explicit).abs().max().item() == 0.0


def test_fast_sampled_head_unbiased():
    torch.manual_seed(123)
    vocab, d, B, T = 512, 32, 2, 16
    emb = torch.randn(vocab, d) * 0.2
    h = torch.randn(B, T, d) * 0.4
    targets = torch.randint(0, vocab, (B, T))
    freq_order = torch.randperm(vocab)
    sh = UnbiasedSampledHead(freq_order, vocab, h.device)

    exact_Z = torch.logsumexp(F.linear(h, emb), dim=-1).exp()
    est_sum = torch.zeros_like(exact_Z)
    n_draws = 250
    for _ in range(n_draws):
        u_ids, kh, n_pos, n_tail, k_neg_eff = sh.sample_subset(targets, k_head=64, k_neg=64)
        lg = F.linear(h, emb[u_ids]).float()
        if k_neg_eff > 0 and (n_tail - n_pos) > k_neg_eff:
            lg[..., kh + n_pos:] += math.log((n_tail - n_pos) / float(k_neg_eff))
        est_sum += torch.logsumexp(lg, dim=-1).exp()

    est_mean = est_sum / float(n_draws)
    rel_err = ((est_mean - exact_Z).abs() / exact_Z).mean().item()
    assert rel_err < 0.015, f"Ring-buffer sampled head biased: mean rel_err={rel_err:.5f}"


def test_quant8bit_tiny_rare_token_gradients():
    torch.manual_seed(0)
    x = torch.randn(1024, 128) * 5e-6
    qs = quantize_state_8bit(x, mode="signed", block_size=128)
    assert (qs.scale == 0).sum().item() == 0
    rec = dequantize_state_8bit(qs, torch.device("cpu"))
    rel_s = ((rec - x).norm() / x.norm()).item()
    assert rel_s < 0.010, f"Signed tiny-gradient INT8 rel_err too high: {rel_s:.5f}"

    v = (torch.randn(1024, 128) * 5e-6).square()
    qv = quantize_state_8bit(v, mode="sqrt_nonneg", block_size=128)
    assert (qv.scale == 0).sum().item() == 0
    rv = dequantize_state_8bit(qv, torch.device("cpu"))
    rel_v = ((rv - v).norm() / v.norm()).item()
    assert rel_v < 0.010, f"Sqrt-nonneg tiny-gradient UINT8 rel_err too high: {rel_v:.5f}"
