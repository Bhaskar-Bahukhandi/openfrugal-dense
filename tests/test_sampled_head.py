"""Unit tests for UnbiasedSampledHead & 3D Joint Growth (Width x Depth x Vocab)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity, flops_fwd_per_token
from openfrugal.sampled_head import UnbiasedSampledHead, compute_freq_order, sampled_head_schedule
from openfrugal.v3_modules import v3_step_flops_fwd_per_token


def test_unbiased_partition_function():
    torch.manual_seed(123)
    vocab, d, B, T = 512, 32, 2, 16
    emb = torch.randn(vocab, d) * 0.2
    h = torch.randn(B, T, d) * 0.4
    targets = torch.randint(0, vocab, (B, T))
    freq_order = torch.randperm(vocab)
    sh = UnbiasedSampledHead(freq_order, vocab, h.device)

    exact_logits = F.linear(h, emb)
    exact_Z = torch.logsumexp(exact_logits, dim=-1).exp()  # (B, T)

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
    assert rel_err < 0.015, f"Partition estimate biased: mean rel_err={rel_err:.5f}"


def test_sampled_head_coverage_and_grads():
    torch.manual_seed(7)
    mc = ModelCfg(vocab=1024, d=64, n_layer=4, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m = GPT(mc)
    m.train()

    arr = np.random.default_rng(0).integers(0, mc.vocab, size=10000, dtype=np.uint16)
    freq_order = compute_freq_order(arr, mc.vocab)
    sh = UnbiasedSampledHead(freq_order, mc.vocab, torch.device("cpu"))

    x = torch.randint(0, mc.vocab, (2, mc.seq))
    targets = torch.randint(0, mc.vocab, (2, mc.seq))

    # Disjointness H, P, N & 100% target coverage
    u_ids, kh, n_pos, n_tail, k_neg_eff = sh.sample_subset(targets, k_head=128, k_neg=128)
    assert len(torch.unique(u_ids)) == len(u_ids) == kh + n_pos + k_neg_eff
    assert set(targets.reshape(-1).tolist()).issubset(set(u_ids[:kh + n_pos].tolist()))

    h_final, _rs = m.forward_hidden_v3(x)
    loss_tok, v_eff = sh.forward_loss(h_final, targets, m.emb.weight, k_head=128, k_neg=128)
    assert v_eff == kh + n_pos + k_neg_eff
    loss = loss_tok.mean()
    loss.backward()

    assert torch.isfinite(loss)
    assert m.emb.weight.grad is not None and torch.isfinite(m.emb.weight.grad).all()
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert assert_state_dict_parity(m, mc)

    # Schedule boundary checks
    assert sampled_head_schedule(0.39, "k1024_70") == (1024, 512)
    assert sampled_head_schedule(0.70, "k1024_70") == (0, 0)
    assert sampled_head_schedule(0.20, "grad_70") == (512, 512)
    assert sampled_head_schedule(0.50, "grad_70") == (1024, 512)
    assert sampled_head_schedule(0.10, "grad_40") == (512, 512)
    assert sampled_head_schedule(0.30, "grad_40") == (1024, 512)
    assert sampled_head_schedule(0.40, "grad_40") == (0, 0)
    assert sampled_head_schedule(0.05, "grad_25") == (512, 512)
    assert sampled_head_schedule(0.20, "grad_25") == (1024, 512)
    assert sampled_head_schedule(0.25, "grad_25") == (0, 0)


def test_3d_grow_flop_accounting():
    mc_full = ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, seq=512, mlp_type="gelu", use_qk_norm=False)
    mc_s0 = ModelCfg(vocab=16384, d=128, n_layer=3, n_head=2, seq=512, mlp_type="gelu", use_qk_norm=False)
    f_full = flops_fwd_per_token(mc_full, 512)
    f_s0_fullvocab = flops_fwd_per_token(mc_s0, 512)
    f_s0_3d = v3_step_flops_fwd_per_token(mc_s0, 512, vocab_eff=1800)

    assert f_s0_3d < 0.40 * f_s0_fullvocab
    assert f_s0_3d < 0.12 * f_full
