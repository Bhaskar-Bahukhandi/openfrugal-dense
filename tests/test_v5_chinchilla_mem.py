"""Unit tests for OpenFrugal-Dense v5 memory & Chinchilla trajectory mechanisms."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import torch

from openfrugal.grow2d import transition_to_stage
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity
from openfrugal.optim import build_optimizers, ns_flops_for_param
from openfrugal.sampled_head import sampled_head_schedule
from openfrugal.v4_memory import QuantizedState8bit
from openfrugal.v5_memory import (
    FusedBackwardManager,
    LAWAWeightAverager,
    QuantizedState4bitGRASP,
    dequantize_state_4bit_grasp,
    quantize_state_4bit_grasp,
    state_bytes,
)


def test_quantize_4bit_grasp_signed_and_unsigned():
    torch.manual_seed(0)
    # 2D matrix with strong rank-2 signal + tiny-scale block to check FP32 scale safety
    u = torch.randn(128, 2)
    u[-1] = 0.0
    v = torch.randn(2, 256)
    mat = (u @ v) * 2.0 + 0.05 * torch.randn(128, 256)
    mat[-1, :] = 1e-12  # rare tiny row below FP16 min-normal (6.1e-5)

    qs = quantize_state_4bit_grasp(mat, mode="signed", block_size=128, subspace_rank=2)
    assert isinstance(qs, QuantizedState4bitGRASP)
    assert qs.u is not None and qs.b is not None
    assert state_bytes(qs) / mat.numel() < 0.70

    rec = dequantize_state_4bit_grasp(qs, mat.device)
    assert rec.shape == mat.shape
    rel_err = (rec - mat).norm() / mat.norm()
    assert rel_err < 0.12
    # Pure zero-rank tiny-scale block (via 1D state) should remain accurately represented (no FP16 zeroing).
    v1 = torch.full((256,), 1e-12)
    qs_1d = quantize_state_4bit_grasp(v1, mode="signed", block_size=128)
    rec_1d = dequantize_state_4bit_grasp(qs_1d, v1.device)
    assert abs(float(rec_1d[-1]) - 1e-12) < 5e-13

    # Unsigned strictly non-negative second moment
    v2 = (torch.rand(128, 256) ** 2) * 1e-4
    v2[0, :128] = 1e-14
    q_u = quantize_state_4bit_grasp(v2, mode="unsigned", block_size=128)
    rec_u = dequantize_state_4bit_grasp(q_u, v2.device)
    assert float(rec_u.min()) >= 0.0
    assert abs(float(rec_u[0, 0]) - 1e-14) < 5e-15


def test_fused_backward_zero_persistent_grads_and_parity():
    torch.manual_seed(42)
    mc = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32)
    m_std = GPT(mc)
    m_fused = copy.deepcopy(m_std)

    opt_std = build_optimizers(m_std, opt_type="polar", batched_orth=False, state_bits=32)
    opt_fused = build_optimizers(m_fused, opt_type="polar", batched_orth=False, state_bits=32)
    mgr = FusedBackwardManager(opt_fused, grad_clip=0.0, accum_steps=1, total_params=m_fused.n_params_total())

    x = torch.randint(0, mc.vocab, (2, mc.seq))
    loss_std = m_std(x[:, :-1], x[:, 1:])
    loss_std.backward()
    expected_ns = sum(
        ns_flops_for_param(p, ns_steps=5, split_chunks=g["split_chunks"])
        for g in opt_std[0].param_groups
        for p in g["params"]
    )
    for o in opt_std:
        o.step()
        o.zero_grad(set_to_none=True)

    mgr.begin_step(accum_steps=1)
    loss_fused = m_fused(x[:, :-1], x[:, 1:])
    loss_fused.backward()
    mgr.end_micro_step()
    mgr.end_step()

    assert abs(mgr.last_ns_flops - expected_ns) < 1e-3
    for p in m_fused.parameters():
        assert p.grad is None
    for p1, p2 in zip(m_std.parameters(), m_fused.parameters()):
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-4)

    # Multi-microbatch accumulation with CPU grad staging
    mgr.begin_step(accum_steps=2)
    (m_fused(x[:, :-1], x[:, 1:]) * 0.5).backward()
    mgr.end_micro_step()
    for p in m_fused.parameters():
        assert p.grad is None
    (m_fused(x[:, :-1], x[:, 1:]) * 0.5).backward()
    mgr.end_micro_step()
    mgr.end_step()
    for p in m_fused.parameters():
        assert p.grad is None
    mgr.remove()


def test_muon_mix_4bit_state_and_grow2d():
    torch.manual_seed(7)
    ref_mc = ModelCfg(vocab=128, d=128, n_layer=4, n_head=4, seq=32)
    mc0 = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32)
    model = GPT(mc0)
    cfg = SimpleNamespace(
        opt_type="polar",
        lr=1e-3,
        muon_lr=0.02,
        muon_wd=0.02,
        adam_wd=0.0,
        use_cautious_adam=True,
        normuon=True,
        cwd=True,
        split_qkv=True,
        ns_steps=5,
        bf16_sr=False,
        opt_state_8bit=False,
        opt_state_bits=4,
        opt_cpu_offload=False,
        ademamix_alpha=1.0,
        ademamix_beta3=0.99,
        ademamix_t_alpha=2,
        grow2d_mode="subspace_zero",
        grow2d_transport=True,
        grow2d_dynamic_lr=True,
        grow2d_sym_noise=0.0,
    )
    opts = build_optimizers(
        model,
        opt_type=cfg.opt_type,
        lr=cfg.lr,
        muon_lr=cfg.muon_lr,
        muon_wd=cfg.muon_wd,
        state_bits=4,
        ademamix_alpha=cfg.ademamix_alpha,
        ademamix_beta3=cfg.ademamix_beta3,
        ademamix_t_alpha=cfg.ademamix_t_alpha,
    )
    x = torch.randint(0, mc0.vocab, (2, mc0.seq))
    for _ in range(3):
        loss = model(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

    # Confirm 4-bit GRASP fast buffer and 8-bit slow EMA buffer
    st_muon = next(iter(opts[0].state.values()))
    assert isinstance(st_muon["buf"], QuantizedState4bitGRASP)
    assert isinstance(st_muon["buf_slow"], QuantizedState8bit)

    model.eval()
    with torch.no_grad():
        logits_before = model.logits(model.hidden(model.emb(x[:, :-1])))

    new_opts = transition_to_stage(model, opts, cfg, ref_mc, 128, 4, 4)
    model.eval()
    with torch.no_grad():
        logits_after = model.logits(model.hidden(model.emb(x[:, :-1])))
    assert (logits_before - logits_after).abs().max().item() < 5e-4

    # Verify transported states retain 4-bit GRASP / 8-bit slow format
    new_muon_st = next(iter(new_opts[0].state.values()))
    assert isinstance(new_muon_st["buf"], QuantizedState4bitGRASP)
    assert isinstance(new_muon_st["buf_slow"], QuantizedState8bit)
    assert assert_state_dict_parity(model, ref_mc)


def test_lawa_averager_exact_mean_and_parity():
    torch.manual_seed(3)
    mc = ModelCfg(vocab=64, d=32, n_layer=2, n_head=2, seq=16)
    model = GPT(mc)
    snaps = [{k: v.detach().clone() for k, v in model.state_dict().items()}]
    lawa = LAWAWeightAverager(model)
    for _ in range(3):
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        snaps.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        lawa.update(model)

    latest = {k: v.detach().clone() for k, v in model.state_dict().items()}
    backup = lawa.load_averaged_into(model)
    for k, p in model.state_dict().items():
        mean_ref = sum(s[k] for s in snaps) / float(len(snaps))
        assert torch.allclose(p, mean_ref, atol=1e-5, rtol=1e-5)

    lawa.restore_backup(model, backup)
    for k, p in model.state_dict().items():
        assert torch.allclose(p, latest[k], atol=1e-6)
    assert assert_state_dict_parity(model, mc)


def test_grad_35_schedule():
    assert sampled_head_schedule(0.10, "grad_35") == (512, 512)
    assert sampled_head_schedule(0.25, "grad_35") == (1024, 512)
    assert sampled_head_schedule(0.36, "grad_35") == (0, 0)


def test_4bit_sqrt_nonneg_and_hybrid_optimizer_dispatch():
    v2 = torch.full((256,), 1e-14)
    v2[0] = 1.0  # force block-0 scale large (1.0/15) so small entries would round to 0 without floor
    qs = quantize_state_4bit_grasp(v2, mode="sqrt_nonneg", block_size=128)
    rec = dequantize_state_4bit_grasp(qs, v2.device)
    assert float(rec.min()) > 0.0  # strictly positive variances never underflow to 0
    assert abs(float(rec[128]) - 1e-14) < 5e-15

    mc = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=16)
    m = GPT(mc)
    opts = build_optimizers(m, opt_type="polar", state_bits=4, ademamix_alpha=1.0)
    assert opts[0].param_groups[0]["state_bits"] == 4
    assert opts[0].param_groups[0]["ademamix_alpha"] == 1.0
    assert opts[1].param_groups[0]["state_bits"] == 8
    assert opts[1].param_groups[0]["ademamix_alpha"] == 0.0
