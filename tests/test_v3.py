"""Unit tests for OpenFrugal-Dense v3 mechanisms (MoD, Fast-MTP, Latent-JEPA, Goldilocks)."""
from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from openfrugal.grow2d import transition_to_stage
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity, flops_fwd_per_token, rope
from openfrugal.optim import build_optimizers
from openfrugal.train import TrainCfg
from openfrugal.v3_modules import (
    V3AuxModules,
    goldilocks_loss,
    v3_step_flops_fwd_per_token,
)


def test_rope_pos_matches_dense():
    torch.manual_seed(0)
    x = torch.randn(2, 4, 32, 16)
    pos = torch.arange(32).unsqueeze(0).expand(2, -1)
    y_none = rope(x, pos=None)
    y_pos = rope(x, pos=pos)
    assert (y_none - y_pos).abs().max().item() < 1e-6


@pytest.mark.parametrize(
    "mod_type,fast_mtp,latent_jepa,goldilocks",
    [
        ("mod_mlp", False, False, False),
        ("mod_block", False, False, False),
        ("", True, False, False),
        ("", False, True, False),
        ("", False, False, True),
        ("mod_block", True, True, True),
    ],
)
def test_v3_mechanisms_forward_backward_parity_and_flops(
    mod_type: str, fast_mtp: bool, latent_jepa: bool, goldilocks: bool
):
    mc = ModelCfg(vocab=256, d=64, n_layer=4, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m = GPT(mc)
    m.train()
    v3 = V3AuxModules(mc.d, mc.n_layer, mod_type=mod_type, fast_mtp=fast_mtp, latent_jepa=latent_jepa)

    x = torch.randint(0, mc.vocab, (2, mc.seq))
    tgt = torch.randint(0, mc.vocab, (2, mc.seq))
    h, _lg, loss_tok, r_scores = m.forward_v3(x, tgt, v3_mod=v3, mod_cap=0.50)

    loss = goldilocks_loss(loss_tok, frac=0.2) if goldilocks else loss_tok.mean()
    if r_scores:
        loss = loss + v3.router_aux_loss(r_scores, loss_tok.detach(), mod_cap=0.50)
    u_cnt = 0
    m_cnt = 0
    if fast_mtp:
        ml, u_cnt = v3.fast_mtp_loss(h, tgt, m.emb.weight, max_unique=64)
        loss = loss + 0.15 * ml
    if latent_jepa:
        jl, m_cnt = v3.latent_jepa_loss(h, n_samples=32)
        loss = loss + 0.08 * jl

    loss.backward()
    assert torch.isfinite(loss)
    for p in m.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    for n, p in v3.named_parameters():
        if n.startswith("routers.0.") or n.startswith(f"routers.{mc.n_layer - 1}."):
            continue
        assert p.grad is not None and torch.isfinite(p.grad).all()

    assert assert_state_dict_parity(m, mc)

    # FLOP ordering check
    f_dense = flops_fwd_per_token(mc, mc.seq)
    f_mlp = v3_step_flops_fwd_per_token(mc, mc.seq, mod_type="mod_mlp", mod_cap=0.50)
    f_blk = v3_step_flops_fwd_per_token(mc, mc.seq, mod_type="mod_block", mod_cap=0.50)
    assert f_blk < f_mlp < f_dense
    assert v3_step_flops_fwd_per_token(mc, mc.seq) == f_dense
    if fast_mtp or latent_jepa:
        f_aux = v3_step_flops_fwd_per_token(
            mc, mc.seq, mod_type=mod_type, mod_cap=0.50,
            fast_mtp=fast_mtp, mtp_u=u_cnt, latent_jepa=latent_jepa, jepa_m=m_cnt,
        )
        assert f_aux > (f_blk if mod_type == "mod_block" else f_mlp if mod_type == "mod_mlp" else f_dense)


def test_v3_with_grow2d_transition():
    ref_mc = ModelCfg(vocab=256, d=128, n_layer=4, n_head=4, seq=32, mlp_type="gelu", use_qk_norm=False)
    mc0 = ModelCfg(vocab=256, d=64, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m = GPT(mc0)
    cfg = TrainCfg(opt_type="polar", use_cautious_adam=True, lr=0.001, muon_lr=0.02,
                   grow2d_mode="hadamard_zero", model=asdict(ref_mc))
    opts = build_optimizers(m, opt_type="polar", use_cautious_adam=True, lr=cfg.lr, muon_lr=cfg.muon_lr)

    # Transition to full (128, 4, 4) then rebuild V3AuxModules
    opts = transition_to_stage(m, opts, cfg, ref_mc, 128, 4, 4)
    assert assert_state_dict_parity(m, ref_mc)
    v3 = V3AuxModules(m.c.d, m.c.n_layer, mod_type="mod_block", fast_mtp=True, latent_jepa=True)
    x = torch.randint(0, ref_mc.vocab, (2, ref_mc.seq))
    tgt = torch.randint(0, ref_mc.vocab, (2, ref_mc.seq))
    h, _lg, loss_tok, r_scores = m.forward_v3(x, tgt, v3_mod=v3, mod_cap=0.50)
    loss = loss_tok.mean() + v3.router_aux_loss(r_scores, loss_tok.detach(), 0.50)
    loss = loss + 0.15 * v3.fast_mtp_loss(h, tgt, m.emb.weight)[0] + 0.08 * v3.latent_jepa_loss(h)[0]
    loss.backward()
    assert torch.isfinite(loss)
