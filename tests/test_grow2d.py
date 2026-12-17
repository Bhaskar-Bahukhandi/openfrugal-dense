"""Unit tests for 2D joint width+depth growth and PolarNorMuon momentum transport."""
from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from openfrugal.grow2d import expand_width_2x, transition_to_stage
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity
from openfrugal.optim import PolarNorMuon, build_optimizers, transfer_lrs
from openfrugal.train import TrainCfg


def _make_nonzero_model(mc: ModelCfg, seed: int = 7) -> GPT:
    torch.manual_seed(seed)
    m = GPT(mc)
    with torch.no_grad():
        m.emb.weight.normal_(0.0, 0.2)
        for b in m.blocks:
            for p in b.parameters():
                p.normal_(0.0, 0.05)
    return m


@pytest.mark.parametrize("mode", ["subspace_zero", "hyperclone_antisym", "hadamard_zero"])
def test_exact_fp32_logit_identity(mode: str):
    mc = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m = _make_nonzero_model(mc, seed=11)
    m.eval()
    x = torch.randint(0, mc.vocab, (3, mc.seq))
    with torch.no_grad():
        logits_before = m(x)

    cfg = TrainCfg(opt_type="polar", use_cautious_adam=True, lr=0.001, muon_lr=0.02, grow2d_mode=mode, model=asdict(mc))
    opts = build_optimizers(m, opt_type="polar", use_cautious_adam=True, lr=cfg.lr, muon_lr=cfg.muon_lr)
    opts = expand_width_2x(m, opts, cfg, ref_d=128, mode=mode, transport_opt=True, dynamic_lr=True)
    assert len(opts) >= 1
    m.eval()
    with torch.no_grad():
        logits_after = m(x)

    max_diff = float((logits_after - logits_before).abs().max().item())
    assert max_diff < 1e-4, f"{mode}: max_abs_diff={max_diff:.6e}"


@pytest.mark.parametrize("mode", ["subspace_zero", "hyperclone_antisym", "hadamard_zero"])
def test_symmetry_breaking_and_optimizer_transport(mode: str):
    mc = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m = _make_nonzero_model(mc, seed=23)
    cfg = TrainCfg(opt_type="polar", use_cautious_adam=True, lr=0.002, muon_lr=0.04, grow2d_mode=mode, model=asdict(mc))
    opts = build_optimizers(m, opt_type="polar", use_cautious_adam=True, lr=cfg.lr, muon_lr=cfg.muon_lr)

    # 3 pre-growth steps
    for step_i in range(3):
        torch.manual_seed(100 + step_i)
        xb = torch.randint(0, mc.vocab, (4, mc.seq + 1))
        loss = m(xb[:, :-1], xb[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

    opts = expand_width_2x(m, opts, cfg, ref_d=128, mode=mode, transport_opt=True, dynamic_lr=True)

    # Verify transported state shapes & finiteness BEFORE post-growth steps
    for o in opts:
        for g in o.param_groups:
            for p in g["params"]:
                st = o.state[p]
                assert st.get("step") == 3
                if isinstance(o, PolarNorMuon):
                    assert st["buf"].shape == p.shape
                    assert st["rv"].shape == (p.size(0), 1)
                    assert torch.isfinite(st["buf"]).all()
                    assert torch.isfinite(st["rv"]).all()
                else:
                    assert st["exp_avg"].shape == p.shape
                    assert st["exp_avg_sq"].shape == p.shape
                    assert torch.isfinite(st["exp_avg"]).all()
                    assert torch.isfinite(st["exp_avg_sq"]).all()

    # 3 post-growth steps -> verify finite grads & asymmetry between upper/lower width subspaces
    for step_i in range(3):
        torch.manual_seed(200 + step_i)
        xb = torch.randint(0, mc.vocab, (4, mc.seq + 1))
        loss = m(xb[:, :-1], xb[:, 1:])
        loss.backward()
        for p in m.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

    d_half = mc.d
    w_o = m.blocks[0].o.weight.detach()
    emb = m.emb.weight.detach()
    assert (w_o[:, :d_half] - w_o[:, d_half:]).abs().max().item() > 1e-6
    assert (emb[:, :d_half] - emb[:, d_half:]).abs().max().item() > 1e-6


def test_multistage_state_dict_parity():
    ref_mc = ModelCfg(vocab=128, d=128, n_layer=4, n_head=4, seq=32, mlp_type="gelu", use_qk_norm=False)

    # Path A: 64x2 -> 64x4 -> 128x4 (depth-first)
    mc_a = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m_a = _make_nonzero_model(mc_a, seed=31)
    cfg_a = TrainCfg(opt_type="polar", lr=0.001, muon_lr=0.02, grow2d_mode="subspace_zero", model=asdict(ref_mc))
    opts_a = build_optimizers(m_a, opt_type="polar", lr=cfg_a.lr, muon_lr=cfg_a.muon_lr)
    opts_a = transition_to_stage(m_a, opts_a, cfg_a, ref_mc, target_d=64, target_n_layer=4, target_n_head=2)
    opts_a = transition_to_stage(m_a, opts_a, cfg_a, ref_mc, target_d=128, target_n_layer=4, target_n_head=4)
    assert assert_state_dict_parity(m_a, ref_mc)

    # Path B: 64x2 -> 128x4 (simultaneous)
    mc_b = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    m_b = _make_nonzero_model(mc_b, seed=37)
    cfg_b = TrainCfg(opt_type="polar", lr=0.001, muon_lr=0.02, grow2d_mode="hadamard_zero", model=asdict(ref_mc))
    opts_b = build_optimizers(m_b, opt_type="polar", lr=cfg_b.lr, muon_lr=cfg_b.muon_lr)
    opts_b = transition_to_stage(m_b, opts_b, cfg_b, ref_mc, target_d=128, target_n_layer=4, target_n_head=4)
    assert assert_state_dict_parity(m_b, ref_mc)


def test_dynamic_lr_transfer():
    ref_mc = ModelCfg(vocab=128, d=256, n_layer=4, n_head=4, seq=32, mlp_type="gelu", use_qk_norm=False)
    mc0 = ModelCfg(vocab=128, d=128, n_layer=2, n_head=2, seq=32, mlp_type="gelu", use_qk_norm=False)
    base_lr, base_muon = 0.001, 0.02

    # dynamic_lr=True: stage 128 -> ref_d 256 sets exact transfer_lrs
    m1 = _make_nonzero_model(mc0, seed=41)
    cfg1 = TrainCfg(opt_type="polar", lr=base_lr, muon_lr=base_muon, grow2d_mode="hyperclone_antisym",
                    grow2d_dynamic_lr=True, model=asdict(ref_mc))
    opts1 = build_optimizers(m1, opt_type="polar", lr=base_lr, muon_lr=base_muon)
    opts1 = transition_to_stage(m1, opts1, cfg1, ref_mc, target_d=256, target_n_layer=4, target_n_head=4)
    exp_adam, exp_muon = transfer_lrs(base_lr, base_muon, 256, 256)
    muon_opt1 = [o for o in opts1 if isinstance(o, PolarNorMuon)][0]
    adam_opt1 = [o for o in opts1 if not isinstance(o, PolarNorMuon)][0]
    assert abs(muon_opt1.param_groups[0]["lr"] - exp_muon) < 1e-12
    assert abs(adam_opt1.param_groups[0]["lr"] - exp_adam) < 1e-12

    # Check narrower target stage 128 gets wider LR via transfer_lrs(base, base_m, ref_d=256, target_d=128)
    m2 = _make_nonzero_model(ModelCfg(vocab=128, d=64, n_layer=2, n_head=1, seq=32, mlp_type="gelu", use_qk_norm=False), seed=43)
    cfg2 = TrainCfg(opt_type="polar", lr=base_lr, muon_lr=base_muon, grow2d_mode="subspace_zero",
                    grow2d_dynamic_lr=True, model=asdict(ref_mc))
    opts2 = build_optimizers(m2, opt_type="polar", lr=base_lr, muon_lr=base_muon)
    opts2 = transition_to_stage(m2, opts2, cfg2, ref_mc, target_d=128, target_n_layer=4, target_n_head=2)
    exp_adam2, exp_muon2 = transfer_lrs(base_lr, base_muon, 256, 128)
    muon_opt2 = [o for o in opts2 if isinstance(o, PolarNorMuon)][0]
    adam_opt2 = [o for o in opts2 if not isinstance(o, PolarNorMuon)][0]
    assert abs(muon_opt2.param_groups[0]["lr"] - exp_muon2) < 1e-12
    assert abs(adam_opt2.param_groups[0]["lr"] - exp_adam2) < 1e-12

    # dynamic_lr=False keeps base LR regardless of width
    m3 = _make_nonzero_model(mc0, seed=47)
    cfg3 = TrainCfg(opt_type="polar", lr=base_lr, muon_lr=base_muon, grow2d_mode="subspace_zero",
                    grow2d_dynamic_lr=False, model=asdict(ref_mc))
    opts3 = build_optimizers(m3, opt_type="polar", lr=base_lr, muon_lr=base_muon)
    opts3 = transition_to_stage(m3, opts3, cfg3, ref_mc, target_d=256, target_n_layer=4, target_n_head=4)
    muon_opt3 = [o for o in opts3 if isinstance(o, PolarNorMuon)][0]
    adam_opt3 = [o for o in opts3 if not isinstance(o, PolarNorMuon)][0]
    assert abs(muon_opt3.param_groups[0]["lr"] - base_muon) < 1e-12
    assert abs(adam_opt3.param_groups[0]["lr"] - base_lr) < 1e-12
