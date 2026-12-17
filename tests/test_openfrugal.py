"""Unit tests for OpenFrugal-Dense v1 primitives."""
from __future__ import annotations

import copy
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from openfrugal.data import DATA_DIR, load_tokenizer  # noqa: E402
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity, flops_fwd_per_token  # noqa: E402
from openfrugal.optim import (  # noqa: E402
    CautiousAdamW,
    DiLoCoWrapper,
    PolarNorMuon,
    build_optimizers,
    jordan_ns,
    polar_express,
)
from openfrugal.train import TrainCfg, apply_grow_zero_id  # noqa: E402


def test_polar_express_sv_bounds():
    torch.manual_seed(0)
    for shape in [(256, 256), (1024, 256)]:
        u, _, vt = torch.linalg.svd(torch.randn(shape), full_matrices=False)
        s = torch.logspace(0, -3, min(shape))
        g = u @ torch.diag(s) @ vt
        xp = polar_express(g, steps=5).float()
        xj = jordan_ns(g, steps=5).float()
        svp = torch.linalg.svdvals(xp)
        svj = torch.linalg.svdvals(xj)
        assert svp.max().item() < 1.25
        # Polar Express should equalize non-zero singular values better than Jordan NS
        assert (svp.max() - svp.min()).item() <= (svj.max() - svj.min()).item() + 0.05


def test_grow_zero_id_exact_preservation():
    torch.manual_seed(0)
    mc_half = ModelCfg(vocab=256, d=64, n_layer=2, n_head=2, seq=32, mlp_type="relu2", use_qk_norm=True)
    mc_full = ModelCfg(vocab=256, d=64, n_layer=4, n_head=2, seq=32, mlp_type="relu2", use_qk_norm=True)
    m = GPT(mc_half)
    cfg = TrainCfg(opt_type="polar", lr=3e-3, muon_lr=0.03, model=vars(mc_full))
    opts = build_optimizers(m, opt_type="polar", lr=3e-3, muon_lr=0.03)

    x = torch.randint(0, 256, (2, 32))
    # Do 2 warmup steps so optimizer state is populated
    for _ in range(2):
        loss = m(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad()

    m.eval()
    with torch.no_grad():
        lg_before = m(x)

    new_opts = apply_grow_zero_id(m, opts, cfg)
    assert len(m.blocks) == 4
    m.eval()
    with torch.no_grad():
        lg_after = m(x)
    max_diff = (lg_before - lg_after).abs().max().item()
    assert max_diff < 1e-5, f"grow_zero_id drift {max_diff}"

    # Verify optimizer state was preserved for old blocks and gradients flow to new blocks
    old_block_param = m.blocks[0].qkv.weight
    assert any(old_block_param in o.state and len(o.state[old_block_param]) > 0 for o in new_opts)
    m.train()
    m(x[:, :-1], x[:, 1:]).backward()
    assert m.blocks[1].o.weight.grad is not None and m.blocks[1].o.weight.grad.abs().sum().item() > 0


def test_mlp_param_parity_and_state_dict():
    c_gelu = ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, mlp_type="gelu", use_qk_norm=False)
    c_relu2 = ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, mlp_type="relu2", use_qk_norm=True)
    c_swiglu = ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, mlp_type="swiglu", use_qk_norm=True)
    with torch.device("meta"):
        mg, mr, ms = GPT(c_gelu), GPT(c_relu2), GPT(c_swiglu)
    assert mg.n_params_nonemb() == mr.n_params_nonemb()
    rel_diff = abs(ms.n_params_nonemb() - mr.n_params_nonemb()) / mr.n_params_nonemb()
    assert rel_diff < 0.04
    assert assert_state_dict_parity(mr, c_relu2)
    assert flops_fwd_per_token(c_relu2, 512) > 0


def test_grad_accum_equivalence():
    torch.manual_seed(1)
    mc = ModelCfg(vocab=128, d=64, n_layer=2, n_head=2, seq=16, mlp_type="relu2", use_qk_norm=True)
    m1 = GPT(mc)
    m2 = copy.deepcopy(m1)
    x = torch.randint(0, 128, (8, 17))

    m1(x[:, :-1], x[:, 1:]).backward()
    for i in range(0, 8, 2):
        (m2(x[i:i + 2, :-1], x[i:i + 2, 1:]) * 0.25).backward()

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert (p1.grad - p2.grad).abs().max().item() < 1e-5


def test_cautious_adamw_polarnormuon_and_diloco():
    torch.manual_seed(2)
    mc = ModelCfg(vocab=64, d=32, n_layer=2, n_head=2, seq=16)
    m = GPT(mc)
    opts = build_optimizers(m, opt_type="polar", lr=3e-3, muon_lr=0.02, use_cautious_adam=True)
    assert any(isinstance(o, PolarNorMuon) for o in opts)
    assert any(isinstance(o, CautiousAdamW) for o in opts)
    diloco = DiLoCoWrapper(m.parameters(), outer_lr=0.7, outer_momentum=0.9)
    x = torch.randint(0, 64, (4, 17))
    loss0 = m(x[:, :-1], x[:, 1:]).item()
    for _ in range(5):
        m(x[:, :-1], x[:, 1:]).backward()
        for o in opts:
            o.step()
            o.zero_grad()
    diloco.outer_step()
    loss1 = m(x[:, :-1], x[:, 1:]).item()
    assert torch.isfinite(torch.tensor(loss1)) and loss1 < loss0


def test_tokenizers_lossless_if_built():
    tok_dir = os.path.join(DATA_DIR, "tokenizers")
    if not os.path.exists(os.path.join(tok_dir, "super_p2_16k.json")):
        return
    sample = "Hello world!  def foo(x):\n    return x * 2  # Café naïve 🚀\n"
    for name in ("std_bpe_16k", "super_bpe_16k"):
        tok = load_tokenizer(name)
        assert tok.vocab_size == 16384
        assert tok.decode(tok.encode(sample)) == sample.encode("utf-8")
