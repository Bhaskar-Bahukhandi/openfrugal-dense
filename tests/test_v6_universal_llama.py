"""Unit tests for OpenFrugal-Dense v6 Universal Llama-3/Qwen architecture
(GQA + SwiGLU + learned RMSNorm weights + untied lm_head + QK-Norm).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from openfrugal.grow2d import transition_to_stage
from openfrugal.model import GPT, ModelCfg, assert_state_dict_parity, flops_fwd_per_token
from openfrugal.optim import CautiousAdamW, PolarNorMuon, build_optimizers
from openfrugal.sampled_head import UnbiasedSampledHead
from openfrugal.train import apply_grow_zero_id


def _llama_mc(d: int = 64, n_layer: int = 2, n_head: int = 4, n_kv_head: int = 2) -> ModelCfg:
    return ModelCfg(
        vocab=128,
        d=d,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_kv_head,
        seq=32,
        mlp_type="swiglu",
        use_qk_norm=True,
        use_learned_rmsnorm=True,
        tie_embeddings=False,
    )


@pytest.mark.parametrize("mode", ["subspace_zero", "hyperclone_antisym", "hadamard_zero"])
def test_llama_universal_exact_fp32_logit_identity(mode: str):
    torch.manual_seed(11)
    ref_mc = _llama_mc(d=128, n_layer=4, n_head=8, n_kv_head=4)
    mc0 = _llama_mc(d=64, n_layer=2, n_head=4, n_kv_head=2)
    model = GPT(mc0)
    # Give non-unit learned RMSNorm weights and non-zero exit weights to verify exact invariance.
    with torch.no_grad():
        model.norm_f_w.uniform_(0.7, 1.4)
        for b in model.blocks:
            b.norm_attn_w.uniform_(0.7, 1.4)
            b.norm_mlp_w.uniform_(0.7, 1.4)
            b.o.weight.normal_(std=0.05)
            b.w_down.weight.normal_(std=0.05)

    opts = build_optimizers(model, opt_type="polar", lr=1e-3, muon_lr=0.02)
    cfg = SimpleNamespace(
        opt_type="polar",
        lr=1e-3,
        muon_lr=0.02,
        muon_wd=0.05,
        adam_wd=0.0,
        use_cautious_adam=True,
        normuon=True,
        cwd=True,
        split_qkv=True,
        ns_steps=5,
        bf16_sr=False,
        opt_state_8bit=False,
        opt_state_bits=32,
        opt_cpu_offload=False,
        ademamix_alpha=1.0,
        ademamix_beta3=0.999,
        ademamix_t_alpha=500,
        grow2d_mode=mode,
        grow2d_transport=True,
        grow2d_dynamic_lr=True,
        grow2d_sym_noise=0.05,
    )

    x = torch.randint(0, mc0.vocab, (2, mc0.seq))
    for _ in range(2):
        loss = model(x[:, :-1], x[:, 1:])
        loss.backward()
        for o in opts:
            o.step()
            o.zero_grad(set_to_none=True)

    model.eval()
    with torch.no_grad():
        logits_before = model(x[:, :-1])

    new_opts = transition_to_stage(model, opts, cfg, ref_mc, 128, 4, 8, target_n_kv_head=4)
    model.eval()
    with torch.no_grad():
        logits_after = model(x[:, :-1])

    max_diff = (logits_before - logits_after).abs().max().item()
    assert max_diff < 5e-4, f"{mode} Llama-GQA transition drift={max_diff:.6f}"
    assert assert_state_dict_parity(model, ref_mc)
    assert model.n_params_nonemb() == sum(
        p.numel()
        for n, p in model.named_parameters()
        if not n.startswith("emb.") and not n.startswith("lm_head.")
    )

    # Verify optimizer parameter routing: GQA q/k/v -> PolarNorMuon; emb, lm_head, 1D norms -> CautiousAdamW
    assert isinstance(new_opts[0], PolarNorMuon)
    assert isinstance(new_opts[1], CautiousAdamW)
    c_adam_ids = {id(p) for g in new_opts[1].param_groups for p in g["params"]}
    assert id(model.emb.weight) in c_adam_ids
    assert id(model.lm_head.weight) in c_adam_ids
    assert id(model.norm_f_w) in c_adam_ids
    assert id(model.blocks[0].norm_attn_w) in c_adam_ids

    # Step once more with transported states + ChunkedCE + SampledHead on untied lm_head
    sh = UnbiasedSampledHead(torch.arange(ref_mc.vocab), ref_mc.vocab, torch.device("cpu"))
    h_fin, _ = model.forward_hidden_v3(x[:, :-1])
    lt, _ = sh.forward_loss(h_fin, x[:, 1:], model.output_weight(), 32, 32)
    lt.mean().backward()
    for o in new_opts:
        o.step()
        o.zero_grad(set_to_none=True)

    loss_ce = model(x[:, :-1], x[:, 1:], chunked_ce=True, ce_chunk_size=16)
    loss_ce.backward()
    assert model.lm_head.weight.grad is not None


def test_gqa_flop_accounting_and_grow_zero_id_untied():
    mc_mha = ModelCfg(vocab=128, d=128, n_layer=4, n_head=8, n_kv_head=0, seq=32, mlp_type="swiglu", use_learned_rmsnorm=True, tie_embeddings=False)
    mc_gqa = ModelCfg(vocab=128, d=128, n_layer=4, n_head=8, n_kv_head=2, seq=32, mlp_type="swiglu", use_learned_rmsnorm=True, tie_embeddings=False)
    assert flops_fwd_per_token(mc_gqa, 32) < flops_fwd_per_token(mc_mha, 32)

    m = GPT(_llama_mc(d=64, n_layer=2, n_head=4, n_kv_head=1))
    opts = build_optimizers(m, opt_type="polar")
    x = torch.randint(0, m.c.vocab, (2, 16))
    m(x[:, :-1], x[:, 1:]).backward()
    for o in opts:
        o.step()
        o.zero_grad(set_to_none=True)

    m.eval()
    with torch.no_grad():
        l0 = m(x[:, :-1])
    cfg = SimpleNamespace(
        opt_type="polar",
        lr=1e-3,
        muon_lr=0.02,
        muon_wd=0.05,
        adam_wd=0.0,
        use_cautious_adam=True,
        normuon=True,
        cwd=True,
        split_qkv=True,
        ns_steps=5,
    )
    new_opts = apply_grow_zero_id(m, opts, cfg, transport_opt=True)
    with torch.no_grad():
        l1 = m(x[:, :-1])
    assert (l0 - l1).abs().max().item() < 1e-5
    assert id(m.lm_head.weight) in {id(p) for o in new_opts for p in o.state.keys()}


def test_v6_fp16_multi_optimizer_gradscaler_nonfinite_guard():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for GradScaler FP16 multi-optimizer regression test")
    device = torch.device("cuda")
    torch.manual_seed(0)
    m = GPT(_llama_mc(d=64, n_layer=2, n_head=2, n_kv_head=1)).to(device)
    opts = build_optimizers(m, opt_type="polar", lr=1e-3, muon_lr=0.02, use_cautious_adam=True)
    scaler = torch.amp.GradScaler("cuda", enabled=True)

    for bad_val, expected_scale in ((float("nan"), 32768.0), (float("inf"), 16384.0)):
        x = torch.randint(0, m.c.vocab, (2, 17), device=device)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = m(x[:, :-1], x[:, 1:])
        scaler.scale(loss).backward()
        m.emb.weight.grad[0, 0] = bad_val

        for o in opts:
            scaler.unscale_(o)
        grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        if bool(torch.isfinite(grad_norm).item()):
            for o in opts:
                scaler.step(o)
        for o in opts:
            o.zero_grad(set_to_none=True)
        scaler.update()

        assert scaler.get_scale() == expected_scale
        assert all(torch.isfinite(p).all().item() for p in m.parameters())

    # Subsequent clean step still updates weights cleanly.
    x = torch.randint(0, m.c.vocab, (2, 17), device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        loss = m(x[:, :-1], x[:, 1:])
    scaler.scale(loss).backward()
    for o in opts:
        scaler.unscale_(o)
    grad_norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    assert bool(torch.isfinite(grad_norm).item())
    for o in opts:
        scaler.step(o)
        o.zero_grad(set_to_none=True)
    scaler.update()
    assert all(torch.isfinite(p).all().item() for p in m.parameters())
