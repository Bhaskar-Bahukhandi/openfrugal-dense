"""
Orchestrates the OpenFrugal-Dense v1 experimental pipeline:
  --phase s_lr : Fair LR tuning at Scale S (6 runs)
  --phase s    : Multi-point baseline + component ratchet + fractional sweeps at Scale S
  --phase m    : Scale M (20.45M total) verification
  --phase l    : Scale L (33.55M total) verification
  --phase eval : 5-domain TOST + ARC-Easy + HellaSwag + LAMBADA + robustness + inference
  --phase all  : Run all phases sequentially

Usage:
  python -m openfrugal.run_experiments --phase s_lr
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

from .eval_benchmarks import evaluate_checkpoint
from .model import ModelCfg
from .optim import transfer_lrs
from .train import RESULTS_DIR, TrainCfg, run_train


def _save_json(name: str, data: dict):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def _load_json(name: str) -> dict:
    with open(os.path.join(RESULTS_DIR, f"{name}.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def _scale_s_cfg() -> ModelCfg:
    return ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, seq=512)


def _scale_m_cfg() -> ModelCfg:
    return ModelCfg(vocab=16384, d=384, n_layer=8, n_head=6, seq=512)


def _scale_l_cfg() -> ModelCfg:
    return ModelCfg(vocab=16384, d=512, n_layer=8, n_head=8, seq=512)


def _baseline_cfg(name: str, mc: ModelCfg, flops: float, lr: float, seed: int = 0,
                  precision: str = "bf16", save_ckpt: bool = True, micro_tokens: int = 2048) -> TrainCfg:
    c = ModelCfg(**asdict(mc))
    c.mlp_type = "gelu"
    c.use_qk_norm = False
    return TrainCfg(
        name=name,
        corpus="raw_web",
        tokenizer="std_bpe_16k",
        seed=seed,
        flops=flops,
        lr=lr,
        opt_type="adamw",
        schedule="cosine",
        slw=False,
        grow_zero_id=False,
        rholoss=False,
        precision=precision,
        save_ckpt=save_ckpt,
        micro_tokens=micro_tokens,
        model=asdict(c),
    )


def phase_s_lr(force: bool = False) -> dict:
    print("\n=== PHASE S_LR: Fair LR Tuning at Scale S (F=2.0e14) ===", flush=True)
    f_lr = 2.0e14
    mc = _scale_s_cfg()

    adam_grid = [
        ("s0_adam_1e3", 1e-3),
        ("s0_adam_3e3", 3e-3),
        ("s0_adam_6e3", 6e-3),
        ("s0_adam_1e2", 1e-2),
    ]
    adam_res = []
    for name, lr in adam_grid:
        r = run_train(_baseline_cfg(name, mc, f_lr, lr, save_ckpt=False), force=force)
        adam_res.append((lr, r["mean_5dom_bpb"], r["train_seconds"]))

    best_adam_lr, best_adam_bpb, _ = min(adam_res, key=lambda x: x[1])
    emb_lr = min(6e-3, best_adam_lr)

    mc_rel = _scale_s_cfg()
    mc_rel.mlp_type = "relu2"
    mc_rel.use_qk_norm = True
    polar_res = []
    for name, mlr in [("s0_polar_02", 0.02), ("s0_polar_04", 0.04)]:
        cfg = TrainCfg(
            name=name,
            corpus="raw_web",
            tokenizer="std_bpe_16k",
            flops=f_lr,
            lr=emb_lr,
            muon_lr=mlr,
            opt_type="polar",
            use_cautious_adam=True,
            schedule="wsd",
            slw=True,
            save_ckpt=False,
            model=asdict(mc_rel),
        )
        r = run_train(cfg, force=force)
        polar_res.append((mlr, r["mean_5dom_bpb"], r["train_seconds"]))

    best_muon_lr, best_polar_bpb, _ = min(polar_res, key=lambda x: x[1])
    max_s = max(t for _, _, t in adam_res + polar_res)
    slow = max_s > 90.0
    f_s = 3.5e14 if slow else 5.0e14
    f_m = 1.0e15 if slow else 1.5e15
    f_l = 2.0e15 if slow else 3.0e15

    info = {
        "best_adam_lr": best_adam_lr,
        "best_adam_bpb": best_adam_bpb,
        "emb_lr": emb_lr,
        "best_muon_lr": best_muon_lr,
        "best_polar_bpb": best_polar_bpb,
        "max_s0_train_s": max_s,
        "f_s": f_s,
        "f_m": f_m,
        "f_l": f_l,
    }
    _save_json("tuned_lrs", info)
    print(f"Tuned LRs: adam={best_adam_lr}, polar={best_muon_lr}, F_S={f_s:.2e}, F_M={f_m:.2e}, F_L={f_l:.2e}", flush=True)
    return info


def get_tuned() -> dict:
    p = os.path.join(RESULTS_DIR, "tuned_lrs.json")
    if os.path.exists(p):
        return _load_json("tuned_lrs")
    return phase_s_lr(force=False)


def phase_s(force: bool = False) -> dict:
    info = get_tuned()
    f_s = info["f_s"]
    adam_lr = info["best_adam_lr"]
    emb_lr = info["emb_lr"]
    muon_lr = info["best_muon_lr"]
    mc = _scale_s_cfg()

    print(f"\n=== PHASE S: Baseline Curve & Component Ratchet (F_S={f_s:.2e}) ===", flush=True)
    # Multi-point 2023 baseline
    b_s0 = run_train(_baseline_cfg("s_base_2023_s0", mc, f_s, adam_lr, seed=0), force=force)
    run_train(_baseline_cfg("s_base_2023_s1", mc, f_s, adam_lr, seed=1), force=force)
    run_train(_baseline_cfg("s_base_2023_fp32", mc, 0.4 * f_s, adam_lr, precision="fp32", save_ckpt=False), force=force)
    run_train(_baseline_cfg("s_base_2023_2x", mc, 2.0 * f_s, adam_lr, save_ckpt=False), force=force)
    run_train(_baseline_cfg("s_base_2023_4x", mc, 4.0 * f_s, adam_lr, save_ckpt=False), force=force)

    # Ratchet 1: Architecture (relu2 vs swiglu + qk_norm + wsd)
    mc_rel = _scale_s_cfg()
    mc_rel.mlp_type = "relu2"
    mc_rel.use_qk_norm = True
    r1_rel = run_train(
        TrainCfg(name="s_r1_relu2_qknorm", corpus="raw_web", tokenizer="std_bpe_16k",
                 flops=f_s, lr=adam_lr, opt_type="adamw", schedule="wsd", model=asdict(mc_rel)),
        force=force,
    )
    mc_swi = _scale_s_cfg()
    mc_swi.mlp_type = "swiglu"
    mc_swi.use_qk_norm = True
    r1_swi = run_train(
        TrainCfg(name="s_r1_swiglu_qknorm", corpus="raw_web", tokenizer="std_bpe_16k",
                 flops=f_s, lr=adam_lr, opt_type="adamw", schedule="wsd", model=asdict(mc_swi)),
        force=force,
    )
    if r1_swi["mean_5dom_bpb"] < r1_rel["mean_5dom_bpb"]:
        best_mlp, r1_best = "swiglu", r1_swi
    else:
        best_mlp, r1_best = "relu2", r1_rel

    mc_best = _scale_s_cfg()
    mc_best.mlp_type = best_mlp
    mc_best.use_qk_norm = True

    # Ratchet 2: Optimizer + SLW (Jordan NS + AdamW(emb) vs Polar Express + C-AdamW(emb))
    r2_jor = run_train(
        TrainCfg(name="s_r2_jordan", corpus="raw_web", tokenizer="std_bpe_16k",
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type="jordan",
                 use_cautious_adam=False, schedule="wsd", slw=True, model=asdict(mc_best)),
        force=force,
    )
    r2_pol = run_train(
        TrainCfg(name="s_r2_polar", corpus="raw_web", tokenizer="std_bpe_16k",
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type="polar",
                 use_cautious_adam=True, schedule="wsd", slw=True, model=asdict(mc_best)),
        force=force,
    )
    if r2_pol["mean_5dom_bpb"] <= r2_jor["mean_5dom_bpb"]:
        best_opt, best_cautious, r2_best = "polar", True, r2_pol
    else:
        best_opt, best_cautious, r2_best = "jordan", False, r2_jor

    # Ratchet 3: Exact identity depth growth (grow_zero_id)
    r3_grow = run_train(
        TrainCfg(name="s_r3_grow_zero_id", corpus="raw_web", tokenizer="std_bpe_16k",
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=True, model=asdict(mc_best)),
        force=force,
    )
    use_grow = (
        r3_grow["mean_5dom_bpb"] < r2_best["mean_5dom_bpb"]
        and r3_grow["val_bpb"]["web"] <= r2_best["val_bpb"]["web"]
    )
    r3_best = r3_grow if use_grow else r2_best
    r3_best_name = "s_r3_grow_zero_id" if use_grow else ("s_r2_polar" if best_opt == "polar" else "s_r2_jordan")

    # Ratchet 4: Large-vocab SuperBPE (V = 16,384) + robustness check
    r4_sup = run_train(
        TrainCfg(name="s_r4_superbpe", corpus="raw_web", tokenizer="super_bpe_16k",
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, model=asdict(mc_best)),
        force=force,
    )
    ev_prev = evaluate_checkpoint(r3_best_name, force=force)
    ev_sup = evaluate_checkpoint("s_r4_superbpe", force=force)
    typo_rel = (ev_sup["robustness"]["typo_swap"] - ev_prev["robustness"]["typo_swap"]) / ev_prev["robustness"]["typo_swap"]
    indent_rel = (ev_sup["robustness"]["code_indent"] - ev_prev["robustness"]["code_indent"]) / ev_prev["robustness"]["code_indent"]
    use_superbpe = (
        r4_sup["mean_5dom_bpb"] < r3_best["mean_5dom_bpb"]
        and typo_rel <= 0.02
        and indent_rel <= 0.02
    )
    best_tok = "super_bpe_16k" if use_superbpe else "std_bpe_16k"

    # Ratchet 5: Online RHO-LOSS on noisy raw FineWeb
    run_train(
        TrainCfg(name="s_r5_rholoss_raw", corpus="raw_web", tokenizer=best_tok,
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, rholoss=True, model=asdict(mc_best)),
        force=force,
    )

    # Ratchet 6: Open Self-Curated Web vs Full Edu + Staged Annealing + Drop-In
    s_self = run_train(
        TrainCfg(name="s_v1_self_100", corpus="self_curated_web", tokenizer=best_tok,
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, model=asdict(mc_best)),
        force=force,
    )
    s_self_rho = run_train(
        TrainCfg(name="s_v1_self_rholoss", corpus="self_curated_web", tokenizer=best_tok,
                 flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, rholoss=True, model=asdict(mc_best)),
        force=force,
    )
    use_rho_self = s_self_rho["mean_5dom_bpb"] < s_self["mean_5dom_bpb"] - 0.005

    run_train(
        TrainCfg(name="s_v1_full_100", corpus="edu_mix", anneal_corpus="anneal_mix", tokenizer=best_tok,
                 seed=0, flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, model=asdict(mc_best)),
        force=force,
    )
    run_train(
        TrainCfg(name="s_v1_full_s1", corpus="edu_mix", anneal_corpus="anneal_mix", tokenizer=best_tok,
                 seed=1, flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, model=asdict(mc_best)),
        force=force,
    )

    # Strict drop-in test (identical GELU + no-QK-norm state_dict to s_base_2023)
    mc_drop = _scale_s_cfg()
    mc_drop.mlp_type = "gelu"
    mc_drop.use_qk_norm = False
    run_train(
        TrainCfg(name="s_v1_dropin_100", corpus="edu_mix", anneal_corpus="anneal_mix", tokenizer=best_tok,
                 seed=0, flops=f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                 use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                 grow_zero_id=use_grow, model=asdict(mc_drop)),
        force=force,
    )

    # Iso-quality fractional budget sweep at Scale S
    for frac_tag, frac_val in [("050", 0.50), ("035", 0.35), ("020", 0.20), ("010", 0.10)]:
        run_train(
            TrainCfg(name=f"s_v1_full_{frac_tag}", corpus="edu_mix", anneal_corpus="anneal_mix", tokenizer=best_tok,
                     flops=frac_val * f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                     use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                     grow_zero_id=use_grow, save_ckpt=(frac_tag == "020"), model=asdict(mc_best)),
            force=force,
        )
    for frac_tag, frac_val in [("050", 0.50), ("025", 0.25)]:
        run_train(
            TrainCfg(name=f"s_v1_self_{frac_tag}", corpus="self_curated_web", tokenizer=best_tok,
                     flops=frac_val * f_s, lr=emb_lr, muon_lr=muon_lr, opt_type=best_opt,
                     use_cautious_adam=best_cautious, schedule="wsd", slw=True,
                     grow_zero_id=use_grow, rholoss=use_rho_self, save_ckpt=False, model=asdict(mc_best)),
            force=force,
        )

    decisions = {
        "best_mlp": best_mlp,
        "best_opt": best_opt,
        "use_cautious_adam": best_cautious,
        "use_grow_zero_id": use_grow,
        "best_tok": best_tok,
        "superbpe_typo_rel": typo_rel,
        "superbpe_indent_rel": indent_rel,
        "use_rho_self": use_rho_self,
        "baseline_s0_mean5": b_s0["mean_5dom_bpb"],
    }
    _save_json("ratchet_decisions", decisions)
    print(f"Ratchet decisions: {decisions}", flush=True)
    return decisions


def get_decisions() -> dict:
    p = os.path.join(RESULTS_DIR, "ratchet_decisions.json")
    if os.path.exists(p):
        return _load_json("ratchet_decisions")
    return phase_s(force=False)


def phase_s_gelu(force: bool = False) -> dict:
    """Complete the strict drop-in (gelu, use_qk_norm=False) Scale-S curve & seeds."""
    info = get_tuned()
    dec = get_decisions()
    f_s = info["f_s"]
    adam_lr = info["best_adam_lr"]
    emb_lr = info["emb_lr"]
    muon_lr = info["best_muon_lr"]
    best_opt = dec["best_opt"]
    best_cautious = dec["use_cautious_adam"]
    use_grow = dec["use_grow_zero_id"]
    best_tok = dec["best_tok"]
    use_rho_self = dec["use_rho_self"]

    mc_drop = _scale_s_cfg()
    mc_drop.mlp_type = "gelu"
    mc_drop.use_qk_norm = False

    print(f"\n=== PHASE S_GELU: Strict Drop-In Curve & Seeds (F_S={f_s:.2e}) ===", flush=True)
    # WSD + GELU ablation (no QK-norm, raw_web)
    run_train(
        TrainCfg(
            name="s_r1_gelu_wsd",
            corpus="raw_web",
            tokenizer="std_bpe_16k",
            flops=f_s,
            lr=adam_lr,
            opt_type="adamw",
            schedule="wsd",
            save_ckpt=False,
            model=asdict(mc_drop),
        ),
        force=force,
    )

    # Second seed for full strict drop-in
    run_train(
        TrainCfg(
            name="s_v1_dropin_s1",
            corpus="edu_mix",
            anneal_corpus="anneal_mix",
            tokenizer=best_tok,
            seed=1,
            flops=f_s,
            lr=emb_lr,
            muon_lr=muon_lr,
            opt_type=best_opt,
            use_cautious_adam=best_cautious,
            schedule="wsd",
            slw=True,
            grow_zero_id=use_grow,
            save_ckpt=True,
            model=asdict(mc_drop),
        ),
        force=force,
    )

    # Fractional sweep for strict drop-in full recipe
    for frac_tag, frac_val in [("050", 0.50), ("035", 0.35), ("025", 0.25), ("015", 0.15)]:
        run_train(
            TrainCfg(
                name=f"s_v1_dropin_{frac_tag}",
                corpus="edu_mix",
                anneal_corpus="anneal_mix",
                tokenizer=best_tok,
                flops=frac_val * f_s,
                lr=emb_lr,
                muon_lr=muon_lr,
                opt_type=best_opt,
                use_cautious_adam=best_cautious,
                schedule="wsd",
                slw=True,
                grow_zero_id=use_grow,
                save_ckpt=(frac_tag == "025"),
                model=asdict(mc_drop),
            ),
            force=force,
        )

    # Self-curated web sweep for strict drop-in
    for frac_tag, frac_val in [("100", 1.0), ("050", 0.50), ("025", 0.25)]:
        run_train(
            TrainCfg(
                name=f"s_v1_self_gelu_{frac_tag}",
                corpus="self_curated_web",
                tokenizer=best_tok,
                flops=frac_val * f_s,
                lr=emb_lr,
                muon_lr=muon_lr,
                opt_type=best_opt,
                use_cautious_adam=best_cautious,
                schedule="wsd",
                slw=True,
                grow_zero_id=use_grow,
                rholoss=use_rho_self,
                save_ckpt=(frac_tag == "100"),
                model=asdict(mc_drop),
            ),
            force=force,
        )

    dec["final_mlp"] = "gelu"
    dec["final_use_qk_norm"] = False
    _save_json("ratchet_decisions", dec)
    print(f"Updated ratchet_decisions: {dec}", flush=True)
    return dec


def _run_scaled_family(prefix: str, mc: ModelCfg, flops_full: float, micro_tokens: int, force: bool):
    info = get_tuned()
    dec = get_decisions()
    adam_lr, _ = transfer_lrs(info["best_adam_lr"], info["best_muon_lr"], 256, mc.d)
    emb_lr, muon_lr = transfer_lrs(info["emb_lr"], info["best_muon_lr"], 256, mc.d)

    mc_v1 = ModelCfg(**asdict(mc))
    mc_v1.mlp_type = dec.get("final_mlp", "gelu")
    mc_v1.use_qk_norm = dec.get("final_use_qk_norm", False)

    print(f"\n=== PHASE {prefix.upper()}: d={mc.d}, L={mc.n_layer}, F={flops_full:.2e} ===", flush=True)
    run_train(_baseline_cfg(f"{prefix}_base_2023", mc, flops_full, adam_lr, micro_tokens=micro_tokens), force=force)

    for tag, frac in [("100", 1.0), ("050", 0.50), ("025", 0.25)]:
        if tag == "025":
            # Run 0.25x for self if 0.50x beat baseline
            b = _load_json(f"{prefix}_base_2023")["mean_5dom_bpb"]
            s050 = _load_json(f"{prefix}_v1_self_050")["mean_5dom_bpb"]
            if s050 > b:
                continue
        run_train(
            TrainCfg(
                name=f"{prefix}_v1_self_{tag}",
                corpus="self_curated_web",
                tokenizer=dec["best_tok"],
                flops=frac * flops_full,
                lr=emb_lr,
                muon_lr=muon_lr,
                opt_type=dec["best_opt"],
                use_cautious_adam=dec["use_cautious_adam"],
                schedule="wsd",
                slw=True,
                grow_zero_id=dec["use_grow_zero_id"],
                rholoss=dec["use_rho_self"],
                micro_tokens=micro_tokens,
                save_ckpt=(tag == "100"),
                model=asdict(mc_v1),
            ),
            force=force,
        )

    for tag, frac in [("100", 1.0), ("050", 0.50), ("025", 0.25), ("0125", 0.125)]:
        run_train(
            TrainCfg(
                name=f"{prefix}_v1_full_{tag}",
                corpus="edu_mix",
                anneal_corpus="anneal_mix",
                tokenizer=dec["best_tok"],
                flops=frac * flops_full,
                lr=emb_lr,
                muon_lr=muon_lr,
                opt_type=dec["best_opt"],
                use_cautious_adam=dec["use_cautious_adam"],
                schedule="wsd",
                slw=True,
                grow_zero_id=dec["use_grow_zero_id"],
                micro_tokens=micro_tokens,
                save_ckpt=(tag == "100"),
                model=asdict(mc_v1),
            ),
            force=force,
        )


def phase_m(force: bool = False):
    info = get_tuned()
    _run_scaled_family("m", _scale_m_cfg(), info["f_m"], micro_tokens=2048, force=force)


def phase_l(force: bool = False):
    info = get_tuned()
    _run_scaled_family("l", _scale_l_cfg(), info["f_l"], micro_tokens=1024, force=force)


def phase_eval(force: bool = False):
    print("\n=== PHASE EVAL: Full 5-Domain TOST + Downstream Zero-Shot + Robustness ===", flush=True)
    groups = [
        ("s_base_2023_s0", ["s_base_2023_s1", "s_r1_relu2_qknorm", "s_r1_swiglu_qknorm",
                            "s_r2_jordan", "s_r2_polar", "s_r3_grow_zero_id", "s_r4_superbpe",
                            "s_r5_rholoss_raw", "s_v1_self_100", "s_v1_full_100", "s_v1_full_s1",
                            "s_v1_dropin_100", "s_v1_dropin_s1", "s_v1_dropin_025",
                            "s_v1_self_gelu_100", "s_v1_full_020"]),
        ("m_base_2023", ["m_v1_self_100", "m_v1_full_100"]),
        ("l_base_2023", ["l_v1_self_100", "l_v1_full_100"]),
    ]
    for ref_name, names in groups:
        if not os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{ref_name}.pt")):
            continue
        ref_res = evaluate_checkpoint(ref_name, ref_chunks=None, force=force)
        ref_chunks = ref_res["domain_chunks"]
        for n in names:
            if os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{n}.pt")):
                evaluate_checkpoint(n, ref_chunks=ref_chunks, force=force)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=str, default="all", choices=["s_lr", "s", "s_gelu", "m", "l", "eval", "all"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.phase in ("s_lr", "all"):
        phase_s_lr(force=args.force)
    if args.phase in ("s", "all"):
        phase_s(force=args.force)
    if args.phase in ("s_gelu", "all"):
        phase_s_gelu(force=args.force)
    if args.phase in ("m", "all"):
        phase_m(force=args.force)
    if args.phase in ("l", "all"):
        phase_l(force=args.force)
    if args.phase in ("eval", "all"):
        phase_eval(force=args.force)


if __name__ == "__main__":
    main()
