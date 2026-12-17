"""
Experiment orchestrator for OpenFrugal-Dense v2 (2D Joint Width+Depth Growth
with PolarNorMuon & CautiousAdamW Momentum Transport).

Phases:
  --phase s_v2      : Mode shootout + momentum/dyn-LR ablations + schedule comparison (Scale S)
  --phase s_v2_pyr  : d/4 -> d/2 -> d geometric pyramid + seed + fractional sweeps + self-curated (Scale S)
  --phase m_v2      : Scale M (20.45M, F_M=1.00e+15) 2D growth verification & fractional sweeps
  --phase l_v2      : Scale L (33.55M, F_L=2.00e+15) 3-stage vs 4-stage d/4 verification & sweeps
  --phase eval_v2   : Full 5-domain TOST + ARC-Easy + HellaSwag + LAMBADA + robustness + inference + plots
  --phase all       : Run all v2 phases sequentially

Usage:
  python -m openfrugal.run_v2_grow2d --phase s_v2_pyr
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eval_benchmarks import evaluate_checkpoint
from .model import ModelCfg
from .optim import transfer_lrs
from .scale_fit import _load, _load_eval, interp_against_base_curve, interp_iso_mult
from .train import RESULTS_DIR, TrainCfg, VAL_DOMAINS, run_train


def _stages_json(tuples: list[tuple[float, int, int, int]]) -> str:
    return json.dumps([
        {"until_frac": uf, "d": d, "n_layer": nl, "n_head": nh}
        for (uf, d, nl, nh) in tuples
    ])


def _v2_cfg(
    name: str,
    target_mc: ModelCfg,
    flops: float,
    mode: str,
    stages: list[tuple[float, int, int, int]],
    corpus: str = "edu_mix",
    anneal_corpus: str = "anneal_mix",
    seed: int = 0,
    micro_tokens: int = 2048,
    transport: bool = True,
    dynamic_lr: bool = True,
    sym_noise: float = 0.05,
    rewarm_frac: float = 0.02,
    save_ckpt: bool = False,
) -> TrainCfg:
    adam_lr, _ = transfer_lrs(0.001, 0.02, 256, target_mc.d)
    _, muon_lr = transfer_lrs(0.001, 0.02, 256, target_mc.d)
    return TrainCfg(
        name=name,
        corpus=corpus,
        anneal_corpus=anneal_corpus,
        tokenizer="std_bpe_16k",
        seed=seed,
        flops=flops,
        micro_tokens=micro_tokens,
        lr=adam_lr,
        muon_lr=muon_lr,
        opt_type="polar",
        use_cautious_adam=True,
        normuon=True,
        cwd=True,
        split_qkv=True,
        ns_steps=5,
        schedule="wsd",
        warmup_frac=0.02,
        cooldown_frac=0.25,
        slw=True,
        slw_frac=0.25,
        slw_min=64,
        grow_zero_id=False,
        grow2d_mode=mode,
        grow2d_stages_json=_stages_json(stages),
        grow2d_transport=transport,
        grow2d_dynamic_lr=dynamic_lr,
        grow2d_sym_noise=sym_noise,
        grow2d_rewarm_frac=rewarm_frac,
        save_ckpt=save_ckpt,
        model=asdict(target_mc),
    )


def _scale_s_mc() -> ModelCfg:
    return ModelCfg(vocab=16384, d=256, n_layer=6, n_head=4, seq=512, mlp_type="gelu", use_qk_norm=False)


def _scale_m_mc() -> ModelCfg:
    return ModelCfg(vocab=16384, d=384, n_layer=8, n_head=6, seq=512, mlp_type="gelu", use_qk_norm=False)


def _scale_l_mc() -> ModelCfg:
    return ModelCfg(vocab=16384, d=512, n_layer=8, n_head=8, seq=512, mlp_type="gelu", use_qk_norm=False)


def _v2_scale_s_cfg(
    name: str,
    flops: float,
    mode: str,
    stages: list[tuple[float, int, int, int]],
    transport: bool = True,
    dynamic_lr: bool = True,
    sym_noise: float = 0.05,
    rewarm_frac: float = 0.02,
    save_ckpt: bool = False,
) -> TrainCfg:
    return _v2_cfg(
        name=name,
        target_mc=_scale_s_mc(),
        flops=flops,
        mode=mode,
        stages=stages,
        transport=transport,
        dynamic_lr=dynamic_lr,
        sym_noise=sym_noise,
        rewarm_frac=rewarm_frac,
        save_ckpt=save_ckpt,
    )


def phase_s_v2(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    df_stages = [(0.25, 128, 3, 2), (0.50, 128, 6, 2), (1.0, 256, 6, 4)]

    print(f"\n=== PHASE S_V2: 2D Joint Growth Mode Shootout (F_S={f_s:.2e}) ===", flush=True)
    shootout = [
        ("s_v2_subspace_df", "subspace_zero"),
        ("s_v2_hyperclone_df", "hyperclone_antisym"),
        ("s_v2_hadamard_df", "hadamard_zero"),
    ]
    shoot_res = []
    for name, mode in shootout:
        r = run_train(_v2_scale_s_cfg(name, f_s, mode, df_stages, save_ckpt=True), force=force)
        shoot_res.append((name, mode, r))

    best_name, best_mode, _ = min(shoot_res, key=lambda x: x[2]["mean_5dom_bpb"])
    print(f"\nWinning 2D growth operator: {best_mode} ({best_name})", flush=True)

    followups = [
        ("s_v2_notransport", df_stages, False, True, False),
        ("s_v2_nodyn_lr", df_stages, True, False, False),
        ("s_v2_simul_35", [(0.35, 128, 3, 2), (1.0, 256, 6, 4)], True, True, True),
        ("s_v2_simul_50", [(0.50, 128, 3, 2), (1.0, 256, 6, 4)], True, True, True),
        ("s_v2_widthfirst", [(0.25, 128, 3, 2), (0.50, 256, 3, 4), (1.0, 256, 6, 4)], True, True, False),
        ("s_v2_df_aggr", [(0.35, 128, 3, 2), (0.60, 128, 6, 2), (1.0, 256, 6, 4)], True, True, True),
    ]
    all_runs = [r for _, _, r in shoot_res]
    for name, st, tr, dlr, sc in followups:
        r = run_train(
            _v2_scale_s_cfg(name, f_s, best_mode, st, transport=tr, dynamic_lr=dlr, save_ckpt=sc),
            force=force,
        )
        all_runs.append(r)

    b_s0 = _load("s_base_2023_s0")
    b_2x = _load("s_base_2023_2x")
    b_4x = _load("s_base_2023_4x")
    v1_drop = _load("s_v1_dropin_100")
    base_curve = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (b_s0, b_2x, b_4x) if r]

    print("\n## Scale S v2 (2D Joint Growth) vs v1 Drop-In & 2023 Baselines")
    print("| Run | FLOPs | Tokens Seen | mean5 bpb | web | edu | wiki | code | stories | Curve Mult vs Base | Train (s) | Grow Events |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    ref_list = [r for r in (b_s0, v1_drop, b_4x) if r]
    for r in ref_list + all_runs:
        nm = r["cfg"]["name"]
        vb = r["val_bpb"]
        _, c_desc = interp_against_base_curve(r["cfg"]["flops"], r["mean_5dom_bpb"], base_curve)
        ge = r.get("grow_events", [])
        ge_str = "; ".join(
            f"@{e['frac']:.2f}->{e['d']}x{e['n_layer']}(dWeb={e['web_after']-e['web_before']:+.4f})"
            for e in ge
        ) or ("grow_zero_id" if r["cfg"].get("grow_zero_id") else "-")
        print(
            f"| `{nm}` | {r['cfg']['flops']:.2e} | {r['tokens_seen']/1e6:.2f}M | {r['mean_5dom_bpb']:.4f} | "
            f"{vb['web']:.4f} | {vb['edu']:.4f} | {vb['wiki']:.4f} | {vb['code']:.4f} | {vb['stories']:.4f} | "
            f"{c_desc} | {r['train_seconds']:.1f} | {ge_str} |"
        )
    return all_runs


def _get_s_champion_stages() -> tuple[str, list[tuple[float, int, int, int]], tuple[float, float]]:
    """Inspect Scale-S v2 runs to determine winning stages and depth-first transition fractions."""
    df_aggr_st = [(0.35, 128, 3, 2), (0.60, 128, 6, 2), (1.0, 256, 6, 4)]
    candidates = [
        ("s_v2_df_aggr", df_aggr_st),
        ("s_v2_pyr4_df", [(0.20, 64, 3, 1), (0.35, 64, 6, 1), (0.60, 128, 6, 2), (1.0, 256, 6, 4)]),
        ("s_v2_pyr3_jump", [(0.25, 64, 3, 1), (0.60, 128, 6, 2), (1.0, 256, 6, 4)]),
        ("s_v2_df_70", [(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)]),
    ]
    loaded = [(nm, st, _load(nm)) for nm, st in candidates]
    valid = [(nm, st, r) for nm, st, r in loaded if r is not None]
    if not valid:
        return "s_v2_df_aggr", df_aggr_st, (0.35, 0.60)
    best_nm, best_st, _ = min(valid, key=lambda x: x[2]["mean_5dom_bpb"])
    r_aggr = _load("s_v2_df_aggr")
    r_70 = _load("s_v2_df_70")
    best_df_fracs = (0.40, 0.70) if (r_70 and r_aggr and r_70["mean_5dom_bpb"] < r_aggr["mean_5dom_bpb"] - 0.002) else (0.35, 0.60)
    return best_nm, best_st, best_df_fracs


def phase_s_v2_pyr(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    mc = _scale_s_mc()
    mode = "hadamard_zero"

    print(f"\n=== PHASE S_V2_PYR: d/4 Pyramid & Iso-Quality Sweeps (F_S={f_s:.2e}) ===", flush=True)
    # Ensure s_v2_df_aggr is available as reference candidate
    r_df_aggr = _load("s_v2_df_aggr")
    if r_df_aggr is None:
        r_df_aggr = run_train(
            _v2_cfg("s_v2_df_aggr", mc, f_s, mode, [(0.35, 128, 3, 2), (0.60, 128, 6, 2), (1.0, 256, 6, 4)], save_ckpt=True),
            force=force,
        )

    pyr_candidates = [
        ("s_v2_pyr4_df", [(0.20, 64, 3, 1), (0.35, 64, 6, 1), (0.60, 128, 6, 2), (1.0, 256, 6, 4)]),
        ("s_v2_pyr3_jump", [(0.25, 64, 3, 1), (0.60, 128, 6, 2), (1.0, 256, 6, 4)]),
        ("s_v2_df_70", [(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)]),
    ]
    cand_runs = [("s_v2_df_aggr", [(0.35, 128, 3, 2), (0.60, 128, 6, 2), (1.0, 256, 6, 4)], r_df_aggr)]
    for nm, st in pyr_candidates:
        r = run_train(_v2_cfg(nm, mc, f_s, mode, st, save_ckpt=True), force=force)
        cand_runs.append((nm, st, r))

    champ_nm, best_s_stages, _ = min(cand_runs, key=lambda x: x[2]["mean_5dom_bpb"])
    print(f"\nScale-S v2 Champion schedule: {champ_nm} -> {best_s_stages}", flush=True)

    # Seed 1 confirmation + fractional full & self-curated sweeps using champion schedule
    runs_out = [r for _, _, r in cand_runs]
    runs_out.append(run_train(_v2_cfg("s_v2_champ_s1", mc, f_s, mode, best_s_stages, seed=1, save_ckpt=True), force=force))

    for tag, frac, sc in [("050", 0.50, False), ("025", 0.25, True), ("015", 0.15, False), ("010", 0.10, False)]:
        runs_out.append(
            run_train(_v2_cfg(f"s_v2_full_{tag}", mc, frac * f_s, mode, best_s_stages, save_ckpt=sc), force=force)
        )

    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("015", 0.15, False)]:
        runs_out.append(
            run_train(
                _v2_cfg(
                    f"s_v2_self_{tag}", mc, frac * f_s, mode, best_s_stages,
                    corpus="self_curated_web", anneal_corpus="", save_ckpt=sc,
                ),
                force=force,
            )
        )

    b_s0 = _load("s_base_2023_s0")
    b_2x = _load("s_base_2023_2x")
    b_4x = _load("s_base_2023_4x")
    v1_drop = _load("s_v1_dropin_100")
    base_curve = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (b_s0, b_2x, b_4x) if r]

    print("\n## Scale S v2 Pyramid & Fractional Sweeps")
    print("| Run | FLOPs | Tokens | mean5 bpb | web | edu | wiki | code | stories | Curve Mult vs Base | Train (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in [r for r in (b_s0, v1_drop, b_4x) if r] + runs_out:
        vb = r["val_bpb"]
        _, cd = interp_against_base_curve(r["cfg"]["flops"], r["mean_5dom_bpb"], base_curve)
        print(
            f"| `{r['cfg']['name']}` | {r['cfg']['flops']:.2e} | {r['tokens_seen']/1e6:.2f}M | {r['mean_5dom_bpb']:.4f} | "
            f"{vb['web']:.4f} | {vb['edu']:.4f} | {vb['wiki']:.4f} | {vb['code']:.4f} | {vb['stories']:.4f} | "
            f"{cd} | {r['train_seconds']:.1f} |"
        )

    full_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v2_full_{t}") for t in ("010", "015", "025", "050")) if r]
    champ_r = _load(champ_nm)
    if champ_r:
        full_pts.append((champ_r["cfg"]["flops"], champ_r["mean_5dom_bpb"]))
    self_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v2_self_{t}") for t in ("015", "025", "050", "100")) if r]

    if b_s0 and v1_drop:
        _, f_vs_b = interp_iso_mult(f_s, b_s0["mean_5dom_bpb"], full_pts)
        _, s_vs_b = interp_iso_mult(f_s, b_s0["mean_5dom_bpb"], self_pts)
        _, f_vs_v1 = interp_iso_mult(f_s, v1_drop["mean_5dom_bpb"], full_pts)
        _, s_vs_v1 = interp_iso_mult(f_s, v1_drop["mean_5dom_bpb"], self_pts)
        print(f"\nScale S v2 Iso-Quality Multipliers:")
        print(f"  v2_full vs 1x Base_2023 (2.6795): {f_vs_b} | vs v1_dropin_100 (2.1843): {f_vs_v1}")
        print(f"  v2_self vs 1x Base_2023 (2.6795): {s_vs_b} | vs v1_dropin_100 (2.1843): {s_vs_v1}")
    return runs_out


def phase_m_v2(force: bool = False) -> list[dict]:
    f_m = 1.0e15
    mc = _scale_m_mc()
    mode = "hadamard_zero"
    _, _, (f1, f2) = _get_s_champion_stages()
    m_stages = [(f1, 192, 4, 3), (f2, 192, 8, 3), (1.0, 384, 8, 6)]

    print(f"\n=== PHASE M_V2: d=384, L=8, F_M={f_m:.2e} (stages={m_stages}) ===", flush=True)
    runs_out = []
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, True), ("0125", 0.125, False)]:
        runs_out.append(
            run_train(_v2_cfg(f"m_v2_full_{tag}", mc, frac * f_m, mode, m_stages, micro_tokens=2048, save_ckpt=sc), force=force)
        )
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("0125", 0.125, False)]:
        runs_out.append(
            run_train(
                _v2_cfg(
                    f"m_v2_self_{tag}", mc, frac * f_m, mode, m_stages,
                    corpus="self_curated_web", anneal_corpus="", micro_tokens=2048, save_ckpt=sc,
                ),
                force=force,
            )
        )
    return runs_out


def phase_l_v2(force: bool = False) -> list[dict]:
    f_l = 2.0e15
    mc = _scale_l_mc()
    mode = "hadamard_zero"
    _, _, (f1, f2) = _get_s_champion_stages()
    df_stages = [(f1, 256, 4, 4), (f2, 256, 8, 4), (1.0, 512, 8, 8)]
    pyr4_stages = [(0.20, 128, 4, 2), (0.35, 128, 8, 2), (0.60, 256, 8, 4), (1.0, 512, 8, 8)]

    print(f"\n=== PHASE L_V2: d=512, L=8, F_L={f_l:.2e} (3-stage vs 4-stage d/4) ===", flush=True)
    r_df = run_train(_v2_cfg("l_v2_df_100", mc, f_l, mode, df_stages, micro_tokens=1024, save_ckpt=True), force=force)
    r_pyr = run_train(_v2_cfg("l_v2_pyr4_100", mc, f_l, mode, pyr4_stages, micro_tokens=1024, save_ckpt=True), force=force)

    best_l_stages = pyr4_stages if r_pyr["mean_5dom_bpb"] < r_df["mean_5dom_bpb"] else df_stages
    best_l_nm = "l_v2_pyr4_100" if r_pyr["mean_5dom_bpb"] < r_df["mean_5dom_bpb"] else "l_v2_df_100"
    print(f"\nScale-L v2 Champion schedule: {best_l_nm} -> {best_l_stages}", flush=True)

    runs_out = [r_df, r_pyr]
    for tag, frac, sc in [("050", 0.50, False), ("025", 0.25, True), ("0125", 0.125, False)]:
        runs_out.append(
            run_train(_v2_cfg(f"l_v2_full_{tag}", mc, frac * f_l, mode, best_l_stages, micro_tokens=1024, save_ckpt=sc), force=force)
        )
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("0125", 0.125, False)]:
        runs_out.append(
            run_train(
                _v2_cfg(
                    f"l_v2_self_{tag}", mc, frac * f_l, mode, best_l_stages,
                    corpus="self_curated_web", anneal_corpus="", micro_tokens=1024, save_ckpt=sc,
                ),
                force=force,
            )
        )
    return runs_out


def _plot_v2_curves() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)

    # Panel 1: Scale S baseline vs v1 DropIn vs v2 Full iso-quality FLOP curves
    b_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_base_2023_s0", "s_base_2023_2x", "s_base_2023_4x")) if r]
    v1_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v1_dropin_{t}") for t in ("015", "025", "035", "050", "100")) if r]
    champ_nm, _, _ = _get_s_champion_stages()
    v2_full_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v2_full_{t}") for t in ("010", "015", "025", "050")) if r]
    champ_r = _load(champ_nm)
    if champ_r:
        v2_full_pts.append((champ_r["cfg"]["flops"], champ_r["mean_5dom_bpb"]))
    v2_self_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v2_self_{t}") for t in ("015", "025", "050", "100")) if r]

    if b_pts:
        ax1.plot([p[0] for p in b_pts], [p[1] for p in b_pts], "o-", lw=2, label="Baseline 2023 (AdamW+Cosine)")
        ax1.axhline(b_pts[0][1], color="gray", ls=":", lw=1.1, label=f"1x Base ({b_pts[0][1]:.3f} bpb)")
    if v1_pts:
        ax1.plot([p[0] for p in v1_pts], [p[1] for p in v1_pts], "s--", lw=2, label="OpenFrugal v1 (Drop-In GELU)")
        ax1.axhline(v1_pts[-1][1], color="tab:orange", ls=":", lw=1.1, label=f"1x v1 ({v1_pts[-1][1]:.3f} bpb)")
    if v2_self_pts:
        ax1.plot([p[0] for p in v2_self_pts], [p[1] for p in v2_self_pts], "d--", lw=1.8, label="OpenFrugal v2 (2D Grow, Self-Curated)")
    if v2_full_pts:
        ax1.plot([p[0] for p in v2_full_pts], [p[1] for p in v2_full_pts], "^-", lw=2.3, label="OpenFrugal v2 (2D Grow, Full)")

    ax1.set_xscale("log")
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean Bits-per-Byte (lower = better)")
    ax1.set_title("Scale S (8.91M): v2 2D Joint Growth vs v1 & 2023 Base")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    # Panel 2: Multi-scale iso-quality FLOP multiplier vs 2023 Base (v1 vs v2)
    scales, m_v1, m_v2_self, m_v2_full = [], [], [], []
    champ_l_r = min(
        [r for r in (_load("l_v2_df_100"), _load("l_v2_pyr4_100")) if r],
        key=lambda x: x["mean_5dom_bpb"],
        default=None,
    )
    configs = [
        ("Scale S\n(8.91M)", "s_base_2023_s0", [f"s_v1_dropin_{t}" for t in ("015", "025", "035", "050", "100")],
         [f"s_v2_self_{t}" for t in ("015", "025", "050", "100")],
         [f"s_v2_full_{t}" for t in ("010", "015", "025", "050")] + [champ_nm]),
        ("Scale M\n(20.45M)", "m_base_2023", [f"m_v1_full_{t}" for t in ("0125", "025", "050", "100")],
         [f"m_v2_self_{t}" for t in ("0125", "025", "050", "100")],
         [f"m_v2_full_{t}" for t in ("0125", "025", "050", "100")]),
        ("Scale L\n(33.55M)", "l_base_2023", [f"l_v1_full_{t}" for t in ("0125", "025", "050", "100")],
         [f"l_v2_self_{t}" for t in ("0125", "025", "050", "100")],
         [f"l_v2_full_{t}" for t in ("0125", "025", "050")] + ([champ_l_r["cfg"]["name"]] if champ_l_r else [])),
    ]
    for lbl, bref, v1_nms, v2s_nms, v2f_nms in configs:
        br = _load(bref)
        if not br:
            continue
        f_ref, tb = br["cfg"]["flops"], br["mean_5dom_bpb"]
        p1 = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in v1_nms) if r]
        p2s = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in v2s_nms) if r]
        p2f = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in v2f_nms) if r]
        if not p2f:
            continue
        mv1, _ = interp_iso_mult(f_ref, tb, p1)
        m2s, _ = interp_iso_mult(f_ref, tb, p2s)
        m2f, _ = interp_iso_mult(f_ref, tb, p2f)
        scales.append(lbl)
        m_v1.append(mv1 or 0.0)
        m_v2_self.append(m2s or 0.0)
        m_v2_full.append(m2f or 0.0)

    if scales:
        x = np.arange(len(scales))
        w = 0.25
        ax2.bar(x - w, m_v1, width=w, label="OpenFrugal v1 (Full)")
        ax2.bar(x, m_v2_self, width=w, label="OpenFrugal v2 (2D Grow, Self)")
        ax2.bar(x + w, m_v2_full, width=w, label="OpenFrugal v2 (2D Grow, Full)")
        for i, (a, b, c) in enumerate(zip(m_v1, m_v2_self, m_v2_full)):
            ax2.text(i - w, a + 0.1, f"{a:.2f}x", ha="center", fontsize=7.5)
            ax2.text(i, b + 0.1, f"{b:.2f}x", ha="center", fontsize=7.5)
            ax2.text(i + w, c + 0.1, f"{c:.2f}x", ha="center", fontsize=7.5)
        ax2.set_xticks(x)
        ax2.set_xticklabels(scales)
        ax2.set_ylabel("Iso-Quality FLOP Multiplier vs 2023 Base")
        ax2.set_title("Multi-Scale Compute Multiplier: v2 vs v1")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v2_scaling_curves.png"))
    plt.close(fig)


def phase_eval_v2(force: bool = False) -> None:
    print("\n=== PHASE EVAL_V2: Full 5-Domain TOST + Zero-Shot + Robustness + Parity ===", flush=True)
    groups = [
        (
            "s_base_2023_s0",
            [
                "s_v2_subspace_df", "s_v2_hyperclone_df", "s_v2_hadamard_df",
                "s_v2_simul_35", "s_v2_simul_50", "s_v2_df_aggr",
                "s_v2_pyr4_df", "s_v2_pyr3_jump", "s_v2_df_70",
                "s_v2_champ_s1", "s_v2_full_025", "s_v2_self_100",
            ],
        ),
        ("m_base_2023", ["m_v2_full_100", "m_v2_full_025", "m_v2_self_100"]),
        ("l_base_2023", ["l_v2_df_100", "l_v2_pyr4_100", "l_v2_full_025", "l_v2_self_100"]),
    ]
    for ref_name, names in groups:
        if not os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{ref_name}.pt")):
            continue
        ref_res = evaluate_checkpoint(ref_name, ref_chunks=None, force=force)
        ref_chunks = ref_res["domain_chunks"]
        for n in names:
            if os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{n}.pt")):
                evaluate_checkpoint(n, ref_chunks=ref_chunks, force=force)

    _plot_v2_curves()

    # Print clean multi-scale comparison: Baseline 2023 vs OpenFrugal v1 vs OpenFrugal v2
    champ_s_nm, _, _ = _get_s_champion_stages()
    l_cands = [r for r in (_load("l_v2_df_100"), _load("l_v2_pyr4_100")) if r]
    champ_l_nm = min(l_cands, key=lambda x: x["mean_5dom_bpb"])["cfg"]["name"] if l_cands else "l_v2_df_100"

    print("\n## Multi-Scale Summary: Baseline 2023 vs OpenFrugal v1 vs OpenFrugal v2 (2D-Grow)")
    print("| Scale | Recipe / Checkpoint | mean5 bpb | Iso-FLOP Mult vs 2023 Base | Iso-FLOP Mult vs v1 | Train (s) | ARC-Easy | HellaSwag | LAMBADA ppl | TOST | Inf MB/s | Inf VRAM |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|")

    scale_defs = [
        ("Scale S (8.91M)", "s_base_2023_s0", "s_v1_dropin_100",
         [("v1_self_gelu", "s_v1_self_gelu_100", [f"s_v1_self_gelu_{t}" for t in ("025", "050", "100")]),
          ("v1_dropin", "s_v1_dropin_100", [f"s_v1_dropin_{t}" for t in ("015", "025", "035", "050", "100")]),
          ("v2_self", "s_v2_self_100", [f"s_v2_self_{t}" for t in ("015", "025", "050", "100")]),
          (f"v2_full({champ_s_nm})", champ_s_nm, [f"s_v2_full_{t}" for t in ("010", "015", "025", "050")] + [champ_s_nm])]),
        ("Scale M (20.45M)", "m_base_2023", "m_v1_full_100",
         [("v1_self", "m_v1_self_100", [f"m_v1_self_{t}" for t in ("025", "050", "100")]),
          ("v1_full", "m_v1_full_100", [f"m_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
          ("v2_self", "m_v2_self_100", [f"m_v2_self_{t}" for t in ("0125", "025", "050", "100")]),
          ("v2_full", "m_v2_full_100", [f"m_v2_full_{t}" for t in ("0125", "025", "050", "100")])]),
        ("Scale L (33.55M)", "l_base_2023", "l_v1_full_100",
         [("v1_self", "l_v1_self_100", [f"l_v1_self_{t}" for t in ("025", "050", "100")]),
          ("v1_full", "l_v1_full_100", [f"l_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
          ("v2_self", "l_v2_self_100", [f"l_v2_self_{t}" for t in ("0125", "025", "050", "100")]),
          (f"v2_full({champ_l_nm})", champ_l_nm, [f"l_v2_full_{t}" for t in ("0125", "025", "050")] + [champ_l_nm])]),
    ]

    for slbl, bref, v1ref, rows in scale_defs:
        br = _load(bref)
        vr = _load(v1ref)
        if not br or not vr:
            continue
        f_ref = br["cfg"]["flops"]
        tb = br["mean_5dom_bpb"]
        tv1 = vr["mean_5dom_bpb"]
        bev = _load_eval(bref)
        b_ds = bev["downstream"] if bev else {}
        b_inf = bev["inference"] if bev else {}
        print(
            f"| {slbl} | `base_2023` | {tb:.4f} | 1.00x | - | {br['train_seconds']:.1f} | "
            f"{b_ds.get('arc_easy_acc', 0)*100:.1f}% | {b_ds.get('hellaswag_acc', 0)*100:.1f}% | {b_ds.get('lambada_ppl', 0):.1f} | "
            f"ref | {b_inf.get('infer_mb_per_s', 0):.2f} | {b_inf.get('infer_peak_vram_mb', 0):.0f}MB |"
        )
        for lbl, cnm, curve_nms in rows:
            cr = _load(cnm)
            if not cr:
                continue
            pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in curve_nms) if r]
            _, m_base = interp_iso_mult(f_ref, tb, pts)
            _, m_v1 = interp_iso_mult(f_ref, tv1, pts)
            ev = _load_eval(cnm)
            ds = ev["downstream"] if ev else {}
            inf = ev["inference"] if ev else {}
            tost = ev.get("tost_vs_ref", {}) if ev else {}
            t_str = f"{sum(1 for v in tost.values() if v['noninferior_05'])}/{len(tost)}" if tost else "-"
            print(
                f"| {slbl} | `{lbl}` | {cr['mean_5dom_bpb']:.4f} | {m_base} | {m_v1} | {cr['train_seconds']:.1f} | "
                f"{ds.get('arc_easy_acc', 0)*100:.1f}% | {ds.get('hellaswag_acc', 0)*100:.1f}% | {ds.get('lambada_ppl', 0):.1f} | "
                f"{t_str} | {inf.get('infer_mb_per_s', 0):.2f} | {inf.get('infer_peak_vram_mb', 0):.0f}MB |"
            )
    print(f"\nSaved v2 plot to {RESULTS_DIR}/v2_scaling_curves.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", type=str, default="s_v2", choices=["s_v2", "s_v2_pyr", "m_v2", "l_v2", "eval_v2", "all"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.phase in ("s_v2", "all"):
        phase_s_v2(force=args.force)
    if args.phase in ("s_v2_pyr", "all"):
        phase_s_v2_pyr(force=args.force)
    if args.phase in ("m_v2", "all"):
        phase_m_v2(force=args.force)
    if args.phase in ("l_v2", "all"):
        phase_l_v2(force=args.force)
    if args.phase in ("eval_v2", "all"):
        phase_eval_v2(force=args.force)


if __name__ == "__main__":
    main()
