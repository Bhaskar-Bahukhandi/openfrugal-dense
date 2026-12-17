"""
Experiment orchestrator for OpenFrugal-Dense v3:
  --phase s_v3       : v3 aux mechanisms shootout (MoD, Fast-MTP, Latent-JEPA, Goldilocks)
  --phase s_v3_3d    : 3D Joint Growth (Width x Depth x Unbiased Sampled Vocab) shootout (Scale S)
  --phase s_v3_sweep : Seed 1 + fractional sweeps down to 1/16x + self-curated (Scale S)
  --phase m_v3       : Scale M (20.45M, F_M=1.00e+15) 3D-Grow multi-scale & fractional sweeps
  --phase l_v3       : Scale L (33.55M, F_L=2.00e+15) 3D-Grow multi-scale & fractional sweeps
  --phase eval_v3    : Full 5-domain TOST + downstream + robustness + v3_scaling_curves.png
  --phase all        : Run all phases sequentially

Usage:
  python -m openfrugal.run_v3_breakthrough --phase s_v3_sweep
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .eval_benchmarks import evaluate_checkpoint
from .run_v2_grow2d import _scale_l_mc, _scale_m_mc, _scale_s_mc, _v2_cfg
from .scale_fit import _load, _load_eval, interp_against_base_curve, interp_iso_mult
from .train import RESULTS_DIR, TrainCfg, run_train


def _v3_scale_s_cfg(
    name: str,
    flops: float = 3.5e14,
    v3_mod_type: str = "",
    v3_mod_cap: float = 0.50,
    v3_fast_mtp: bool = False,
    v3_mtp_weight: float = 0.15,
    v3_latent_jepa: bool = False,
    v3_jepa_weight: float = 0.08,
    v3_goldilocks: bool = False,
    v3_head_mode: str = "",
    save_ckpt: bool = False,
) -> TrainCfg:
    mc = _scale_s_mc()
    df70 = [(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)]
    cfg = _v2_cfg(name, mc, flops, "hadamard_zero", df70, save_ckpt=save_ckpt)
    cfg.v3_mod_type = v3_mod_type
    cfg.v3_mod_cap = v3_mod_cap
    cfg.v3_fast_mtp = v3_fast_mtp
    cfg.v3_mtp_weight = v3_mtp_weight
    cfg.v3_latent_jepa = v3_latent_jepa
    cfg.v3_jepa_weight = v3_jepa_weight
    cfg.v3_goldilocks = v3_goldilocks
    cfg.v3_head_mode = v3_head_mode
    return cfg


def phase_s_v3(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    print(f"\n=== PHASE S_V3: Breakthrough Shootout on v2 df_70 (F_S={f_s:.2e}) ===", flush=True)

    r_v2 = _load("s_v2_df_70")
    if r_v2 is None:
        r_v2 = run_train(_v3_scale_s_cfg("s_v2_df_70", f_s, save_ckpt=True), force=force)
    ref_bpb = r_v2["mean_5dom_bpb"]

    r_mlp50 = run_train(_v3_scale_s_cfg("s_v3_mod_mlp_50", f_s, v3_mod_type="mod_mlp", v3_mod_cap=0.50), force=force)
    r_blk50 = run_train(_v3_scale_s_cfg("s_v3_mod_blk_50", f_s, v3_mod_type="mod_block", v3_mod_cap=0.50), force=force)
    r_blk65 = run_train(_v3_scale_s_cfg("s_v3_mod_blk_65", f_s, v3_mod_type="mod_block", v3_mod_cap=0.65), force=force)
    r_mtp = run_train(_v3_scale_s_cfg("s_v3_fast_mtp", f_s, v3_fast_mtp=True, v3_mtp_weight=0.15), force=force)
    r_jepa = run_train(_v3_scale_s_cfg("s_v3_latent_jepa", f_s, v3_latent_jepa=True, v3_jepa_weight=0.08), force=force)
    r_gold = run_train(_v3_scale_s_cfg("s_v3_goldilocks", f_s, v3_goldilocks=True), force=force)

    mod_cands = [
        (r_mlp50, "mod_mlp", 0.50),
        (r_blk50, "mod_block", 0.50),
        (r_blk65, "mod_block", 0.65),
    ]
    best_mod_r, best_mod_type, best_mod_cap = min(mod_cands, key=lambda x: x[0]["mean_5dom_bpb"])
    win_mod_type, win_mod_cap = (best_mod_type, best_mod_cap) if best_mod_r["mean_5dom_bpb"] < ref_bpb else ("", 1.0)
    win_mtp = r_mtp["mean_5dom_bpb"] < ref_bpb
    win_jepa = r_jepa["mean_5dom_bpb"] < ref_bpb
    win_gold = r_gold["mean_5dom_bpb"] < ref_bpb

    print(
        f"\nWinners strictly beating s_v2_df_70 ({ref_bpb:.4f}): "
        f"mod=({win_mod_type or 'none'}, {win_mod_cap}), fast_mtp={win_mtp}, latent_jepa={win_jepa}, goldilocks={win_gold}",
        flush=True,
    )
    r_combo = run_train(
        _v3_scale_s_cfg(
            "s_v3_combo",
            f_s,
            v3_mod_type=win_mod_type,
            v3_mod_cap=win_mod_cap,
            v3_fast_mtp=win_mtp,
            v3_mtp_weight=0.15,
            v3_latent_jepa=win_jepa,
            v3_jepa_weight=0.08,
            v3_goldilocks=win_gold,
            save_ckpt=True,
        ),
        force=force,
    )

    v3_runs = [r_mlp50, r_blk50, r_blk65, r_mtp, r_jepa, r_gold, r_combo]
    b_s0 = _load("s_base_2023_s0")
    b_2x = _load("s_base_2023_2x")
    b_4x = _load("s_base_2023_4x")
    v1_drop = _load("s_v1_dropin_100")
    base_curve = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (b_s0, b_2x, b_4x) if r]

    print("\n## Scale S v3 Shootout vs v2 (`s_v2_df_70`), v1 (`s_v1_dropin_100`), & 2023 Baselines")
    print("| Run | FLOPs | Tokens Seen | mean5 bpb | web | edu | wiki | code | stories | Curve Mult vs Base | Train (s) | VRAM (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    refs = [r for r in (b_s0, v1_drop, b_4x, r_v2) if r]
    for r in refs + v3_runs:
        vb = r["val_bpb"]
        _, cd = interp_against_base_curve(r["cfg"]["flops"], r["mean_5dom_bpb"], base_curve)
        print(
            f"| `{r['cfg']['name']}` | {r['cfg']['flops']:.2e} | {r['tokens_seen']/1e6:.2f}M | {r['mean_5dom_bpb']:.4f} | "
            f"{vb['web']:.4f} | {vb['edu']:.4f} | {vb['wiki']:.4f} | {vb['code']:.4f} | {vb['stories']:.4f} | "
            f"{cd} | {r['train_seconds']:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    return v3_runs


def phase_s_v3_3d(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    print(f"\n=== PHASE S_V3_3D: 3D Joint Growth (Width x Depth x Sampled Vocab, F_S={f_s:.2e}) ===", flush=True)

    r_v2 = _load("s_v2_df_70")
    if r_v2 is None:
        r_v2 = run_train(_v3_scale_s_cfg("s_v2_df_70", f_s, save_ckpt=True), force=force)

    head_cands = [
        ("s_v3_3d_k1024", "k1024_70"),
        ("s_v3_3d_k512", "k512_70"),
        ("s_v3_3d_grad", "grad_70"),
        ("s_v3_3d_to80", "k1024_80"),
    ]
    head_runs = []
    for nm, hmode in head_cands:
        r = run_train(_v3_scale_s_cfg(nm, f_s, v3_head_mode=hmode, save_ckpt=True), force=force)
        head_runs.append((nm, hmode, r))

    best_nm, best_head_mode, _ = min(head_runs, key=lambda x: x[2]["mean_5dom_bpb"])
    print(f"\nWinning 3D-Grow sampled head schedule: {best_head_mode} ({best_nm})", flush=True)

    r_mod65 = run_train(
        _v3_scale_s_cfg(
            "s_v3_3d_modmlp65", f_s, v3_head_mode=best_head_mode,
            v3_mod_type="mod_mlp", v3_mod_cap=0.65, save_ckpt=True,
        ),
        force=force,
    )
    r_mtp = run_train(
        _v3_scale_s_cfg(
            "s_v3_3d_fastmtp", f_s, v3_head_mode=best_head_mode,
            v3_fast_mtp=True, v3_mtp_weight=0.15, save_ckpt=True,
        ),
        force=force,
    )

    all_3d = [r for _, _, r in head_runs] + [r_mod65, r_mtp]
    b_s0 = _load("s_base_2023_s0")
    b_2x = _load("s_base_2023_2x")
    b_4x = _load("s_base_2023_4x")
    v1_drop = _load("s_v1_dropin_100")
    base_curve = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (b_s0, b_2x, b_4x) if r]

    print("\n## Scale S 3D-Grow (Width x Depth x Sampled Vocab) vs v2, v1 & 2023 Baselines")
    print("| Run | FLOPs | Tokens Seen | mean5 bpb | web | edu | wiki | code | stories | Curve Mult vs Base | Train (s) | VRAM (MB) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    refs = [r for r in (b_s0, v1_drop, b_4x, r_v2) if r]
    for r in refs + all_3d:
        vb = r["val_bpb"]
        _, cd = interp_against_base_curve(r["cfg"]["flops"], r["mean_5dom_bpb"], base_curve)
        print(
            f"| `{r['cfg']['name']}` | {r['cfg']['flops']:.2e} | {r['tokens_seen']/1e6:.2f}M | {r['mean_5dom_bpb']:.4f} | "
            f"{vb['web']:.4f} | {vb['edu']:.4f} | {vb['wiki']:.4f} | {vb['code']:.4f} | {vb['stories']:.4f} | "
            f"{cd} | {r['train_seconds']:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    return all_3d


def _v3_3d_cfg(
    name: str,
    mc,
    flops: float,
    stages: list[tuple[float, int, int, int]],
    corpus: str = "edu_mix",
    anneal_corpus: str = "anneal_mix",
    seed: int = 0,
    micro_tokens: int = 2048,
    head_mode: str = "grad_70",
    save_ckpt: bool = False,
) -> TrainCfg:
    cfg = _v2_cfg(
        name=name,
        target_mc=mc,
        flops=flops,
        mode="hadamard_zero",
        stages=stages,
        corpus=corpus,
        anneal_corpus=anneal_corpus,
        seed=seed,
        micro_tokens=micro_tokens,
        save_ckpt=save_ckpt,
    )
    cfg.v3_head_mode = head_mode
    return cfg


def phase_s_v3_sweep(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    mc = _scale_s_mc()
    df70 = [(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)]

    print(f"\n=== PHASE S_V3_SWEEP: Seed 1 & 1/16x..1x Sweeps (F_S={f_s:.2e}, grad_70) ===", flush=True)
    r_grad = _load("s_v3_3d_grad") or run_train(
        _v3_3d_cfg("s_v3_3d_grad", mc, f_s, df70, save_ckpt=True), force=force
    )
    runs_out = [r_grad]
    runs_out.append(run_train(_v3_3d_cfg("s_v3_grad_s1", mc, f_s, df70, seed=1, save_ckpt=True), force=force))

    for tag, frac, sc in [("050", 0.50, False), ("025", 0.25, True), ("0125", 0.125, True), ("00625", 0.0625, False)]:
        runs_out.append(run_train(_v3_3d_cfg(f"s_v3_full_{tag}", mc, frac * f_s, df70, save_ckpt=sc), force=force))

    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs_out.append(
            run_train(
                _v3_3d_cfg(
                    f"s_v3_self_{tag}", mc, frac * f_s, df70,
                    corpus="self_curated_web", anneal_corpus="", save_ckpt=sc,
                ),
                force=force,
            )
        )

    b_s0 = _load("s_base_2023_s0")
    v1_drop = _load("s_v1_dropin_100")
    v2_r = _load("s_v2_df_70")
    full_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v3_full_00625", "s_v3_full_0125", "s_v3_full_025", "s_v3_full_050", "s_v3_3d_grad")) if r]
    self_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v3_self_00625", "s_v3_self_0125", "s_v3_self_025", "s_v3_self_050", "s_v3_self_100")) if r]
    if b_s0 and v1_drop and v2_r:
        _, mf_b = interp_iso_mult(f_s, b_s0["mean_5dom_bpb"], full_pts)
        _, mf_1 = interp_iso_mult(f_s, v1_drop["mean_5dom_bpb"], full_pts)
        _, mf_2 = interp_iso_mult(f_s, v2_r["mean_5dom_bpb"], full_pts)
        _, ms_b = interp_iso_mult(f_s, b_s0["mean_5dom_bpb"], self_pts)
        _, ms_1 = interp_iso_mult(f_s, v1_drop["mean_5dom_bpb"], self_pts)
        _, ms_2 = interp_iso_mult(f_s, v2_r["mean_5dom_bpb"], self_pts)
        print(f"\nScale S v3 (3D-Grow) Iso-Quality FLOP Multipliers:")
        print(f"  v3_full: vs Base_2023={mf_b} | vs v1={mf_1} | vs v2={mf_2}")
        print(f"  v3_self: vs Base_2023={ms_b} | vs v1={ms_1} | vs v2={ms_2}")
    return runs_out


def phase_m_v3(force: bool = False) -> list[dict]:
    f_m = 1.0e15
    mc = _scale_m_mc()
    stages = [(0.40, 192, 4, 3), (0.70, 192, 8, 3), (1.0, 384, 8, 6)]
    print(f"\n=== PHASE M_V3: d=384, L=8, F_M={f_m:.2e} (3D-Grow grad_70) ===", flush=True)
    runs_out = []
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, True), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs_out.append(
            run_train(_v3_3d_cfg(f"m_v3_full_{tag}", mc, frac * f_m, stages, micro_tokens=2048, save_ckpt=sc), force=force)
        )
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs_out.append(
            run_train(
                _v3_3d_cfg(
                    f"m_v3_self_{tag}", mc, frac * f_m, stages,
                    corpus="self_curated_web", anneal_corpus="", micro_tokens=2048, save_ckpt=sc,
                ),
                force=force,
            )
        )
    return runs_out


def phase_l_v3(force: bool = False) -> list[dict]:
    f_l = 2.0e15
    mc = _scale_l_mc()
    stages = [(0.40, 256, 4, 4), (0.70, 256, 8, 4), (1.0, 512, 8, 8)]
    print(f"\n=== PHASE L_V3: d=512, L=8, F_L={f_l:.2e} (3D-Grow grad_70) ===", flush=True)
    runs_out = []
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, True), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs_out.append(
            run_train(_v3_3d_cfg(f"l_v3_full_{tag}", mc, frac * f_l, stages, micro_tokens=1024, save_ckpt=sc), force=force)
        )
    for tag, frac, sc in [("100", 1.0, True), ("050", 0.50, False), ("025", 0.25, False), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs_out.append(
            run_train(
                _v3_3d_cfg(
                    f"l_v3_self_{tag}", mc, frac * f_l, stages,
                    corpus="self_curated_web", anneal_corpus="", micro_tokens=1024, save_ckpt=sc,
                ),
                force=force,
            )
        )
    return runs_out


def _plot_v3_curves() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), dpi=150)

    b_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_base_2023_s0", "s_base_2023_2x", "s_base_2023_4x")) if r]
    v1_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v1_dropin_{t}") for t in ("015", "025", "035", "050", "100")) if r]
    v2_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v2_full_010", "s_v2_full_015", "s_v2_full_025", "s_v2_full_050", "s_v2_df_70")) if r]
    v3s_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v3_self_{t}") for t in ("00625", "0125", "025", "050", "100")) if r]
    v3f_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v3_full_00625", "s_v3_full_0125", "s_v3_full_025", "s_v3_full_050", "s_v3_3d_grad")) if r]

    if b_pts:
        ax1.plot([p[0] for p in b_pts], [p[1] for p in b_pts], "o-", lw=2, label="Baseline 2023 (AdamW+Cosine)")
        ax1.axhline(b_pts[0][1], color="gray", ls=":", lw=1.1, label=f"1x Base ({b_pts[0][1]:.3f} bpb)")
    if v1_pts:
        ax1.plot([p[0] for p in v1_pts], [p[1] for p in v1_pts], "s--", lw=1.8, label="OpenFrugal v1 (Drop-In)")
    if v2_pts:
        ax1.plot([p[0] for p in v2_pts], [p[1] for p in v2_pts], "^-.", lw=2.0, label="OpenFrugal v2 (2D-Grow)")
    if v3s_pts:
        ax1.plot([p[0] for p in v3s_pts], [p[1] for p in v3s_pts], "d--", lw=1.9, label="OpenFrugal v3 (3D-Grow, Self)")
    if v3f_pts:
        ax1.plot([p[0] for p in v3f_pts], [p[1] for p in v3f_pts], "*-", ms=8, lw=2.4, label="OpenFrugal v3 (3D-Grow, Full)")

    ax1.set_xscale("log")
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean Bits-per-Byte (lower = better)")
    ax1.set_title("Scale S (8.91M): 3D-Grow vs v2, v1 & 2023 Baseline")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    scales, mv1, mv2, mv3s, mv3f = [], [], [], [], []
    defs = [
        ("Scale S\n(8.91M)", "s_base_2023_s0",
         [f"s_v1_dropin_{t}" for t in ("015", "025", "035", "050", "100")],
         ["s_v2_full_010", "s_v2_full_015", "s_v2_full_025", "s_v2_full_050", "s_v2_df_70"],
         [f"s_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")],
         ["s_v3_full_00625", "s_v3_full_0125", "s_v3_full_025", "s_v3_full_050", "s_v3_3d_grad"]),
        ("Scale M\n(20.45M)", "m_base_2023",
         [f"m_v1_full_{t}" for t in ("0125", "025", "050", "100")],
         [f"m_v2_full_{t}" for t in ("0125", "025", "050", "100")],
         [f"m_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")],
         [f"m_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")]),
        ("Scale L\n(33.55M)", "l_base_2023",
         [f"l_v1_full_{t}" for t in ("0125", "025", "050", "100")],
         ["l_v2_full_0125", "l_v2_full_025", "l_v2_full_050", "l_v2_df_100"],
         [f"l_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")],
         [f"l_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")]),
    ]
    for lbl, bref, n1, n2, n3s, n3f in defs:
        br = _load(bref)
        if not br:
            continue
        f_ref, tb = br["cfg"]["flops"], br["mean_5dom_bpb"]
        p1 = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in n1) if r]
        p2 = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in n2) if r]
        p3s = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in n3s) if r]
        p3f = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in n3f) if r]
        if not p3f:
            continue
        scales.append(lbl)
        mv1.append(interp_iso_mult(f_ref, tb, p1)[0] or 0.0)
        mv2.append(interp_iso_mult(f_ref, tb, p2)[0] or 0.0)
        mv3s.append(interp_iso_mult(f_ref, tb, p3s)[0] or 0.0)
        mv3f.append(interp_iso_mult(f_ref, tb, p3f)[0] or 0.0)

    if scales:
        x = np.arange(len(scales))
        w = 0.20
        ax2.bar(x - 1.5 * w, mv1, width=w, label="v1 (Drop-In)")
        ax2.bar(x - 0.5 * w, mv2, width=w, label="v2 (2D-Grow)")
        ax2.bar(x + 0.5 * w, mv3s, width=w, label="v3 (3D-Grow, Self)")
        ax2.bar(x + 1.5 * w, mv3f, width=w, label="v3 (3D-Grow, Full)")
        for i, (a, b, c, d) in enumerate(zip(mv1, mv2, mv3s, mv3f)):
            ax2.text(i - 1.5 * w, a + 0.15, f"{a:.1f}x", ha="center", fontsize=7)
            ax2.text(i - 0.5 * w, b + 0.15, f"{b:.1f}x", ha="center", fontsize=7)
            ax2.text(i + 0.5 * w, c + 0.15, f"{c:.1f}x", ha="center", fontsize=7)
            ax2.text(i + 1.5 * w, d + 0.15, f"{d:.1f}x", ha="center", fontsize=7)
        ax2.set_xticks(x)
        ax2.set_xticklabels(scales)
        ax2.set_ylabel("Iso-Quality FLOP Multiplier vs 2023 Base")
        ax2.set_title("Multi-Scale Compute Savings: v1 -> v2 -> v3 (3D-Grow)")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v3_scaling_curves.png"))
    plt.close(fig)


def phase_eval_v3(force: bool = False) -> None:
    print("\n=== PHASE EVAL_V3: Full 5-Domain TOST + Zero-Shot + Robustness + Parity ===", flush=True)
    groups = [
        (
            "s_base_2023_s0",
            [
                "s_v3_3d_grad", "s_v3_grad_s1", "s_v3_self_100", "s_v3_full_025", "s_v3_full_0125",
                "s_v3_3d_k1024", "s_v3_3d_k512", "s_v3_3d_to80", "s_v3_3d_modmlp65", "s_v3_3d_fastmtp",
            ],
        ),
        ("m_base_2023", ["m_v3_full_100", "m_v3_self_100", "m_v3_full_025"]),
        ("l_base_2023", ["l_v3_full_100", "l_v3_self_100", "l_v3_full_025"]),
    ]
    for ref_name, names in groups:
        if not os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{ref_name}.pt")):
            continue
        ref_res = evaluate_checkpoint(ref_name, ref_chunks=None, force=force)
        ref_chunks = ref_res["domain_chunks"]
        for n in names:
            if os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{n}.pt")):
                evaluate_checkpoint(n, ref_chunks=ref_chunks, force=force)

    _plot_v3_curves()

    print("\n## Master Multi-Scale Comparison: Baseline 2023 vs v1 vs v2 (2D-Grow) vs v3 (3D-Grow)")
    print("| Scale | Variant / Checkpoint | mean5 bpb | vs 2023 Base | vs v1 | vs v2 | Train (s) | ARC-Easy | HellaSwag | LAMBADA ppl | TOST | Inf VRAM |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")

    defs = [
        ("Scale S (8.91M)", "s_base_2023_s0", "s_v1_dropin_100", "s_v2_df_70",
         [("v1_dropin", "s_v1_dropin_100", [f"s_v1_dropin_{t}" for t in ("015", "025", "035", "050", "100")]),
          ("v2_full", "s_v2_df_70", ["s_v2_full_010", "s_v2_full_015", "s_v2_full_025", "s_v2_full_050", "s_v2_df_70"]),
          ("v3_self", "s_v3_self_100", [f"s_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")]),
          ("v3_full", "s_v3_3d_grad", ["s_v3_full_00625", "s_v3_full_0125", "s_v3_full_025", "s_v3_full_050", "s_v3_3d_grad"])]),
        ("Scale M (20.45M)", "m_base_2023", "m_v1_full_100", "m_v2_full_100",
         [("v1_full", "m_v1_full_100", [f"m_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
          ("v2_full", "m_v2_full_100", [f"m_v2_full_{t}" for t in ("0125", "025", "050", "100")]),
          ("v3_self", "m_v3_self_100", [f"m_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")]),
          ("v3_full", "m_v3_full_100", [f"m_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")])]),
        ("Scale L (33.55M)", "l_base_2023", "l_v1_full_100", "l_v2_df_100",
         [("v1_full", "l_v1_full_100", [f"l_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
          ("v2_full", "l_v2_df_100", ["l_v2_full_0125", "l_v2_full_025", "l_v2_full_050", "l_v2_df_100"]),
          ("v3_self", "l_v3_self_100", [f"l_v3_self_{t}" for t in ("00625", "0125", "025", "050", "100")]),
          ("v3_full", "l_v3_full_100", [f"l_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")])]),
    ]
    for slbl, bref, v1ref, v2ref, rows in defs:
        br, r1, r2 = _load(bref), _load(v1ref), _load(v2ref)
        if not br or not r1 or not r2:
            continue
        f_ref = br["cfg"]["flops"]
        tb, t1, t2 = br["mean_5dom_bpb"], r1["mean_5dom_bpb"], r2["mean_5dom_bpb"]
        bev = _load_eval(bref)
        b_ds = bev["downstream"] if bev else {}
        b_inf = bev["inference"] if bev else {}
        print(
            f"| {slbl} | `base_2023` | {tb:.4f} | 1.00x | - | - | {br['train_seconds']:.1f} | "
            f"{b_ds.get('arc_easy_acc', 0)*100:.1f}% | {b_ds.get('hellaswag_acc', 0)*100:.1f}% | {b_ds.get('lambada_ppl', 0):.1f} | "
            f"ref | {b_inf.get('infer_peak_vram_mb', 0):.0f}MB |"
        )
        for lbl, cnm, curve_nms in rows:
            cr = _load(cnm)
            if not cr:
                continue
            pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in curve_nms) if r]
            _, mb = interp_iso_mult(f_ref, tb, pts)
            _, m1 = interp_iso_mult(f_ref, t1, pts)
            _, m2 = interp_iso_mult(f_ref, t2, pts)
            ev = _load_eval(cnm)
            ds = ev["downstream"] if ev else {}
            inf = ev["inference"] if ev else {}
            tost = ev.get("tost_vs_ref", {}) if ev else {}
            t_str = f"{sum(1 for v in tost.values() if v['noninferior_05'])}/{len(tost)}" if tost else "-"
            print(
                f"| {slbl} | `{lbl}` | {cr['mean_5dom_bpb']:.4f} | {mb} | {m1} | {m2} | {cr['train_seconds']:.1f} | "
                f"{ds.get('arc_easy_acc', 0)*100:.1f}% | {ds.get('hellaswag_acc', 0)*100:.1f}% | {ds.get('lambada_ppl', 0):.1f} | "
                f"{t_str} | {inf.get('infer_peak_vram_mb', 0):.0f}MB |"
            )
    print(f"\nSaved v3 plot to {RESULTS_DIR}/v3_scaling_curves.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        type=str,
        default="s_v3",
        choices=["s_v3", "s_v3_3d", "s_v3_sweep", "m_v3", "l_v3", "eval_v3", "all"],
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.phase in ("s_v3", "all"):
        phase_s_v3(force=args.force)
    if args.phase in ("s_v3_3d", "all"):
        phase_s_v3_3d(force=args.force)
    if args.phase in ("s_v3_sweep", "all"):
        phase_s_v3_sweep(force=args.force)
    if args.phase in ("m_v3", "all"):
        phase_m_v3(force=args.force)
    if args.phase in ("l_v3", "all"):
        phase_l_v3(force=args.force)
    if args.phase in ("eval_v3", "all"):
        phase_eval_v3(force=args.force)


if __name__ == "__main__":
    main()
