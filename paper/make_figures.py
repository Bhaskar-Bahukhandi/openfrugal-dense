"""
Generate publication-quality vector PDF + 300-DPI PNG figures in `paper/figures/`
directly from verified run & eval JSON artifacts in `results/openfrugal/`.

Usage:
  python paper/make_figures.py
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator, NullFormatter
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from openfrugal.scale_fit import _load, interp_iso_mult
from openfrugal.train import RESULTS_DIR

FIG_DIR = os.path.join(ROOT, "paper", "figures")


def _save_fig(fig: plt.Figure, stem: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png", flush=True)


def make_fig1_multiscale() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.3))

    # Panel A: Iso-Quality BF16 FLOP Savings across S, M, L, XL (v1 -> v2 -> v3 -> v4)
    def _mult(bref: str, names: list[str]) -> float:
        br = _load(bref)
        pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in names) if r]
        m, _ = interp_iso_mult(br["cfg"]["flops"], br["mean_5dom_bpb"], pts)
        return float(m or 0.0)

    scales = ["Scale S\n(8.91M)", "Scale M\n(20.45M)", "Scale L\n(33.55M)", "Scale XL\n(125.83M)"]
    m_v1 = [
        _mult("s_base_2023_s0", [f"s_v1_dropin_{t}" for t in ("015", "025", "035", "050", "100")]),
        _mult("m_base_2023", [f"m_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
        _mult("l_base_2023", [f"l_v1_full_{t}" for t in ("0125", "025", "050", "100")]),
        np.nan,
    ]
    m_v2 = [
        _mult("s_base_2023_s0", ["s_v2_full_010", "s_v2_full_015", "s_v2_full_025", "s_v2_full_050", "s_v2_df_70"]),
        _mult("m_base_2023", [f"m_v2_full_{t}" for t in ("0125", "025", "050", "100")]),
        _mult("l_base_2023", ["l_v2_full_0125", "l_v2_full_025", "l_v2_full_050", "l_v2_df_100"]),
        np.nan,
    ]
    m_v3 = [
        _mult("s_base_2023_s0", ["s_v3_full_00625", "s_v3_full_0125", "s_v3_full_025", "s_v3_full_050", "s_v3_3d_grad"]),
        _mult("m_base_2023", [f"m_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")]),
        _mult("l_base_2023", [f"l_v3_full_{t}" for t in ("00625", "0125", "025", "050", "100")]),
        np.nan,
    ]
    m_v4 = [
        _mult("s_base_2023_s0", ["s_v4_full_00625", "s_v4_bf16sr_int8"]),
        np.nan,
        _mult("l_base_2023", ["l_v4_full_00625", "l_v4_full_0125", "l_v4_full_100"]),
        _mult("xl_base_2023", ["xl_v4_full_00625", "xl_v4_full_0125", "xl_v4_full_025", "xl_v4_full_100"]),
    ]

    x = np.arange(len(scales))
    w = 0.20
    bars = [
        (x - 1.5 * w, m_v1, "v1 (Drop-In)", "#4c72b0"),
        (x - 0.5 * w, m_v2, "v2 (2D-Grow)", "#dd8452"),
        (x + 0.5 * w, m_v3, "v3 (3D-Grow)", "#55a868"),
        (x + 1.5 * w, m_v4, "v4 (VRAM-Frugal 3D)", "#c44e52"),
    ]
    for pos, vals, lbl, col in bars:
        mask = ~np.isnan(vals)
        ax1.bar(pos[mask], np.array(vals)[mask], width=w, label=lbl, color=col)
        for xi, vi in zip(pos[mask], np.array(vals)[mask]):
            dy = 0.65 if (lbl.startswith("v4") and abs(vi - 13.4) < 0.5) else 0.25
            ax1.text(xi, vi + dy, f"{vi:.1f}x", ha="center", va="bottom", fontsize=6.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels(scales)
    ax1.set_ylabel("Iso-Quality BF16 FLOP Savings vs 2023 Base")
    ax1.set_title("(a) Compute Multiplier Across Generations & Scales")
    ax1.set_ylim(0, 22.2)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper left", ncol=2)

    # Panel B: v4 Iso-Quality BF16 FLOP vs Real BF16 Wall-Clock Speedup (S, L, XL)
    s_b = _load("s_base_2023_s0")
    l_b = _load("l_base_2023")
    x_b = _load("xl_base_2023")
    v4_scales = ["Scale S\n(8.91M, self)", "Scale L\n(33.55M)", "Scale XL\n(125.83M)"]
    flop_v4 = [
        _mult("s_base_2023_s0", ["s_v4_self_00625"]),
        m_v4[2],
        m_v4[3],
    ]
    wall_v4 = [
        s_b["train_seconds"] / _load("s_v4_self_00625")["train_seconds"],
        l_b["train_seconds"] / _load("l_v4_full_0125")["train_seconds"],
        x_b["train_seconds"] / _load("xl_v4_full_00625")["train_seconds"],
    ]
    x2 = np.arange(len(v4_scales))
    w2 = 0.34
    ax2.bar(x2 - w2 / 2, flop_v4, width=w2, label="Iso-Quality BF16 FLOP Savings", color="#4c72b0")
    ax2.bar(x2 + w2 / 2, wall_v4, width=w2, label="Measured BF16 Wall-Clock Speedup", color="#dd8452")
    for i, (fm, wm) in enumerate(zip(flop_v4, wall_v4)):
        lbl_f = ">16.0x" if i == 0 else (f"~{fm:.1f}x" if i == 2 else f"{fm:.1f}x")
        ax2.text(i - w2 / 2, fm + 0.3, lbl_f, ha="center", va="bottom", fontsize=8)
        ax2.text(i + w2 / 2, wm + 0.3, f"{wm:.2f}x", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(v4_scales)
    ax2.set_ylabel("Speedup / Compute Multiplier vs 2023 Base")
    ax2.set_title("(b) v4 FLOP Savings vs Single-GPU Wall-Clock (RTX 2050)")
    ax2.set_ylim(0, 21.5)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig1_multiscale_compute")


def make_fig2_vram_ceiling() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    with open(os.path.join(RESULTS_DIR, "evals", "v4_vram_probe.json"), "r", encoding="utf-8") as fh:
        probe = json.load(fh)
    cfgs = probe["configs"]
    rows = probe["rows"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    styles = [
        ("base_2023", "o-", "2023 Base (FP32 AdamW)", "#1f77b4"),
        ("v3_stage2", "s--", "v3 Stage 2 (FP32 PolarNorMuon)", "#ff7f0e"),
        ("v4_pure_gpu", "^-", "v4 Pure GPU (BF16-SR+8bit+CCE+Ckpt)", "#2ca02c"),
        ("v4_cpu_offload", "*-", "v4 + Pinned CPU 8-bit Offload", "#d62728"),
    ]
    for mode, fmt, lbl, col in styles:
        xs, ys, ms = [], [], []
        for c in cfgs:
            ent = rows.get(c["label"], {}).get(mode, {})
            if ent.get("status") == "ok":
                xs.append(c["params_total"] / 1e6)
                ys.append(ent["peak_vram_mb"] / 1000.0)
                ms.append(ent["ms_per_step"] / 1000.0)
        ax1.plot(xs, ys, fmt, lw=2.0, ms=6.5, color=col, label=lbl)
        ax2.plot(xs, ms, fmt, lw=2.0, ms=6.5, color=col, label=lbl)

    ax1.axhline(4.29, color="crimson", ls=":", lw=1.6, label="RTX 2050 Physical VRAM (4.29 GB)")
    ax1.annotate("base_2023 OOM\nat 650M", xy=(520.09, 10.35), xytext=(555, 9.5),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=7.8, color="#1f77b4")
    ax1.set_xlim(0, 695)
    ax1.set_xlabel("Model Parameters (Millions)")
    ax1.set_ylabel("Peak Training VRAM (GB)")
    ax1.set_title("(a) Training Memory Ceiling (33.55M to 650.12M)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.3, loc="upper left")

    ax2.set_yscale("log")
    ax2.set_xlabel("Model Parameters (Millions)")
    ax2.set_ylabel("Seconds per Step (log scale, seq=512)")
    ax2.set_title("(b) Step Latency: Avoiding Shared-Memory Spill")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.3, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig2_vram_ceiling")


def make_fig3_chinchilla() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

    b100 = _load("ch_base_2023_100")
    v1_100 = _load("ch_v1_full_100")
    v4_100 = _load("ch_v4_win_100")
    win_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v4_win_00625", "ch_v4_win_0125", "ch_v4_win_025", "ch_v4_grad70_050", "ch_v4_win_100"))
        if r
    ]
    raw_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("ch_v4_raw_025", "ch_v4_raw_050")) if r]

    ax1.plot([p[0] for p in win_pts], [p[1] for p in win_pts], "o-", lw=2.2, ms=6.5, label="OpenFrugal v4 (Curated)")
    ax1.plot([p[0] for p in raw_pts], [p[1] for p in raw_pts], "s--", lw=2.0, ms=6, label="OpenFrugal v4 (Pure Algo on Raw Web)")
    ax1.scatter([b100["cfg"]["flops"]], [b100["mean_5dom_bpb"]], s=95, marker="X", color="#d62728", zorder=5,
                label=f"Base 2023 1x ({b100['mean_5dom_bpb']:.4f})")
    ax1.scatter([v1_100["cfg"]["flops"]], [v1_100["mean_5dom_bpb"]], s=85, marker="D", color="#9467bd", zorder=5,
                label=f"v1 Full 1x ({v1_100['mean_5dom_bpb']:.4f})")
    ax1.axhline(b100["mean_5dom_bpb"], color="#d62728", ls=":", lw=1.1)
    ax1.axhline(v1_100["mean_5dom_bpb"], color="#9467bd", ls=":", lw=1.1)
    for lbl, nm, col in [("early_40 (0.5x)", "ch_v4_early40_050", "#ff7f0e"), ("early_25 (0.5x)", "ch_v4_early25_050", "#2ca02c")]:
        rr = _load(nm)
        ax1.scatter([rr["cfg"]["flops"]], [rr["mean_5dom_bpb"]], s=55, color=col, label=f"{lbl}: {rr['mean_5dom_bpb']:.4f}")
    ax1.set_xscale("log")
    ax1.xaxis.set_major_locator(FixedLocator([3.5e14, 7.0e14, 1.4e15, 2.8e15, 5.6e15]))
    ax1.xaxis.set_major_formatter(FixedFormatter(["3.5e14", "7.0e14", "1.4e15", "2.8e15", "5.6e15"]))
    ax1.xaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean BPB (lower = better)")
    ax1.set_title("(a) Scale S at Chinchilla 20.4D (F_C = 5.60e15 FLOPs)")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.3, loc="upper right")

    # Panel B: Per-domain delta bpb vs ch_base_2023_100 at 20.4D (revealing anneal_mix domain shift)
    doms = ["web", "edu", "wiki", "code", "stories"]
    d_v1 = [v1_100["val_bpb"][d] - b100["val_bpb"][d] for d in doms]
    d_v4 = [v4_100["val_bpb"][d] - b100["val_bpb"][d] for d in doms]
    x = np.arange(len(doms))
    w = 0.35
    ax2.bar(x - w / 2, d_v1, width=w, label="ch_v1_full_100 - ch_base", color="#9467bd")
    ax2.bar(x + w / 2, d_v4, width=w, label="ch_v4_win_100 - ch_base (34,170 steps)", color="#2ca02c")
    ax2.axhline(0.0, color="black", lw=1.0)
    for i, (a, b) in enumerate(zip(d_v1, d_v4)):
        ax2.text(i - w / 2, a + (0.005 if a >= 0 else -0.012), f"{a:+.3f}", ha="center", fontsize=7.2)
        ax2.text(i + w / 2, b + (0.005 if b >= 0 else -0.012), f"{b:+.3f}", ha="center", fontsize=7.2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Web", "Edu", "Wiki", "Code", "Stories"])
    ax2.set_ylabel("Delta BPB vs ch_base_2023_100 (negative = better)")
    ax2.set_title("(b) 20.4D Domain-Shift Tax: anneal_mix vs raw_web")
    ax2.set_ylim(-0.145, 0.165)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.6, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig3_chinchilla_horizon")


def make_fig4_ablations() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel A: Complete v0 -> v4 progression at Scale S (F_S = 3.50e14) + v4 precision check
    prog = [
        ("2023 Base", "s_base_2023_s0", "#7f7f7f"),
        ("WSD+GELU", "s_r1_gelu_wsd", "#8c564b"),
        ("+Polar/SLW", "s_r2_polar", "#e377c2"),
        ("+GrowZId", "s_r3_grow_zero_id", "#bcbd22"),
        ("v1 DropIn", "s_v1_dropin_100", "#4c72b0"),
        ("v2 2D-Grow", "s_v2_df_70", "#dd8452"),
        ("v3 3D-Grow", "s_v3_3d_grad", "#55a868"),
        ("v4 INT8-Opt", "s_v4_int8_opt", "#17becf"),
        ("v4 BF16-SR", "s_v4_bf16sr_int8", "#c44e52"),
        ("v4 No-SR", "s_v4_bf16rtn_int8", "#d62728"),
    ]
    vals = [_load(n)["mean_5dom_bpb"] for _, n, _ in prog]
    cols = [c for _, _, c in prog]
    labels = [l for l, _, _ in prog]
    y = np.arange(len(prog))
    ax1.barh(y, vals, color=cols, height=0.68)
    for yi, v in enumerate(vals):
        ax1.text(v + 0.015, yi, f"{v:.4f}", va="center", fontsize=7.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.2)
    ax1.invert_yaxis()
    ax1.set_xlim(1.6, 2.86)
    ax1.set_xlabel("5-Domain Mean BPB at F_S = 3.50e14 (lower = better)")
    ax1.set_title("(a) Cumulative Progression & v4 Precision Ablation")
    ax1.grid(True, axis="x", alpha=0.25)

    # Panel B: Honest Negative-Result Scoreboard (delta mean5 bpb vs corresponding reference)
    neg = [
        ("RHO-LOSS (raw_web)", _load("s_r5_rholoss_raw")["mean_5dom_bpb"] - _load("s_r3_grow_zero_id")["mean_5dom_bpb"]),
        ("MoD Block (cap=0.50)", _load("s_v3_mod_blk_50")["mean_5dom_bpb"] - _load("s_v2_df_70")["mean_5dom_bpb"]),
        ("SuperBPE (V=16k)", _load("s_r4_superbpe")["mean_5dom_bpb"] - _load("s_r3_grow_zero_id")["mean_5dom_bpb"]),
        ("4-Stage d/4 Pyramid", _load("s_v2_pyr4_df")["mean_5dom_bpb"] - _load("s_v2_df_70")["mean_5dom_bpb"]),
        ("Latent-JEPA (t+2,t+4)", _load("s_v3_latent_jepa")["mean_5dom_bpb"] - _load("s_v2_df_70")["mean_5dom_bpb"]),
        ("Chinchilla early_25", _load("ch_v4_early25_050")["mean_5dom_bpb"] - _load("ch_v4_grad70_050")["mean_5dom_bpb"]),
        ("Fast-MTP on 3D-Grow", _load("s_v3_3d_fastmtp")["mean_5dom_bpb"] - _load("s_v3_3d_grad")["mean_5dom_bpb"]),
        ("Goldilocks Weighting", _load("s_v3_goldilocks")["mean_5dom_bpb"] - _load("s_v2_df_70")["mean_5dom_bpb"]),
        ("MoD-MLP on 3D-Grow", _load("s_v3_3d_modmlp65")["mean_5dom_bpb"] - _load("s_v3_3d_grad")["mean_5dom_bpb"]),
    ]
    neg_labels = [n[0] for n in neg]
    neg_vals = [n[1] for n in neg]
    y2 = np.arange(len(neg))
    ax2.barh(y2, neg_vals, color="#d6616b", height=0.65)
    for yi, v in enumerate(neg_vals):
        ax2.text(v + 0.004, yi, f"+{v:.4f}", va="center", fontsize=7.8)
    ax2.set_yticks(y2)
    ax2.set_yticklabels(neg_labels, fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(neg_vals) * 1.22)
    ax2.set_xlabel("BPB Regression vs Reference at Equal FLOPs (positive = worse)")
    ax2.set_title("(b) Rejected Hypotheses Under Exact FLOP Accounting")
    ax2.grid(True, axis="x", alpha=0.25)

    fig.tight_layout()
    _save_fig(fig, "fig4_ablations_ratchet")


def make_fig5_v5_1b_and_chinchilla() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel A: 125.83M -> 1.417B GPU VRAM Ceiling (breaking 1.044B inside 4.29 GB)
    with open(os.path.join(RESULTS_DIR, "evals", "v5_vram_probe.json"), "r", encoding="utf-8") as fh:
        probe = json.load(fh)
    cfgs = probe["configs"]
    rows = probe["rows"]
    styles = [
        ("v4_pure_gpu", "s--", "v4 Pure GPU (8-bit Opt)", "#ff7f0e"),
        ("v4_cpu_offload", "d:", "v4 CPU Offload (8-bit)", "#8c564b"),
        ("v5_4bit_fused_gpu", "o-", "v5 Pure GPU (4-bit GRASP + Fused Bwd)", "#1f77b4"),
        ("v5_4bit_fused_cpu", "^-", "v5 CPU Offload (4-bit GRASP + Fused Bwd)", "#2ca02c"),
    ]
    for mode, fmt, lbl, col in styles:
        xs, ys = [], []
        for c in cfgs:
            ent = rows.get(c["label"], {}).get(mode, {})
            if ent.get("status") == "ok":
                xs.append(c["params_total"] / 1e6)
                ys.append(ent["peak_vram_mb"] / 1000.0)
        ax1.plot(xs, ys, fmt, lw=2.1, ms=6.2, color=col, label=lbl)

    row1b_8bit = rows.get("1.044B", {}).get("v5_8bit_fused_cpu", {})
    if row1b_8bit.get("status") == "ok":
        ax1.scatter([1044.38], [row1b_8bit["peak_vram_mb"] / 1000.0], marker="*", s=130, color="#9467bd", zorder=6,
                    label=f"v5 8-bit Fused CPU @ 1.044B ({row1b_8bit['peak_vram_mb']/1000.0:.2f} GB)")

    ax1.axhline(4.29, color="crimson", ls="--", lw=1.5, label="RTX 2050 4.29 GB Physical VRAM")
    ax1.annotate("1.044B fits on-GPU\n(3.73 GB) & offload (3.12 GB)", xy=(1044.38, 3.73), xytext=(800, 1.65),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=7.5, color="#1f77b4")
    ax1.set_xlabel("Model Parameters (Millions)")
    ax1.set_ylabel("Peak Training GPU VRAM (GB)")
    ax1.set_title("(a) OpenFrugal v5 VRAM Ceiling: 1.044B < 4.29 GB")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.0, loc="upper left")

    # Panel B: True Chinchilla 20.4D v5 Scaling Curve (F_C = 5.60e15)
    b100 = _load("ch_base_2023_100")
    v1_100 = _load("ch_v1_full_100")
    v5_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v5_win_00625", "ch_v5_win_0125", "ch_v5_bal_025", "ch_v5_win_050", "ch_v5_win_100"))
        if r
    ]
    v5_raw_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v5_raw_025", "ch_v5_raw_050", "ch_v5_raw_100"))
        if r
    ]
    v4_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v4_win_00625", "ch_v4_win_0125", "ch_v4_win_025", "ch_v4_grad70_050", "ch_v4_win_100"))
        if r
    ]
    ax2.plot([p[0] for p in v5_pts], [p[1] for p in v5_pts], "o-", color="#1f77b4", lw=2.3, ms=6.5, label="OpenFrugal v5 Balanced (1.6787)")
    ax2.plot([p[0] for p in v5_raw_pts], [p[1] for p in v5_raw_pts], "^-", color="#2ca02c", lw=2.0, ms=6.2, label="OpenFrugal v5 Raw Web (1.6989)")
    ax2.plot([p[0] for p in v4_pts], [p[1] for p in v4_pts], "s--", color="#ff7f0e", lw=1.7, ms=5.5, alpha=0.85, label="OpenFrugal v4 Curated (1.6976)")
    ax2.scatter([b100["cfg"]["flops"]], [b100["mean_5dom_bpb"]], s=100, marker="X", color="#d62728", zorder=5,
                label=f"Base 2023 1x ({b100['mean_5dom_bpb']:.4f})")
    ax2.scatter([v1_100["cfg"]["flops"]], [v1_100["mean_5dom_bpb"]], s=85, marker="D", color="#9467bd", zorder=5,
                label=f"v1 Full 1x ({v1_100['mean_5dom_bpb']:.4f})")
    ax2.axhline(b100["mean_5dom_bpb"], color="#d62728", ls=":", lw=1.1)
    ax2.set_xscale("log")
    ax2.xaxis.set_major_locator(FixedLocator([3.5e14, 7.0e14, 1.4e15, 2.8e15, 5.6e15]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["3.5e14", "7.0e14", "1.4e15", "2.8e15", "5.6e15"]))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel("Training FLOPs (log scale)")
    ax2.set_ylabel("5-Domain Mean BPB (lower = better)")
    ax2.set_title("(b) Chinchilla 20.4D Scaling (v5 Beats Base & v4)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.1, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, "fig5_v5_1b_and_chinchilla")


def make_fig6_v6_kaggle_llama_7b() -> None:
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.35))

    # Panel A: Kaggle 16GB T4 Universal Llama-3/Qwen Peak Training VRAM (0.46B -> 3.46B)
    k_vram_path = os.path.join(ROOT, "results", "kaggle_v6", "mem_3b_7b", "v6_kaggle_vram_probe.json")
    with open(k_vram_path, "r", encoding="utf-8") as fh:
        kprobe = json.load(fh)
    kcfgs = kprobe["configs"]
    krows = kprobe["rows"]
    kstyles = [
        ("base_2023", "X-", "2023 Base (FP32 AdamW)", "#d62728"),
        ("v4_pure_gpu", "s--", "v4 Pure GPU (8-bit Opt)", "#ff7f0e"),
        ("v5_8bit_fused_gpu", "d:", "v6/v5 8-bit Fused GPU", "#9467bd"),
        ("v5_4bit_fused_gpu", "o-", "v6/v5 4-bit GRASP GPU", "#1f77b4"),
        ("v5_8bit_fused_cpu", "^-", "v6/v5 8-bit Fused CPU Offload", "#2ca02c"),
    ]
    for mode, fmt, lbl, col in kstyles:
        xs, ys = [], []
        for c in kcfgs:
            ent = krows.get(c["label"], {}).get(mode, {})
            if ent.get("status") == "ok":
                xs.append(c["params_total"] / 1e9)
                ys.append(ent["peak_vram_mb"] / 1000.0)
        ax1.plot(xs, ys, fmt, lw=2.0, ms=6.0, color=col, label=lbl)

    t4_gb = kprobe["gpu_vram_mb"] / 1000.0
    ax1.axhline(t4_gb, color="crimson", ls="--", lw=1.4, label=f"Tesla T4 Ceiling ({t4_gb:.2f} GB)")
    ax1.annotate("base OOM @ 0.89B", xy=(0.46, 9.17), xytext=(0.75, 11.8),
                 arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=7.6, color="#d62728")
    ax1.annotate("v4 OOM @ 3.46B", xy=(2.77, 14.84), xytext=(1.60, 14.3),
                 arrowprops=dict(arrowstyle="->", color="#ff7f0e"), fontsize=7.6, color="#ff7f0e")
    ax1.annotate("3.46B fits @ 10.18 GB\n(1.10B fits @ 4.08 GB)", xy=(3.46, 10.18), xytext=(2.18, 2.2),
                 arrowprops=dict(arrowstyle="->", color="#2ca02c"), fontsize=7.6, color="#2ca02c")
    ax1.set_xlim(0.25, 3.70)
    ax1.set_ylim(0, 16.9)
    ax1.set_xlabel("Actual Llama-3 / Qwen Parameters (Billions)")
    ax1.set_ylabel("Peak Training GPU VRAM (GB)")
    ax1.set_title("(a) Universal Llama-3/Qwen VRAM on 16 GB Tesla T4")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=6.9, loc="upper left")

    # Panel B: Kaggle 2x T4 Llama-3/Qwen 24.98M True Chinchilla 20D (F_C = 2.00e16)
    k_ch_path = os.path.join(ROOT, "results", "kaggle_v6", "chinchilla_33m", "v6_kaggle_chinchilla_summary.json")
    with open(k_ch_path, "r", encoding="utf-8") as fh:
        kch = json.load(fh)
    runs = kch["runs"]
    b_r = runs["l_llama_base_2023_100"]
    bal_pts = [runs[n] for n in ("l_llama_v6_bal_025", "l_llama_v6_bal_050", "l_llama_v6_bal_100")]
    raw_pts = [runs[n] for n in ("l_llama_v6_raw_050", "l_llama_v6_raw_100")]

    ax2.plot([r["flops"] for r in bal_pts], [r["mean_5dom_bpb"] for r in bal_pts],
             "o-", color="#1f77b4", lw=2.3, ms=6.8, label=f"v6 Balanced (2.52x iso-m5; 1x: {bal_pts[-1]['mean_5dom_bpb']:.4f}, 4/5 NI)")
    ax2.plot([r["flops"] for r in raw_pts], [r["mean_5dom_bpb"] for r in raw_pts],
             "^-", color="#2ca02c", lw=2.1, ms=6.6, label=f"v6 Raw Web (2.15x iso-m5; 1x: {raw_pts[-1]['mean_5dom_bpb']:.4f}, 5/5 Holm NI)")
    ax2.scatter([b_r["flops"]], [b_r["mean_5dom_bpb"]], s=105, marker="X", color="#d62728", zorder=5,
                label=f"Llama-3 Base 2023 1x ({b_r['mean_5dom_bpb']:.4f})")
    ax2.axhline(b_r["mean_5dom_bpb"], color="#d62728", ls=":", lw=1.2)
    ax2.annotate("0.50x beats Base mean5\n(1.20-1.21x faster; 1-2/5 NI)", xy=(1.0e16, 1.6089), xytext=(5.4e15, 1.579),
                 arrowprops=dict(arrowstyle="->", color="#1f77b4"), fontsize=7.6, color="#1f77b4")
    ax2.set_xscale("log")
    ax2.xaxis.set_major_locator(FixedLocator([5.0e15, 1.0e16, 2.0e16]))
    ax2.xaxis.set_major_formatter(FixedFormatter(["5.0e15", "1.0e16", "2.0e16"]))
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlim(4.4e15, 2.3e16)
    ax2.set_ylim(1.560, 1.682)
    ax2.set_xlabel("Training FLOPs (log scale, F_C = 2.00e16)")
    ax2.set_ylabel("5-Domain Mean BPB (lower = better)")
    ax2.set_title("(b) Llama-3/Qwen 24.98M Chinchilla 20D (2x T4)")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=7.0, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, "fig6_v6_kaggle_llama_7b")


def main() -> None:
    make_fig1_multiscale()
    make_fig2_vram_ceiling()
    make_fig3_chinchilla()
    make_fig4_ablations()
    make_fig5_v5_1b_and_chinchilla()
    make_fig6_v6_kaggle_llama_7b()


if __name__ == "__main__":
    main()
