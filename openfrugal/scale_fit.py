"""
Analyze all OpenFrugal-Dense v1 results, compute exact iso-quality FLOP
multipliers across Scales S/M/L and all 5 domains, fit power-law curves,
compute empirical overlap alpha, and save publication PNG charts.

Usage:
  python -m openfrugal.scale_fit
"""
from __future__ import annotations

import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import DATA_DIR
from .train import RESULTS_DIR, VAL_DOMAINS

EVAL_DIR = os.path.join(RESULTS_DIR, "evals")
META_FILES = {"tuned_lrs.json", "ratchet_decisions.json"}


def _load(name: str) -> dict | None:
    p = os.path.join(RESULTS_DIR, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_eval(name: str) -> dict | None:
    p = os.path.join(EVAL_DIR, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def verify_all_runs() -> None:
    files = sorted(f for f in os.listdir(RESULTS_DIR) if f.endswith(".json") and f not in META_FILES)
    bad = []
    params_by_d = {}
    for fn in files:
        with open(os.path.join(RESULTS_DIR, fn), "r", encoding="utf-8") as fh:
            d = json.load(fh)
        ok_m = d.get("state_dict_match") is True
        ok_f = all(math.isfinite(v) for v in d.get("val_bpb", {}).values()) and math.isfinite(d.get("mean_5dom_bpb", float("nan")))
        dim = d["cfg"]["model"]["d"]
        params_by_d.setdefault(dim, set()).add((d["params_total"], d["params_nonemb"]))
        if not ok_m or not ok_f:
            bad.append((fn, ok_m, ok_f))
    print(f"Verified {len(files)} run JSONs: failures={len(bad)}, params_by_width={ {k: sorted(v) for k, v in params_by_d.items()} }")
    if bad:
        raise AssertionError(f"Run verification failures: {bad}")


def interp_iso_mult(f_ref: float, target_bpb: float, pts: list[tuple[float, float]]) -> tuple[float | None, str]:
    """pts: list of (flops, bpb). Returns (mult_or_extrap, human_label)."""
    pts = sorted(pts, key=lambda x: x[0])
    if not pts:
        return None, "n/a"
    if pts[0][1] <= target_bpb:
        # Extrapolate conservatively in log-FLOP space from two lowest FLOP points
        bound = f_ref / pts[0][0]
        if len(pts) >= 2 and pts[1][1] < pts[0][1]:
            (f0, b0), (f1, b1) = pts[0], pts[1]
            slope = (b1 - b0) / (math.log(f1) - math.log(f0))
            log_f_extrap = math.log(f0) + (target_bpb - b0) / slope
            ext = f_ref / math.exp(log_f_extrap)
            ext = min(ext, bound * 3.0)
            return ext, f">{bound:.1f}x (extrap ~{ext:.1f}x)"
        return bound, f">{bound:.1f}x"
    if pts[-1][1] > target_bpb:
        return None, f"<1.0x (best {pts[-1][1]:.4f} > {target_bpb:.4f})"
    for (f0, b0), (f1, b1) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            val = f_ref / math.exp(log_f)
            return val, f"{val:.2f}x"
    return None, "n/a"


def interp_against_base_curve(treat_flops: float, treat_bpb: float, base_pts: list[tuple[float, float]]) -> tuple[float | None, str]:
    """Compare a treatment point (f, bpb) against a multi-point baseline curve (1x, 2x, 4x)."""
    pts = sorted(base_pts, key=lambda x: x[0])
    if len(pts) < 2:
        return None, "n/a"
    if treat_bpb <= pts[-1][1]:
        # Extrapolate baseline curve beyond 4x
        (f0, b0), (f1, b1) = pts[-2], pts[-1]
        if b1 < b0:
            slope = (b1 - b0) / (math.log(f1) - math.log(f0))
            log_f_eq = math.log(f1) + (treat_bpb - b1) / slope
            mult = math.exp(log_f_eq) / treat_flops
            return mult, f">{pts[-1][0]/treat_flops:.1f}x (curve-fit ~{mult:.1f}x)"
        return pts[-1][0] / treat_flops, f">{pts[-1][0]/treat_flops:.1f}x"
    for (f0, b0), (f1, b1) in zip(pts[:-1], pts[1:]):
        if b0 >= treat_bpb >= b1 and b0 != b1:
            t = (b0 - treat_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            mult = math.exp(log_f) / treat_flops
            return mult, f"{mult:.2f}x"
    return None, "<1.0x"


def fit_power_law(pts: list[tuple[float, float]]) -> tuple[float, float, float]:
    """Fit L(C) = E + A * C^(-gamma) via grid search on E + log-linear regression."""
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    best = (float("inf"), 0.0, 0.0, 0.0)
    y_min = float(ys.min())
    for e in np.linspace(0.2, y_min - 0.05, 200):
        ly = np.log(ys - e)
        lx = np.log(xs)
        slope, intercept = np.polyfit(lx, ly, 1)
        gamma = -slope
        if not (0.01 <= gamma <= 0.6):
            continue
        A = math.exp(intercept)
        pred = e + A * (xs ** (-gamma))
        mse = float(np.mean((pred - ys) ** 2))
        if mse < best[0]:
            best = (mse, float(e), float(A), float(gamma))
    return best[1], best[2], best[3]


def fit_power_law_2p(pts: list[tuple[float, float]]) -> tuple[float, float]:
    """Fit 2-parameter power law L(C) = A * C^(-gamma) in log-log space."""
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    slope, intercept = np.polyfit(np.log(xs), np.log(ys), 1)
    return float(math.exp(intercept)), float(-slope)


def plot_charts(f_s: float) -> None:
    # 1. Scaling curves (Scale S baseline curve + GELU drop-in v1_self + v1_full + M/L multipliers)
    base_names = ["s_base_2023_s0", "s_base_2023_2x", "s_base_2023_4x"]
    full_names = ["s_v1_dropin_015", "s_v1_dropin_025", "s_v1_dropin_035", "s_v1_dropin_050", "s_v1_dropin_100"]
    self_names = ["s_v1_self_gelu_025", "s_v1_self_gelu_050", "s_v1_self_gelu_100"]

    b_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in base_names) if r]
    f_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in full_names) if r]
    s_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in self_names) if r]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
    if b_pts:
        ax1.plot([p[0] for p in b_pts], [p[1] for p in b_pts], "o-", lw=2, label="Baseline 2023 (AdamW+Cosine, Raw FineWeb)")
    if s_pts:
        ax1.plot([p[0] for p in s_pts], [p[1] for p in s_pts], "s--", lw=2, label="OpenFrugal v1 (Self-Curated FineWeb, GELU)")
    if f_pts:
        ax1.plot([p[0] for p in f_pts], [p[1] for p in f_pts], "^-", lw=2.2, label="OpenFrugal v1 (Full Edu+Anneal, GELU Drop-In)")
    if b_pts:
        ax1.axhline(b_pts[0][1], color="gray", ls=":", lw=1.2, label=f"1x Baseline Quality ({b_pts[0][1]:.3f} bpb)")
    ax1.set_xscale("log")
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean Bits-per-Byte (lower = better)")
    ax1.set_title("Scale S (8.91M): Iso-Quality Compute Curves")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)

    # Panel 2: Multi-scale iso-quality FLOP multipliers (GELU Drop-In champion)
    scales = []
    mults_self = []
    mults_full = []
    for label, pfx in [("Scale S\n(8.91M)", "s"), ("Scale M\n(20.45M)", "m"), ("Scale L\n(33.55M)", "l")]:
        b_name = "s_base_2023_s0" if pfx == "s" else f"{pfx}_base_2023"
        br = _load(b_name)
        if not br:
            continue
        f_ref = br["cfg"]["flops"]
        tb = br["mean_5dom_bpb"]
        if pfx == "s":
            sr = [r for r in (_load(f"s_v1_self_gelu_{t}") for t in ("025", "050", "100")) if r]
            fr = [r for r in (_load(f"s_v1_dropin_{t}") for t in ("015", "025", "035", "050", "100")) if r]
        else:
            sr = [r for r in (_load(f"{pfx}_v1_self_{t}") for t in ("025", "050", "100")) if r]
            fr = [r for r in (_load(f"{pfx}_v1_full_{t}") for t in ("010", "0125", "020", "025", "035", "050", "100")) if r]
        ms, _ = interp_iso_mult(f_ref, tb, [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in sr])
        mf, _ = interp_iso_mult(f_ref, tb, [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in fr])
        scales.append(label)
        mults_self.append(ms or 0.0)
        mults_full.append(mf or 0.0)

    if scales:
        x = np.arange(len(scales))
        w = 0.34
        ax2.bar(x - w / 2, mults_self, width=w, label="OpenFrugal v1 (Self-Curated Web)")
        ax2.bar(x + w / 2, mults_full, width=w, label="OpenFrugal v1 (Full Edu+Anneal)")
        for i, (vs, vf) in enumerate(zip(mults_self, mults_full)):
            ax2.text(i - w / 2, vs + 0.08, f"{vs:.2f}x", ha="center", fontsize=8)
            ax2.text(i + w / 2, vf + 0.08, f"{vf:.2f}x", ha="center", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(scales)
        ax2.set_ylabel("Iso-Quality FLOP Multiplier vs. 2023 Baseline")
        ax2.set_title("Multi-Scale Compute Savings (0 Extra Final VRAM)")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "scaling_curves.png"))
    plt.close(fig)

    # 2. Ratchet ablation bar chart
    ratchet_order = [
        ("2023 Base", "s_base_2023_s0"),
        ("+WSD(GELU)", "s_r1_gelu_wsd"),
        ("+ReLU2/QKN", "s_r1_relu2_qknorm"),
        ("+SwiGLU", "s_r1_swiglu_qknorm"),
        ("+Jordan", "s_r2_jordan"),
        ("+Polar/C-Adam", "s_r2_polar"),
        ("+GrowId", "s_r3_grow_zero_id"),
        ("+SuperBPE", "s_r4_superbpe"),
        ("+RHO(raw)", "s_r5_rholoss_raw"),
        ("v1 Self(R)", "s_v1_self_100"),
        ("v1 Full(R)", "s_v1_full_100"),
        ("v1 Self(G)", "s_v1_self_gelu_100"),
        ("v1 DropIn(G)", "s_v1_dropin_100"),
    ]
    labels, mean5, webs = [], [], []
    for lbl, rname in ratchet_order:
        r = _load(rname)
        if r:
            labels.append(lbl)
            mean5.append(r["mean_5dom_bpb"])
            webs.append(r["val_bpb"]["web"])

    if labels:
        fig, ax = plt.subplots(figsize=(11, 4.5), dpi=150)
        x = np.arange(len(labels))
        ax.plot(x, mean5, "o-", lw=2, label="5-Domain Mean bpb")
        ax.plot(x, webs, "s--", lw=1.8, label="Unfiltered val_web bpb")
        for i, m in enumerate(mean5):
            ax.text(i, m + 0.015, f"{m:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel("Bits-per-Byte at Fixed FLOPs (lower = better)")
        ax.set_title("Scale S Component-by-Component Ratchet")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS_DIR, "ratchet_ablation.png"))
        plt.close(fig)


def main():
    if not os.path.exists(RESULTS_DIR):
        print("No OpenFrugal results directory found.")
        return
    verify_all_runs()

    tuned = _load("tuned_lrs")
    dec = _load("ratchet_decisions")
    if tuned:
        print(f"\nTuned LRs: adam={tuned['best_adam_lr']}, polar={tuned['best_muon_lr']}, "
              f"F_S={tuned['f_s']:.2e}, F_M={tuned['f_m']:.2e}, F_L={tuned['f_l']:.2e}")
    if dec:
        print(f"Ratchet Decisions: {dec}")

    cur_p = os.path.join(DATA_DIR, "curation_stats.json")
    if os.path.exists(cur_p):
        with open(cur_p, "r", encoding="utf-8") as fh:
            cs = json.load(fh)
        print(f"Curation: ROC-AUC={cs['classifier_val_roc_auc']:.4f}, docs/s={cs['docs_per_sec']:.0f}, "
              f"total_cpu_s={cs['total_curation_seconds']:.1f}s, dedup={cs['dedup_kept_docs']}/{cs['raw_web_train_docs']}")

    # Scale S table
    b_s0 = _load("s_base_2023_s0")
    if b_s0:
        f_s = b_s0["cfg"]["flops"]
        b_2x = _load("s_base_2023_2x")
        b_4x = _load("s_base_2023_4x")
        b_fp32 = _load("s_base_2023_fp32")
        base_curve = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (b_s0, b_2x, b_4x) if r]

        if b_fp32:
            t_fp32 = b_fp32["used_flops"] / max(1e-6, b_fp32["train_seconds"])
            t_bf16 = b_s0["used_flops"] / max(1e-6, b_s0["train_seconds"])
            print(f"\nHardware FP32 -> BF16 throughput: {t_fp32/1e12:.2f} -> {t_bf16/1e12:.2f} TFLOP/s ({t_bf16/t_fp32:.2f}x wall-clock)")

        print(f"\n## Scale S Ratchet & Baseline (8.91M total / 4.72M non-emb, F_S={f_s:.2e})")
        print("| Run | FLOPs | mean5 bpb | web | edu | wiki | code | stories | Curve Mult vs Base | Train (s) | VRAM (MB) |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        s_names = [
            "s_base_2023_s0", "s_base_2023_s1", "s_base_2023_2x", "s_base_2023_4x",
            "s_r1_gelu_wsd", "s_r1_relu2_qknorm", "s_r1_swiglu_qknorm", "s_r2_jordan", "s_r2_polar",
            "s_r3_grow_zero_id", "s_r4_superbpe", "s_r5_rholoss_raw",
            "s_v1_self_100", "s_v1_self_rholoss",
            "s_v1_full_100", "s_v1_full_s1", "s_v1_full_050", "s_v1_full_035", "s_v1_full_020", "s_v1_full_010",
            "s_v1_self_050", "s_v1_self_025",
            "s_v1_dropin_100", "s_v1_dropin_s1", "s_v1_dropin_050", "s_v1_dropin_035", "s_v1_dropin_025", "s_v1_dropin_015",
            "s_v1_self_gelu_100", "s_v1_self_gelu_050", "s_v1_self_gelu_025",
        ]
        for nm in s_names:
            r = _load(nm)
            if not r:
                continue
            vb = r["val_bpb"]
            _, c_desc = interp_against_base_curve(r["cfg"]["flops"], r["mean_5dom_bpb"], base_curve)
            print(
                f"| `{nm}` | {r['cfg']['flops']:.2e} | {r['mean_5dom_bpb']:.4f} | "
                f"{vb['web']:.4f} | {vb['edu']:.4f} | {vb['wiki']:.4f} | {vb['code']:.4f} | {vb['stories']:.4f} | "
                f"{c_desc} | {r['train_seconds']:.1f} | {r['peak_vram_mb']:.0f} |"
            )

        # Empirical overlap alpha on Scale S
        step_runs = [
            ("wsd(g)", _load("s_r1_gelu_wsd")),
            ("arch", _load("s_r1_relu2_qknorm") if dec and dec["best_mlp"] == "relu2" else _load("s_r1_swiglu_qknorm")),
            ("opt", _load("s_r2_polar") if dec and dec["best_opt"] == "polar" else _load("s_r2_jordan")),
            ("tok", _load("s_r4_superbpe") if dec and dec["best_tok"] == "super_bpe_16k" else None),
            ("selfR", _load("s_v1_self_100")),
            ("fullR", _load("s_v1_full_100")),
            ("selfG", _load("s_v1_self_gelu_100")),
            ("dropG", _load("s_v1_dropin_100")),
        ]
        print("\nRatchet marginal curve multipliers (against 1x-4x baseline curve):")
        prev_m = 1.0
        for label, rr in step_runs:
            if rr:
                mv, desc = interp_against_base_curve(rr["cfg"]["flops"], rr["mean_5dom_bpb"], base_curve)
                if mv and prev_m > 0:
                    print(f"  {label:<6}: cumulative={desc} | incremental={mv/prev_m:.2f}x")
                    prev_m = mv

        if len(base_curve) >= 3:
            e_b, a_b, g_b = fit_power_law(base_curve)
            a2_b, g2_b = fit_power_law_2p(base_curve)
            print(f"Baseline Scale-S 3p power-law: L(C) = {e_b:.3f} + {a_b:.2f} * C^(-{g_b:.3f})")
            print(f"Baseline Scale-S 2p power-law: L(C) = {a2_b:.2f} * C^(-{g2_b:.3f})")
        drop_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v1_dropin_{t}") for t in ("015", "025", "035", "050", "100")) if r]
        if len(drop_pts) >= 3:
            e_d, a_d, g_d = fit_power_law(drop_pts)
            a2_d, g2_d = fit_power_law_2p(drop_pts)
            print(f"OpenFrugal-DropIn(GELU) Scale-S 3p power-law: L(C) = {e_d:.3f} + {a_d:.2f} * C^(-{g_d:.3f})")
            print(f"OpenFrugal-DropIn(GELU) Scale-S 2p power-law: L(C) = {a2_d:.2f} * C^(-{g2_d:.3f})")
        full_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(f"s_v1_full_{t}") for t in ("010", "020", "035", "050", "100")) if r]
        if len(full_pts) >= 3:
            e_f, a_f, g_f = fit_power_law(full_pts)
            a2_f, g2_f = fit_power_law_2p(full_pts)
            print(f"OpenFrugal-ReLU2 Scale-S 3p power-law: L(C) = {e_f:.3f} + {a_f:.2f} * C^(-{g_f:.3f})")
            print(f"OpenFrugal-ReLU2 Scale-S 2p power-law: L(C) = {a2_f:.2f} * C^(-{g2_f:.3f})")

    # Multi-scale summary across S, M, L
    print("\n## Multi-Scale Iso-Quality FLOP Multipliers (vs 1.0x Baseline_2023 at each scale)")
    print("| Scale | Params (tot/non-emb) | Variant | mean5 bpb mult | val_web mult | val_edu mult | val_wiki mult | val_code mult | val_stories mult |")
    print("|---|---|---|---|---|---|---|---|---|")
    scale_rows = [
        ("Scale S (GELU)", "s_base_2023_s0", "v1_self_gelu", "s_v1_self_gelu_", ("025", "050", "100")),
        ("Scale S (GELU)", "s_base_2023_s0", "v1_dropin_full", "s_v1_dropin_", ("015", "025", "035", "050", "100")),
        ("Scale S (ReLU2+QKN)", "s_base_2023_s0", "v1_self_relu2", "s_v1_self_", ("025", "050", "100")),
        ("Scale S (ReLU2+QKN)", "s_base_2023_s0", "v1_full_relu2", "s_v1_full_", ("010", "020", "035", "050", "100")),
        ("Scale M (GELU)", "m_base_2023", "v1_self", "m_v1_self_", ("025", "050", "100")),
        ("Scale M (GELU)", "m_base_2023", "v1_full", "m_v1_full_", ("0125", "025", "050", "100")),
        ("Scale L (GELU)", "l_base_2023", "v1_self", "l_v1_self_", ("025", "050", "100")),
        ("Scale L (GELU)", "l_base_2023", "v1_full", "l_v1_full_", ("0125", "025", "050", "100")),
    ]
    for label, b_name, var, r_pfx, tags in scale_rows:
        br = _load(b_name)
        if not br:
            continue
        f_ref = br["cfg"]["flops"]
        p_tot = f"{br['params_total']/1e6:.2f}M / {br['params_nonemb']/1e6:.2f}M"
        runs = [r for r in (_load(f"{r_pfx}{t}") for t in tags) if r]
        if not runs:
            continue
        _, m_mean = interp_iso_mult(f_ref, br["mean_5dom_bpb"], [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in runs])
        dom_strs = []
        for dom in VAL_DOMAINS:
            _, dm = interp_iso_mult(f_ref, br["val_bpb"][dom], [(r["cfg"]["flops"], r["val_bpb"][dom]) for r in runs])
            dom_strs.append(dm)
        print(f"| {label} | {p_tot} | `{var}` | {m_mean} | " + " | ".join(dom_strs) + " |")

    # Downstream & Robustness & TOST summary
    if os.path.exists(EVAL_DIR):
        print("\n## Downstream Zero-Shot, TOST Non-Inferiority, & Inference Parity")
        print("| Checkpoint | mean5 | ARC-Easy | HellaSwag | LAMBADA ppl | TOST pass (of 5) | Inf MB/s | Inf VRAM (MB) |")
        print("|---|---:|---:|---:|---:|---|---:|---:|")
        for fn in sorted(os.listdir(EVAL_DIR)):
            if not fn.endswith(".json"):
                continue
            ev = _load_eval(fn[:-5])
            if not ev or "downstream" not in ev:
                continue
            ds = ev["downstream"]
            inf = ev["inference"]
            tost = ev.get("tost_vs_ref", {})
            t_str = f"{sum(1 for v in tost.values() if v['noninferior_05'])}/{len(tost)}" if tost else "ref"
            print(
                f"| `{ev['name']}` | {ev['mean_5dom_bpb']:.4f} | {ds['arc_easy_acc']*100:.1f}% | "
                f"{ds['hellaswag_acc']*100:.1f}% | {ds['lambada_ppl']:.1f} | {t_str} | "
                f"{inf['infer_mb_per_s']:.2f} | {inf['infer_peak_vram_mb']:.0f} |"
            )

    if b_s0:
        plot_charts(b_s0["cfg"]["flops"])
        print(f"\nSaved plots to {RESULTS_DIR}/scaling_curves.png and ratchet_ablation.png")


if __name__ == "__main__":
    main()
