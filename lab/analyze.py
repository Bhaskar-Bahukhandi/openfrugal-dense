"""
Summarize and verify all experimental runs in lab/results/.

Usage:
  python lab/analyze.py
"""
from __future__ import annotations

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")


def load_opt(name: str) -> dict | None:
    p = os.path.join(RESULTS, f"{name}.json")
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def curve_crossing_mult(base_flops: float, target_bpb: float, curve: list[list[float]]) -> str:
    """First interpolated FLOP on curve where mean_bpb <= target_bpb (mid-curve is pre-cooldown!)."""
    pts = sorted(curve, key=lambda r: r[0])
    # curve entry: [used_flops, train_s, mean_bpb, p90_bpb]
    for (f0, _, b0, _), (f1, _, b1, _) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1 and f0 > 0:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            return f">{base_flops / math.exp(log_f):.2f}x*"
    if pts and pts[-1][2] <= target_bpb and pts[-1][0] > 0:
        return f">{base_flops / pts[-1][0]:.2f}x*"
    return "<1.00x"


def curve_crossing_num(base_flops: float, target_bpb: float, curve: list[list[float]]) -> float | None:
    pts = sorted(curve, key=lambda r: r[0])
    for (f0, _, b0, _), (f1, _, b1, _) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1 and f0 > 0:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            return base_flops / math.exp(log_f)
    if pts and pts[-1][2] <= target_bpb and pts[-1][0] > 0:
        return base_flops / pts[-1][0]
    return None


def interp_iso_mult(f_target: float, target_bpb: float, runs: list[dict]) -> tuple[float | None, str]:
    pts = sorted([(r["cfg"]["flops"], r["final_bpb"]) for r in runs], key=lambda x: x[0])
    if not pts:
        return None, "n/a"
    if pts[0][1] <= target_bpb:
        val = f_target / pts[0][0]
        return val, f">{val:.2f}x (even lowest budget beat baseline)"
    if pts[-1][1] > target_bpb:
        return None, f"<1.00x (did not match baseline at {pts[-1][0]:.2e})"
    for (f0, b0), (f1, b1) in zip(pts[:-1], pts[1:]):
        if b0 >= target_bpb >= b1 and b0 != b1:
            t = (b0 - target_bpb) / (b0 - b1)
            log_f = math.log(f0) + t * (math.log(f1) - math.log(f0))
            val = f_target / math.exp(log_f)
            return val, f"{val:.2f}x"
    return None, "n/a"


def verify_all() -> None:
    meta_files = {"tuned_lrs.json", "winners.json", "formula_winners.json", "bpe_vs_superbpe.json"}
    files = sorted(f for f in os.listdir(RESULTS) if f.endswith(".json") and f not in meta_files)
    bad = []
    params_by_d = {}
    for fn in files:
        with open(os.path.join(RESULTS, fn), "r", encoding="utf-8") as fh:
            d = json.load(fh)
        ok_match = d.get("state_dict_match") is True
        ok_fin = math.isfinite(d.get("final_bpb", float("nan"))) and math.isfinite(d.get("final_p90_bpb", float("nan")))
        dim = d["cfg"]["model"]["d"]
        params_by_d.setdefault(dim, set()).add(d["params_nonemb"])
        if not ok_match or not ok_fin:
            bad.append((fn, ok_match, ok_fin))
    print(f"Verified {len(files)} run JSONs: failures={len(bad)}, params_by_width={ {k: sorted(v) for k, v in params_by_d.items()} }")
    if bad:
        print("FAILURES:", bad)


def main():
    if not os.path.exists(RESULTS):
        print("No results directory found.")
        return
    verify_all()

    # Stage 1
    tuned = load_opt("tuned_lrs")
    if tuned:
        print("\n## Stage 1: Fair LR Sweep (F=1.0e14)")
        print("| Run | Optimizer | LR | Final bpb | Final p90 | Train (s) |")
        print("|---|---|---:|---:|---:|---:|")
        for name in ("s1_adam_1e3", "s1_adam_3e3", "s1_adam_6e3", "s1_adam_1e2", "s1_muon_015", "s1_muon_030"):
            r = load_opt(name)
            if r:
                opt = r["cfg"]["optimizer"]
                lr_val = r["cfg"]["muon_lr"] if opt == "muon" else r["cfg"]["lr"]
                print(f"| `{name}` | {opt} | {lr_val:g} | {r['final_bpb']:.4f} | {r['final_p90_bpb']:.4f} | {r['train_seconds']:.1f} |")
        print(f"Chosen LRs: best_adam_lr={tuned['best_adam_lr']}, best_muon_lr={tuned['best_muon_lr']}, F2={tuned['f2']:.2e}, F4={tuned['f4']:.2e}")

    # Stage 2
    s2_base = load_opt("s2_baseline")
    if s2_base:
        f2 = s2_base["cfg"]["flops"]
        bb = s2_base["final_bpb"]
        bp90 = s2_base["final_p90_bpb"]
        rows = []
        for fn in os.listdir(RESULTS):
            if fn.startswith("s2_") and fn.endswith(".json"):
                r = load_opt(fn[:-5])
                if r:
                    rows.append(r)
        rows.sort(key=lambda r: r["final_bpb"])
        print(f"\n## Stage 2: 14-Method Controlled Screen (F={f2:.2e}, 4.72M non-emb params)")
        print("| Method | Final bpb | Delta bpb | Final p90 | Delta p90 | Curve Cross* | Train (s) | Peak VRAM (MB) | Notes |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in rows:
            m = r["cfg"]["method"]
            db = bb - r["final_bpb"]  # positive = better (lower bpb)
            dp90 = r["final_p90_bpb"] - bp90  # negative = better
            cross = "1.00x (ref)" if m == "baseline" else curve_crossing_mult(f2, bb, r["curve"])
            notes = []
            if r.get("merge_max_abs_diff") is not None:
                notes.append(f"merge_diff={r['merge_max_abs_diff']:.2e}")
            if r.get("proxy_flops_frac", 0) > 0:
                notes.append(f"proxy_flops={100*r['proxy_flops_frac']:.1f}%")
            if r.get("collapse_before_bpb") is not None:
                notes.append(f"collapse {r['collapse_before_bpb']:.3f}->{r['collapse_after_bpb']:.3f}")
            if r.get("grow_before_bpb") is not None:
                notes.append(f"grow@{r['grow_before_bpb']:.3f}")
            if r.get("patch_switch_before_bpb") is not None:
                notes.append(f"patch_sw@{r['patch_switch_before_bpb']:.3f}")
            print(
                f"| `{m}` | {r['final_bpb']:.4f} | {db:+.4f} | {r['final_p90_bpb']:.4f} | "
                f"{dp90:+.4f} | {cross} | {r['train_seconds']:.1f} | {r['peak_train_vram_mb']:.0f} | {', '.join(notes) or '-'} |"
            )
        print("*Curve Cross compares mid-training pre-cooldown curve points against baseline's post-cooldown final_bpb (conservative).")

    # Stage 3
    winners = load_opt("winners")
    s3_100 = load_opt("s3_stack_100")
    if winners and s3_100 and s2_base:
        f2 = s2_base["cfg"]["flops"]
        s3_b1 = load_opt("s3_base_seed1")
        s3_s1 = load_opt("s3_stack_seed1")
        s3_050 = load_opt("s3_stack_050")
        s3_025 = load_opt("s3_stack_025")
        s3_0125 = load_opt("s3_stack_0125")
        stack_runs = [r for r in (s3_0125, s3_025, s3_050, s3_100) if r is not None]
        base_mean = (s2_base["final_bpb"] + s3_b1["final_bpb"]) / 2 if s3_b1 else s2_base["final_bpb"]
        m_act, m_desc = interp_iso_mult(f2, s2_base["final_bpb"], stack_runs)

        print(f"\n## Stage 3: Stacking & Empirical Overlap (winners={winners['winners']})")
        print("| Run | Method | FLOPs | Seed | Final bpb | Final p90 | Train (s) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in [s2_base, s3_b1, s3_100, s3_s1, s3_050, s3_025, s3_0125]:
            if r:
                print(f"| `{r['cfg']['name']}` | `{r['cfg']['method']}` | {r['cfg']['flops']:.2e} | {r['cfg']['seed']} | {r['final_bpb']:.4f} | {r['final_p90_bpb']:.4f} | {r['train_seconds']:.1f} |")

        for top_name in ("s3_stack_top3_100", "s3_stack_top3_050"):
            tr = load_opt(top_name)
            if tr:
                print(f"| `{tr['cfg']['name']}` | `{tr['cfg']['method']}` | {tr['cfg']['flops']:.2e} | {tr['cfg']['seed']} | {tr['final_bpb']:.4f} | {tr['final_p90_bpb']:.4f} | {tr['train_seconds']:.1f} |")

        # Compute naive product from Stage-2 curve crossings of winners
        ind_mults = {}
        for m in winners["winners"]:
            rm = load_opt(f"s2_{m}")
            if rm:
                c = curve_crossing_num(f2, s2_base["final_bpb"], rm["curve"])
                if c is not None and c > 1.0:
                    ind_mults[m] = c
        naive_prod = 1.0
        for v in ind_mults.values():
            naive_prod *= v
        print(f"\nBaseline 2-seed spread: {s2_base['final_bpb']:.4f} vs {s3_b1['final_bpb']:.4f}" if s3_b1 else "")
        if s3_s1:
            print(f"Stack 2-seed spread: {s3_100['final_bpb']:.4f} vs {s3_s1['final_bpb']:.4f}")
        print(f"True post-cooldown iso-quality FLOP multiplier (full stack): {m_desc}")
        if ind_mults:
            print(f"Naive product of conservative Stage-2 curve crossings { {k: round(v, 2) for k, v in ind_mults.items()} }: {naive_prod:.2f}x")
            if m_act and m_act > 1.0 and naive_prod > 1.0:
                alpha = math.log(m_act) / math.log(naive_prod)
                print(f"Empirical overlap exponent alpha = ln({m_act:.2f}) / ln({naive_prod:.2f}) = {alpha:.2f}")

        t100 = load_opt("s3_stack_top3_100")
        t050 = load_opt("s3_stack_top3_050")
        if t100 and t050:
            mt, mtd = interp_iso_mult(f2, s2_base["final_bpb"], [t050, t100])
            print(f"Top-3 subset post-cooldown iso-quality FLOP multiplier: {mtd}")

    # Stage 4
    s4_base = load_opt("s4_base_100")
    s4_100 = load_opt("s4_stack_100")
    if s4_base and s4_100:
        f4 = s4_base["cfg"]["flops"]
        s4_050 = load_opt("s4_stack_050")
        s4_025 = load_opt("s4_stack_025")
        runs4 = [r for r in (s4_025, s4_050, s4_100) if r is not None]
        m4, m4_desc = interp_iso_mult(f4, s4_base["final_bpb"], runs4)
        print(f"\n## Stage 4: 3x Scale Transfer (d=384, L=8, 14.16M non-emb params, F4={f4:.2e})")
        print("| Run | Method | FLOPs | Final bpb | Delta vs s4_base | Final p90 | Train (s) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in [s4_base, s4_100, s4_050, s4_025]:
            if r:
                db = s4_base["final_bpb"] - r["final_bpb"]
                print(f"| `{r['cfg']['name']}` | `{r['cfg']['method']}` | {r['cfg']['flops']:.2e} | {r['final_bpb']:.4f} | {db:+.4f} | {r['final_p90_bpb']:.4f} | {r['train_seconds']:.1f} |")
        print(f"14.16M post-cooldown iso-quality FLOP multiplier: {m4_desc}")

    # Stage 5: SuperBPE
    bpe = load_opt("bpe_vs_superbpe")
    if bpe:
        rs, rsup = bpe["std_bpe"], bpe["super_bpe"]
        print(f"\n## Stage 5: SuperBPE vs Standard BPE (V={rs['vocab']}, FLOPs={bpe['flops_budget']:.2e}, state_dict_match={bpe['state_dict_match']})")
        print("| Tokenizer | Bytes/Token | Clean bpb | Double-Space bpb | Typo-Swap bpb | Upper-20% bpb | Inf MB/s |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for label, r in [("std_bpe", rs), ("super_bpe", rsup)]:
            p = r["probes_bpb"]
            print(
                f"| `{label}` | {r['bytes_per_token']:.3f} | {r['clean_bpb']:.4f} | "
                f"{p['double_space']:.4f} | {p['typo_swap']:.4f} | {p['upper_20']:.4f} | {r['infer_bytes_per_s']/1e6:.2f} |"
            )
        print(f"Token savings: {bpe['token_savings_pct']:.1f}% | Inference bytes/s speedup: {bpe['infer_bytes_speedup']:.2f}x")

    analyze_formulas()


def analyze_formulas():
    f1_names = [
        "f1_normuon_cwd",
        "f1_ns3",
        "f1_grow_smooth",
        "f1_multirate",
        "f1_mtp_drop",
        "f1_ent_reweight",
        "f1_hybrid_patch",
        "f1_moe_kd",
    ]
    f1_runs = [r for r in (load_opt(n) for n in f1_names) if r is not None]
    s3_v1 = load_opt("s3_stack_100")
    s2_base = load_opt("s2_baseline")
    if f1_runs and s3_v1:
        v1_bpb = s3_v1["final_bpb"]
        v1_p90 = s3_v1["final_p90_bpb"]
        f2 = s3_v1["cfg"]["flops"]
        f1_runs.sort(key=lambda r: r["final_bpb"])
        print(f"\n## Formula Round 1: 8 New Formulas vs v1 muon,slw (F2={f2:.2e}, v1_bpb={v1_bpb:.4f})")
        print("| Run | Method | Final bpb | Delta vs v1 | Final p90 | Delta p90 | Train (s) | VRAM (MB) | Notes |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in f1_runs:
            db = v1_bpb - r["final_bpb"]
            dp90 = r["final_p90_bpb"] - v1_p90
            notes = []
            if r.get("grow_before_bpb") is not None:
                ga = r.get("grow_after_bpb")
                notes.append(f"grow {r['grow_before_bpb']:.3f}->{ga:.3f}" if ga is not None else f"grow@{r['grow_before_bpb']:.3f}")
            if r.get("mtp_drop_before_bpb") is not None:
                notes.append(f"mtp_drop@{r['mtp_drop_before_bpb']:.3f}")
            if r.get("patch_switch_before_bpb") is not None:
                notes.append(f"patch_sw@{r['patch_switch_before_bpb']:.3f}")
            if r.get("collapse_before_bpb") is not None:
                s = f"collapse {r['collapse_before_bpb']:.3f}->{r['collapse_after_bpb']:.3f}"
                if r.get("kd_end_bpb") is not None:
                    s += f"->kd_end@{r['kd_end_bpb']:.3f}"
                notes.append(s)
            if r.get("kd_teacher_flops_frac", 0) > 0:
                notes.append(f"kd_flops={100*r['kd_teacher_flops_frac']:.1f}%")
            print(
                f"| `{r['cfg']['name']}` | `{r['cfg']['method']}` | {r['final_bpb']:.4f} | {db:+.4f} | "
                f"{r['final_p90_bpb']:.4f} | {dp90:+.4f} | {r['train_seconds']:.1f} | {r['peak_train_vram_mb']:.0f} | {', '.join(notes) or '-'} |"
            )

    fw = load_opt("formula_winners")
    c100 = load_opt("f2_champ_100")
    if fw and c100 and s3_v1 and s2_base:
        f2 = s3_v1["cfg"]["flops"]
        cs1 = load_opt("f2_champ_seed1")
        c075 = load_opt("f2_champ_075")
        c050 = load_opt("f2_champ_050")
        c035 = load_opt("f2_champ_035")
        c025 = load_opt("f2_champ_025")
        runs2 = [r for r in (c025, c035, c050, c075, c100) if r is not None]
        _, d_adam = interp_iso_mult(f2, s2_base["final_bpb"], runs2)
        _, d_v1 = interp_iso_mult(f2, s3_v1["final_bpb"], runs2)
        print(f"\n## Formula Round 2: Champion Stack (best_champ={fw.get('best_champ_str')})")
        print("| Run | Method | FLOPs | Seed | Final bpb | Final p90 | Train (s) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in [c100, cs1, c075, c050, c035, c025, load_opt("f2_top2_100"), load_opt("f2_top2_050")]:
            if r:
                print(f"| `{r['cfg']['name']}` | `{r['cfg']['method']}` | {r['cfg']['flops']:.2e} | {r['cfg']['seed']} | {r['final_bpb']:.4f} | {r['final_p90_bpb']:.4f} | {r['train_seconds']:.1f} |")
        if cs1:
            print(f"Champion 2-seed spread: {c100['final_bpb']:.4f} vs {cs1['final_bpb']:.4f}")
        print(f"Post-cooldown iso-quality vs s2_baseline (AdamW): {d_adam}")
        print(f"Post-cooldown iso-quality vs s3_stack_100 (muon,slw): {d_v1}")

    f3_100 = load_opt("f3_scale_100")
    s4_base = load_opt("s4_base_100")
    s4_v1 = load_opt("s4_stack_100")
    if f3_100 and s4_base and s4_v1:
        f4 = s4_base["cfg"]["flops"]
        f3_075 = load_opt("f3_scale_075")
        f3_050 = load_opt("f3_scale_050")
        f3_025 = load_opt("f3_scale_025")
        runs3 = [r for r in (f3_025, f3_050, f3_075, f3_100) if r is not None]
        _, d4_adam = interp_iso_mult(f4, s4_base["final_bpb"], runs3)
        _, d4_v1 = interp_iso_mult(f4, s4_v1["final_bpb"], runs3)
        print(f"\n## Formula Round 3: 3x Scale Check (14.16M, F4={f4:.2e})")
        print("| Run | Method | FLOPs | Final bpb | Delta vs s4_v1 | Final p90 | Train (s) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for r in [s4_base, s4_v1, f3_100, f3_075, f3_050, f3_025]:
            if r:
                dv1 = s4_v1["final_bpb"] - r["final_bpb"]
                print(f"| `{r['cfg']['name']}` | `{r['cfg']['method']}` | {r['cfg']['flops']:.2e} | {r['final_bpb']:.4f} | {dv1:+.4f} | {r['final_p90_bpb']:.4f} | {r['train_seconds']:.1f} |")
        print(f"14.16M iso-quality vs s4_base_100 (AdamW): {d4_adam}")
        print(f"14.16M iso-quality vs s4_stack_100 (muon,slw): {d4_v1}")


if __name__ == "__main__":
    main()
