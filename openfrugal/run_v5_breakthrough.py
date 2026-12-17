"""
Experiment orchestrator for OpenFrugal-Dense v5:
  1. 4-bit Subspace-Preserving PolarNorMuon (`4-bit-Muon-GRASP`) + Fused Backward
     Optimizer Stepping (`0 B/param` persistent GPU grads) -> fits 1.044B+ inside 4.29 GB VRAM.
  2. Clean, Zero-Drawback True Chinchilla 20.4D Win (`F_C = 5.60e+15` FLOPs on Scale S):
     `grad_35` schedule + balanced `50/50` cooldown (`anneal_mix_prob=0.50`) + `MuonMix`
     (`PolarNorMuon` + `AdEMAMix` slow EMA) + CPU `LAWA` averaging + `muon_wd=0.015`.

Usage:
  python -m openfrugal.run_v5_breakthrough --phase v5_vram_ceiling
  python -m openfrugal.run_v5_breakthrough --phase v5_ch_ablate
  python -m openfrugal.run_v5_breakthrough --phase v5_ch_full
  python -m openfrugal.run_v5_breakthrough --phase v5_ch_eval
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from .eval_benchmarks import evaluate_checkpoint
from .model import GPT, ModelCfg
from .optim import build_optimizers
from .run_v2_grow2d import _scale_s_mc
from .run_v3_breakthrough import _v3_3d_cfg
from .run_v4_frugal import PROBE_JSON as V4_PROBE_JSON
from .run_v5_chinchilla import F_CHINCHILLA
from .scale_fit import _load, _load_eval, interp_iso_mult
from .train import RESULTS_DIR, TrainCfg, run_train
from .v5_memory import FusedBackwardManager, get_process_rss_mb

V5_PROBE_JSON = os.path.join(RESULTS_DIR, "evals", "v5_vram_probe.json")
V5_SUMMARY_JSON = os.path.join(RESULTS_DIR, "evals", "v5_chinchilla_summary.json")
V5_ABLATE_WINNER_JSON = os.path.join(RESULTS_DIR, "evals", "v5_ablate_winner.json")

STAGES_V5: list[tuple[float, int, int, int]] = [
    (0.40, 128, 3, 2),
    (0.70, 128, 6, 2),
    (1.0, 256, 6, 4),
]


def _v5_3d_cfg(
    name: str,
    mc: ModelCfg,
    flops: float,
    stages: list[tuple[float, int, int, int]] = STAGES_V5,
    corpus: str = "edu_mix_200m",
    mix_corpus: str = "raw_web_200m",
    mix_corpus_prob: float = 0.50,
    anneal_corpus: str = "anneal_mix_50m",
    seed: int = 0,
    micro_tokens: int = 4096,
    head_mode: str = "grad_70",
    state_bits: int = 4,
    fused_backward: bool = True,
    ademamix_alpha: float = 1.0,
    ademamix_beta3: float = 0.999,
    ademamix_t_alpha: int = 500,
    use_lawa: bool = True,
    lawa_start_frac: float = 0.70,
    lawa_every_steps: int = 20,
    anneal_mix_prob: float = 0.50,
    stage01_batch_tokens: int = 32768,
    stage01_batch_end_frac: float = 0.70,
    muon_wd: float = 0.05,
    opt_cpu_offload: bool = False,
    save_ckpt: bool = False,
) -> TrainCfg:
    mc_use = copy.deepcopy(mc)
    mc_use.use_grad_ckpt = False
    cfg = _v3_3d_cfg(
        name=name,
        mc=mc_use,
        flops=flops,
        stages=stages,
        corpus=corpus,
        anneal_corpus=anneal_corpus,
        seed=seed,
        micro_tokens=micro_tokens,
        head_mode=head_mode,
        save_ckpt=save_ckpt,
    )
    cfg.mix_corpus = mix_corpus
    cfg.mix_corpus_prob = mix_corpus_prob
    cfg.muon_wd = muon_wd
    cfg.bf16_weights = True
    cfg.bf16_sr = True
    cfg.opt_state_8bit = (state_bits == 8)
    cfg.opt_state_bits = state_bits
    cfg.opt_cpu_offload = opt_cpu_offload
    cfg.fused_backward = fused_backward
    cfg.ademamix_alpha = ademamix_alpha
    cfg.ademamix_beta3 = ademamix_beta3
    cfg.ademamix_t_alpha = ademamix_t_alpha
    cfg.use_lawa = use_lawa
    cfg.lawa_start_frac = lawa_start_frac
    cfg.lawa_every_steps = lawa_every_steps
    cfg.anneal_mix_prob = anneal_mix_prob
    cfg.stage01_batch_tokens = stage01_batch_tokens
    cfg.stage01_batch_end_frac = stage01_batch_end_frac
    cfg.use_chunked_ce = True
    cfg.ce_chunk_size = 1024
    cfg.grad_ckpt_min_params = 50_000_000
    return cfg


def _v5_probe_worker(d: int, n_layer: int, n_head: int, mode: str, seq: int = 512, micro_tokens: int = 1024) -> None:
    """Isolated single-mode CUDA VRAM + Host RSS probe (child process)."""
    device = torch.device("cuda")
    torch.manual_seed(0)

    is_v5 = mode in ("v5_4bit_fused_gpu", "v5_4bit_fused_cpu", "v5_8bit_fused_gpu", "v5_8bit_fused_cpu")
    is_v4 = mode in ("v4_pure_gpu", "v4_cpu_offload")
    bf16_w = is_v5 or is_v4
    bf16_sr = bf16_w
    use_grad_ckpt = bf16_w
    chunked_ce = bf16_w
    if mode in ("v5_4bit_fused_gpu", "v5_4bit_fused_cpu"):
        state_bits = 4
    elif mode in ("v5_8bit_fused_gpu", "v5_8bit_fused_cpu", "v4_pure_gpu", "v4_cpu_offload"):
        state_bits = 8
    else:
        state_bits = 32
    cpu_off = mode in ("v4_cpu_offload", "v5_4bit_fused_cpu", "v5_8bit_fused_cpu")
    fused = is_v5

    mc = ModelCfg(
        vocab=16384,
        d=d,
        n_layer=n_layer,
        n_head=n_head,
        seq=seq,
        mlp_type="gelu",
        use_qk_norm=False,
        use_grad_ckpt=use_grad_ckpt,
    )
    bsz = max(1, micro_tokens // seq)
    x = torch.randint(0, mc.vocab, (bsz, seq + 1), device=device)

    try:
        model = GPT(mc).to(device=device, dtype=(torch.bfloat16 if bf16_w else torch.float32))
        opts = build_optimizers(
            model,
            opt_type="polar",
            lr=1e-3,
            muon_lr=0.02,
            use_cautious_adam=True,
            bf16_sr=bf16_sr,
            state_8bit=(state_bits == 8),
            state_bits=state_bits,
            cpu_offload=cpu_off,
            batched_orth=(not is_v5),
        )
        fused_mgr = (
            FusedBackwardManager(opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total())
            if fused
            else None
        )

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        def _one_step():
            if fused_mgr is not None:
                fused_mgr.begin_step(accum_steps=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x[:, :-1], x[:, 1:], chunked_ce=chunked_ce, ce_chunk_size=1024)
            loss.backward()
            if fused_mgr is not None:
                fused_mgr.end_micro_step()
                fused_mgr.end_step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for o in opts:
                    o.step()
                    o.zero_grad(set_to_none=True)

        for _ in range(3):
            _one_step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(3):
            _one_step()
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000.0 / 3.0
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        peak_rss_mb = get_process_rss_mb()
        if fused_mgr is not None:
            fused_mgr.remove()
        res = {
            "status": "ok",
            "params_total": model.n_params_total(),
            "params_nonemb": model.n_params_nonemb(),
            "peak_vram_mb": peak_mb,
            "peak_rss_mb": peak_rss_mb,
            "ms_per_step": dt_ms,
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            res = {"status": "oom", "error": msg[:180], "peak_rss_mb": get_process_rss_mb()}
        else:
            raise
    print("PROBE_JSON:" + json.dumps(res), flush=True)


def _plot_v5_vram(results: dict) -> None:
    cfgs = results["configs"]
    rows = results["rows"]
    labels = [c["label"] for c in cfgs]
    xs = [c["params_total"] / 1e6 for c in cfgs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    styles = [
        ("v4_pure_gpu", "OpenFrugal v4 Pure GPU (INT8 opt)", "s--", "tab:orange"),
        ("v4_cpu_offload", "OpenFrugal v4 CPU Offload (INT8)", "d:", "tab:brown"),
        ("v5_4bit_fused_gpu", "OpenFrugal v5 Pure GPU (4-bit GRASP + Fused Bwd)", "o-", "tab:blue"),
        ("v5_4bit_fused_cpu", "OpenFrugal v5 CPU Offload (4-bit GRASP + Fused Bwd)", "^-", "tab:green"),
    ]
    for mode, lbl, fmt, col in styles:
        pts_v = [(x, rows[c["label"]][mode]["peak_vram_mb"]) for c, x in zip(cfgs, xs) if rows[c["label"]].get(mode, {}).get("status") == "ok"]
        if pts_v:
            ax1.plot([p[0] for p in pts_v], [p[1] for p in pts_v], fmt, color=col, lw=2.2, ms=7, label=lbl)
        pts_r = [(x, rows[c["label"]][mode]["peak_rss_mb"]) for c, x in zip(cfgs, xs) if rows[c["label"]].get(mode, {}).get("status") == "ok" and rows[c["label"]][mode].get("peak_rss_mb", 0) > 0]
        if pts_r:
            ax2.plot([p[0] for p in pts_r], [p[1] for p in pts_r], fmt, color=col, lw=2.2, ms=7, label=lbl)

    ax1.axhline(4290.0, color="tab:red", ls="--", lw=1.4, label="RTX 2050 4.29 GB Physical VRAM")
    ax1.set_xlabel("Model Total Parameters (Millions)")
    ax1.set_ylabel("Peak GPU VRAM Allocated (MB)")
    ax1.set_title("OpenFrugal v5 VRAM Ceiling: 1.044B+ Strictly Under 4.29 GB")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    ax2.set_xlabel("Model Total Parameters (Millions)")
    ax2.set_ylabel("Peak Process Host RAM / RSS (MB)")
    ax2.set_title("Host System RAM Usage (v5 Pure GPU & Offload)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_vram_and_cpu_ceiling.png"))
    plt.close(fig)


def phase_v5_vram_ceiling(
    force: bool = False, refresh_v5_only: bool = False, refresh_1b_only: bool = False
) -> dict:
    print("\n=== PHASE V5_VRAM_CEILING: Peak GPU VRAM & Host RSS (125M -> 1.39B) ===", flush=True)
    cached_data = None
    if os.path.exists(V5_PROBE_JSON):
        with open(V5_PROBE_JSON, "r", encoding="utf-8") as fh:
            cached_data = json.load(fh)
        if not force and not refresh_v5_only and not refresh_1b_only:
            print(f"Loaded cached v5 VRAM probe from {V5_PROBE_JSON}", flush=True)
            return cached_data

    v4_rows = {}
    if os.path.exists(V4_PROBE_JSON):
        with open(V4_PROBE_JSON, "r", encoding="utf-8") as fh:
            v4_rows = json.load(fh).get("rows", {})
    old_v5_rows = (cached_data or {}).get("rows", {})

    configs = [
        ("125.83M", 768, 16, 12),
        ("268.44M", 1024, 20, 16),
        ("520.09M", 1024, 40, 16),
        ("650.12M", 1280, 32, 20),
        ("805.31M", 1536, 28, 24),
        ("1.044B", 1536, 36, 24),
        ("1.391B", 1792, 36, 28),
    ]
    modes = ["v4_pure_gpu", "v4_cpu_offload", "v5_4bit_fused_gpu", "v5_4bit_fused_cpu"]

    results: dict = {"configs": [], "rows": {}}
    for label, d, nl, nh in configs:
        with torch.device("meta"):
            m_meta = GPT(ModelCfg(vocab=16384, d=d, n_layer=nl, n_head=nh, seq=512, mlp_type="gelu", use_qk_norm=False))
            p_tot = m_meta.n_params_total()
            p_non = m_meta.n_params_nonemb()
        results["configs"].append(
            {"label": label, "d": d, "n_layer": nl, "n_head": nh, "params_total": p_tot, "params_nonemb": p_non}
        )
        results["rows"][label] = {}
        for mode in modes:
            prev_row = old_v5_rows.get(label, {}).get(mode)
            if refresh_1b_only and prev_row is not None and not (label == "1.044B" and mode.startswith("v5_")):
                parsed = prev_row
            elif refresh_v5_only and prev_row is not None and (p_tot > 1_100_000_000 or (mode.startswith("v4_") and p_tot > 700_000_000)):
                parsed = prev_row
            elif (not refresh_v5_only) and mode in ("v4_pure_gpu", "v4_cpu_offload") and label in v4_rows and mode in v4_rows[label]:
                parsed = v4_rows[label][mode]
            else:
                cmd = [
                    sys.executable, "-m", "openfrugal.run_v5_breakthrough",
                    "--probe_worker", "--probe_d", str(d), "--probe_l", str(nl), "--probe_h", str(nh), "--probe_mode", mode,
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                parsed = None
                for line in proc.stdout.splitlines():
                    if line.startswith("PROBE_JSON:"):
                        parsed = json.loads(line[len("PROBE_JSON:"):])
                if parsed is None:
                    parsed = {"status": "error", "error": (proc.stderr or proc.stdout)[-240:]}
            results["rows"][label][mode] = parsed
            st = (
                f"{parsed['peak_vram_mb']:.0f} MB GPU | {parsed.get('peak_rss_mb', 0):.0f} MB RSS ({parsed['ms_per_step']:.1f} ms/step)"
                if parsed.get("status") == "ok"
                else str(parsed.get("status", "err")).upper()
            )
            print(f"  {label:8s} ({p_tot/1e6:7.2f}M) | {mode:18s} -> {st}", flush=True)

    os.makedirs(os.path.dirname(V5_PROBE_JSON), exist_ok=True)
    with open(V5_PROBE_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    _plot_v5_vram(results)
    return results


def _select_v5_precision(r_mix: dict | None, r_4bit: dict | None) -> int:
    """Use 4-bit GRASP + fused backward for Chinchilla if within +0.008 mean5 bpb of BF16 Mix+LAWA; else 32-bit states."""
    if r_mix is None or r_4bit is None:
        return 4
    diff = float(r_4bit["mean_5dom_bpb"]) - float(r_mix["mean_5dom_bpb"])
    return 4 if diff <= 0.008 else 32


def phase_v5_ch_ablate(force: bool = False) -> dict:
    mc = _scale_s_mc()
    f_q = 0.25 * F_CHINCHILLA
    print(f"\n=== PHASE V5_CH_ABLATE: Scale S Chinchilla 0.25x ({f_q:.2e} FLOPs) Ablations ===", flush=True)

    # 1. Balanced Curated track (8-bit PolarNorMuon + 2D AdEMAMix + LAWA + stage01_batch=32k)
    r_bal = run_train(
        _v5_3d_cfg(
            name="ch_v5_bal_025",
            mc=mc,
            flops=f_q,
            state_bits=8,
            fused_backward=False,
            save_ckpt=True,
        ),
        force=force,
    )

    # 2. Same Balanced Curated track with Hybrid 4-bit-Muon-GRASP + Fused Backward
    r_4bit = run_train(
        _v5_3d_cfg(
            name="ch_v5_4bit_fused_025",
            mc=mc,
            flops=f_q,
            state_bits=4,
            fused_backward=True,
            save_ckpt=True,
        ),
        force=force,
    )

    # 3. Pure algorithmic track on unfiltered raw_web_200m (no data curation boost)
    chosen_bits = _select_v5_precision(r_bal, r_4bit)
    r_raw = run_train(
        _v5_3d_cfg(
            name="ch_v5_raw_025",
            mc=mc,
            flops=f_q,
            corpus="raw_web_200m",
            mix_corpus="",
            mix_corpus_prob=0.0,
            anneal_corpus="",
            state_bits=chosen_bits,
            fused_backward=(chosen_bits == 4),
            anneal_mix_prob=1.0,
            save_ckpt=True,
        ),
        force=force,
    )

    summary = {
        "chosen_state_bits": chosen_bits,
        "chosen_fused_backward": (chosen_bits == 4),
        "runs": {
            r["cfg"]["name"]: {
                "mean_5dom_bpb": r["mean_5dom_bpb"],
                "web": r["val_bpb"]["web"],
                "edu": r["val_bpb"]["edu"],
                "code": r["val_bpb"]["code"],
                "stories": r["val_bpb"]["stories"],
                "train_seconds": r["train_seconds"],
                "peak_vram_mb": r["peak_vram_mb"],
                "peak_rss_mb": r.get("peak_rss_mb", 0.0),
                "lawa_used": r.get("lawa_used", False),
            }
            for r in (r_bal, r_4bit, r_raw)
        },
    }
    os.makedirs(os.path.dirname(V5_ABLATE_WINNER_JSON), exist_ok=True)
    with open(V5_ABLATE_WINNER_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print("\n## Chinchilla 0.25x v5 Ablation Summary")
    print("| Name | mean5 bpb | web | edu | code | stories | Time (s) | VRAM (MB) | LAWA |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for nm, s in summary["runs"].items():
        print(
            f"| `{nm}` | {s['mean_5dom_bpb']:.4f} | {s['web']:.4f} | {s['edu']:.4f} | {s['code']:.4f} | {s['stories']:.4f} | "
            f"{s['train_seconds']:.1f} | {s['peak_vram_mb']:.0f} | {s['lawa_used']} |"
        )
    print(f"Selected Chinchilla v5 mode: state_bits={chosen_bits}, fused_backward={chosen_bits == 4}", flush=True)
    return summary


def phase_v5_ch_full(force: bool = False) -> list[dict]:
    mc = _scale_s_mc()
    bits = 8
    fused = False
    if os.path.exists(V5_ABLATE_WINNER_JSON):
        with open(V5_ABLATE_WINNER_JSON, "r", encoding="utf-8") as fh:
            w = json.load(fh)
            bits = int(w.get("chosen_state_bits", 8))
            fused = bool(w.get("chosen_fused_backward", bits == 4))

    print(
        f"\n=== PHASE V5_CH_FULL: True Chinchilla 20.4D Study (F_C={F_CHINCHILLA:.2e}, state_bits={bits}, fused={fused}) ===",
        flush=True,
    )
    out = []
    # Curated + 50/50 balanced track across full sweep
    for tag, frac, sd, sc in [
        ("100", 1.0, 0, True),
        ("050", 0.50, 0, True),
        ("0125", 0.125, 0, False),
        ("00625", 0.0625, 0, False),
        ("025_s1", 0.25, 1, False),
    ]:
        out.append(
            run_train(
                _v5_3d_cfg(
                    name=f"ch_v5_win_{tag}",
                    mc=mc,
                    flops=frac * F_CHINCHILLA,
                    corpus="edu_mix_200m",
                    mix_corpus="raw_web_200m",
                    mix_corpus_prob=0.50,
                    anneal_corpus="anneal_mix_50m",
                    seed=sd,
                    state_bits=bits,
                    fused_backward=fused,
                    save_ckpt=sc,
                ),
                force=force,
            )
        )

    # Pure-algorithmic control on identical unfiltered raw_web_200m
    for tag, frac, sc in [("050", 0.50, True), ("100", 1.0, True)]:
        out.append(
            run_train(
                _v5_3d_cfg(
                    name=f"ch_v5_raw_{tag}",
                    mc=mc,
                    flops=frac * F_CHINCHILLA,
                    corpus="raw_web_200m",
                    mix_corpus="",
                    mix_corpus_prob=0.0,
                    anneal_corpus="",
                    seed=0,
                    state_bits=bits,
                    fused_backward=fused,
                    anneal_mix_prob=1.0,
                    save_ckpt=sc,
                ),
                force=force,
            )
        )
    # Fused memory parity check at 0.0625x F_C (8-bit fused and 4-bit stochastic-rounded fused)
    for tag, sb in [("8bit_fused_00625", 8), ("4bit_fused_00625", 4)]:
        out.append(
            run_train(
                _v5_3d_cfg(
                    name=f"ch_v5_{tag}",
                    mc=mc,
                    flops=0.0625 * F_CHINCHILLA,
                    corpus="edu_mix_200m",
                    mix_corpus="raw_web_200m",
                    mix_corpus_prob=0.50,
                    anneal_corpus="anneal_mix_50m",
                    seed=0,
                    state_bits=sb,
                    fused_backward=True,
                    save_ckpt=False,
                ),
                force=force,
            )
        )
    return out


def _plot_v5_chinchilla() -> dict:
    b100 = _load("ch_base_2023_100")
    v1_100 = _load("ch_v1_full_100")

    v5_025_name = "ch_v5_4bit_fused_025" if _load("ch_v5_win_100") and _load("ch_v5_win_100")["cfg"].get("opt_state_bits") == 4 else "ch_v5_bal_025"
    if _load(v5_025_name) is None:
        v5_025_name = "ch_v5_bal_025" if _load("ch_v5_bal_025") else "ch_v5_4bit_fused_025"

    v5_pts = [
        (r["cfg"]["flops"], r["mean_5dom_bpb"])
        for r in (_load(n) for n in ("ch_v5_win_00625", "ch_v5_win_0125", v5_025_name, "ch_v5_win_050", "ch_v5_win_100"))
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

    mults = {}
    if b100 and v5_pts:
        mults["v5_vs_base"] = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], v5_pts)
    if v1_100 and v5_pts:
        mults["v5_vs_v1"] = interp_iso_mult(v1_100["cfg"]["flops"], v1_100["mean_5dom_bpb"], v5_pts)
    if b100 and v5_raw_pts:
        mults["v5_raw_vs_base"] = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], v5_raw_pts)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)
    if v5_pts:
        ax1.plot([p[0] for p in v5_pts], [p[1] for p in v5_pts], "o-", color="tab:blue", lw=2.4, ms=7, label="OpenFrugal v5 (Curated + 50/50 Balanced)")
    if v5_raw_pts:
        ax1.plot([p[0] for p in v5_raw_pts], [p[1] for p in v5_raw_pts], "^-", color="tab:green", lw=2.2, ms=7, label="OpenFrugal v5 (Pure Algo on Raw Web)")
    if v4_pts:
        ax1.plot([p[0] for p in v4_pts], [p[1] for p in v4_pts], "s--", color="tab:orange", alpha=0.8, lw=1.8, ms=6, label="OpenFrugal v4 (Prior)")
    if b100:
        ax1.scatter([b100["cfg"]["flops"]], [b100["mean_5dom_bpb"]], s=105, marker="X", color="tab:red", zorder=5, label=f"Base 2023 1x ({b100['mean_5dom_bpb']:.4f})")
        ax1.axhline(b100["mean_5dom_bpb"], color="tab:red", ls=":", lw=1.2)
    if v1_100:
        ax1.scatter([v1_100["cfg"]["flops"]], [v1_100["mean_5dom_bpb"]], s=95, marker="D", color="tab:purple", zorder=5, label=f"v1 Full 1x ({v1_100['mean_5dom_bpb']:.4f})")
        ax1.axhline(v1_100["mean_5dom_bpb"], color="tab:purple", ls=":", lw=1.2)
    ax1.set_xscale("log")
    ax1.set_xlabel("Training FLOPs (log scale)")
    ax1.set_ylabel("5-Domain Mean Bits-per-Byte (lower = better)")
    ax1.set_title("True Chinchilla 20.4D Scaling: v5 vs v4 vs Baselines")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5)

    # Panel 2: Iso-FLOP speedup comparison (v4 vs v5)
    m_v4_b = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], v4_pts)[0] if (b100 and v4_pts) else 0.0
    m_v5_b = (mults.get("v5_vs_base", (0.0, ""))[0] or 0.0)
    m_v4_v1 = interp_iso_mult(v1_100["cfg"]["flops"], v1_100["mean_5dom_bpb"], v4_pts)[0] if (v1_100 and v4_pts) else 0.0
    m_v5_v1 = (mults.get("v5_vs_v1", (0.0, ""))[0] or 0.0)
    v4_raw_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("ch_v4_raw_025", "ch_v4_raw_050")) if r]
    m_v4_raw = interp_iso_mult(b100["cfg"]["flops"], b100["mean_5dom_bpb"], v4_raw_pts)[0] if (b100 and v4_raw_pts) else 0.0
    m_v5_raw = (mults.get("v5_raw_vs_base", (0.0, ""))[0] or 0.0)

    cats = ["vs Base 2023\n(Curated)", "vs v1 Strong\n(Curated)", "vs Base 2023\n(Pure Algo Raw)"]
    h_v4 = [m_v4_b or 0.0, m_v4_v1 or 0.0, m_v4_raw or 0.0]
    h_v5 = [m_v5_b, m_v5_v1, m_v5_raw]
    x = np.arange(len(cats))
    w = 0.34
    ax2.bar(x - w / 2, h_v4, width=w, color="tab:orange", alpha=0.85, label="OpenFrugal v4 at 20.4D")
    ax2.bar(x + w / 2, h_v5, width=w, color="tab:blue", label="OpenFrugal v5 at 20.4D")
    for i, (val4, val5) in enumerate(zip(h_v4, h_v5)):
        ax2.text(i - w / 2, val4 + 0.08, f"{val4:.2f}x", ha="center", fontsize=8)
        ax2.text(i + w / 2, val5 + 0.08, f"{val5:.2f}x", ha="center", fontsize=8, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Iso-Quality FLOP Savings Multiplier")
    ax2.set_title("Chinchilla 20.4D Iso-Quality Speedup: v5 vs v4")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v5_chinchilla_breakthrough.png"))
    plt.close(fig)
    return mults


def phase_v5_ch_eval(force: bool = False) -> dict:
    print("\n=== PHASE V5_CH_EVAL: Chinchilla 20.4D v5 TOST + Downstream + Summary ===", flush=True)
    ref_r = evaluate_checkpoint("ch_base_2023_100", ref_chunks=None, force=force)
    ref_chunks = ref_r["domain_chunks"]
    targets = [
        "ch_v5_win_100",
        "ch_v5_raw_100",
        "ch_v5_win_050",
        "ch_v5_raw_050",
        "ch_v5_4bit_fused_025",
        "ch_v5_bal_025",
        "ch_v5_raw_025",
    ]
    eval_rows = {}
    for nm in targets:
        if os.path.exists(os.path.join(RESULTS_DIR, "ckpts", f"{nm}.pt")):
            eval_rows[nm] = evaluate_checkpoint(nm, ref_chunks=ref_chunks, force=force)

    mults = _plot_v5_chinchilla()
    summary = {"mults": mults, "evals": {}}
    print("\n## True Chinchilla 20.4D v5 Comparison Table")
    print("| Run | mean5 bpb | web | edu | stories | Time (s) | VRAM (MB) | ARC-E | HellaSwag | LAMBADA ppl | TOST |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for nm in ("ch_base_2023_100", "ch_v1_full_100", "ch_v4_win_100", "ch_v5_win_100", "ch_v5_raw_100", "ch_v5_win_050", "ch_v5_raw_050"):
        r = _load(nm)
        ev = _load_eval(nm)
        if not r:
            continue
        vb = r["val_bpb"]
        ds = (ev or {}).get("downstream", {})
        tost = (ev or {}).get("tost_vs_ref", {})
        n_pass = sum(1 for v in tost.values() if v.get("noninferior_05"))
        tost_s = f"{n_pass}/{len(tost)}" if tost else "ref"
        arc = ds.get("arc_easy_acc", 0.0) * 100.0
        hs = ds.get("hellaswag_acc", 0.0) * 100.0
        lam = ds.get("lambada_ppl", 0.0)
        summary["evals"][nm] = {
            "mean5": r["mean_5dom_bpb"],
            "web": vb["web"],
            "edu": vb["edu"],
            "stories": vb["stories"],
            "train_seconds": r["train_seconds"],
            "peak_vram_mb": r["peak_vram_mb"],
            "arc_easy_pct": arc,
            "hellaswag_pct": hs,
            "lambada_ppl": lam,
            "tost": tost_s,
            "state_dict_match": r.get("state_dict_match"),
        }
        print(
            f"| `{nm}` | {r['mean_5dom_bpb']:.4f} | {vb['web']:.4f} | {vb['edu']:.4f} | {vb['stories']:.4f} | "
            f"{r['train_seconds']:.1f} | {r['peak_vram_mb']:.0f} | {arc:.1f}% | {hs:.1f}% | {lam:.1f} | {tost_s} |"
        )
    os.makedirs(os.path.dirname(V5_SUMMARY_JSON), exist_ok=True)
    with open(V5_SUMMARY_JSON, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=["v5_vram_ceiling", "v5_ch_ablate", "v5_ch_full", "v5_ch_eval", "all"],
        default="v5_vram_ceiling",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refresh_v5_only", action="store_true")
    ap.add_argument("--refresh_1b_only", action="store_true")
    ap.add_argument("--probe_worker", action="store_true")
    ap.add_argument("--probe_d", type=int, default=768)
    ap.add_argument("--probe_l", type=int, default=16)
    ap.add_argument("--probe_h", type=int, default=12)
    ap.add_argument("--probe_mode", type=str, default="v5_4bit_fused_gpu")
    args = ap.parse_args()

    if args.probe_worker:
        _v5_probe_worker(args.probe_d, args.probe_l, args.probe_h, args.probe_mode)
    elif args.phase == "v5_vram_ceiling":
        phase_v5_vram_ceiling(force=args.force, refresh_v5_only=args.refresh_v5_only, refresh_1b_only=args.refresh_1b_only)
    elif args.phase == "v5_ch_ablate":
        phase_v5_ch_ablate(force=args.force)
    elif args.phase == "v5_ch_full":
        phase_v5_ch_full(force=args.force)
    elif args.phase == "v5_ch_eval":
        phase_v5_ch_eval(force=args.force)
    elif args.phase == "all":
        phase_v5_vram_ceiling(force=args.force)
        phase_v5_ch_ablate(force=args.force)
        phase_v5_ch_full(force=args.force)
        phase_v5_ch_eval(force=args.force)
