"""
Experiment orchestrator for OpenFrugal-Dense v4 (VRAM-Frugal + Fast 3D-Grow):
  --phase vram_ceiling : Isolated CUDA VRAM & step-latency ceiling probe (33M -> 650M)
  --phase s_v4         : Scale S (8.91M) v4 ablation (fast_only, int8_opt, bf16sr+int8, bf16rtn+int8, 1/16x)
  --phase l_v4         : Scale L (33.55M) v4 speed & VRAM verification (1x, 1/8x, 1/16x)
  --phase xl_v4        : Scale XL (125.83M, GPT-2 Small class) on 4 GB VRAM!
  --phase eval_v4      : Full 5-domain TOST + downstream + robustness + v4_vram_and_speed.png
  --phase all          : Run all v4 phases sequentially

Usage:
  python -m openfrugal.run_v4_frugal --phase vram_ceiling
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
from .optim import build_optimizers, transfer_lrs
from .run_experiments import _baseline_cfg
from .run_v2_grow2d import _scale_l_mc, _scale_s_mc
from .run_v3_breakthrough import _v3_3d_cfg
from .scale_fit import _load, _load_eval, interp_iso_mult
from .train import RESULTS_DIR, TrainCfg, run_train

PROBE_JSON = os.path.join(RESULTS_DIR, "evals", "v4_vram_probe.json")


def _scale_xl_mc() -> ModelCfg:
    return ModelCfg(vocab=16384, d=768, n_layer=16, n_head=12, seq=512, mlp_type="gelu", use_qk_norm=False)


def _v4_3d_cfg(
    name: str,
    mc: ModelCfg,
    flops: float,
    stages: list[tuple[float, int, int, int]],
    corpus: str = "edu_mix",
    anneal_corpus: str = "anneal_mix",
    seed: int = 0,
    micro_tokens: int = 2048,
    head_mode: str = "grad_70",
    bf16_weights: bool = True,
    bf16_sr: bool = True,
    opt_state_8bit: bool = True,
    opt_cpu_offload: bool = False,
    use_chunked_ce: bool = True,
    ce_chunk_size: int = 1024,
    use_grad_ckpt: bool = False,
    grad_ckpt_min_params: int = 50_000_000,
    save_ckpt: bool = False,
) -> TrainCfg:
    mc_use = copy.deepcopy(mc)
    mc_use.use_grad_ckpt = use_grad_ckpt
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
    cfg.bf16_weights = bf16_weights
    cfg.bf16_sr = bf16_sr
    cfg.opt_state_8bit = opt_state_8bit
    cfg.opt_cpu_offload = opt_cpu_offload
    cfg.use_chunked_ce = use_chunked_ce
    cfg.ce_chunk_size = ce_chunk_size
    cfg.grad_ckpt_min_params = grad_ckpt_min_params
    return cfg


def _probe_worker(d: int, n_layer: int, n_head: int, mode: str, seq: int = 512, micro_tokens: int = 1024) -> None:
    """Run an isolated single-mode CUDA VRAM & latency probe (called as child process)."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    use_grad_ckpt = mode in ("v4_pure_gpu", "v4_cpu_offload")
    bf16_w = mode in ("v4_pure_gpu", "v4_cpu_offload")
    bf16_sr = mode in ("v4_pure_gpu", "v4_cpu_offload")
    state_8bit = mode in ("v4_pure_gpu", "v4_cpu_offload")
    cpu_off = mode == "v4_cpu_offload"
    chunked_ce = mode in ("v4_pure_gpu", "v4_cpu_offload")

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
        if mode == "base_2023":
            opts = build_optimizers(model, opt_type="adamw", lr=1e-3)
        elif mode == "v3_stage2":
            opts = build_optimizers(model, opt_type="polar", lr=1e-3, muon_lr=0.02, use_cautious_adam=True)
        else:
            opts = build_optimizers(
                model,
                opt_type="polar",
                lr=1e-3,
                muon_lr=0.02,
                use_cautious_adam=True,
                bf16_sr=bf16_sr,
                state_8bit=state_8bit,
                cpu_offload=cpu_off,
            )

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        def _one_step():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x[:, :-1], x[:, 1:], chunked_ce=chunked_ce, ce_chunk_size=1024)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
                o.zero_grad(set_to_none=True)

        for _ in range(5):
            _one_step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(5):
            _one_step()
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000.0 / 5.0
        peak_mb = torch.cuda.max_memory_allocated() / 1e6
        res = {
            "status": "ok",
            "params_total": model.n_params_total(),
            "params_nonemb": model.n_params_nonemb(),
            "peak_vram_mb": peak_mb,
            "ms_per_step": dt_ms,
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        msg = str(exc)
        if "out of memory" in msg.lower():
            res = {"status": "oom", "error": msg[:180]}
        else:
            raise
    print("PROBE_JSON:" + json.dumps(res), flush=True)


def phase_vram_ceiling(force: bool = False, refresh_v4_only: bool = False) -> dict:
    print("\n=== PHASE VRAM_CEILING: Peak Training VRAM & Step Speed (33M -> 650M) ===", flush=True)
    cached_data = None
    if os.path.exists(PROBE_JSON):
        with open(PROBE_JSON, "r", encoding="utf-8") as fh:
            cached_data = json.load(fh)
        if not force and not refresh_v4_only:
            print(f"Loaded cached VRAM probe from {PROBE_JSON}", flush=True)
            return cached_data

    configs = [
        ("33.55M", 512, 8, 8),
        ("125.83M", 768, 16, 12),
        ("268.44M", 1024, 20, 16),
        ("369.10M", 1024, 28, 16),
        ("520.09M", 1024, 40, 16),
        ("650.12M", 1280, 32, 20),
    ]
    modes = ["base_2023", "v3_stage2", "v4_pure_gpu", "v4_cpu_offload"]
    old_rows = (cached_data or {}).get("rows", {})
    if "352.32M" in old_rows and "369.10M" not in old_rows:
        old_rows["369.10M"] = old_rows.pop("352.32M")

    results: dict = {"configs": [], "rows": {}}
    for label, d, nl, nh in configs:
        with torch.device("meta"):
            m_meta = GPT(ModelCfg(vocab=16384, d=d, n_layer=nl, n_head=nh, seq=512, mlp_type="gelu", use_qk_norm=False))
            p_tot = m_meta.n_params_total()
            p_non = m_meta.n_params_nonemb()
        results["configs"].append({"label": label, "d": d, "n_layer": nl, "n_head": nh, "params_total": p_tot, "params_nonemb": p_non})
        results["rows"][label] = {}
        for mode in modes:
            if refresh_v4_only and mode in ("base_2023", "v3_stage2") and mode in old_rows.get(label, {}):
                parsed = old_rows[label][mode]
            else:
                cmd = [
                    sys.executable, "-m", "openfrugal.run_v4_frugal",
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
                f"{parsed['peak_vram_mb']:.0f} MB ({parsed['ms_per_step']:.1f} ms/step)"
                if parsed["status"] == "ok"
                else parsed["status"].upper()
            )
            print(f"  {label:8s} ({p_tot/1e6:6.2f}M) | {mode:15s} -> {st}", flush=True)

    os.makedirs(os.path.dirname(PROBE_JSON), exist_ok=True)
    with open(PROBE_JSON, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    return results


def phase_s_v4(force: bool = False) -> list[dict]:
    f_s = 3.5e14
    mc = _scale_s_mc()
    df70 = [(0.40, 128, 3, 2), (0.70, 128, 6, 2), (1.0, 256, 6, 4)]
    print(f"\n=== PHASE S_V4: Scale S (8.91M, F_S={f_s:.2e}) Ablation vs v3 (`1.8607`, 383.7s) ===", flush=True)

    runs = [
        run_train(_v4_3d_cfg("s_v4_fast_only", mc, f_s, df70, bf16_weights=False, bf16_sr=False, opt_state_8bit=False, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=0), force=force),
        run_train(_v4_3d_cfg("s_v4_int8_opt", mc, f_s, df70, bf16_weights=False, bf16_sr=False, opt_state_8bit=True, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=0), force=force),
        run_train(_v4_3d_cfg("s_v4_bf16sr_int8", mc, f_s, df70, bf16_weights=True, bf16_sr=True, opt_state_8bit=True, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=50_000_000, save_ckpt=True), force=force),
        run_train(_v4_3d_cfg("s_v4_bf16rtn_int8", mc, f_s, df70, bf16_weights=True, bf16_sr=False, opt_state_8bit=True, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=50_000_000), force=force),
        run_train(_v4_3d_cfg("s_v4_full_00625", mc, 0.0625 * f_s, df70, bf16_weights=True, bf16_sr=True, opt_state_8bit=True, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=50_000_000), force=force),
        run_train(_v4_3d_cfg("s_v4_self_00625", mc, 0.0625 * f_s, df70, corpus="self_curated_web", anneal_corpus="", bf16_weights=True, bf16_sr=True, opt_state_8bit=True, use_chunked_ce=True, use_grad_ckpt=False, grad_ckpt_min_params=50_000_000), force=force),
    ]
    return runs


def phase_l_v4(force: bool = False) -> list[dict]:
    f_l = 2.0e15
    mc = _scale_l_mc()
    stages = [(0.40, 256, 4, 4), (0.70, 256, 8, 4), (1.0, 512, 8, 8)]
    print(f"\n=== PHASE L_V4: Scale L (33.55M, F_L={f_l:.2e}) VRAM & Wall-Clock Verification ===", flush=True)

    runs = [
        run_train(_v4_3d_cfg("l_v4_full_100", mc, f_l, stages, micro_tokens=2048, save_ckpt=True), force=force),
        run_train(_v4_3d_cfg("l_v4_full_0125", mc, 0.125 * f_l, stages, micro_tokens=2048), force=force),
        run_train(_v4_3d_cfg("l_v4_full_00625", mc, 0.0625 * f_l, stages, micro_tokens=2048), force=force),
    ]
    return runs


def phase_xl_v4(force: bool = False) -> list[dict]:
    f_xl = 3.0e15
    mc = _scale_xl_mc()
    stages = [(0.40, 384, 8, 6), (0.70, 384, 16, 6), (1.0, 768, 16, 12)]
    print(f"\n=== PHASE XL_V4: Scale XL (125.83M, F_XL={f_xl:.2e}) on 4 GB VRAM ===", flush=True)

    adam_lr, _ = transfer_lrs(0.003, 0.02, 256, mc.d)
    base_cfg = _baseline_cfg("xl_base_2023", mc, f_xl, adam_lr, micro_tokens=1024)
    try:
        r_base = run_train(base_cfg, force=force)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" not in str(exc).lower():
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("[xl_base_2023] OOM at micro_tokens=1024; falling back to micro_tokens=512", flush=True)
        base_cfg = _baseline_cfg("xl_base_2023", mc, f_xl, adam_lr, micro_tokens=512)
        r_base = run_train(base_cfg, force=force)

    runs = [r_base]
    for tag, frac, sc in [("100", 1.0, True), ("025", 0.25, False), ("0125", 0.125, False), ("00625", 0.0625, False)]:
        runs.append(
            run_train(_v4_3d_cfg(f"xl_v4_full_{tag}", mc, frac * f_xl, stages, micro_tokens=2048, save_ckpt=sc), force=force)
        )
    runs.append(
        run_train(
            _v4_3d_cfg(
                "xl_v4_self_100",
                mc,
                f_xl,
                stages,
                corpus="self_curated_web",
                anneal_corpus="",
                micro_tokens=2048,
                save_ckpt=True,
            ),
            force=force,
        )
    )
    return runs


def _plot_v4() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    if os.path.exists(PROBE_JSON):
        with open(PROBE_JSON, "r", encoding="utf-8") as fh:
            probe = json.load(fh)
        cfgs = probe["configs"]
        rows = probe["rows"]
        mode_styles = [
            ("base_2023", "o-", "2023 Base (FP32 AdamW)"),
            ("v3_stage2", "s--", "v3 Stage 2 (FP32 PolarNorMuon)"),
            ("v4_pure_gpu", "^-", "v4 Pure GPU (BF16-SR + 8-bit Opt + ChunkCE + Ckpt)"),
            ("v4_cpu_offload", "*-", "v4 + CPU 8-bit Offload"),
        ]
        for mode, fmt, lbl in mode_styles:
            xs, ys = [], []
            for c in cfgs:
                ent = rows.get(c["label"], {}).get(mode, {})
                if ent.get("status") == "ok":
                    xs.append(c["params_total"] / 1e6)
                    ys.append(ent["peak_vram_mb"] / 1000.0)
            if xs:
                ax1.plot(xs, ys, fmt, lw=2.0, ms=7, label=lbl)
        ax1.axhline(4.29, color="crimson", ls=":", lw=1.6, label="RTX 2050 Ceiling (4.29 GB)")
        ax1.set_xlabel("Model Parameters (Millions)")
        ax1.set_ylabel("Peak Training VRAM (GB)")
        ax1.set_title("Training Memory Ceiling on 4 GB RTX 2050")
        ax1.grid(True, alpha=0.3)
        ax1.legend(fontsize=7.5)

    # Panel 2: Iso-Quality FLOP vs Wall-Clock Speedups across Scales
    scale_labels, flop_mults, wall_mults = [], [], []
    # Scale S
    sb = _load("s_base_2023_s0")
    s_v4_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("s_v4_full_00625", "s_v4_bf16sr_int8")) if r]
    s0625 = _load("s_v4_full_00625")
    ss0625 = _load("s_v4_self_00625")
    if sb and s_v4_pts:
        fm, _ = interp_iso_mult(sb["cfg"]["flops"], sb["mean_5dom_bpb"], s_v4_pts)
        cand_s = [r for r in (s0625, ss0625, _load("s_v4_bf16sr_int8")) if r and r["mean_5dom_bpb"] <= sb["mean_5dom_bpb"]]
        wm = sb["train_seconds"] / max(1e-6, cand_s[0]["train_seconds"]) if cand_s else 1.0
        scale_labels.append("Scale S\n(8.91M)")
        flop_mults.append(fm or 0.0)
        wall_mults.append(wm)
    # Scale L
    lb = _load("l_base_2023")
    l_v4_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("l_v4_full_00625", "l_v4_full_0125", "l_v4_full_100")) if r]
    l00625 = _load("l_v4_full_00625")
    l0125 = _load("l_v4_full_0125")
    if lb and l_v4_pts:
        fm, _ = interp_iso_mult(lb["cfg"]["flops"], lb["mean_5dom_bpb"], l_v4_pts)
        # Use tightest verified fraction <= baseline bpb for conservative real wall-clock bar
        cand_wall = [r for r in (l00625, l0125) if r and r["mean_5dom_bpb"] <= lb["mean_5dom_bpb"]]
        wm = lb["train_seconds"] / max(1e-6, cand_wall[0]["train_seconds"]) if cand_wall else 1.0
        scale_labels.append("Scale L\n(33.55M)")
        flop_mults.append(fm or 0.0)
        wall_mults.append(wm)
    # Scale XL
    xb = _load("xl_base_2023")
    x_v4_pts = [(r["cfg"]["flops"], r["mean_5dom_bpb"]) for r in (_load(n) for n in ("xl_v4_full_00625", "xl_v4_full_0125", "xl_v4_full_025", "xl_v4_full_100")) if r]
    if xb and x_v4_pts:
        fm, _ = interp_iso_mult(xb["cfg"]["flops"], xb["mean_5dom_bpb"], x_v4_pts)
        cand_wall = [_load(n) for n in ("xl_v4_full_00625", "xl_v4_full_0125", "xl_v4_full_025", "xl_v4_full_100")]
        cand_ok = [r for r in cand_wall if r and r["mean_5dom_bpb"] <= xb["mean_5dom_bpb"]]
        wm = xb["train_seconds"] / max(1e-6, cand_ok[0]["train_seconds"]) if cand_ok else 1.0
        scale_labels.append("Scale XL\n(125.83M)")
        flop_mults.append(fm or 0.0)
        wall_mults.append(wm)

    if scale_labels:
        x = np.arange(len(scale_labels))
        w = 0.34
        ax2.bar(x - w / 2, flop_mults, width=w, label="Iso-Quality BF16 FLOP Savings vs Base 2023")
        ax2.bar(x + w / 2, wall_mults, width=w, label="Measured BF16 Wall-Clock Speedup (beating Base)")
        for i, (fm, wm) in enumerate(zip(flop_mults, wall_mults)):
            ax2.text(i - w / 2, fm + 0.25, f"{fm:.1f}x", ha="center", fontsize=8)
            ax2.text(i + w / 2, wm + 0.25, f"{wm:.1f}x", ha="center", fontsize=8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(scale_labels)
        ax2.set_ylabel("Speedup / Compute Multiplier vs 2023 Base")
        ax2.set_title("v4 Compute & Real Wall-Clock Speedup Across Scales")
        ax2.grid(True, axis="y", alpha=0.3)
        ax2.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "v4_vram_and_speed.png"))
    plt.close(fig)


def phase_eval_v4(force: bool = False) -> None:
    print("\n=== PHASE EVAL_V4: TOST + Zero-Shot + Robustness + Parity (L & XL) ===", flush=True)
    pairs = [
        ("l_base_2023", ["l_v4_full_100"]),
        ("xl_base_2023", ["xl_v4_full_100", "xl_v4_self_100"]),
    ]
    for ref_name, targets in pairs:
        ref_r = evaluate_checkpoint(ref_name, ref_chunks=None, force=force)
        ref_chunks = ref_r["domain_chunks"]
        for t in targets:
            evaluate_checkpoint(t, ref_chunks=ref_chunks, force=force)

    _plot_v4()
    print("\n--- v4 Evaluation Summary ---")
    for name in ("l_base_2023", "l_v3_full_100", "l_v4_full_100", "xl_base_2023", "xl_v4_full_100", "xl_v4_self_100"):
        ev = _load_eval(name)
        if not ev:
            continue
        ds = ev["downstream"]
        tost_ok = sum(1 for v in ev.get("tost_vs_ref", {}).values() if v.get("noninferior_05"))
        print(
            f"  {name:16s} | mean5={ev['mean_5dom_bpb']:.4f} | ARC={ds['arc_easy_acc']*100:.1f}% "
            f"HS={ds['hellaswag_acc']*100:.1f}% LAM={ds['lambada_ppl']:.1f}ppl | "
            f"TOST={tost_ok}/5 | infVRAM={ev['inference']['infer_peak_vram_mb']:.0f}MB"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--phase",
        choices=["vram_ceiling", "s_v4", "l_v4", "xl_v4", "eval_v4", "all"],
        default="all",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refresh_v4_probe", action="store_true")
    ap.add_argument("--probe_worker", action="store_true")
    ap.add_argument("--probe_d", type=int, default=512)
    ap.add_argument("--probe_l", type=int, default=8)
    ap.add_argument("--probe_h", type=int, default=8)
    ap.add_argument("--probe_mode", type=str, default="v4_pure_gpu")
    args = ap.parse_args()

    if args.probe_worker:
        _probe_worker(args.probe_d, args.probe_l, args.probe_h, args.probe_mode)
        return

    if args.phase in ("vram_ceiling", "all"):
        phase_vram_ceiling(force=args.force, refresh_v4_only=args.refresh_v4_probe)
    if args.phase in ("s_v4", "all"):
        phase_s_v4(force=args.force)
    if args.phase in ("l_v4", "all"):
        phase_l_v4(force=args.force)
    if args.phase in ("xl_v4", "all"):
        phase_xl_v4(force=args.force)
    if args.phase in ("eval_v4", "all"):
        phase_eval_v4(force=args.force)


if __name__ == "__main__":
    main()
