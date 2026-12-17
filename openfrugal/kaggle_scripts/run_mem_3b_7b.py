"""Kaggle GPU Kernel 1: Universal Llama-3/Qwen 0.5B -> 7B 16GB VRAM Probe & 1.5B Live Training Sanity Check."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time


def _setup_repo() -> str:
    work_repo = "/kaggle/working/repo"
    if os.path.exists(work_repo):
        shutil.rmtree(work_repo)
    src_root = None
    for root, dirs, files in os.walk("/kaggle/input"):
        if "openfrugal" in dirs and os.path.isdir(os.path.join(root, "openfrugal")):
            src_root = root
            break
    assert src_root is not None, f"Could not find openfrugal inside /kaggle/input: {os.listdir('/kaggle/input')}"
    shutil.copytree(src_root, work_repo)
    os.chdir(work_repo)
    sys.path.insert(0, work_repo)
    return work_repo


def _probe_worker(d: int, n_layer: int, n_head: int, n_kv: int, mode: str, vocab: int = 32000, seq: int = 512, micro_tokens: int = 1024) -> None:
    import torch
    from openfrugal.model import GPT, ModelCfg
    from openfrugal.optim import build_optimizers
    from openfrugal.v5_memory import FusedBackwardManager, get_process_rss_mb

    device = torch.device("cuda")
    torch.manual_seed(0)
    cap_major = torch.cuda.get_device_capability(device)[0]
    lowp_dtype = torch.bfloat16 if cap_major >= 8 else torch.float16

    is_4bit = mode in ("v5_4bit_fused_gpu", "v5_4bit_fused_cpu")
    is_8bit = mode in ("v4_pure_gpu", "v4_cpu_offload", "v5_8bit_fused_gpu", "v5_8bit_fused_cpu")
    is_v5 = mode.startswith("v5_")
    is_lowp = is_4bit or is_8bit
    state_bits = 4 if is_4bit else (8 if is_8bit else 32)
    cpu_off = mode in ("v4_cpu_offload", "v5_4bit_fused_cpu", "v5_8bit_fused_cpu")

    mc = ModelCfg(
        vocab=vocab,
        d=d,
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_kv,
        seq=seq,
        mlp_type="swiglu",
        use_qk_norm=True,
        use_learned_rmsnorm=True,
        tie_embeddings=False,
        use_grad_ckpt=is_lowp,
    )
    bsz = max(1, micro_tokens // seq)
    x = torch.randint(0, mc.vocab, (bsz, seq + 1), device=device)

    try:
        model = GPT(mc).to(device=device, dtype=(lowp_dtype if is_lowp else torch.float32))
        if mode == "base_2023":
            opts = build_optimizers(model, opt_type="adamw", lr=1e-3)
        else:
            opts = build_optimizers(
                model,
                opt_type="polar",
                lr=1e-3,
                muon_lr=0.02,
                use_cautious_adam=True,
                bf16_sr=(lowp_dtype == torch.bfloat16),
                state_8bit=(state_bits == 8),
                state_bits=state_bits,
                cpu_offload=cpu_off,
                batched_orth=(not is_v5),
            )
        fused_mgr = (
            FusedBackwardManager(opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total())
            if is_v5
            else None
        )

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        def _one_step():
            if fused_mgr is not None:
                fused_mgr.begin_step(accum_steps=1)
            with torch.autocast("cuda", dtype=lowp_dtype):
                loss = model(x[:, :-1], x[:, 1:], chunked_ce=is_lowp, ce_chunk_size=1024)
            loss.backward()
            if fused_mgr is not None:
                fused_mgr.end_micro_step()
                fused_mgr.end_step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                for o in opts:
                    o.step()
                    o.zero_grad(set_to_none=True)

        for _ in range(2):
            _one_step()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(2):
            _one_step()
        torch.cuda.synchronize()
        dt_ms = (time.time() - t0) * 1000.0 / 2.0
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


def _live_1_5b_check() -> dict:
    import torch
    from openfrugal.model import GPT, ModelCfg
    from openfrugal.optim import build_optimizers
    from openfrugal.v5_memory import FusedBackwardManager, get_process_rss_mb

    device = torch.device("cuda")
    cap_major = torch.cuda.get_device_capability(device)[0]
    lowp = torch.bfloat16 if cap_major >= 8 else torch.float16
    mc = ModelCfg(
        vocab=32000, d=2048, n_layer=22, n_head=16, n_kv_head=4, seq=512,
        mlp_type="swiglu", use_qk_norm=True, use_learned_rmsnorm=True, tie_embeddings=False, use_grad_ckpt=True,
    )
    torch.manual_seed(7)
    model = GPT(mc).to(device=device, dtype=lowp)
    opts = build_optimizers(
        model, opt_type="polar", lr=5e-4, muon_lr=0.01, use_cautious_adam=True,
        bf16_sr=(lowp == torch.bfloat16), state_bits=8, cpu_offload=True, batched_orth=False,
    )
    mgr = FusedBackwardManager(opts, grad_clip=1.0, accum_steps=1, total_params=model.n_params_total())
    torch.cuda.reset_peak_memory_stats()
    # Repeating pattern so cross-entropy must genuinely decrease on a 1.5B Llama-3 model!
    pat = torch.randint(0, 512, (2, 513), device=device)
    losses = []
    t0 = time.time()
    for _ in range(25):
        mgr.begin_step(accum_steps=1)
        with torch.autocast("cuda", dtype=lowp):
            loss = model(pat[:, :-1], pat[:, 1:], chunked_ce=True, ce_chunk_size=1024)
        losses.append(float(loss.detach().item()))
        loss.backward()
        mgr.end_micro_step()
        mgr.end_step()
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated() / 1e6
    peak_rss_mb = get_process_rss_mb()
    mgr.remove()
    out = {
        "params_total": model.n_params_total(),
        "dtype": str(lowp),
        "steps": 25,
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "losses_sample": [round(x, 4) for x in losses[::4]] + [round(losses[-1], 4)],
        "peak_vram_mb": peak_vram_mb,
        "peak_rss_mb": peak_rss_mb,
        "total_seconds": dt,
    }
    print("LIVE_1_5B_CHECK:", json.dumps(out), flush=True)
    return out


def _compile_bench() -> dict:
    import torch
    from openfrugal.model import GPT, ModelCfg

    device = torch.device("cuda")
    cap_major = torch.cuda.get_device_capability(device)[0]
    amp_dt = torch.bfloat16 if cap_major >= 8 else torch.float16
    mc = ModelCfg(
        vocab=16384, d=512, n_layer=8, n_head=8, n_kv_head=2, seq=512,
        mlp_type="swiglu", use_qk_norm=True, use_learned_rmsnorm=True, tie_embeddings=False,
    )
    x = torch.randint(0, mc.vocab, (8, 513), device=device)
    res = {}
    for mode in ("eager", "compiled"):
        m = GPT(mc).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        if mode == "compiled":
            try:
                m = torch.compile(m)
            except Exception as exc:
                res[mode] = {"error": str(exc)[:180]}
                continue
        for _ in range(4):
            with torch.autocast("cuda", dtype=amp_dt):
                loss = m(x[:, :-1], x[:, 1:])
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(12):
            with torch.autocast("cuda", dtype=amp_dt):
                loss = m(x[:, :-1], x[:, 1:])
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        res[mode] = {"ms_per_step": (time.time() - t0) * 1000.0 / 12.0}
    print("COMPILE_BENCH:", json.dumps(res), flush=True)
    return res


def main() -> None:
    if "--worker" in sys.argv:
        idx = sys.argv.index("--worker")
        d, nl, nh, nkv = int(sys.argv[idx + 1]), int(sys.argv[idx + 2]), int(sys.argv[idx + 3]), int(sys.argv[idx + 4])
        mode = sys.argv[idx + 5]
        _probe_worker(d, nl, nh, nkv, mode)
        return

    _setup_repo()
    import torch
    from openfrugal.model import GPT, ModelCfg

    print("=== Environment ===", flush=True)
    print("GPU:", torch.cuda.get_device_name(0), "VRAM_GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "cap:", torch.cuda.get_device_capability(0), "count:", torch.cuda.device_count(), flush=True)
    subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)

    configs = [
        ("0.51B", 1280, 22, 16, 4),
        ("1.04B", 1536, 32, 24, 6),
        ("1.52B", 2048, 22, 16, 4),
        ("2.06B", 2048, 30, 16, 4),
        ("3.02B", 2560, 28, 20, 4),
        ("4.06B", 3072, 26, 24, 6),
        ("5.04B", 3584, 24, 28, 7),
        ("5.91B", 4096, 32, 32, 8),
        ("6.97B", 4096, 38, 32, 8),
    ]
    modes = ["base_2023", "v4_pure_gpu", "v5_8bit_fused_gpu", "v5_8bit_fused_cpu", "v5_4bit_fused_gpu", "v5_4bit_fused_cpu"]
    oomed = {m: False for m in modes}

    results = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_vram_mb": torch.cuda.get_device_properties(0).total_memory / 1e6,
        "gpu_cap": list(torch.cuda.get_device_capability(0)),
        "configs": [],
        "rows": {},
    }
    for label, d, nl, nh, nkv in configs:
        with torch.device("meta"):
            mm = GPT(ModelCfg(vocab=32000, d=d, n_layer=nl, n_head=nh, n_kv_head=nkv, seq=512, mlp_type="swiglu", use_qk_norm=True, use_learned_rmsnorm=True, tie_embeddings=False))
            pt, pn = mm.n_params_total(), mm.n_params_nonemb()
        results["configs"].append({"label": label, "d": d, "n_layer": nl, "n_head": nh, "n_kv_head": nkv, "params_total": pt, "params_nonemb": pn})
        results["rows"][label] = {}
        for mode in modes:
            if oomed[mode]:
                results["rows"][label][mode] = {"status": "oom_skipped_larger"}
                print(f"  {label:6s} ({pt/1e9:.2f}B) | {mode:18s} -> OOM (skipped larger)", flush=True)
                continue
            proc = subprocess.run(
                [sys.executable, __file__, "--worker", str(d), str(nl), str(nh), str(nkv), mode],
                capture_output=True, text=True, check=False,
            )
            parsed = None
            for line in proc.stdout.splitlines():
                if line.startswith("PROBE_JSON:"):
                    parsed = json.loads(line[len("PROBE_JSON:"):])
            if parsed is None:
                parsed = {"status": "error", "error": (proc.stderr or proc.stdout)[-240:]}
            if parsed.get("status") == "oom":
                oomed[mode] = True
            results["rows"][label][mode] = parsed
            st = (
                f"{parsed['peak_vram_mb']:.0f} MB GPU | {parsed.get('peak_rss_mb',0):.0f} MB RSS ({parsed['ms_per_step']:.0f} ms)"
                if parsed.get("status") == "ok"
                else str(parsed.get("status", "err")).upper()
            )
            print(f"  {label:6s} ({pt/1e9:.2f}B) | {mode:18s} -> {st}", flush=True)

    results["live_1_5b_check"] = _live_1_5b_check()
    results["compile_bench"] = _compile_bench()

    out_path = "/kaggle/working/v6_kaggle_vram_probe.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        # Ensure repo is importable in child process
        if os.path.isdir("/kaggle/working/repo"):
            os.chdir("/kaggle/working/repo")
            sys.path.insert(0, "/kaggle/working/repo")
        main()
    else:
        main()
