"""v5 ultra-low-memory & Chinchilla trajectory helpers:
- 4-bit Subspace-Preserving quantization (4-bit-Muon-GRASP) with FP32 scales
- Unified 4/8/32-bit optimizer state read/write/clone helpers
- Hook-based Fused Backward Optimizer Stepping (0 B/param persistent GPU grads)
- CPU-only LAWA trajectory weight averaging during cooldown (0% inference cost)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable

import torch

from .v4_memory import (
    QuantizedState8bit,
    quantize_state_8bit,
    dequantize_state_8bit,
)


@dataclass
class QuantizedState4bitGRASP:
    """Packed 4-bit blockwise quantized state with optional rank-r BF16 subspace sketch.

    Stores:
      - ``packed``: ``uint8`` tensor of length ``ceil(padded_numel / 2)`` holding two
        4-bit nibbles per byte (low nibble = even index, high nibble = odd index).
      - ``scale``: ``float32`` per-block absmax scale (never FP16, avoiding rare-token underflow).
      - ``u``, ``b``: optional rank-r low-rank subspace factors in ``bfloat16`` for 2D+
        matrices (``X ~= u @ b + dequant(packed)``), preserving dominant singular directions.
    """

    packed: torch.Tensor
    scale: torch.Tensor
    orig_shape: tuple[int, ...]
    numel: int
    padded_numel: int
    mode: str = "signed"  # "signed" ([-7, +7] -> [0, 14]) or "unsigned" ([0, 15])
    block_size: int = 128
    u: torch.Tensor | None = None
    b: torch.Tensor | None = None
    mat_rows: int = 0
    mat_cols: int = 0


def _compute_grasp_subspace(
    t: torch.Tensor,
    rank: int = 2,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, int, int]:
    """Extract a fast rank-r randomized subspace sketch (U, B) for 2D+ matrices."""
    if t.ndim < 2 or rank <= 0:
        return None, None, t.detach().float().reshape(-1), 0, 0
    rows = t.shape[0]
    cols = t.numel() // rows
    if min(rows, cols) < 32 or t.numel() < 8192:
        return None, None, t.detach().float().reshape(-1), 0, 0

    mat = t.detach().float().reshape(rows, cols)
    # Deterministic per-shape probe keeps overhead tiny and avoids RNG perturbation.
    g = torch.Generator(device=mat.device)
    g.manual_seed(1337 + rows * 31 + cols)
    probe = torch.randn((cols, rank), generator=g, device=mat.device, dtype=torch.float32)
    y = mat @ probe
    # 1 power step sharpens top-r singular subspace capture cheaply.
    y = mat @ (mat.T @ y)
    if float(y.abs().max().item()) == 0.0:
        return None, None, mat.reshape(-1), 0, 0
    q_u, _ = torch.linalg.qr(y, mode="reduced")
    del y, probe
    q_u_bf = q_u.to(torch.bfloat16).contiguous()
    del q_u
    b_bf = (q_u_bf.float().T @ mat).to(torch.bfloat16).contiguous()
    resid = mat - (q_u_bf.float() @ b_bf.float())
    del mat
    return q_u_bf, b_bf, resid.reshape(-1), rows, cols


@torch.no_grad()
def quantize_state_4bit_grasp(
    t: torch.Tensor,
    mode: str = "signed",
    block_size: int = 128,
    subspace_rank: int = 2,
    offload_cpu: bool = False,
) -> QuantizedState4bitGRASP:
    """Quantize a tensor to packed 4-bit with optional rank-r BF16 subspace protection."""
    orig_shape = tuple(t.shape)
    numel = t.numel()

    if mode == "signed" and subspace_rank > 0:
        u, b, flat, mat_rows, mat_cols = _compute_grasp_subspace(t, rank=subspace_rank)
    else:
        u, b, mat_rows, mat_cols = None, None, 0, 0
        flat = t.detach().float().reshape(-1)

    pad = (-numel) % block_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=torch.float32)], dim=0)
    # Ensure even total length so two 4-bit nibbles pack cleanly into uint8 bytes.
    if flat.numel() % 2 != 0:
        flat = torch.cat([flat, torch.zeros(1, device=flat.device, dtype=torch.float32)], dim=0)

    blocks = flat[: ((numel + block_size - 1) // block_size) * block_size].reshape(-1, block_size)
    if mode == "signed":
        scale = blocks.abs().amax(dim=1).clamp_min(1e-35) / 7.0
        scaled = blocks / scale[:, None]
        q = torch.floor(scaled + torch.rand_like(scaled)).clamp(-7.0, 7.0) + 7.0
        q_u8 = q.to(torch.uint8).reshape(-1)
    elif mode == "unsigned":
        flat_pos = blocks.clamp_min(0.0)
        scale = flat_pos.amax(dim=1).clamp_min(1e-35) / 15.0
        q = torch.round(flat_pos / scale[:, None]).clamp(0.0, 15.0)
        q_u8 = q.to(torch.uint8).reshape(-1)
    elif mode == "sqrt_nonneg":
        flat_pos = blocks.clamp_min(0.0)
        sq = flat_pos.sqrt()
        scale = sq.amax(dim=1).clamp_min(1e-35) / 15.0
        q = torch.round(sq / scale[:, None]).clamp(0.0, 15.0)
        # Never round a strictly positive variance to 0 in Adam second moments.
        q = torch.where((flat_pos > 0.0) & (q < 1.0), torch.ones_like(q), q)
        q_u8 = q.to(torch.uint8).reshape(-1)
    else:
        raise ValueError(f"Unknown 4-bit quantization mode: {mode}")

    # Trim padding beyond even(numel) to save memory while preserving full block scales.
    even_numel = numel + (numel % 2)
    q_u8 = q_u8[:even_numel]
    packed = (q_u8[0::2] & 0x0F) | ((q_u8[1::2] & 0x0F) << 4)
    packed = packed.contiguous()
    scale = scale.to(torch.float32).contiguous()

    if offload_cpu and packed.device.type != "cpu":
        packed = packed.to("cpu", non_blocking=True)
        scale = scale.to("cpu", non_blocking=True)
        if u is not None:
            u = u.to("cpu", non_blocking=True)
            b = b.to("cpu", non_blocking=True)

    return QuantizedState4bitGRASP(
        packed=packed,
        scale=scale,
        orig_shape=orig_shape,
        numel=numel,
        padded_numel=even_numel,
        mode=mode,
        block_size=block_size,
        u=u,
        b=b,
        mat_rows=mat_rows,
        mat_cols=mat_cols,
    )


@torch.no_grad()
def dequantize_state_4bit_grasp(
    qs: QuantizedState4bitGRASP,
    device: torch.device,
) -> torch.Tensor:
    """Reconstruct FP32 tensor from 4-bit GRASP state on the requested device."""
    packed = qs.packed.to(device, non_blocking=True)
    scale = qs.scale.to(device, non_blocking=True)

    lo = packed & 0x0F
    hi = (packed >> 4) & 0x0F
    q_u8 = torch.empty(qs.padded_numel, device=device, dtype=torch.uint8)
    q_u8[0::2] = lo
    q_u8[1::2] = hi
    q_u8 = q_u8[: qs.numel]

    n_full_blocks = qs.numel // qs.block_size
    rem = qs.numel % qs.block_size
    if qs.mode == "signed":
        vals = q_u8.float() - 7.0
    elif qs.mode in ("unsigned", "sqrt_nonneg"):
        vals = q_u8.float()
    else:
        raise ValueError(f"Unknown 4-bit quantization mode: {qs.mode}")

    if rem == 0:
        out_flat = (vals.reshape(-1, qs.block_size) * scale[:, None]).reshape(-1)
    else:
        parts = []
        if n_full_blocks > 0:
            full_part = (
                vals[: n_full_blocks * qs.block_size].reshape(n_full_blocks, qs.block_size)
                * scale[:n_full_blocks, None]
            ).reshape(-1)
            parts.append(full_part)
        tail_part = vals[n_full_blocks * qs.block_size :] * scale[n_full_blocks]
        parts.append(tail_part)
        out_flat = torch.cat(parts, dim=0)

    if qs.mode == "sqrt_nonneg":
        out_flat = out_flat.square()

    out = out_flat.reshape(qs.orig_shape)
    if qs.u is not None and qs.b is not None:
        u = qs.u.to(device, non_blocking=True).float()
        b = qs.b.to(device, non_blocking=True).float()
        out = out + (u @ b).reshape(qs.orig_shape)
    return out


def state_bytes(val) -> int:
    """Return exact tensor storage footprint in bytes for a state entry."""
    if isinstance(val, QuantizedState4bitGRASP):
        total = val.packed.numel() * val.packed.element_size()
        total += val.scale.numel() * val.scale.element_size()
        if val.u is not None:
            total += val.u.numel() * val.u.element_size()
        if val.b is not None:
            total += val.b.numel() * val.b.element_size()
        return int(total)
    if isinstance(val, QuantizedState8bit):
        return int(val.q.numel() * val.q.element_size() + val.scale.numel() * val.scale.element_size())
    if isinstance(val, torch.Tensor):
        return int(val.numel() * val.element_size())
    return 0


@torch.no_grad()
def get_state_tensor(
    st: dict,
    key: str,
    device: torch.device,
    default_shape: tuple[int, ...] | None = None,
    default_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Read an optimizer state entry (Tensor, 8-bit, or 4-bit GRASP) onto ``device``."""
    val = st.get(key)
    if val is None:
        if default_shape is None:
            raise KeyError(f"Missing optimizer state key '{key}' with no default_shape")
        return torch.zeros(default_shape, device=device, dtype=default_dtype)
    if isinstance(val, QuantizedState4bitGRASP):
        return dequantize_state_4bit_grasp(val, device)
    if isinstance(val, QuantizedState8bit):
        return dequantize_state_8bit(val, device)
    if val.device != device:
        return val.to(device, non_blocking=True)
    return val


def get_process_rss_mb() -> float:
    """Return current process resident set size (RSS) in MB (decimal, 1e6 bytes)."""
    try:
        import os

        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            get_proc = ctypes.windll.kernel32.GetCurrentProcess
            get_proc.restype = wintypes.HANDLE
            handle = get_proc()
            psapi_fn = ctypes.windll.psapi.GetProcessMemoryInfo
            psapi_fn.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            psapi_fn.restype = wintypes.BOOL
            if psapi_fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / 1e6
        else:
            import resource

            return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1e3
    except Exception:
        pass
    return 0.0


@torch.no_grad()
def set_state_tensor(
    st: dict,
    key: str,
    tensor: torch.Tensor,
    state_bits: int = 32,
    state_8bit: bool = False,
    cpu_offload: bool = False,
    mode: str = "signed",
    block_size: int = 128,
    subspace_rank: int = 2,
) -> None:
    """Store an optimizer state tensor according to active bitwidth and offload policy."""
    bits = state_bits if state_bits in (4, 8, 32) else (8 if state_8bit else 32)
    if bits == 4:
        st[key] = quantize_state_4bit_grasp(
            tensor,
            mode=mode,
            block_size=block_size,
            subspace_rank=subspace_rank,
            offload_cpu=cpu_offload,
        )
    elif bits == 8:
        m8 = "sqrt_nonneg" if mode == "unsigned" else mode
        st[key] = quantize_state_8bit(
            tensor, mode=m8, block_size=block_size, cpu_offload=cpu_offload
        )
    elif cpu_offload:
        st[key] = tensor.detach().to("cpu", non_blocking=True)
    else:
        st[key] = tensor.detach()


def clone_state_value(val, device: torch.device | None = None):
    """Deep-copy an optimizer state entry (Tensor, 8-bit, or 4-bit GRASP)."""
    if isinstance(val, QuantizedState4bitGRASP):
        tgt = device if device is not None else val.packed.device
        return QuantizedState4bitGRASP(
            packed=val.packed.to(tgt).clone(),
            scale=val.scale.to(tgt).clone(),
            orig_shape=val.orig_shape,
            numel=val.numel,
            padded_numel=val.padded_numel,
            mode=val.mode,
            block_size=val.block_size,
            u=val.u.to(tgt).clone() if val.u is not None else None,
            b=val.b.to(tgt).clone() if val.b is not None else None,
            mat_rows=val.mat_rows,
            mat_cols=val.mat_cols,
        )
    if isinstance(val, QuantizedState8bit):
        tgt = device if device is not None else val.q.device
        return QuantizedState8bit(
            q=val.q.to(tgt).clone(),
            scale=val.scale.to(tgt).clone(),
            orig_shape=val.orig_shape,
            numel=val.numel,
            mode=val.mode,
            block_size=val.block_size,
        )
    if isinstance(val, torch.Tensor):
        tgt = device if device is not None else val.device
        return val.to(tgt).clone()
    return val


class FusedBackwardManager:
    """Per-parameter post-accumulate gradient hook for zero persistent GPU gradients.

    When ``accum_steps == 1``, each parameter steps immediately during ``loss.backward()``
    as soon as its gradient is produced, then clears ``p.grad = None``.
    When ``accum_steps > 1``, intermediate micro-steps offload ``p.grad`` to CPU accumulation
    buffers (``0`` persistent GPU gradient bytes), and the final micro-step merges the CPU
    gradient back onto GPU, applies the optimizer update immediately, and frees ``p.grad``.
    """

    def __init__(
        self,
        optimizers: Iterable[torch.optim.Optimizer],
        grad_clip: float = 1.0,
        accum_steps: int = 1,
        total_params: int = 0,
    ):
        self.optimizers = list(optimizers)
        self.grad_clip = float(grad_clip)
        self.accum_steps = max(1, int(accum_steps))
        self.total_params = int(total_params)
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._param_to_opt: dict[int, torch.optim.Optimizer] = {}
        self._cpu_accums: dict[int, torch.Tensor] = {}
        self._micro_idx: int = 0
        self._enabled: bool = False
        self._prev_grad_norm: float | None = None
        self._running_norm_sq: float = 0.0
        self._step_clip_scale: float = 1.0
        self.last_ns_flops: float = 0.0
        self._accum_dtype = torch.float32 if total_params <= 200_000_000 else torch.bfloat16

        self._register_hooks()

    def _register_hooks(self) -> None:
        for opt in self.optimizers:
            for group in opt.param_groups:
                for p in group["params"]:
                    if not p.requires_grad:
                        continue
                    pid = id(p)
                    self._param_to_opt[pid] = opt
                    h = p.register_post_accumulate_grad_hook(self._make_hook(p, opt))
                    self._handles.append(h)

    def _make_hook(self, param: torch.Tensor, opt: torch.optim.Optimizer) -> Callable:
        pid = id(param)

        @torch.no_grad()
        def _hook(p: torch.Tensor) -> None:
            if not self._enabled or p.grad is None:
                return
            g = p.grad
            is_last_micro = self._micro_idx >= (self.accum_steps - 1)

            if self.accum_steps > 1:
                if not is_last_micro:
                    buf = self._cpu_accums.get(pid)
                    g_cpu = g.detach().to("cpu", dtype=self._accum_dtype)
                    if buf is None:
                        self._cpu_accums[pid] = g_cpu
                    else:
                        buf.add_(g_cpu)
                    p.grad = None
                    return
                buf = self._cpu_accums.pop(pid, None)
                if buf is not None:
                    g = g.float() + buf.to(device=g.device, dtype=torch.float32)
                    g = g.to(dtype=p.grad.dtype)
                    p.grad = g

            # Track global gradient norm for lagged clipping + immediate per-parameter spike protection.
            g_norm_sq = float(g.float().pow(2).sum().item())
            self._running_norm_sq += g_norm_sq
            scale_clip = self._step_clip_scale if (self.grad_clip > 0.0 and self._step_clip_scale < 1.0) else 1.0
            g_norm = math.sqrt(g_norm_sq) * scale_clip
            if self.grad_clip > 0.0 and g_norm > self.grad_clip:
                scale_clip *= self.grad_clip / (g_norm + 1e-8)
            if scale_clip < 1.0:
                g.mul_(scale_clip)

            self.last_ns_flops += float(opt.step_param(p))
            p.grad = None

        return _hook

    def begin_step(self, accum_steps: int | None = None) -> None:
        if accum_steps is not None:
            self.accum_steps = max(1, int(accum_steps))
        self._micro_idx = 0
        self._running_norm_sq = 0.0
        self.last_ns_flops = 0.0
        if self.grad_clip > 0.0 and self._prev_grad_norm is not None and self._prev_grad_norm > self.grad_clip:
            self._step_clip_scale = self.grad_clip / max(self._prev_grad_norm, 1e-8)
        else:
            self._step_clip_scale = 1.0
        self._enabled = True

    def end_micro_step(self) -> None:
        self._micro_idx += 1

    def end_step(self) -> float:
        """Disable hooks after backward and record global grad norm for next step."""
        self._enabled = False
        norm = math.sqrt(max(self._running_norm_sq, 0.0))
        self._prev_grad_norm = norm
        self._cpu_accums.clear()
        return norm

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._cpu_accums.clear()
        self._enabled = False


class LAWAWeightAverager:
    """CPU-only running average of model parameters during cooldown (0 GPU VRAM overhead)."""

    def __init__(self, model: torch.nn.Module):
        self._cpu_avg: dict[str, torch.Tensor] = {}
        self.count: int = 0
        for name, p in model.named_parameters():
            self._cpu_avg[name] = p.detach().to("cpu", dtype=torch.float32).clone()
        self.count = 1

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.count += 1
        inv_n = 1.0 / float(self.count)
        for name, p in model.named_parameters():
            buf = self._cpu_avg.get(name)
            p_cpu = p.detach().to("cpu", dtype=torch.float32)
            if buf is None or buf.shape != p_cpu.shape:
                self._cpu_avg[name] = p_cpu.clone()
            else:
                buf.lerp_(p_cpu, inv_n)

    @torch.no_grad()
    def load_averaged_into(self, model: torch.nn.Module) -> dict[str, torch.Tensor]:
        """Swap averaged CPU weights into ``model`` and return backup CPU snapshot."""
        backup: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            backup[name] = p.detach().to("cpu").clone()
            avg = self._cpu_avg.get(name)
            if avg is not None and avg.shape == p.shape:
                p.copy_(avg.to(device=p.device, dtype=p.dtype))
        return backup

    @torch.no_grad()
    def restore_backup(self, model: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        for name, p in model.named_parameters():
            if name in backup:
                p.copy_(backup[name].to(device=p.device, dtype=p.dtype))
