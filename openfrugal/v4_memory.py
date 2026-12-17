"""
Memory-compression and low-precision training primitives for OpenFrugal-Dense v4:
  1. Exact IEEE-754 FP32 -> BF16 Stochastic Rounding (fp32_to_bf16_sr, add_bf16_sr_)
  2. Exact Chunked Cross-Entropy Loss (ChunkedCrossEntropy / chunked_cross_entropy)
     - Never materializes the (B*T, V) logit tensor in VRAM
     - Supports z-loss and arbitrary reduction ("mean", "none") with exact gradients
  3. Blockwise 8-Bit Optimizer State Quantization + Optional Pinned CPU Offload
 *     - Signed INT8 blockwise quantization (block_size=128) for 1st-moment / Muon buffers
     - Sqrt-compressed UINT8 blockwise quantization for non-negative 2nd moments (v_t)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@torch.no_grad()
def fp32_to_bf16_sr(y: torch.Tensor) -> torch.Tensor:
    """Stochastically round a finite FP32 tensor to BF16 using IEEE-754 bit-level ULP noise."""
    yf = y.float().contiguous()
    bits = yf.view(torch.int32)
    sign = bits & (-2147483648)
    # Clamp magnitude below max finite BF16 rounding threshold so +rand never produces Inf/NaN.
    mag = (bits & 0x7FFFFFFF).clamp_max(0x7F7EFFFF)
    rand = torch.randint(0, 65536, yf.shape, device=yf.device, dtype=torch.int32)
    mag_rounded = (mag + rand) & 0x7FFF0000
    return (sign | mag_rounded).view(torch.float32).to(torch.bfloat16)


@torch.no_grad()
def add_bf16_sr_(w_bf16: torch.Tensor, delta_fp32: torch.Tensor) -> torch.Tensor:
    """Apply an FP32 update delta in-place to a BF16 parameter via stochastic rounding."""
    y = w_bf16.float().add_(delta_fp32)
    w_bf16.copy_(fp32_to_bf16_sr(y))
    return w_bf16


class ChunkedCrossEntropy(torch.autograd.Function):
    """Exact cross-entropy (+ optional z-loss) computed in token chunks without (N, V) allocation."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        targets: torch.Tensor,
        weight: torch.Tensor,
        chunk_size: int = 512,
        z_loss_coeff: float = 0.0,
        reduction: str = "mean",
    ) -> torch.Tensor:
        h_flat = h.reshape(-1, h.size(-1)).contiguous()
        t_flat = targets.reshape(-1).contiguous()
        n_tok = h_flat.size(0)
        mm_dtype = h_flat.dtype
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

        losses = torch.empty((n_tok,), device=h_flat.device, dtype=torch.float32)
        with torch.no_grad():
            for start in range(0, n_tok, chunk_size):
                end = min(n_tok, start + chunk_size)
                h_c = h_flat[start:end]
                t_c = t_flat[start:end]
                lg_c = F.linear(h_c, w_mm).float()
                lse = torch.logsumexp(lg_c, dim=-1)
                tgt_lg = lg_c.gather(-1, t_c.unsqueeze(-1)).squeeze(-1)
                ce_c = lse - tgt_lg
                if z_loss_coeff > 0.0 and reduction == "mean":
                    ce_c = ce_c + z_loss_coeff * (lse * lse)
                losses[start:end] = ce_c

        ctx.save_for_backward(h_flat, t_flat, weight)
        ctx.chunk_size = int(chunk_size)
        ctx.z_loss_coeff = float(z_loss_coeff)
        ctx.reduction = reduction
        ctx.h_shape = h.shape
        ctx.t_shape = targets.shape

        if reduction == "mean":
            return losses.mean()
        if reduction == "sum":
            return losses.sum()
        if reduction == "none":
            return losses.view(targets.shape)
        raise ValueError(f"Unsupported reduction: {reduction}")

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h_flat, t_flat, weight = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        z_loss_coeff = ctx.z_loss_coeff
        reduction = ctx.reduction
        n_tok = h_flat.size(0)

        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[2]
        mm_dtype = h_flat.dtype
        w_mm = weight if weight.dtype == mm_dtype else weight.to(mm_dtype)

        grad_h = torch.empty_like(h_flat) if need_h else None
        grad_w_fp32 = torch.zeros_like(weight, dtype=torch.float32) if need_w else None

        if reduction == "mean":
            go_mean = grad_output.float() / float(max(1, n_tok))
            go_flat = None
        elif reduction == "sum":
            go_mean = grad_output.float()
            go_flat = None
        else:
            go_mean = None
            go_flat = grad_output.reshape(-1).float()

        for start in range(0, n_tok, chunk_size):
            end = min(n_tok, start + chunk_size)
            c_len = end - start
            h_c = h_flat[start:end]
            t_c = t_flat[start:end]

            lg_c = F.linear(h_c, w_mm).float()
            lse = torch.logsumexp(lg_c, dim=-1)
            probs = torch.exp(lg_c - lse.unsqueeze(-1))
            d_lg = probs.clone()
            row_ix = torch.arange(c_len, device=lg_c.device, dtype=torch.long)
            d_lg[row_ix, t_c] -= 1.0
            if z_loss_coeff > 0.0 and reduction == "mean":
                d_lg.add_(probs * (2.0 * z_loss_coeff * lse).unsqueeze(-1))

            if go_mean is not None:
                d_lg.mul_(go_mean)
            else:
                d_lg.mul_(go_flat[start:end].unsqueeze(-1))

            d_lg_m = d_lg.to(mm_dtype)
            if need_h:
                grad_h[start:end] = d_lg_m @ w_mm
            if need_w:
                grad_w_fp32.add_((d_lg_m.T @ h_c).float())

        out_h = grad_h.view(ctx.h_shape) if need_h else None
        out_w = grad_w_fp32.to(weight.dtype) if need_w else None
        return out_h, None, out_w, None, None, None


def chunked_cross_entropy(
    h: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_size: int = 512,
    z_loss_coeff: float = 0.0,
    reduction: str = "mean",
) -> torch.Tensor:
    return ChunkedCrossEntropy.apply(h, targets, weight, int(chunk_size), float(z_loss_coeff), reduction)


@dataclass
class QuantizedState8bit:
    q: torch.Tensor
    scale: torch.Tensor
    orig_shape: tuple[int, ...]
    numel: int
    mode: str = "signed"
    block_size: int = 128


@torch.no_grad()
def quantize_state_8bit(
    x: torch.Tensor,
    mode: str = "signed",
    block_size: int = 128,
    cpu_offload: bool = False,
) -> QuantizedState8bit:
    """Quantize an FP32/BF16 optimizer state tensor into 8-bit blocks with FP32 per-block scales."""
    orig_shape = tuple(x.shape)
    flat = x.float().reshape(-1)
    numel = flat.numel()
    rem = numel % block_size
    if rem != 0:
        flat = F.pad(flat, (0, block_size - rem))
    blocks = flat.view(-1, block_size)

    if mode == "signed":
        scale = (blocks.abs().amax(dim=-1, keepdim=True).clamp_min(1e-35)) / 127.0
        q = (blocks / scale).round().clamp(-127.0, 127.0).to(torch.int8)
    elif mode == "sqrt_nonneg":
        s_blk = blocks.clamp_min(0.0).sqrt()
        scale = (s_blk.amax(dim=-1, keepdim=True).clamp_min(1e-35)) / 255.0
        q = (s_blk / scale).round().clamp(0.0, 255.0).to(torch.uint8)
    else:
        raise ValueError(f"Unknown 8-bit quantization mode: {mode}")

    scale_fp32 = scale.float()
    if cpu_offload and q.is_cuda:
        q = q.to("cpu", non_blocking=False).pin_memory()
        scale_fp32 = scale_fp32.to("cpu", non_blocking=False).pin_memory()
    elif cpu_offload and q.device.type != "cpu":
        q = q.cpu()
        scale_fp32 = scale_fp32.cpu()

    return QuantizedState8bit(
        q=q,
        scale=scale_fp32,
        orig_shape=orig_shape,
        numel=numel,
        mode=mode,
        block_size=block_size,
    )


@torch.no_grad()
def dequantize_state_8bit(qs: QuantizedState8bit, device: torch.device) -> torch.Tensor:
    """Reconstruct FP32 tensor on target device from a QuantizedState8bit container."""
    q_dev = qs.q if qs.q.device == device else qs.q.to(device, non_blocking=True)
    s_dev = qs.scale if qs.scale.device == device else qs.scale.to(device, non_blocking=True)
    vals = q_dev.float() * s_dev.float()
    if qs.mode == "sqrt_nonneg":
        vals = vals.square()
    return vals.reshape(-1)[:qs.numel].reshape(qs.orig_shape).contiguous()


@torch.no_grad()
def get_state_tensor(
    st: dict,
    key: str,
    device: torch.device,
    default_shape: tuple[int, ...] | None = None,
    default_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Read an optimizer state tensor (GPU Tensor, CPU-offloaded Tensor, or QuantizedState8bit) onto device."""
    val = st.get(key)
    if val is None:
        if default_shape is None:
            raise KeyError(f"Missing optimizer state key '{key}' with no default_shape")
        return torch.zeros(default_shape, device=device, dtype=default_dtype)
    if isinstance(val, QuantizedState8bit):
        return dequantize_state_8bit(val, device)
    if val.device != device:
        return val.to(device, non_blocking=True)
    return val


@torch.no_grad()
def set_state_tensor(
    st: dict,
    key: str,
    tensor: torch.Tensor,
    state_8bit: bool = False,
    mode: str = "signed",
    cpu_offload: bool = False,
    block_size: int = 128,
) -> None:
    """Store an optimizer state tensor, optionally quantized to 8-bit and/or offloaded to pinned CPU RAM."""
    if state_8bit:
        st[key] = quantize_state_8bit(tensor, mode=mode, block_size=block_size, cpu_offload=cpu_offload)
        return
    if cpu_offload:
        t_cpu = tensor.detach().to("cpu", non_blocking=False)
        if torch.cuda.is_available():
            t_cpu = t_cpu.pin_memory()
        st[key] = t_cpu
        return
    st[key] = tensor


def clone_state_value(v):
    """Deep-clone any optimizer state value (Tensor, QuantizedState8bit, or scalar)."""
    if isinstance(v, QuantizedState8bit):
        q_c = v.q.clone()
        s_c = v.scale.clone()
        if q_c.device.type == "cpu" and torch.cuda.is_available():
            q_c = q_c.pin_memory()
            s_c = s_c.pin_memory()
        return QuantizedState8bit(
            q=q_c,
            scale=s_c,
            orig_shape=v.orig_shape,
            numel=v.numel,
            mode=v.mode,
            block_size=v.block_size,
        )
    if torch.is_tensor(v):
        vc = v.clone()
        if vc.device.type == "cpu" and vc.ndim > 0 and torch.cuda.is_available():
            vc = vc.pin_memory()
        return vc
    return v
