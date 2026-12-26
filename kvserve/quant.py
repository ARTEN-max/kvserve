"""Python wrappers around the C++ INT8 / INT4 weight-quantization kernels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from kvserve import _C


def _as_f32_numpy(weight: torch.Tensor) -> np.ndarray:
    return weight.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()


@dataclass
class QuantizedLinear:
    """Weight-only quantized replacement for `y = x @ W.T`."""

    mode: str
    in_features: int
    out_features: int
    fp32_weight: torch.Tensor | None
    packed: object | None
    use_cpp_kernels: bool
    bias: torch.Tensor | None = None

    def dequantized_weight(self) -> torch.Tensor:
        if self.mode == "none":
            assert self.fp32_weight is not None
            return self.fp32_weight
        if self.mode == "int8":
            arr = _C.dequantize_int8(self.packed)
        elif self.mode == "int4":
            arr = _C.dequantize_int4(self.packed)
        else:
            raise ValueError(self.mode)
        return torch.from_numpy(np.array(arr, copy=True))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        if self.mode == "none" or not self.use_cpp_kernels:
            w = self.dequantized_weight().to(device=x.device, dtype=x.dtype)
            y = x2 @ w.t()
        else:
            x_np = _as_f32_numpy(x2)
            if self.mode == "int8":
                y_np = _C.gemm_int8(x_np, self.packed)
            elif self.mode == "int4":
                y_np = _C.gemm_int4(x_np, self.packed)
            else:
                raise ValueError(self.mode)
            y = torch.from_numpy(np.array(y_np, copy=True)).to(
                device=x.device, dtype=x.dtype
            )
        if self.bias is not None:
            y = y + self.bias
        return y.reshape(*orig_shape[:-1], self.out_features)

    def weight_bytes(self) -> int:
        if self.mode == "none":
            assert self.fp32_weight is not None
            return int(self.fp32_weight.numel() * self.fp32_weight.element_size())
        if self.mode == "int8":
            return int(self.out_features * self.in_features + self.out_features * 4)
        # INT4: 0.5 byte per weight + FP32 scale per group.
        groups = (self.in_features + self.packed.group_size - 1) // self.packed.group_size
        packed = self.out_features * ((self.in_features + 1) // 2)
        scales = self.out_features * groups * 4
        return int(packed + scales)


def quantize_weight(
    weight: torch.Tensor,
    mode: str,
    group_size: int = 32,
    use_cpp_kernels: bool = False,
) -> QuantizedLinear:
    if weight.ndim != 2:
        raise ValueError("expected 2-D weight [out, in]")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    w = weight.detach().to(dtype=torch.float32, device="cpu").contiguous()
    if mode == "none":
        return QuantizedLinear(
            mode="none",
            in_features=in_features,
            out_features=out_features,
            fp32_weight=w,
            packed=None,
            use_cpp_kernels=False,
        )
    w_np = w.numpy()
    if mode == "int8":
        packed = _C.quantize_int8_per_channel(w_np)
    elif mode == "int4":
        packed = _C.quantize_int4_grouped(w_np, group_size)
    else:
        raise ValueError(f"unknown quantization mode {mode}")
    return QuantizedLinear(
        mode=mode,
        in_features=in_features,
        out_features=out_features,
        fp32_weight=None,
        packed=packed,
        use_cpp_kernels=use_cpp_kernels,
    )


def reconstruction_error(weight: torch.Tensor, qlinear: QuantizedLinear) -> dict[str, float]:
    w = weight.detach().to(dtype=torch.float32, device="cpu")
    hat = qlinear.dequantized_weight()
    diff = (w - hat).abs()
    cos = torch.nn.functional.cosine_similarity(
        w.reshape(1, -1), hat.reshape(1, -1)
    ).item()
    return {
        "max_abs": float(diff.max().item()),
        "mean_abs": float(diff.mean().item()),
        "rmse": float(torch.sqrt((diff * diff).mean()).item()),
        "cosine": float(cos),
    }
