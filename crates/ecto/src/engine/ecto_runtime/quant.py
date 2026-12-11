"""Weight quantization for the denoiser."""

# ruff: noqa: F401, E402

import argparse
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

from .base import (  # noqa: F401
    log,
    module_gb,
)

# ---------------------------------------------------------------- quantization & attention stack


def maybe_quantize_module(mod, method: str, label: str) -> str | None:
    if mod is None or method == "off":
        return None
    try:
        from torchao.quantization import float8_weight_only, int8_weight_only, quantize_
    except Exception as exc:
        log(f"Quantization '{method}' skipped for {label} (install torchao to enable): {exc}")
        return None
    try:
        qcfg = float8_weight_only() if method == "fp8" else int8_weight_only()
        quantize_(mod, qcfg)
        return method
    except Exception as exc:
        log(f"Quantization '{method}' failed for {label}: {exc}")
        return None


def _w8a8_linear_cls(torch_mod):
    nn, F = torch_mod.nn, torch_mod.nn.functional

    class W8A8Linear(nn.Module):
        """int8 x int8 matmul on tensor cores (Turing+), int32 accumulate.

        Weights: int8 + one fp32 scale per output row (quantized once). Activations: quantized per
        token (row) on every call. y = (Xq @ Wq^T) * x_scale * w_scale + bias. Tiny batches or shapes
        the int8 kernel can't take fall back to a dequantized fp16 matmul (same result, no speedup)."""

        def __init__(self, lin):
            super().__init__()
            w = lin.weight.detach().float()
            scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
            self.in_features, self.out_features = lin.in_features, lin.out_features
            self.weight = nn.Parameter((w / scale[:, None]).round().clamp(-127, 127).to(torch_mod.int8), requires_grad=False)
            self.w_scale = nn.Parameter(scale, requires_grad=False)
            self.bias = lin.bias
            self.int8_ok = self.in_features % 8 == 0 and self.out_features % 8 == 0

        def forward(self, x):
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            if not self.int8_ok or x2.shape[0] <= 16:
                w = self.weight.to(x.dtype) * self.w_scale.to(x.dtype)[:, None]
                return F.linear(x, w, self.bias)
            xf = x2.float()
            xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            xq = (xf / xs).round().clamp(-127, 127).to(torch_mod.int8)
            y = torch_mod._int_mm(xq, self.weight.t()).float() * xs * self.w_scale[None, :]
            if self.bias is not None:
                y = y + self.bias.float()
            return y.to(x.dtype).reshape(*shp[:-1], self.out_features)

    return W8A8Linear


def quantize_denoiser_w8a8(denoiser, torch_mod, hw) -> str | None:
    """Swap every nn.Linear inside the repeated transformer blocks for W8A8Linear. Embeddings, the
    timestep MLP and the output head stay fp16 (small, and most sensitive)."""
    blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
    if blocks is None:
        log("w8a8 skipped: no transformer blocks found.")
        return None
    dev = "cuda" if hw["device"] == "cuda" else "cpu"
    if dev == "cuda":
        if hw.get("cc") and tuple(hw["cc"]) < (7, 5):
            log(f"w8a8 skipped: int8 tensor cores need sm_75+ (this GPU is sm_{hw['cc'][0]}{hw['cc'][1]}).")
            return None
        try:  # the int8 kernel must actually run here (driver/cuBLAS support), else stay fp16
            a = torch_mod.ones(32, 64, dtype=torch_mod.int8, device=dev)
            torch_mod._int_mm(a, torch_mod.ones(64, 32, dtype=torch_mod.int8, device=dev))
        except Exception as exc:
            log(f"w8a8 skipped: int8 matmul unavailable on this GPU ({str(exc).splitlines()[0][:120]}).")
            return None
    W8A8Linear = _w8a8_linear_cls(torch_mod)
    swapped = 0
    for blk in blocks:
        for name, mod in list(blk.named_modules()):
            for child_name, child in list(mod.named_children()):
                if type(child) is torch_mod.nn.Linear:
                    setattr(mod, child_name, W8A8Linear(child))
                    swapped += 1
    log(f"w8a8: {swapped} linear layers in {len(blocks)} blocks now run int8 x int8 (weights {module_gb(denoiser):.2f} GB).")
    return f"w8a8({swapped} layers)" if swapped else None
