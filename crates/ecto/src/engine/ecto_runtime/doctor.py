"""Hardware doctor and saved GPU profiles."""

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
    _quiet,
    log,
)

def supports_sage_auto(hw) -> bool:
    """SageAttention INT8 Triton kernels require Ampere+ (sm_80+); T4 (sm_75) hits MLIR lowering bugs."""
    cc = hw.get("cc")
    return hw.get("device") == "cuda" and cc is not None and cc[0] >= 8


# ---------------------------------------------------------------- doctor: per-PC profile

GPU_FAMILIES = [  # (min compute capability, family, notes)
    ((12, 0), "blackwell", "bf16, FP8/FP4; FlashAttention via SDPA"),
    ((9, 0), "hopper", "bf16, FP8; FlashAttention-3 class kernels"),
    ((8, 9), "ada", "bf16, FP8 weights; SageAttention 2"),
    ((8, 0), "ampere", "bf16; FlashAttention-2 via SDPA; SageAttention INT8"),
    ((7, 5), "turing", "fp16 tensor cores, no bf16; memory-efficient SDPA; optional fa-turing; int8 matmul"),
    ((7, 0), "volta", "fp16 tensor cores; needs PyTorch <= 2.14 (CUDA 12.6 wheels)"),
    ((6, 0), "pascal", "slow fp16 on consumer cards: fp32 maths; needs PyTorch <= 2.14 (CUDA 12.6 wheels)"),
    ((0, 0), "maxwell-or-older", "fp32 maths; needs PyTorch <= 2.14 (CUDA 12.6 wheels); draft preset at low resolution"),
]


def _bench_ms(torch_mod, fn, reps: int = 5) -> float:
    fn()
    torch_mod.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch_mod.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000.0


def run_doctor(torch_mod, out_path: Path) -> dict:
    """`ecto doctor`: what this PC is and what is fast on it, measured in about a minute. Writes
    ~/.ecto/profile.json, which `--attn auto` reads to pick the fastest working attention kernel."""
    import platform

    prof = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch_mod.__version__,
            "python": platform.python_version(), "os": platform.platform()}
    try:
        import psutil

        prof["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception as _exc:
        _quiet(_exc, "run_doctor")
    if not torch_mod.cuda.is_available():
        mps = getattr(torch_mod.backends, "mps", None)
        prof["device"] = "mps" if (mps and mps.is_available()) else "cpu"
        prof["advice"] = ["No CUDA GPU found: expect minutes per clip; use --preset draft --size 360p."]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prof, indent=2))
        return prof
    F = torch_mod.nn.functional
    cc = torch_mod.cuda.get_device_capability(0)
    fam = next(f for f in GPU_FAMILIES if cc >= f[0])
    props = torch_mod.cuda.get_device_properties(0)
    prof.update(device="cuda", gpu=props.name, gpus=torch_mod.cuda.device_count(), cc=f"{cc[0]}.{cc[1]}",
                family=fam[1], family_notes=fam[2], vram_gb=round(props.total_memory / 1e9, 1),
                bf16=bool(torch_mod.cuda.is_bf16_supported()) and cc >= (8, 0))
    bench = {}
    n = 4096
    for name, dt in [("fp32", torch_mod.float32), ("fp16", torch_mod.float16)] + ([("bf16", torch_mod.bfloat16)] if prof["bf16"] else []):
        a = torch_mod.randn(n, n, device="cuda", dtype=dt)
        ms = _bench_ms(torch_mod, lambda: a @ a)
        bench[f"matmul_{name}_tflops"] = round(2 * n ** 3 / (ms / 1000) / 1e12, 1)
    try:
        a8 = torch_mod.randint(-8, 8, (n, n), device="cuda", dtype=torch_mod.int8)
        ms = _bench_ms(torch_mod, lambda: torch_mod._int_mm(a8, a8))
        bench["matmul_int8_tops"] = round(2 * n ** 3 / (ms / 1000) / 1e12, 1)
    except Exception:
        bench["matmul_int8_tops"] = None
    # attention at Wan 1.3B's real shape: 33 frames at 832x480 = 14,040 tokens, 12 heads of 128
    dt = torch_mod.float16
    q = torch_mod.randn(1, 12, 14040, 128, device="cuda", dtype=dt)
    attn = {"sdpa": _bench_ms(torch_mod, lambda: F.scaled_dot_product_attention(q, q, q), reps=3)}
    ref = F.scaled_dot_product_attention(q, q, q).float()
    try:
        from sageattention import sageattn

        o = sageattn(q, q, q, tensor_layout="HND", is_causal=False)
        if float((o.float() - ref).norm() / ref.norm()) < 0.05:
            attn["sage"] = _bench_ms(torch_mod, lambda: sageattn(q, q, q, tensor_layout="HND", is_causal=False), reps=3)
    except Exception as _exc:
        _quiet(_exc, "run_doctor")
    try:
        sys.path.insert(0, str(Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "tools" / "flash-attention-turing"))
        from flash_attention_interface import flash_attn_func

        qt = q.transpose(1, 2).contiguous()
        o = flash_attn_func(qt, qt, qt).transpose(1, 2)
        if float((o.float() - ref).norm() / ref.norm()) < 0.01:
            attn["fa-turing"] = _bench_ms(torch_mod, lambda: flash_attn_func(qt, qt, qt), reps=3)
    except Exception as _exc:
        _quiet(_exc, "run_doctor")
    bench["attention_ms_14k_tokens"] = {k: round(v, 1) for k, v in attn.items()}
    best = min(attn, key=attn.get)
    prof["best_attn"] = best
    prof["bench"] = bench
    vram = prof["vram_gb"]
    advice = [f"Attention: {best} is fastest here ({attn[best]:.0f} ms per call at 14k tokens)."]
    if vram < 6:
        advice.append("Under 6 GB: use --preset draft (or fast) at 480p or lower; Ecto streams the model from RAM.")
    elif vram < 12:
        advice.append("6-12 GB: all presets fit at 480p; 720p works with streaming.")
    else:
        advice.append("12 GB or more: all presets; 720p and 1080p (upscaled) are fine.")
    if fam[1] in ("volta", "pascal", "maxwell-or-older"):
        advice.append("This GPU needs PyTorch 2.14 or older: newer PyTorch wheels no longer support it.")
    if prof["gpus"] > 1:
        advice.append(f"{prof['gpus']} GPUs: use `ecto serve --workers auto` to run one clip per GPU.")
    prof["advice"] = advice
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prof, indent=2))
    return prof


def load_profile() -> dict:
    try:
        return json.loads((Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "profile.json").read_text())
    except Exception:
        return {}


@contextmanager
def fast_attention_context(torch_mod, hw, attn_mode: str):
    """Prefer SageAttention INT8 (Ampere+ sm_80+, or explicit --attn sage) with safe CUDA SDPA fallback."""
    if hw["device"] != "cuda":
        yield "cpu-sdpa"
        return

    import torch.nn.functional as F

    patched_sage = False
    orig_sdpa = F.scaled_dot_product_attention
    active_label = "sdpa"

    if attn_mode == "auto":
        prof = load_profile()
        if prof.get("best_attn") in ("fa-turing", "sage") and prof.get("gpu") == hw.get("name"):
            attn_mode = prof["best_attn"]  # measured fastest by `ecto doctor` on this GPU
            log(f"Attention: {attn_mode} (fastest in this PC's ecto doctor profile).")
    if attn_mode == "auto" and not supports_sage_auto(hw):
        cc = hw.get("cc")
        if cc is not None:
            log(f"Attention: using CUDA SDPA (SageAttention INT8 auto-skipped on sm_{cc[0]}{cc[1]}; requires sm_80+).")
    elif attn_mode in ("auto", "sage"):
        try:
            from sageattention import sageattn

            sage_disabled = False

            def ecto_sage_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
                nonlocal sage_disabled
                if (
                    not sage_disabled
                    and attn_mask is None
                    and dropout_p == 0.0
                    and query.is_cuda
                    and query.dtype in (torch_mod.float16, torch_mod.bfloat16)
                    and query.shape[-1] in (64, 96, 128)
                ):
                    try:
                        return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        sage_disabled = True
                        log(f"SageAttention failed ({exc}); falling back to PyTorch SDPA.")
                return orig_sdpa(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kwargs,
                )

            F.scaled_dot_product_attention = ecto_sage_sdpa
            patched_sage = True
            active_label = "sage-int8"
        except Exception:
            if attn_mode == "sage":
                log("SageAttention not installed; falling back to PyTorch SDPA (pip install sageattention).")

    if attn_mode == "fa-turing":
        try:
            try:
                from flash_attention_interface import flash_attn_func as fa_turing
            except ImportError:
                # pip installs only the compiled kernel; its Python wrapper stays in the source folder.
                sys.path.insert(0, str(Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "tools" / "flash-attention-turing"))
                from flash_attention_interface import flash_attn_func as fa_turing

            fa_disabled = False
            prev_sdpa = F.scaled_dot_product_attention

            def ecto_fa_turing_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
                nonlocal fa_disabled
                if (not fa_disabled and attn_mask is None and dropout_p == 0.0 and query.is_cuda and not kwargs
                        and query.dtype == torch_mod.float16 and key.dtype == torch_mod.float16
                        and query.dim() == 4 and query.shape[-1] in (64, 96, 128)
                        and key.shape[1] == query.shape[1]):
                    try:
                        # SDPA layout is (B, H, L, D); this kernel takes (B, L, H, D).
                        out = fa_turing(query.transpose(1, 2).contiguous(), key.transpose(1, 2).contiguous(),
                                        value.transpose(1, 2).contiguous(), softmax_scale=scale, causal=is_causal)
                        return out.transpose(1, 2)
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        fa_disabled = True
                        log(f"flash-attention-turing failed ({str(exc).splitlines()[0][:120]}); falling back to SDPA.")
                return prev_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                 is_causal=is_causal, scale=scale, **kwargs)

            F.scaled_dot_product_attention = ecto_fa_turing_sdpa
            patched_sage = True  # restored on exit like the Sage patch
            active_label = "fa-turing"
        except Exception:
            log("flash-attention-turing not installed (bash bench/install_fa_turing.sh); using PyTorch SDPA.")

    if attn_mode == "radial":
        active_label = "radial-sdpa"

    ctx = nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        if not hw["pascal_safe"]:
            backends.insert(0, SDPBackend.FLASH_ATTENTION)
        ctx = sdpa_kernel(backends)
    except Exception:
        ctx = nullcontext()

    try:
        with ctx:
            yield active_label
    finally:
        if patched_sage:
            F.scaled_dot_product_attention = orig_sdpa
