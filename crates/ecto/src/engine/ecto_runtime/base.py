"""Shared constants, logging, dependency checks, hardware detection and dtype policy."""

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

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".gif")


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")


TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3")


DENOISER_ATTRS = ("transformer", "transformer_2", "unet")


# Per-family rules. frame_mult: num_frames must be frame_mult*k + 1. res_mult: H and W
# must be multiples of it. Defaults are sized for a 16 GB T4.
VIDEO_FAMILIES = {
    "wan": {
        "pipelines": ("WanPipeline", "WanImageToVideoPipeline", "WanVACEPipeline"),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 16,
        "default_hw": (480, 832),
        "default_frames": 33,
        "vae_fp32": True,
    },
    "ltx": {
        "pipelines": ("LTXPipeline", "LTXConditionPipeline", "LTXImageToVideoPipeline"),
        "frame_mult": 8,
        "res_mult": 32,
        "fps": 24,
        "default_hw": (480, 704),
        "default_frames": 49,
        "vae_fp32": False,
        "frame_rate_kwarg": True,
    },
    "cogvideox": {
        "pipelines": ("CogVideoXPipeline",),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 8,
        "default_hw": (480, 720),
        "default_frames": 49,
        "vae_fp32": False,
    },
    "hunyuan": {
        "pipelines": ("HunyuanVideoPipeline", "HunyuanVideo15Pipeline"),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 24,
        "default_hw": (320, 512),
        "default_frames": 33,
        "vae_fp32": False,
    },
    "kandinsky5": {
        "pipelines": ("Kandinsky5T2VPipeline",),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 24,
        "default_hw": (512, 768),
        "default_frames": 49,
        "vae_fp32": False,
    },
    "ltx2": {
        "pipelines": ("LTX2Pipeline",),
        "frame_mult": 8,
        "res_mult": 32,
        "fps": 24,
        "default_hw": (544, 960),
        "default_frames": 121,
        "vae_fp32": False,
        "frame_rate_kwarg": True,
        "audio": True,
    },
    "mochi": {
        "pipelines": ("MochiPipeline",),
        "frame_mult": 6,
        "res_mult": 16,
        "fps": 30,
        "default_hw": (480, 848),
        "default_frames": 31,
        "vae_fp32": False,
    },
}


GB = 1024**3


def log(msg: str):
    print(f"[ecto video] {msg}", flush=True)


def _quiet(exc, where: str):
    """Optional steps fail quietly; set ECTO_DEBUG=1 to see why."""
    if os.environ.get("ECTO_DEBUG"):
        log(f"[debug] ignored in {where}: {type(exc).__name__}: {str(exc)[:200]}")


def ensure_runtime_deps():
    missing = []
    for mod in ("torch", "diffusers", "transformers", "numpy", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            missing.append("pillow" if mod == "PIL" else mod)
    if missing:
        print(
            f"[ecto video] Missing Python runtime packages: {', '.join(missing)}.\n"
            f"Run: pip install -U {' '.join(missing)} accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg",
            file=sys.stderr,
        )
        sys.exit(2)


# ---------------------------------------------------------------- hardware & precision


def detect_hardware(torch_mod, gpu_target: str):
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        free_b, total_b = torch_mod.cuda.mem_get_info(0)
        return {
            "device": "cuda",
            "name": props.name,
            "cc": (props.major, props.minor),
            "gpu_count": torch_mod.cuda.device_count(),
            "total_vram_gb": round(total_b / GB, 2),
            "free_vram_gb": round(free_b / GB, 2),
            "pascal_safe": props.major <= 6 or gpu_target == "pascal-2016",
        }
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return {
            "device": "mps",
            "name": "Apple Silicon MPS",
            "cc": None,
            "gpu_count": 1,
            "total_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "pascal_safe": False,
        }
    return {
        "device": "cpu",
        "name": "CPU",
        "cc": None,
        "gpu_count": 0,
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "pascal_safe": True,
    }


def pick_dtype(torch_mod, hw, requested: str):
    """Return (dtype, reason). bf16 only where the GPU executes it natively (sm_80+)."""
    names = {"fp32": torch_mod.float32, "fp16": torch_mod.float16, "bf16": torch_mod.bfloat16}
    native_bf16 = hw["device"] == "cuda" and hw["cc"][0] >= 8
    if requested in names:
        if requested == "bf16" and hw["device"] == "cuda" and not native_bf16:
            log("Warning: bf16 is emulated on this GPU (pre-Ampere) and will be much slower than fp16.")
        return names[requested], f"requested {requested}"
    if hw["device"] == "cpu":
        return torch_mod.float32, "CPU"
    if hw["device"] == "mps":
        return torch_mod.float16, "MPS"
    if native_bf16:
        return torch_mod.bfloat16, "native bf16 (sm_80+)"
    major, minor = hw["cc"]
    if major < 6 or (major == 6 and minor != 0):
        # Maxwell (sm_5x) and consumer Pascal (sm_61/62, GTX 10-series) run fp16 math at a small
        # fraction of fp32 speed. P100 (sm_60) has fast fp16 and keeps it.
        return torch_mod.float32, f"sm_{major}{minor}: fp16 math is slow, using fp32"
    return torch_mod.float16, f"sm_{major}{minor}: no native bf16, using fp16"


# ---------------------------------------------------------------- memory plan


def module_gb(mod) -> float:
    if mod is None or not hasattr(mod, "parameters"):
        return 0.0
    # Buffers count too: int8 layers keep their weights as buffers (missing them hid ~5.7 GB of UMT5).
    tensors = list(mod.parameters()) + list(mod.buffers()) if hasattr(mod, "buffers") else list(mod.parameters())
    return sum(t.numel() * t.element_size() for t in tensors) / GB


def _sample_parts(out):
    if isinstance(out, tuple):
        return out[0], lambda s: (s,) + tuple(out[1:])
    if hasattr(out, "sample"):
        return out.sample, lambda s: out.__class__(sample=s)
    return out, lambda s: s


# ---------------------------------------------------------------- max mode: two-device guidance & split VAE


def _map_tensors(obj, fn):
    if hasattr(obj, "to") and hasattr(obj, "shape"):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


def ecto_home() -> Path:
    return Path(os.environ.get("ECTO_HOME") or Path.home() / ".ecto")
