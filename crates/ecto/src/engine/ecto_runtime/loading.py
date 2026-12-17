"""Pipeline loading, family detection and frame/size snapping."""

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
    VIDEO_FAMILIES,
    _quiet,
    log,
)
from .local_models import (  # noqa: F401
    _analyze_and_prefetch_model_shards,
    _resolve_local_model_dir,
)
from .vae import (  # noqa: F401
    _dtype_kwarg,
)

def _hf_repo_cache(model_ref: str):
    """The Hugging Face cache folder a repo id downloads into, or None for a path."""
    if "/" not in model_ref or Path(model_ref).exists():
        return None
    root = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    return Path(root) / ("models--" + model_ref.replace("/", "--"))


def _folder_gb(path: Path) -> float:
    total = 0
    for f in path.rglob("*"):
        try:
            if f.is_file() and not f.is_symlink():
                total += f.stat().st_size
        except OSError:
            pass
    return total / 1e9


def _watch_download(model_ref: str):
    """While weights download, tells Studio how far along it is ("downloading model, 3.2 GB so far").
    Returns a stop function. Does nothing outside `ecto serve` or for local models."""
    import threading
    from .state import serve_event
    cache = _hf_repo_cache(model_ref)
    if cache is None:
        return lambda: None
    stop = threading.Event()
    start_gb = _folder_gb(cache) if cache.exists() else 0.0

    def run():
        last = -1.0
        while not stop.wait(3.0):
            gb = (_folder_gb(cache) if cache.exists() else 0.0) - start_gb
            if gb > 0.05 and gb - last >= 0.05:
                last = gb
                serve_event("stage", stage=f"downloading model, {gb:.1f} GB so far")

    threading.Thread(target=run, daemon=True, name="ecto-download-watch").start()
    return stop.set


def load_pipeline(diffusers_mod, model_ref: str, dtype, skip_attrs=None, local_files_only: bool = False, fast_shards: bool = True):
    stop = _watch_download(model_ref) if not local_files_only else (lambda: None)
    try:
        return _load_pipeline(diffusers_mod, model_ref, dtype, skip_attrs, local_files_only, fast_shards)
    finally:
        stop()


def _load_pipeline(diffusers_mod, model_ref: str, dtype, skip_attrs=None, local_files_only: bool = False, fast_shards: bool = True):
    dkw = _dtype_kwarg(diffusers_mod, dtype)
    resolved_ref, is_local = _resolve_local_model_dir(model_ref, local_only=local_files_only)
    if is_local and Path(resolved_ref).is_dir() and resolved_ref != model_ref:
        log(f"Using cached local snapshot (zero HF network fetch): {resolved_ref}")
    if Path(resolved_ref).is_dir():
        _analyze_and_prefetch_model_shards(resolved_ref, skip_attrs=skip_attrs, fast_shards=fast_shards)

    p = Path(resolved_ref)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        for cls_name in ("StableDiffusionXLPipeline", "StableDiffusionPipeline"):
            cls = getattr(diffusers_mod, cls_name, None)
            if cls is not None and hasattr(cls, "from_single_file"):
                try:
                    return cls.from_single_file(str(p), **dkw)
                except TypeError:
                    return cls.from_single_file(str(p), torch_dtype=dtype)
                except Exception as _exc:
                    _quiet(_exc, "load_pipeline")

    local_kw = {"local_files_only": True} if (local_files_only or is_local) else {}
    if skip_attrs:
        try:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, **dkw, **skip_attrs, low_cpu_mem_usage=True, **local_kw)
            gc.collect()
            return pipe_obj
        except TypeError:
            try:
                pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, **skip_attrs, low_cpu_mem_usage=True, **local_kw)
                gc.collect()
                return pipe_obj
            except Exception as _exc:
                _quiet(_exc, "load_pipeline")
        except Exception as _exc:
            _quiet(_exc, "load_pipeline")
    try:
        pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, **dkw, low_cpu_mem_usage=True, **local_kw)
        gc.collect()
        return pipe_obj
    except TypeError:
        try:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, low_cpu_mem_usage=True, **local_kw)
        except TypeError:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, **local_kw)
        gc.collect()
        return pipe_obj


def detect_family(pipe):
    name = type(pipe).__name__
    for family, spec in VIDEO_FAMILIES.items():
        if name in spec["pipelines"]:
            if family == "wan" and int(getattr(getattr(getattr(pipe, "vae", None), "config", None), "z_dim", 16) or 16) == 48:
                # Wan2.2 TI2V-5B: 16x16 VAE + 2x2 patch -> sizes in multiples of 32, 24 fps, 720p-native.
                return family, {**spec, "res_mult": 32, "fps": 24, "default_hw": (704, 1280), "default_frames": 49}
            return family, spec
    return None, None


def is_video_pipeline(pipe) -> bool:
    return "num_frames" in inspect.signature(pipe.__call__).parameters


def snap_frames(frames: int, mult: int) -> int:
    k = max(1, round((max(frames, 2) - 1) / mult))
    return k * mult + 1


def snap_dim(value: int, mult: int) -> int:
    return max(mult, (value // mult) * mult)


def resolve_shape(args, spec):
    """Return (frames, height, width) valid for the family, with a note if changed."""
    if spec is None:
        return args.frames, args.height, args.width, None
    h, w = spec["default_hw"]
    size = str(getattr(args, "size", "") or "").lower()
    if size and args.height <= 0 and args.width <= 0:
        # Human sizes keep the model's aspect; 1080p renders at half size and upscales x2 (Wan was trained small).
        target = {"360p": 360, "480p": 480, "540p": 544, "720p": 720, "1080p": 1088}.get(size)
        if target:
            if target >= 1080 and int(getattr(args, "upscale", 1) or 1) <= 1:
                args.upscale = 2
            args.height = target
            args.width = int(round(target * w / h))
    if float(getattr(args, "seconds", 0) or 0) > 0 and args.frames <= 0:
        fps = args.fps if args.fps > 0 else spec["fps"]
        args.frames = int(round(float(args.seconds) * fps)) + 1
    if getattr(args, "frame_trade", False) and not getattr(args, "_frame_traded", False):
        if args.frames <= 0:
            args.frames = spec["default_frames"]
        resolve_frame_trade(args)
    # With an upscale the model renders at 1/up size, so the final frame must divide into whole model blocks.
    mult = spec["res_mult"] * max(1, int(getattr(args, "upscale", 1) or 1))
    height = snap_dim(args.height, mult) if args.height > 0 else h
    width = snap_dim(args.width, mult) if args.width > 0 else w
    frames = snap_frames(args.frames, spec["frame_mult"]) if args.frames > 0 else spec["default_frames"]
    notes = []
    if args.frames > 0 and frames != args.frames:
        notes.append(f"frames {args.frames}->{frames} (must be {spec['frame_mult']}k+1)")
    if args.height > 0 and height != args.height:
        notes.append(f"height {args.height}->{height}")
    if args.width > 0 and width != args.width:
        notes.append(f"width {args.width}->{width} (multiple of {spec['res_mult']})")
    return frames, height, width, ", ".join(notes) or None


def resolve_frame_trade(args):
    """--frame-trade: halve the generated frames (kept at 4k+1 for Wan) before the run."""
    if not getattr(args, "frame_trade", False) or getattr(args, "_frame_traded", False):
        return
    f = int(args.frames or 0)
    if f <= 0:
        return  # frames come from --seconds or the model default; resolve_shape applies the trade then
    if f < 9:
        log("--frame-trade needs 9 or more frames; ignoring it.")
        args.frame_trade = False
        return
    half = max(4, round(((f - 1) / 2) / 4) * 4) + 1
    log(f"Frame trade: generating {half} frames instead of {f}, then interpolating x2 ({args.interpolator}).")
    args.frames, args._frame_traded, args.interpolate = half, True, 2
