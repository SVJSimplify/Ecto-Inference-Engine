"""Serve-mode and debug state, job events, previews, cancellation and parking components."""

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
    GB,
    TEXT_ENCODER_ATTRS,
    _quiet,
    log,
)
from .local_models import (  # noqa: F401
    _available_system_ram_gb,
)
from .vae import (  # noqa: F401
    _taew21_path,
    build_taew21_decoder,
)

# --serve keeps the process (and the text encoder, ~75 s of each cold load on Wan) alive between jobs.
# Only text encoders are reused: they are never wrapped by Ecto's speed hooks, so reusing them cannot
# leak per-job state. Denoiser and VAE reload per job (a few seconds from the page cache).
SERVE_STATE = {"active": False, "te_cache": {}, "pipe_cache": {}, "job": None}


DEBUG_STATE = {"stage": "startup", "plan": None, "sizes": None, "torch": None}


def gpu_mem_line(torch_mod=None) -> str:
    """One line of per-GPU memory: allocated / reserved / peak / free (respects --vram-limit)."""
    torch_mod = torch_mod or DEBUG_STATE.get("torch")
    if torch_mod is None or not torch_mod.cuda.is_available():
        return f"ram_avail={_available_system_ram_gb():.1f}GB"
    parts = []
    for i in range(torch_mod.cuda.device_count()):
        try:
            free_b = torch_mod.cuda.mem_get_info(i)[0]
            parts.append(f"gpu{i} alloc={torch_mod.cuda.memory_allocated(i) / GB:.2f} reserved={torch_mod.cuda.memory_reserved(i) / GB:.2f} "
                         f"peak={torch_mod.cuda.max_memory_allocated(i) / GB:.2f} free={free_b / GB:.2f}GB")
        except Exception as _exc:
            _quiet(_exc, "gpu_mem_line")
    parts.append(f"ram_avail={_available_system_ram_gb():.1f}GB")
    return " | ".join(parts)


def debug_stage(stage: str):
    DEBUG_STATE["stage"] = stage
    log(f"[debug] stage={stage} :: {gpu_mem_line()}")


def dump_debug(exc):
    """Printed on failure: what Ecto was doing and where memory was."""
    log("=" * 20 + " ECTO DEBUG " + "=" * 20)
    log(f"[debug] failed during stage: {DEBUG_STATE['stage']}")
    log(f"[debug] error: {type(exc).__name__}: {str(exc).splitlines()[0][:300] if str(exc) else ''}")
    log(f"[debug] memory plan: {DEBUG_STATE['plan']}  component sizes GB: {DEBUG_STATE['sizes']}")
    log(f"[debug] memory now: {gpu_mem_line()}")
    t = DEBUG_STATE.get("torch")
    if t is not None and t.cuda.is_available():
        for i in range(t.cuda.device_count()):
            # Which modules hold GPU memory: helps tell 'text encoder still on GPU' from 'activations too big'.
            log(f"[debug] gpu{i} summary:\n" + t.cuda.memory_summary(i, abbreviated=True))
    log("=" * 52)


def serve_event(kind: str, **data):
    """In --serve mode, emit a machine-readable progress line for the current job (read by `ecto serve`)."""
    if kind == "stage" and "stage" in data:
        debug_stage(str(data["stage"]))
    job = SERVE_STATE.get("job")
    if SERVE_STATE["active"] and job is not None:
        print("ECTO_PROGRESS " + json.dumps({"job": job["id"], "kind": kind, **data}), flush=True)


def emit_step_preview(latents, step: int, torch_mod):
    """Studio's live preview: decode the middle latent frame with the tiny decoder (tens of ms) and write a JPEG
    next to the job's output. Mid-run latents are still part noise, so the preview sharpens step by step."""
    job = SERVE_STATE.get("job") or {}
    out = job.get("output")
    if not out or latents.ndim != 5 or latents.shape[1] != 16:
        return
    try:
        st = SERVE_STATE.setdefault("_preview", {})
        if "dec" not in st:
            st["dec"] = build_taew21_decoder(torch_mod, _taew21_path(argparse.Namespace(), False))
        dec, decode_ntchw = st["dec"]
        dev = latents.device
        dt = torch_mod.float16 if dev.type == "cuda" else torch_mod.float32
        dec.to(dev, dt)
        mid = latents.shape[2] // 2
        with torch_mod.inference_mode():
            img = decode_ntchw(latents[:1, :, mid:mid + 1].to(dt).transpose(1, 2))[0, -1]
        arr = (img.float().clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch_mod.uint8).cpu().numpy()
        from PIL import Image as _Image

        dest = Path(out).with_name(f"{Path(out).stem}_preview.jpg")
        tmp = dest.with_suffix(".tmp.jpg")
        _Image.fromarray(arr).save(tmp, quality=82)
        tmp.replace(dest)
        serve_event("preview", file=dest.name, step=step)
    except Exception as exc:
        if not SERVE_STATE.get("_preview_warned"):
            SERVE_STATE["_preview_warned"] = True
            log(f"Live preview off ({str(exc).splitlines()[0][:100]})")


def _is_cuda_oom(exc, torch_mod) -> bool:
    oom = getattr(getattr(torch_mod, "cuda", None), "OutOfMemoryError", None)
    if oom is not None and isinstance(exc, oom):
        return True
    msg = str(exc).lower()  # also "CUDA error: out of memory", cuBLAS/cuDNN allocation failures
    return "out of memory" in msg or "cublas_status_alloc_failed" in msg or "cudnn_status_alloc_failed" in msg


def _start_cancel_watch(job):
    """Stop works at any moment, not only between steps: while loading or downloading, a watcher thread sees the
    cancel file and interrupts the main thread (KeyboardInterrupt), which the serve loop reports as cancelled."""
    import threading
    import _thread

    done = threading.Event()

    def watch():
        while not done.wait(0.3):
            path = job.get("cancel_file")
            if path and os.path.exists(path):
                job["cancelled"] = True
                # Give the step callback a moment to stop cleanly first. An interrupt can be swallowed (it may
                # land in a __del__ during loading, which Python ignores), so retry a few times.
                for _ in range(4):
                    if done.wait(1.5) or job.get("stopping"):
                        return
                    _thread.interrupt_main()
                return

    t = threading.Thread(target=watch, daemon=True, name="ecto-cancel-watch")
    t.start()
    return (done, t)


def _stop_cancel_watch(watch):
    if not watch:
        return
    done, t = watch
    done.set()
    t.join(timeout=2)
    try:  # swallow an interrupt that was raised just as the job finished
        for _ in range(1000):
            pass
    except KeyboardInterrupt:
        pass


def serve_cancel_requested() -> bool:
    job = SERVE_STATE.get("job")
    path = job.get("cancel_file") if job else None
    if path and os.path.exists(path):
        job["cancelled"] = True
        return True
    return False


def _serve_te_key(args, dtype):
    # Wan 2.1 T2V and Wan 2.1 VACE ship the same umt5-xxl text encoder: share one loaded copy between them
    # instead of holding two (about 11 GB each in RAM), which ran Kaggle out of memory on the first edit.
    m = str(args.model).lower()
    family = "wan2.1-umt5-xxl" if ("wan2.1" in m or "wan2_1" in m or "wan-2.1" in m) else str(args.model)
    return (family, str(dtype), getattr(args, "quantize", "off"))


def park_text_encoders(pipe, torch_mod):
    """Move text encoders that sit on a GPU to RAM (once the prompt is encoded) and free the cache."""
    moved = False
    for name in TEXT_ENCODER_ATTRS:
        te = getattr(pipe, name, None)
        p = next(te.parameters(), None) if te is not None else None
        if p is not None and p.is_cuda and getattr(te, "_ecto_stays_on", None) is None:
            te.to("cpu")
            moved = True
    if moved and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    return moved


# Settings that may differ between two clips made with one ready set-up.
_PER_CLIP_ARGS = ("prompt", "negative_prompt", "seed", "output", "metrics_json", "serve")
# Features that change the pipeline per clip or keep per-clip state in it: value that means "not used".
_READY_NEEDS = {"cache": "off", "image": "", "extend": 0, "long": 0, "continue_video": "", "region_video": "", "vace_video": "",
                "init_video": "", "refine_steps": 0, "drafts": 1, "cfg_steps": 0, "motion_merge": "off", "asymmetric_cfg": "off",
                "cfg_cache": "off", "sparse_attn": "off", "prune_heads": 0, "offload": "auto", "keep_ready": "auto",
                "profile": False, "compare": False, "auto_throttle": False}


def ready_key(mode: str, args):
    """Identifies a set-up that later serve jobs can reuse whole, or None when this job can't share one."""
    if mode != "ecto" or not SERVE_STATE["active"] or any(getattr(args, k, v) != v for k, v in _READY_NEEDS.items()):
        return None
    return json.dumps({k: v for k, v in vars(args).items() if k not in _PER_CLIP_ARGS and not k.startswith("_")},
                      sort_keys=True, default=str)


def take_ready(key, torch_mod):
    """The set-up kept by the last job if it fits this one. Either way it leaves the store: a job that fails
    never hands a half-used pipeline to the next, and other settings get the GPU memory back."""
    kept = SERVE_STATE.pop("ready", None)
    if kept is None:
        return None
    if key is not None and kept[0] == key:
        return kept[1]
    release_ready(kept[1], torch_mod)
    return None


def release_ready(setup, torch_mod):
    for name in TEXT_ENCODER_ATTRS:
        te = getattr(setup.pipe, name, None)
        if te is not None and getattr(te, "_ecto_stays_on", None) is not None:
            te._ecto_stays_on = None
            te.to("cpu")
    vars(setup).clear()  # its closures point at each other: only the collector frees them
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def park_serve_components(torch_mod):
    """Between jobs: strip accelerate offload hooks from cached text encoders and keep them in CPU RAM."""
    for comps in SERVE_STATE["te_cache"].values():
        for mod in comps.values():
            if getattr(mod, "_ecto_stays_on", None) is not None:
                if "ready" in SERVE_STATE:
                    continue  # in use by the set-up kept for the next clip
                mod._ecto_stays_on = None  # that job failed: nothing uses it on the second GPU any more
            try:
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(mod, recurse=True)
            except Exception as _exc:
                _quiet(_exc, "park_serve_components")
            try:
                mod.to("cpu")
            except Exception as _exc:
                _quiet(_exc, "park_serve_components")
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


class _JobCancelled(Exception):
    pass
