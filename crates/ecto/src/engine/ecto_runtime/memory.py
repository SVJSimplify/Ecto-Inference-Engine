"""Memory plans: component sizes, moving modules, resident hooks and streaming."""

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
    DENOISER_ATTRS,
    GB,
    TEXT_ENCODER_ATTRS,
    _quiet,
    log,
    module_gb,
)
from .local_models import (  # noqa: F401
    _available_system_ram_gb,
)
from .state import (  # noqa: F401
    SERVE_STATE,
)

def component_sizes(pipe):
    sizes = {}
    for name in (*DENOISER_ATTRS, *TEXT_ENCODER_ATTRS, "vae"):
        gb = module_gb(getattr(pipe, name, None))
        if gb > 0:
            sizes[name] = round(gb, 2)
    return sizes


def choose_memory_plan(requested: str, hw, sizes, reserve_gb: float):
    if hw["device"] != "cuda":
        return requested if requested in ("prefetch", "none") else "none"
    if requested != "auto":
        return requested
    free = hw["free_vram_gb"]
    total = sum(sizes.values())
    denoiser_vae = sum(sizes.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
    largest = max(sizes.values()) if sizes else 0.0
    if total + reserve_gb < free:
        return "none"
    if denoiser_vae > 0 and denoiser_vae + reserve_gb < free:
        # Keep the denoiser + VAE 100% GPU-resident and evict text encoders after encode_prompt.
        return "resident"
    if largest > 0:
        # Use double-buffered async predictive block streaming before falling back to slower offload.
        return "prefetch"
    if largest + reserve_gb < free:
        return "model"
    return "group"


def _contains_any(mod, targets) -> bool:
    if mod in targets:
        return True
    return any(_contains_any(c, targets) for c in getattr(mod, "_modules", {}).values() if c is not None)


def _move_module_preserving_shards(mod, target_device, pinned_blocks=None, preserve_streamed: bool = True):
    target_is_cpu = str(target_device) == "cpu"
    if pinned_blocks is None:
        pinned_blocks = getattr(mod, "_ecto_stage1_blocks", None)
    skip_blocks = set(pinned_blocks) if pinned_blocks else set()
    if preserve_streamed and not target_is_cpu:
        streamed_blocks = getattr(mod, "_ecto_streamed_blocks", None)
        if streamed_blocks:
            skip_blocks.update(streamed_blocks)
    if not skip_blocks:
        mod.to(target_device)
        return
    if mod in skip_blocks:
        return
    if not _contains_any(mod, skip_blocks):
        mod.to(target_device)
        return
    for child in mod._modules.values():
        if child is not None:
            _move_module_preserving_shards(child, target_device, skip_blocks, preserve_streamed=False)
    target_str = str(target_device)
    for param in mod._parameters.values():
        if param is not None and str(param.device) != target_str:
            param.data = param.data.to(target_device)
    for b_name, buf in list(mod._buffers.items()):
        if buf is not None and str(buf.device) != target_str:
            mod._buffers[b_name] = buf.to(target_device)


def is_oom(exc) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def decode_park_always() -> bool:
    """ECTO_DECODE_PARK=always restores the old behaviour: free the denoiser before every decode."""
    return os.environ.get("ECTO_DECODE_PARK", "") == "always"


def _move_attrs(pipe, attrs, target_device):
    for attr in attrs:
        mod = getattr(pipe, attr, None)
        if mod is not None and hasattr(mod, "to"):
            _move_module_preserving_shards(mod, target_device)


def _move_pipeline_preserving_shards(pipe, target_device):
    moved_any = False
    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        for comp in comps.values():
            if comp is not None and hasattr(comp, "to"):
                _move_module_preserving_shards(comp, target_device)
                moved_any = True
    if not moved_any:
        pipe.to(target_device)


def _ram_available_gb():
    """Free RAM in GB (None if unknown). Reads /proc/meminfo so it needs no extra package."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1048576
    except Exception as _exc:
        _quiet(_exc, "_ram_available_gb")
    try:
        import psutil
        return psutil.virtual_memory().available / 1073741824
    except Exception:
        return None


def _mem_debug_str(torch_mod) -> str:
    avail_ram = _available_system_ram_gb()
    parts = [f"ram_avail={avail_ram:.2f}GB" if avail_ram > 0 else "ram_avail=?"]
    if torch_mod is not None and torch_mod.cuda.is_available():
        for i in range(torch_mod.cuda.device_count()):
            try:
                free_b, _tot_b = torch_mod.cuda.mem_get_info(i)
                parts.append(f"gpu{i}_free={free_b / GB:.2f}GB")
            except Exception as _exc:
                _quiet(_exc, "_mem_debug_str")
    return " | ".join(parts)


def _te_blocks(te):
    """The repeated layers of a text encoder (T5/UMT5, CLIP, decoder-only LLMs), or None."""
    for path in (("encoder", "block"), ("text_model", "encoder", "layers"), ("model", "layers"), ("layers",)):
        mod = te
        for name in path:
            mod = getattr(mod, name, None)
            if mod is None:
                break
        if mod is not None and hasattr(mod, "__len__") and len(mod) >= 2:
            return list(mod)
    return None


def _stream_text_encoders(pipe, torch_mod, device: str):
    """Put a text encoder on the GPU one layer at a time: only the embeddings plus one layer are resident.
    Bounds GPU use to ~(embeddings + 1 layer) whatever the encoder's total size. Returns hook handles."""
    handles = []
    for attr in TEXT_ENCODER_ATTRS:
        te = getattr(pipe, attr, None)
        if te is None:
            continue
        blocks = _te_blocks(te)
        if not blocks:
            _move_module_preserving_shards(te, device)
            continue
        _move_module_preserving_shards(te, device, pinned_blocks=blocks, preserve_streamed=False)
        def _load(m, _a):
            m.to(device)  # return None: a hook's return value would replace the layer's input/output

        def _unload(m, _i, _o):
            m.to("cpu")

        for blk in blocks:
            handles.append(blk.register_forward_pre_hook(_load))
            handles.append(blk.register_forward_hook(_unload))
    return handles


def _pin_execution_device(pipe, torch_mod, device: str):
    """Make pipe._execution_device report the compute device.

    Diffusers derives it from the first module component, which is the text encoder. When that encoder
    waits on the CPU (an injected int8 encoder, or one parked until encode_prompt), the pipeline would
    build its token ids, latents and timesteps on the CPU and fail against a GPU-resident denoiser."""
    cls = type(pipe)
    if getattr(cls, "_ecto_pinned_device", None) is not None:
        return
    dev = torch_mod.device(device)
    pipe.__class__ = type(cls.__name__, (cls,), {
        "_execution_device": property(lambda self: dev),
        "_ecto_pinned_device": dev,
    })


def _text_encoders_on_second_gpu(pipe, torch_mod):
    """Keep the text encoder on the GPU named by pipe._ecto_te_device between clips: moving ~6 GB onto a card for
    every new prompt costs seconds, encoding on it a fraction of one. Returns that device, or None if it can't fit."""
    dev = getattr(pipe, "_ecto_te_device", None)
    encoders = [m for m in (getattr(pipe, a, None) for a in TEXT_ENCODER_ATTRS) if m is not None]
    if dev is None or not encoders:
        return None
    dev = torch_mod.device(dev)
    if all(getattr(m, "_ecto_stays_on", None) == dev for m in encoders):
        return dev
    need, free = sum(module_gb(m) for m in encoders), torch_mod.cuda.mem_get_info(dev)[0] / GB
    if need + 2.5 > free:
        log(f"Text encoder ({need:.1f} GB) doesn't fit next to the model on {dev} ({free:.1f} GB free); moving it per prompt.")
        pipe._ecto_te_device = None
        return None
    try:
        for m in encoders:
            m.to(dev)
    except torch_mod.cuda.OutOfMemoryError:
        for m in encoders:
            m.to("cpu")
        torch_mod.cuda.empty_cache()
        pipe._ecto_te_device = None
        return None
    for m in encoders:
        m._ecto_stays_on = dev
    log(f"Text encoder ({need:.1f} GB) stays on {dev}: the next prompts skip the move.")
    return dev


def _install_resident_hooks(pipe, torch_mod, device: str):
    """Run text encoders on GPU once during encode_prompt, then keep only denoiser + VAE on GPU."""
    _move_attrs(pipe, (*DENOISER_ATTRS, "vae"), device)
    if torch_mod.device(device).type == "cuda":
        _pin_execution_device(pipe, torch_mod, device)
    orig_encode = getattr(pipe, "encode_prompt", None)
    if orig_encode is not None:
        def resident_encode(*a, **kw):
            stay = _text_encoders_on_second_gpu(pipe, torch_mod)
            if stay is not None:
                want = kw.get("device") or torch_mod.device(device)
                out = orig_encode(*a, **dict(kw, device=stay))
                return tuple(t.to(want) if hasattr(t, "to") else t for t in out)
            te_gb = sum(module_gb(getattr(pipe, attr, None)) for attr in TEXT_ENCODER_ATTRS)
            parked_attrs = []
            stream_handles = []
            is_cuda = torch_mod.device(device).type == "cuda"
            tm = {"t0": time.perf_counter()}

            def mark(name):
                if is_cuda:
                    torch_mod.cuda.synchronize()
                tm[name] = time.perf_counter()

            if is_cuda:
                free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
                if te_gb + 1.5 >= free_gb:
                    for attr in (*DENOISER_ATTRS, "vae"):
                        if getattr(pipe, attr, None) is not None:
                            _move_attrs(pipe, (attr,), "cpu")
                            parked_attrs.append(attr)
                    torch_mod.cuda.empty_cache()
                mark("park")
                free_after = torch_mod.cuda.mem_get_info(0)[0] / GB
                # Whole encoder only with a wide margin; otherwise stream it layer by layer.
                te_where = "gpu" if te_gb + 2.0 < free_after else "gpu-streamed"
                if te_where == "gpu":
                    try:
                        _move_attrs(pipe, TEXT_ENCODER_ATTRS, device)
                    except torch_mod.cuda.OutOfMemoryError:
                        _move_attrs(pipe, TEXT_ENCODER_ATTRS, "cpu")
                        torch_mod.cuda.empty_cache()
                        te_where = "gpu-streamed"
                if te_where == "gpu-streamed":
                    stream_handles.extend(_stream_text_encoders(pipe, torch_mod, device))
                log(f"[debug] text encode: te={te_gb:.2f}GB free={free_after:.2f}GB parked={parked_attrs or 'none'} "
                    f"te_on={te_where} gpu_alloc_after_move={torch_mod.cuda.memory_allocated(0) / GB:.2f}GB")
                mark("to_gpu")
            try:
                out = orig_encode(*a, **kw)
                mark("encode")
                return out
            finally:
                for h in stream_handles:
                    h.remove()
                avail_ram = _available_system_ram_gb()
                if SERVE_STATE["active"] and any(getattr(pipe, attr, None) is not None for attr in TEXT_ENCODER_ATTRS):
                    if 0 < avail_ram < te_gb + 2.0:
                        # Not enough RAM to keep it between jobs: forget it (it reloads next job).
                        held = {id(getattr(pipe, attr, None)) for attr in TEXT_ENCODER_ATTRS}
                        for k, comps in list(SERVE_STATE["te_cache"].items()):
                            if any(id(m) in held for m in comps.values()):
                                SERVE_STATE["te_cache"].pop(k, None)
                        log("Serve mode: too little RAM to keep the text encoder between jobs.")
                    else:
                        _move_attrs(pipe, TEXT_ENCODER_ATTRS, "cpu")
                # Release large (>=4GB) spent text encoders directly instead of copying 10+ GB back into CPU RAM.
                if te_gb >= 4.0 or (0 < avail_ram < 14.0 and te_gb >= 1.5):
                    released = []
                    for attr in TEXT_ENCODER_ATTRS:
                        if getattr(pipe, attr, None) is not None:
                            try:
                                setattr(pipe, attr, None)
                                released.append(attr)
                            except Exception as _exc:
                                _quiet(_exc, "_install_resident_hooks")
                    gc.collect()
                    if torch_mod.device(device).type == "cuda":
                        torch_mod.cuda.empty_cache()
                    if released:
                        log(f"Released {', '.join(released)} ({te_gb:.2f} GB) after prompt encoding ({_mem_debug_str(torch_mod)})")
                else:
                    _move_attrs(pipe, TEXT_ENCODER_ATTRS, "cpu")
                    gc.collect()
                    if torch_mod.device(device).type == "cuda":
                        torch_mod.cuda.empty_cache()
                if parked_attrs:
                    _move_attrs(pipe, tuple(parked_attrs), device)
                mark("restore")
                steps, prev = [], tm["t0"]
                for k in ("park", "to_gpu", "encode", "restore"):
                    if k in tm:
                        steps.append(f"{k} {tm[k] - prev:.1f}s")
                        prev = tm[k]
                log(f"Text-encode breakdown ({te_gb:.1f} GB encoder): {', '.join(steps)}")

        resident_encode.__wrapped__ = getattr(orig_encode, "__wrapped__", orig_encode)
        pipe.encode_prompt = resident_encode

    vae = getattr(pipe, "vae", None)
    orig_decode = getattr(vae, "decode", None) if vae is not None else None
    if orig_decode is not None and torch_mod.device(device).type == "cuda":
        def safe_decode(*a, **kw):
            # Decode first; move the denoiser off the GPU only if the decoder really runs out of memory.
            # (Parking it whenever < 5.5 GB was free cost seconds per clip on models whose decoder is small.)
            if not decode_park_always():
                try:
                    return orig_decode(*a, **kw)
                except Exception as exc:
                    if not is_oom(exc):
                        raise
                    log("Decoder ran out of video memory; moving the denoiser off the GPU and trying again.")
            torch_mod.cuda.empty_cache()
            _move_attrs(pipe, DENOISER_ATTRS, "cpu")
            torch_mod.cuda.empty_cache()
            try:
                return orig_decode(*a, **kw)
            finally:
                _move_attrs(pipe, DENOISER_ATTRS, device)

        vae.decode = safe_decode


class AsyncPredictiveStreamer:
    """Wave 2: Double-buffered async block prefetching across pinned CPU RAM and GPU VRAM."""

    def __init__(self, pipe, torch_mod, device: str, reserve_gb: float = 3.0):
        self.pipe = pipe
        self.torch = torch_mod
        self.device = device
        self.is_cuda = torch_mod.device(device).type == "cuda"
        self.copy_stream = torch_mod.cuda.Stream() if self.is_cuda else None
        self.pinned_blocks = 0
        self.streamed_blocks = 0
        self.prefetch_hits = 0
        self.block_params = {}
        self.loaded = {}

        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) if denoiser else None
        if denoiser is None or blocks is None or len(blocks) < 2:
            _install_resident_hooks(pipe, torch_mod, device)
            return

        block_list = list(blocks)
        n_blocks = len(block_list)
        if self.is_cuda:
            # Measured before anything is placed: the non-block parts (embeddings, head) and the VAE
            # go on the GPU too, so they come out of the budget.
            free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
            vae_gb = module_gb(getattr(pipe, "vae", None))
            blocks_gb = sum(module_gb(b) for b in block_list)
            rest_gb = max(0.0, module_gb(denoiser) - blocks_gb)
            avg_blk_gb = max(0.05, blocks_gb / max(1, n_blocks))
            budget_gb = max(0.0, free_gb - reserve_gb - vae_gb - rest_gb - 0.8)
            pinned = min(n_blocks - 1, max(0, int(budget_gb / avg_blk_gb)))
        else:
            # On CPU/explicit prefetch validation, stream trailing blocks so hooks run end-to-end.
            pinned = max(1, n_blocks // 2)

        self.pinned_blocks = pinned
        self.streamed_blocks = n_blocks - pinned
        streamed_set = set(range(pinned, n_blocks))
        if streamed_set:
            # Mark first: the resident placement below skips these, so the full model never lands on the GPU.
            denoiser._ecto_streamed_blocks = {block_list[idx] for idx in streamed_set}
        _install_resident_hooks(pipe, torch_mod, device)
        if not streamed_set:
            return
        for idx in range(pinned):
            block_list[idx].to(device)

        # Each streamed block keeps ONE pinned host copy of its parameters for the whole run.
        # Loading copies host->device; evicting just re-points at the host copy (no D2H copy,
        # no re-pinning). Buffers are small and stay resident on the device.
        self.block_params = {}
        for idx in streamed_set:
            blk = block_list[idx]
            blk.to("cpu")
            params = []
            for sub in blk.modules():
                for p in sub._parameters.values():
                    if p is None:
                        continue
                    host = p.data
                    if self.is_cuda and not host.is_pinned():
                        host = host.pin_memory()
                    p.data = host
                    p._ecto_host = host
                    params.append(p)
                for b_name, buf in list(sub._buffers.items()):
                    if buf is not None:
                        sub._buffers[b_name] = buf.to(device)
            self.block_params[idx] = params

        streamer = self
        self.loaded = {}  # idx -> CUDA event recorded on the copy stream (None if loaded synchronously)
        stream_order = sorted(streamed_set)
        next_of = {idx: stream_order[(pos + 1) % len(stream_order)] for pos, idx in enumerate(stream_order)}

        def load_block(idx: int, async_copy: bool):
            if idx in streamer.loaded:
                return
            params = streamer.block_params[idx]
            if async_copy and streamer.is_cuda and streamer.copy_stream is not None:
                with streamer.torch.cuda.stream(streamer.copy_stream):
                    for p in params:
                        p.data = p._ecto_host.to(streamer.device, non_blocking=True)
                    ev = streamer.torch.cuda.Event()
                    ev.record(streamer.copy_stream)
                streamer.loaded[idx] = ev
            else:
                for p in params:
                    p.data = p._ecto_host.to(streamer.device, non_blocking=streamer.is_cuda)
                streamer.loaded[idx] = None

        def evict_block(idx: int):
            if streamer.loaded.pop(idx, False) is False:
                return
            for p in streamer.block_params[idx]:
                p.data = p._ecto_host

        self._load_block = load_block

        for idx in streamed_set:
            blk = block_list[idx]
            orig_fwd = blk.forward

            def make_streamed_fwd(b_idx: int, orig):
                def streamed_fwd(*a, **kw):
                    nxt = next_of[b_idx]
                    # Blocks skipped by outer wrappers never run their eviction; drop them here so
                    # at most the current and next block occupy VRAM.
                    for stale in [i for i in streamer.loaded if i != b_idx and i != nxt]:
                        evict_block(stale)
                    params = streamer.block_params[b_idx]
                    if b_idx in streamer.loaded and streamer.is_cuda and params and not params[0].data.is_cuda:
                        # Something (e.g. VAE-decode offload) moved the block back to CPU meanwhile.
                        evict_block(b_idx)
                    if b_idx in streamer.loaded:
                        ev = streamer.loaded[b_idx]
                        if ev is not None:
                            streamer.prefetch_hits += 1
                            cur = streamer.torch.cuda.current_stream()
                            cur.wait_event(ev)
                            # Memory came from the copy stream's pool; tie its lifetime to compute.
                            for p in params:
                                p.data.record_stream(cur)
                            streamer.loaded[b_idx] = None
                    else:
                        load_block(b_idx, async_copy=False)
                    if nxt != b_idx:
                        load_block(nxt, async_copy=True)
                    try:
                        # Looked up per call: torch.compile may swap in a compiled version of the
                        # block's math (the weight moves above stay plain Python).
                        return block_list[b_idx]._ecto_inner_forward(*a, **kw)
                    finally:
                        evict_block(b_idx)

                return streamed_fwd

            blk._ecto_inner_forward = orig_fwd
            blk.forward = make_streamed_fwd(idx, orig_fwd)

        # Kick off the first streamed block when the last pinned block starts, so it is not
        # loaded synchronously on the critical path.
        first_streamed = stream_order[0]
        trigger = block_list[pinned - 1] if pinned > 0 else denoiser

        def prefetch_first(_mod, _inputs):
            load_block(first_streamed, async_copy=True)

        trigger.register_forward_pre_hook(prefetch_first)

    def stats(self):
        return {
            "pinned_blocks": self.pinned_blocks,
            "streamed_blocks": self.streamed_blocks,
            "prefetch_hits": self.prefetch_hits,
        }


def apply_memory_plan(pipe, plan: str, torch_mod, device: str, reserve_gb: float = 3.0):
    """Returns the plan actually applied (group falls back to sequential if unsupported)."""
    if plan == "none":
        try:
            _move_pipeline_preserving_shards(pipe, device)
            return plan
        except torch_mod.cuda.OutOfMemoryError:
            # Estimate was too optimistic: put everything back and keep only denoiser + VAE resident.
            log("Full GPU placement ran out of memory; switching to resident placement.")
            _move_pipeline_preserving_shards(pipe, "cpu")
            torch_mod.cuda.empty_cache()
            plan = "resident"
    if plan == "resident":
        try:
            _install_resident_hooks(pipe, torch_mod, device)
            return plan
        except torch_mod.cuda.OutOfMemoryError:
            # Denoiser + VAE did not fit after all (other processes, allocator fragmentation): stream blocks instead.
            log("Resident placement ran out of memory; switching to block prefetch.")
            _move_attrs(pipe, (*DENOISER_ATTRS, "vae"), "cpu")
            torch_mod.cuda.empty_cache()
            plan = "prefetch"
    if plan == "prefetch":
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) if denoiser else None
        if blocks is not None and len(blocks) >= 2:
            pipe._ecto_prefetcher = AsyncPredictiveStreamer(pipe, torch_mod, device, reserve_gb=reserve_gb)
            return "prefetch"
        log("Predictive prefetch requires transformer blocks; falling back to resident placement.")
        _install_resident_hooks(pipe, torch_mod, device)
        return "resident"
    if plan == "model":
        try:
            pipe.enable_model_cpu_offload()
            return plan
        except Exception as exc:
            log(f"Model offload unavailable ({exc}); falling back to resident placement.")
            _install_resident_hooks(pipe, torch_mod, device)
            return "resident"
    if plan == "group" and hasattr(pipe, "enable_group_offload"):
        try:
            pipe.enable_group_offload(
                onload_device=torch_mod.device(device),
                offload_device=torch_mod.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=True,
            )
            return plan
        except Exception as exc:  # older diffusers or unsupported module
            log(f"Group offload unavailable ({exc}); falling back to sequential offload.")
    try:
        pipe.enable_sequential_cpu_offload()
        return "sequential"
    except Exception as exc:
        log(f"Sequential offload unavailable ({exc}); keeping modules on {device}.")
        pipe.to(device)
        return "none"
