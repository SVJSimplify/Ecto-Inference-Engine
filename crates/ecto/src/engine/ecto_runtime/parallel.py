"""Multi-GPU: dual-device CFG, model parallel, sequence parallel and split VAE decode."""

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
    _map_tensors,
    _sample_parts,
    log,
    module_gb,
)

def clone_module_to(module, dev, torch_mod, memo=None):
    """Deep-copy a module straight onto dev. copy.deepcopy(m).to(dev) first clones every weight on the
    source GPU, which doubles its footprint there (5B on one T4 = OOM). Falls back to that path if a
    tensor type refuses the direct copy."""
    memo = dict(memo or {})
    try:
        for p in module.parameters(recurse=True):
            if id(p) not in memo:
                memo[id(p)] = torch_mod.nn.Parameter(p.detach().to(dev, copy=True), requires_grad=p.requires_grad)
        for b in module.buffers(recurse=True):
            if id(b) not in memo:
                memo[id(b)] = b.detach().to(dev, copy=True)
    except Exception as exc:
        log(f"Direct copy to {dev} unavailable ({type(exc).__name__}); copying via source device.")
        return copy.deepcopy(module, memo).to(dev)
    return copy.deepcopy(module, memo).to(dev)


def _safe_move_tensor(ten, dst_dev, torch_mod):
    """Moves a tensor across GPUs without async stream races or unstable container P2P DMA."""
    if not hasattr(ten, "device") or ten.device == dst_dev:
        return ten
    src_dev = ten.device
    if src_dev.type == "cuda":
        torch_mod.cuda.current_stream(src_dev).synchronize()
    if src_dev.type == "cuda" and dst_dev.type == "cuda":
        use_p2p = os.environ.get("ECTO_CUDA_P2P", "0") == "1"
        if not use_p2p:
            out = ten.detach().cpu().to(dst_dev)
            torch_mod.cuda.current_stream(dst_dev).synchronize()
            return out
    out = ten.to(dst_dev)
    if dst_dev.type == "cuda":
        torch_mod.cuda.current_stream(dst_dev).synchronize()
    return out


class DualDeviceCFG:
    """Runs classifier-free guidance's two denoiser passes on two devices at once.

    Single host thread: the replica's kernels are queued on device 2 (CUDA launches are
    asynchronous), then the main pass is queued on device 1, so both GPUs compute concurrently.
    A worker thread driving device 2 raced into illegal-address faults on Kaggle 2xT4.
    """

    def __init__(self, torch_mod, replica, device2, use_cache_context: bool, threaded: bool = False):
        self.torch = torch_mod
        self.replica = replica
        self.device2 = torch_mod.device(device2)
        self.use_cache_context = use_cache_context
        # threaded=True: a worker thread launches the device-2 pass so neither GPU waits on the
        # other's kernel-launch queue or host syncs (e.g. first-block-cache decisions). Inputs are
        # still staged on the main thread; the worker only touches device 2.
        self.pool = ThreadPoolExecutor(max_workers=1) if threaded else None
        self.orig = None
        self.neg = None
        self.neg_dev2 = None
        self.last_first = None
        self.pending = None
        self.stats = {"parallel_pairs": 0, "batch_splits": 0, "serial_calls": 0}

    def install(self, module):
        self.orig = module.forward
        module.forward = self

    def _to_dev2(self, kwargs, use_cached_neg: bool = False):
        def move_val(k, v):
            if use_cached_neg and k == "encoder_hidden_states" and self.neg_dev2 is not None:
                return self.neg_dev2
            return _map_tensors(v, lambda ten: _safe_move_tensor(ten, self.device2, self.torch))

        return {k: move_val(k, v) for k, v in kwargs.items()}

    def _launch_replica(self, kwargs, context_name):
        """Queue the replica pass on device 2 without waiting; results are synced when moved back."""
        torch = self.torch
        device_ctx = torch.cuda.device(self.device2) if self.device2.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_ctx:
            ctx = self.replica.cache_context(context_name) if self.use_cache_context else nullcontext()
            with ctx:
                return self.replica(**kwargs)

    def _start_replica(self, kwargs, context_name):
        if self.pool is not None:
            return self.pool.submit(self._run_replica, kwargs, context_name)
        return self._launch_replica(kwargs, context_name)

    @staticmethod
    def _finish(handle):
        return handle.result() if hasattr(handle, "result") and callable(handle.result) else handle

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None

    def _run_replica(self, kwargs, context_name):
        torch = self.torch
        device_ctx = torch.cuda.device(self.device2) if self.device2.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_ctx:
            ctx = self.replica.cache_context(context_name) if self.use_cache_context else nullcontext()
            with ctx:
                out = self.replica(**kwargs)
            if self.device2.type == "cuda":
                torch.cuda.synchronize(self.device2)
            return out

    def _same_neg(self, ehs) -> bool:
        if ehs is self.neg:
            return True
        if (
            self.neg is not None
            and hasattr(ehs, "shape")
            and hasattr(self.neg, "shape")
            and ehs.shape == self.neg.shape
            and ehs.device == self.neg.device
        ):
            return bool(self.torch.equal(ehs, self.neg))
        return False

    def _same_hs(self, a, b) -> bool:
        if a is b:
            return True
        if hasattr(a, "data_ptr") and hasattr(b, "data_ptr") and hasattr(a, "shape") and hasattr(b, "shape"):
            return a.shape == b.shape and a.device == b.device and a.data_ptr() == b.data_ptr()
        return False

    def _same_t(self, a, b) -> bool:
        if a is b:
            return True
        if hasattr(a, "shape") and hasattr(b, "shape"):
            return a.shape == b.shape and a.device == b.device and bool(self.torch.equal(a, b))
        return a == b

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states")
        if args or hs is None:
            self.stats["serial_calls"] += 1
            return self.orig(*args, **kwargs)
        batch = hs.shape[0]
        if batch >= 2 and batch % 2 == 0:
            return self._split(kwargs, batch)
        return self._paired(kwargs)

    def _split(self, kwargs, batch):
        half = batch // 2

        def part(obj, lo, hi):
            return _map_tensors(obj, lambda t: t[lo:hi] if t.ndim > 0 and t.shape[0] == batch else t)

        # Stage inputs on device 2 from THIS thread: the worker must never touch device 1 while
        # the main thread is computing on it (cross-thread access raced into illegal-address faults).
        kw2 = self._to_dev2(part(kwargs, half, batch))
        out1 = self._start_replica(kw2, "cond_uncond")
        out0 = self.orig(**part(kwargs, 0, half))
        out1 = self._finish(out1)
        s0, rebuild = _sample_parts(out0)
        s1, _ = _sample_parts(out1)
        self.stats["batch_splits"] += 1
        return rebuild(self.torch.cat([s0, _safe_move_tensor(s1, s0.device, self.torch)], dim=0))

    def _paired(self, kwargs):
        hs, t, ehs = kwargs["hidden_states"], kwargs.get("timestep"), kwargs.get("encoder_hidden_states")
        pend = self.pending
        if pend is not None and self._same_hs(hs, pend["hs"]) and self._same_t(t, pend["t"]) and self._same_neg(ehs):
            self.pending, self.last_first = None, None
            self.stats["parallel_pairs"] += 1
            out = self._finish(pend["out"])
            s, rebuild = _sample_parts(out)
            return rebuild(_safe_move_tensor(s, hs.device, self.torch))
        if pend is not None:
            self.pending = None
        if self.last_first is not None and self._same_hs(hs, self.last_first[0]) and self._same_t(t, self.last_first[1]):
            self.neg, self.last_first = ehs, None
            self.neg_dev2 = _map_tensors(ehs, lambda ten: _safe_move_tensor(ten, self.device2, self.torch))
            self.stats["serial_calls"] += 1
            out = self._run_replica(self._to_dev2(kwargs, use_cached_neg=True), "uncond")
            s, rebuild = _sample_parts(out)
            return rebuild(_safe_move_tensor(s, hs.device, self.torch))
        self.last_first = (hs, t)
        if self.neg is not None:
            # Stage on device 2 here (main thread); the worker only ever touches device 2.
            kw2 = self._to_dev2(dict(kwargs), use_cached_neg=True)
            out2 = self._start_replica(kw2, "uncond")
            self.pending = {"hs": hs, "t": t, "out": out2}
        return self.orig(**kwargs)


def _normalize_device(torch_mod, dev):
    d = torch_mod.device(dev)
    if d.type == "cuda" and d.index is None:
        return torch_mod.device("cuda:0")
    return d


def parse_parallel_devices(args, hw):
    if args.parallel_devices:
        return [d.strip() for d in args.parallel_devices.split(",") if d.strip()]
    if hw["device"] == "cuda" and hw["gpu_count"] >= 2:
        return ["cuda:0", "cuda:1"]
    return []


def initialize_cuda_devices(torch_mod, devices):
    """Explicitly initialize CUDA contexts on every target GPU before weight placement."""
    if not torch_mod.cuda.is_available():
        return []
    candidates = list(devices) if devices else [f"cuda:{i}" for i in range(torch_mod.cuda.device_count())]
    initialized = []
    seen = set()
    for d_str in candidates:
        dev = _normalize_device(torch_mod, d_str)
        if dev.type != "cuda":
            continue
        idx = dev.index or 0
        if idx in seen or idx >= torch_mod.cuda.device_count():
            continue
        seen.add(idx)
        with torch_mod.cuda.device(idx):
            _ = torch_mod.empty((1,), device=dev)
            torch_mod.cuda.synchronize(idx)
            free_b, total_b = torch_mod.cuda.mem_get_info(idx)
            props = torch_mod.cuda.get_device_properties(idx)
        initialized.append(f"cuda:{idx}={props.name} ({free_b / GB:.2f}/{total_b / GB:.2f} GB free)")
    if len(initialized) >= 2:
        log(f"Initialized {len(initialized)} CUDA GPUs: {' | '.join(initialized)}")
    return initialized


def _move_extra_tensors(root_mod, target_dev, torch_mod):
    for mod in root_mod.modules():
        for attr_name, attr_val in list(vars(mod).items()):
            if isinstance(attr_val, torch_mod.Tensor) and attr_val.device != target_dev:
                setattr(mod, attr_name, attr_val.to(target_dev))


def can_fit_sharded_resident(sizes, denoiser, devices, torch_mod, hw, reserve_gb: float) -> bool:
    if hw.get("device") != "cuda" or len(devices) < 2 or denoiser is None:
        return False
    blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
    if blocks is None or len(blocks) < 3:
        return False
    n = len(blocks)
    split_idx = n // 2
    end_idx = n - 1
    stage1_gb = sum(module_gb(blocks[i]) for i in range(split_idx, end_idx))
    denoiser_gb = sum(sizes.get(k, 0.0) for k in DENOISER_ATTRS)
    stage0_gb = max(0.0, denoiser_gb - stage1_gb)
    vae_gb = sizes.get("vae", 0.0)
    dev0 = _normalize_device(torch_mod, devices[0])
    dev1 = _normalize_device(torch_mod, devices[1])
    if dev0.type != "cuda" or dev1.type != "cuda":
        return False
    free0 = torch_mod.cuda.mem_get_info(dev0.index or 0)[0] / GB
    free1 = torch_mod.cuda.mem_get_info(dev1.index or 0)[0] / GB
    return (stage0_gb + vae_gb + reserve_gb < free0) and (stage1_gb + 1.0 < free1)


class PipelineModelParallel:
    """Layer-sharded 2-GPU model parallelism across transformer blocks.

    Pins Stage 0 (stem, blocks[0..split_idx-1], blocks[-1], norm_out, proj_out) on GPU 0 and
    Stage 1 (blocks[split_idx..n-2]) on GPU 1. Keeping blocks[0] and blocks[-1] on GPU 0 preserves
    exact compatibility with FirstBlockCache, TaylorSeer, PAB, and AsymmetricCfgWrapper.
    """

    def __init__(self, torch_mod, denoiser, device0_str: str, device1_str: str):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.dev0 = _normalize_device(torch_mod, device0_str)
        self.dev1 = _normalize_device(torch_mod, device1_str)
        self.blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
        self.split_idx = 0
        self.end_idx = 0
        self.sharded = False
        self.wrapped = False
        self._arg_cache = {}
        self.stage1_calls = 0
        self.forward_hops = 0

    def shard_stage1(self) -> bool:
        if self.sharded:
            return True
        if self.blocks is None or len(self.blocks) < 3:
            return False
        n = len(self.blocks)
        self.split_idx = n // 2
        self.end_idx = n - 1
        if self.end_idx <= self.split_idx:
            return False

        stage1_mods = [self.blocks[i] for i in range(self.split_idx, self.end_idx)]
        if self.dev1.type == "cuda":
            need_gb = sum(module_gb(m) for m in stage1_mods) + 1.0
            free_b, _ = self.torch.cuda.mem_get_info(self.dev1.index or 0)
            if free_b / GB < need_gb:
                log(f"Pipeline model parallel skipped: {self.dev1} has {free_b / GB:.1f} GB free, needs ~{need_gb:.1f} GB.")
                return False

        for blk in stage1_mods:
            blk.to(self.dev1)
            _move_extra_tensors(blk, self.dev1, self.torch)
        self.denoiser._ecto_stage1_blocks = set(stage1_mods)
        if self.dev0.type == "cuda":
            self.torch.cuda.empty_cache()
        self.sharded = True
        return True

    def _to_dev1(self, obj):
        def move(ten):
            if ten.device == self.dev1:
                return ten
            key = id(ten)
            cached = self._arg_cache.get(key)
            if cached is not None and cached[0] is ten:
                return cached[1]
            moved = _safe_move_tensor(ten, self.dev1, self.torch)
            self._arg_cache[key] = (ten, moved)
            return moved

        return _map_tensors(obj, move)

    def _to_dev0(self, obj):
        return _map_tensors(obj, lambda ten: _safe_move_tensor(ten, self.dev0, self.torch))

    def install_wrappers(self) -> bool:
        if self.wrapped:
            return True
        if not self.shard_stage1():
            return False

        ctrl = self

        # Clear per-pass cached conditioning on block 0 before any skip hooks execute.
        blk0 = self.blocks[0]
        orig_blk0 = blk0.forward

        def stage0_entry(*args, **kwargs):
            ctrl._arg_cache.clear()
            return orig_blk0(*args, **kwargs)

        blk0.forward = stage0_entry

        # Wrap Stage 1 blocks (blocks[split_idx .. end_idx-1]) on dev1.
        for idx in range(self.split_idx, self.end_idx):
            blk = self.blocks[idx]
            orig_fwd = blk.forward
            is_first = idx == self.split_idx
            is_last = idx == (self.end_idx - 1)

            def make_stage1_fwd(orig_fn, first_flag: bool, last_flag: bool):
                def stage1_fwd(*args, **kwargs):
                    if first_flag:
                        ctrl._arg_cache.clear()
                        ctrl.forward_hops += 1
                    ctrl.stage1_calls += 1
                    a1 = ctrl._to_dev1(args)
                    kw1 = ctrl._to_dev1(kwargs)
                    d_ctx = ctrl.torch.cuda.device(ctrl.dev1) if ctrl.dev1.type == "cuda" else nullcontext()
                    try:
                        with d_ctx:
                            out = orig_fn(*a1, **kw1)
                        if last_flag:
                            out = ctrl._to_dev0(out)
                            ctrl.forward_hops += 1
                        return out
                    finally:
                        if last_flag:
                            ctrl._arg_cache.clear()

                return stage1_fwd

            blk.forward = make_stage1_fwd(orig_fwd, is_first, is_last)

        # Boundary guard on the final dev0 block (never skipped by AsymmetricCfg) ensures
        # hidden_states returns to dev0 even if an earlier Stage 1 block was skipped by inner hooks.
        blk_end = self.blocks[self.end_idx]
        orig_end = blk_end.forward

        def stage0_tail(*args, **kwargs):
            ctrl._arg_cache.clear()
            a0 = ctrl._to_dev0(args)
            kw0 = ctrl._to_dev0(kwargs)
            return orig_end(*a0, **kw0)

        blk_end.forward = stage0_tail
        self.wrapped = True
        return True

    def stats(self):
        total = len(self.blocks) if self.blocks is not None else 0
        s1 = max(0, self.end_idx - self.split_idx)
        return {
            "device0": str(self.dev0),
            "device1": str(self.dev1),
            "stage0_blocks": max(0, total - s1),
            "stage1_blocks": s1,
            "stage1_calls": self.stage1_calls,
            "forward_hops": self.forward_hops,
        }


def prepare_dual_device(pipe, plan: str, args, hw, torch_mod):
    """Create the denoiser replica for max mode, or return None with a reason."""
    devices = parse_parallel_devices(args, hw)
    denoiser = getattr(pipe, "transformer", None)
    if len(devices) < 2:
        log("Max mode: one GPU found, so guidance runs on one device.")
        return None
    if plan not in ("none", "resident"):
        log(f"Max mode: memory plan is '{plan}', so two-device guidance is skipped to avoid offload hook conflicts.")
        return None
    if denoiser is None:
        log("Max mode: no transformer denoiser; two-device guidance skipped.")
        return None
    if getattr(pipe, "transformer_2", None) is not None:
        log("Max mode: two-expert model (transformer_2); two-device guidance skipped.")
        return None
    if 0.0 < getattr(args, "guidance_scale", 0.0) <= 1.0:
        log("Max mode: guidance_scale <= 1.0 (CFG disabled); using sequence-split on GPU 2 instead.")
        return None
    need_gb = module_gb(denoiser) + 1.5
    dev2 = torch_mod.device(devices[1])
    if dev2.type == "cuda":
        free_b, _ = torch_mod.cuda.mem_get_info(dev2.index or 0)
        if free_b / GB < need_gb:
            log(f"Max mode: {devices[1]} has {free_b / GB:.1f} GB free, needs ~{need_gb:.1f} GB; skipped.")
            return None
    replica = clone_module_to(denoiser, dev2, torch_mod)
    _move_extra_tensors(replica, dev2, torch_mod)
    replica.eval()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    return DualDeviceCFG(
        torch_mod,
        replica,
        devices[1],
        use_cache_context=hasattr(replica, "cache_context"),
        threaded=getattr(args, "dual_dispatch", "async") == "thread",
    )


def install_split_vae_decode(pipe, args, hw, torch_mod):
    """Innovation #4: Split 3D VAE decoding spatially along Height across 2 devices.

    Unlike slicing causal time frames (which alters temporal context in Wan/LTX VAEs),
    splitting height with a 2-latent-row overlap preserves exact causal frame counts (1+4k / 8k+1).
    """
    vae = getattr(pipe, "vae", None)
    if vae is None or args.split_vae == "off":
        return None
    devices = parse_parallel_devices(args, hw)
    if len(devices) < 2:
        return None
    if args.split_vae == "auto" and args.mode != "max":
        return None

    dev2 = torch_mod.device(devices[1])
    if dev2.type == "cuda":
        free_b, _ = torch_mod.cuda.mem_get_info(dev2.index or 0)
        if free_b / GB < module_gb(vae) + 1.0:
            return None

    vae2 = clone_module_to(vae, dev2, torch_mod)
    # Remove any instance-level decode wrapper (e.g. resident safe_decode bound to cuda:0 vae).
    vae2.__dict__.pop("decode", None)
    _move_extra_tensors(vae2, dev2, torch_mod)
    vae2.eval()
    orig_decode = vae.decode
    stats = {"split_decodes": 0, "device2": str(dev2)}

    def split_decode(latents, *a, **kw):
        if not hasattr(latents, "ndim") or latents.ndim != 5 or latents.shape[3] < 16:
            return orig_decode(latents, *a, **kw)

        h_lat = latents.shape[3]
        mid = h_lat // 2
        overlap = min(2, mid - 1, h_lat - mid - 1)
        if overlap <= 0:
            return orig_decode(latents, *a, **kw)

        top_lat = latents[:, :, :, : mid + overlap, :]
        bot_lat_dev2 = _safe_move_tensor(latents[:, :, :, mid - overlap :, :], dev2, torch_mod)

        try:
            # Queue the bottom half on device 2 (async launch), then decode the top half here.
            # No worker thread: cross-thread multi-GPU work raced into illegal-address faults.
            d_ctx = torch_mod.cuda.device(dev2) if dev2.type == "cuda" else nullcontext()
            with d_ctx:
                out_bot = vae2.decode(bot_lat_dev2, *a, **kw)
            out_top = orig_decode(top_lat, *a, **kw)
        except Exception as exc:
            log(f"Split VAE decode fallback to single GPU ({exc}).")
            return orig_decode(latents, *a, **kw)

        top_px, rebuild = _sample_parts(out_top)
        bot_px, _ = _sample_parts(out_bot)
        bot_px = _safe_move_tensor(bot_px, top_px.device, torch_mod)

        scale_h = top_px.shape[3] // top_lat.shape[3]
        top_cut = mid * scale_h
        bot_skip = overlap * scale_h
        ov_px = min(overlap * scale_h, top_px.shape[3] - top_cut, bot_px.shape[3])

        if ov_px > 0:
            alpha = torch_mod.linspace(0.0, 1.0, ov_px, device=top_px.device, dtype=top_px.dtype).view(1, 1, 1, ov_px, 1)
            seam = (1.0 - alpha) * top_px[:, :, :, top_cut : top_cut + ov_px, :] + alpha * bot_px[:, :, :, bot_skip : bot_skip + ov_px, :]
            full = torch_mod.cat(
                [top_px[:, :, :, :top_cut, :], seam, bot_px[:, :, :, bot_skip + ov_px :, :]],
                dim=3,
            )
        else:
            full = torch_mod.cat([top_px[:, :, :, :top_cut, :], bot_px[:, :, :, bot_skip:, :]], dim=3)
        stats["split_decodes"] += 1
        return rebuild(full)

    vae.decode = split_decode
    return {"stats": stats}


class _SplitHidden:
    """The video tokens of one Wan forward pass, split in two halves that live on two devices between blocks."""

    __slots__ = ("h0", "h1", "ctx")

    def __init__(self, h0, h1, ctx):
        self.h0, self.h1, self.ctx = h0, h1, ctx


class WanSequenceParallel:
    """Two-GPU sequence parallelism for Wan transformer blocks (guidance-free runs: few-step presets).

    Each GPU keeps half of the video tokens through every block; before self-attention the halves swap
    their keys and values, so every query still attends to the whole video. Cross-attention, the FFN and the
    per-token modulation are local to each half. GPU 2 holds a replica of the blocks; patch embedding,
    conditioning and the output head stay on GPU 1. Same maths as one device (up to fp16 rounding); about
    half the compute per GPU plus one K/V swap per block."""

    MIN_TOKENS = 256

    def __init__(self, torch_mod, denoiser, device2_str, min_tokens: int | None = None):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.dev2 = torch_mod.device(device2_str)
        if min_tokens is None:
            min_tokens = int(os.environ.get("ECTO_SEQ_MIN_TOKENS", self.MIN_TOKENS))
        self.min_tokens = int(min_tokens)
        self.replicas = []
        self.split_calls = 0
        self.installed_blocks = 0
        # How keys/values cross between GPUs: "pinned" (async through page-locked RAM, no CPU waits),
        # "p2p" (direct GPU-to-GPU copy) or "safe" (synchronous through RAM, the old path).
        self.swap = os.environ.get("ECTO_SEQ_SWAP", "pinned")
        if self.swap == "p2p" and self.dev2.type == "cuda":
            try:
                if not torch_mod.cuda.can_device_access_peer(0, self.dev2.index or 0):
                    log("ECTO_SEQ_SWAP=p2p: these GPUs can't reach each other directly; using pinned copies.")
                    self.swap = "pinned"
            except Exception:
                self.swap = "pinned"

    def _move(self, t, dev):
        if t.device == dev:
            return t
        tc = self.torch.cuda
        if self.swap == "p2p" and t.is_cuda and dev.type == "cuda":
            return t.to(dev, non_blocking=True)
        if self.swap == "pinned" and t.is_cuda and dev.type == "cuda":
            src = tc.current_stream(t.device)
            host = self.torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            with tc.stream(src):
                host.copy_(t, non_blocking=True)
            done = tc.Event()
            done.record(src)
            dst = tc.current_stream(dev)
            dst.wait_event(done)  # the GPU waits for the download; the CPU never blocks
            with tc.device(dev), tc.stream(dst):
                return host.to(dev, non_blocking=True)
        return _safe_move_tensor(t, dev, self.torch)

    def install(self) -> bool:
        blocks = getattr(self.denoiser, "blocks", None)
        if blocks is None or not len(blocks) or type(self.denoiser).__name__ != "WanTransformer3DModel":
            return False
        for blk in blocks:
            a1 = getattr(blk, "attn1", None)
            if (type(blk).__name__ != "WanTransformerBlock" or "forward" in vars(blk) or blk._forward_hooks
                    or blk._forward_pre_hooks or a1 is None or getattr(a1, "fused_projections", False)
                    or getattr(a1, "to_q", None) is None or getattr(a1, "add_k_proj", None) is not None):
                return False
        if self.dev2.type == "cuda":
            need_gb = sum(module_gb(b) for b in blocks) + 1.5
            free_b, _ = self.torch.cuda.mem_get_info(self.dev2.index or 0)
            if free_b / GB < need_gb:
                log(f"Two-GPU attention skipped: {self.dev2} needs ~{need_gb:.1f} GB free.")
                return False
        for blk in blocks:
            # Share attention processors (they hold no weights; NAG's keeps a module reference that can't be copied).
            memo = {id(m.processor): m.processor for m in blk.modules() if getattr(m, "processor", None) is not None}
            try:
                rep = clone_module_to(blk, self.dev2, self.torch, memo)
            except Exception as exc:
                log(f"Two-GPU attention skipped: block copy failed ({exc}).")
                self.replicas.clear()
                return False
            _move_extra_tensors(rep, self.dev2, self.torch)
            for m in rep.modules():  # instance-level forward overrides point back at GPU-1 modules
                m.__dict__.pop("forward", None)
            rep.eval()
            self.replicas.append(rep)
        last = len(blocks) - 1
        for i, blk in enumerate(blocks):
            blk.forward = self._make_forward(i, blk, last)
            self.installed_blocks += 1
        self._warm_up()
        return True

    def _warm_up(self, tokens: int = 7040):
        """Run each GPU-2 block once on dummy data during load: GPU 2's first real step otherwise pays its
        one-time set-up (kernel loading, cuBLAS handles, memory pool growth), measured at +3 s on a T4."""
        t0 = time.perf_counter()
        try:
            rep = self.replicas[0]
            p = next(rep.parameters())
            dim = int(rep.scale_shift_table.shape[-1])
            head = dim // int(rep.attn1.heads)
            # Compute dtype comes from a linear layer: some small tables (scale_shift_table) stay float32.
            dev, dt = self.dev2, getattr(getattr(getattr(rep, "attn1", None), "to_q", None), "weight", p).dtype
            with self.torch.inference_mode():
                h = self.torch.zeros(1, tokens, dim, device=dev, dtype=dt)
                enc = self.torch.zeros(1, 64, dim, device=dev, dtype=dt)
                temb = self.torch.zeros(1, 6, dim, device=dev, dtype=self.torch.float32)
                cos = self.torch.ones(1, tokens, 1, head, device=dev, dtype=self.torch.float32)
                sin = self.torch.zeros(1, tokens, 1, head, device=dev, dtype=self.torch.float32)
                for r in self.replicas:
                    h = type(r).forward(r, h, enc, temb, (cos, sin))
            if dev.type == "cuda":
                self.torch.cuda.synchronize(dev)
            log(f"Two-GPU attention: {self.dev2} warmed up in {time.perf_counter() - t0:.1f}s.")
        except Exception as exc:
            log(f"Two-GPU attention: warm-up skipped ({str(exc).splitlines()[0][:100]}).")

    def _make_forward(self, i, blk, last):
        ctrl = self
        cls_forward = type(blk).forward

        def fwd(hidden_states, encoder_hidden_states, temb, rotary_emb):
            st = hidden_states
            if not isinstance(st, _SplitHidden):
                if st.shape[1] < ctrl.min_tokens:
                    return cls_forward(blk, st, encoder_hidden_states, temb, rotary_emb)
                st = ctrl._split(st, encoder_hidden_states, temb, rotary_emb)
            st = ctrl._block(blk, ctrl.replicas[i], st)
            if i == last:
                ctrl.split_calls += 1
                return ctrl.torch.cat([st.h0, ctrl._move(st.h1, st.h0.device)], dim=1)
            return st

        return fwd

    def _split(self, h, enc, temb, rot):
        mid = h.shape[1] // 2
        d2 = self.dev2
        cos, sin = rot
        if temb.ndim == 4:  # Wan 2.2 TI2V: per-token modulation
            t0, t1 = temb[:, :mid], self._move(temb[:, mid:], d2)
        else:
            t0, t1 = temb, self._move(temb, d2)
        ctx = {
            "enc": (enc, self._move(enc, d2)),
            "temb": (t0, t1),
            "rot": ((cos[:, :mid], sin[:, :mid]), (self._move(cos[:, mid:], d2), self._move(sin[:, mid:], d2))),
        }
        return _SplitHidden(h[:, :mid], self._move(h[:, mid:], d2), ctx)

    @staticmethod
    def _mod(blk, temb):
        if temb.ndim == 4:
            parts = (blk.scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
            return [p.squeeze(2) for p in parts]
        return list((blk.scale_shift_table + temb.float()).chunk(6, dim=1))

    @staticmethod
    def _rope(x, cos, sin):
        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        c, s = cos[..., 0::2], sin[..., 1::2]
        out = x.new_empty(x.shape)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out

    def _qkv(self, blk, x, mods, rot):
        shift, scale = mods[0], mods[1]
        a = blk.attn1
        nx = (blk.norm1(x.float()) * (1 + scale) + shift).type_as(x)
        q = a.norm_q(a.to_q(nx)).unflatten(2, (a.heads, -1))
        k = a.norm_k(a.to_k(nx)).unflatten(2, (a.heads, -1))
        v = a.to_v(nx).unflatten(2, (a.heads, -1))
        q = self._rope(q, *rot).type_as(q)
        k = self._rope(k, *rot).type_as(k)
        return q, k, v

    def _rest(self, blk, proc, x, mods, q, k, v, enc):
        import torch.nn.functional as F  # looked up per call: Ecto may patch scaled_dot_product_attention

        a = blk.attn1
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        o = o.transpose(1, 2).flatten(2, 3).type_as(q)
        o = a.to_out[1](a.to_out[0](o))
        x = (x.float() + o * mods[2]).type_as(x)
        n2 = blk.norm2(x.float()).type_as(x)
        x = x + proc(blk.attn2, n2, enc, None, None)
        n3 = (blk.norm3(x.float()) * (1 + mods[4]) + mods[3]).type_as(x)
        return (x.float() + blk.ffn(n3).float() * mods[5]).type_as(x)

    def _block(self, blk, rep, st):
        c = st.ctx
        m0, m1 = self._mod(blk, c["temb"][0]), self._mod(rep, c["temb"][1])
        # Phase 1: both halves project Q/K/V at the same time (kernels queue on both GPUs).
        q0, k0, v0 = self._qkv(blk, st.h0, m0, c["rot"][0])
        q1, k1, v1 = self._qkv(rep, st.h1, m1, c["rot"][1])
        # Swap keys/values so each half attends to the whole video.
        dev0, dev1 = st.h0.device, st.h1.device
        k0f = self.torch.cat([k0, self._move(k1, dev0)], dim=1)
        v0f = self.torch.cat([v0, self._move(v1, dev0)], dim=1)
        k1f = self.torch.cat([self._move(k0, dev1), k1], dim=1)
        v1f = self.torch.cat([self._move(v0, dev1), v1], dim=1)
        # Phase 2: attention, cross-attention (GPU-1's processor, so NAG applies to both halves) and FFN.
        proc = blk.attn2.processor
        h0 = self._rest(blk, proc, st.h0, m0, q0, k0f, v0f, c["enc"][0])
        h1 = self._rest(rep, proc, st.h1, m1, q1, k1f, v1f, c["enc"][1])
        return _SplitHidden(h0, h1, c)

    def stats(self):
        return {"device2": str(self.dev2), "kind": "attention+ffn", "swap": self.swap, "installed_blocks": self.installed_blocks,
                "split_calls": self.split_calls}


class SequenceSplitFFNController:
    """Wave 3: Splits Transformer FFN/MLP sequence tokens across 2 devices concurrently.

    Works on single-pass / distilled / CFG-free pipelines where DualDeviceCFG cannot apply,
    while maintaining mathematical equivalence with single-device execution.
    """

    def __init__(self, torch_mod, denoiser, device2_str: str):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.dev2 = torch_mod.device(device2_str)
        self.split_calls = 0
        self.installed_blocks = 0

    def install(self) -> bool:
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        if blocks is None:
            return False
        ff_mods = []
        for blk in blocks:
            ff_attr = next((a for a in ("ffn", "ff", "mlp") if getattr(blk, a, None) is not None), None)
            if ff_attr is not None:
                ff_mods.append(getattr(blk, ff_attr))
        if not ff_mods:
            return False

        if self.dev2.type == "cuda":
            need_gb = sum(module_gb(m) for m in ff_mods) + 0.75
            free_b, _ = self.torch.cuda.mem_get_info(self.dev2.index or 0)
            if free_b / GB < need_gb:
                log(f"Sequence-split FFN skipped: {self.dev2} needs ~{need_gb:.1f} GB free.")
                return False

        ctrl = self
        for ff_mod in ff_mods:
            rep = clone_module_to(ff_mod, self.dev2, self.torch)
            _move_extra_tensors(rep, self.dev2, self.torch)
            rep.eval()
            orig_fwd = ff_mod.forward

            def make_split(orig, replica):
                def split_fwd(x, *args, **kwargs):
                    if (
                        args
                        or kwargs
                        or not hasattr(x, "ndim")
                        or x.ndim != 3
                        or x.shape[1] < 16
                    ):
                        return orig(x, *args, **kwargs)

                    mid = x.shape[1] // 2
                    x0 = x[:, :mid, :]
                    x1_dev2 = _safe_move_tensor(x[:, mid:, :], ctrl.dev2, ctrl.torch)

                    # Queue device-2 half first (async launch), then device-1 half; no worker thread.
                    d_ctx = ctrl.torch.cuda.device(ctrl.dev2) if ctrl.dev2.type == "cuda" else nullcontext()
                    with d_ctx:
                        out1 = replica(x1_dev2)
                    y0 = orig(x0)
                    y1 = _safe_move_tensor(out1, y0.device, ctrl.torch)
                    ctrl.split_calls += 1
                    return ctrl.torch.cat([y0, y1], dim=1)

                return split_fwd

            ff_mod.forward = make_split(orig_fwd, rep)
            self.installed_blocks += 1

        return self.installed_blocks > 0

    def stats(self):
        return {
            "device2": str(self.dev2),
            "installed_blocks": self.installed_blocks,
            "split_calls": self.split_calls,
        }
