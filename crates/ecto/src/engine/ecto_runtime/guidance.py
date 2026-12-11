"""NAG, static caches, motion control and CFG wrappers."""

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
    _map_tensors,
    _sample_parts,
)
from .step_cache import (  # noqa: F401
    _timestep_key,
)

def _compiler_opaque(fn):
    """Keep torch.compile from tracing a Python-side cache wrapper (dict lookups, identity checks,
    storage_offset on inference tensors break Dynamo). The wrapped module call still runs eagerly."""
    try:
        import torch

        return torch.compiler.disable(fn)
    except Exception:
        return fn


def _tensor_version(t):
    """In-place version counter; inference-mode tensors have none (accessing it raises)."""
    try:
        return t._version
    except (RuntimeError, AttributeError):
        return None


# ---------------------------------------------------------------- NAG (normalized attention guidance)

NAG_BASE_NEGATIVE = "blurry, low resolution, static, distorted, deformed, oversaturated, watermark, text"


_PERSON_WORDS = ("person", "people", "man", "men", "woman", "women", "girl", "boy", "child", "kid", "couple",
                 "family", "crowd", "human", "lady", "guy", "friends", "dancer", "player", "someone", "portrait",
                 "face", "he", "she", "they", "his", "her", "him", "them", "children", "baby", "babies", "toddler",
                 "teen", "teenager", "student", "mother", "father", "mom", "dad", "grandma", "grandpa", "bride",
                 "groom", "astronaut", "soldier", "chef", "cook", "worker", "runner", "surfer", "skater", "skier",
                 "hiker", "climber", "swimmer", "rider", "cyclist", "driver", "pilot", "sailor", "fisherman",
                 "fishermen", "farmer", "doctor", "nurse", "scientist", "musician", "singer", "guitarist", "drummer",
                 "athlete", "boxer", "fighter", "knight", "warrior", "samurai", "ninja", "pirate", "cowboy", "king",
                 "queen", "prince", "princess", "wizard", "witch", "monk", "clown", "actor", "actress", "police",
                 "policeman", "policemen", "firefighter", "tourist", "traveler", "explorer", "vendor", "pedestrian",
                 "audience", "hand", "hands", "fingers", "selfie")


def auto_negative_prompt(prompt: str) -> str:
    """Negatives implied by the prompt (keyword rules; an LLM can replace this later).
    No person asked for -> keep people out; people asked for -> guard the usual anatomy failures."""
    words = set(re.findall(r"[a-z]+", str(prompt).lower()))
    wants_people = any(w in words or (w + "s") in words for w in _PERSON_WORDS)
    extra = ("extra fingers, deformed hands, extra limbs, merged bodies, distorted face" if wants_people
             else "people, person, human, crowd")
    return f"{NAG_BASE_NEGATIVE}, {extra}"


class NAGWanAttnProcessor:
    """Cross-attention with Normalized Attention Guidance (Chen et al. 2025, arXiv 2505.21179; MIT reference
    code github.com/ChenDarYen/Normalized-Attention-Guidance). The block receives [positive; negative] text
    states (2B). Both are attended with the same query, then extrapolated away from the negative, L1-normalised
    per token (ratio capped at tau) and blended with alpha. Batch B (no negative) falls back to the base path."""

    def __init__(self, base, scale: float, tau: float, alpha: float, torch_mod, dispatch=None):
        self.base, self.scale, self.tau, self.alpha = base, float(scale), float(tau), float(alpha)
        self.torch, self.dispatch = torch_mod, dispatch
        self.calls = 0

    def _attend(self, q, k, v):
        if self.dispatch is not None:
            return self.dispatch(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False)
        F = self.torch.nn.functional
        return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, **kw):
        B = hidden_states.shape[0]
        enc = encoder_hidden_states
        nag_ok = (enc is not None and enc.shape[0] == 2 * B and getattr(attn, "add_k_proj", None) is None
                  and not getattr(attn, "fused_projections", False) and attention_mask is None)
        if not nag_ok:
            if enc is not None and enc.shape[0] == 2 * B:
                enc = enc[:B]
            return self.base(attn, hidden_states, enc, attention_mask, rotary_emb, **kw)
        torch = self.torch
        q = attn.norm_q(attn.to_q(hidden_states)).unflatten(2, (attn.heads, -1))
        k = attn.norm_k(attn.to_k(enc)).unflatten(2, (attn.heads, -1))
        v = attn.to_v(enc).unflatten(2, (attn.heads, -1))
        k_p, k_n = k.chunk(2)
        v_p, v_n = v.chunk(2)
        z_p = self._attend(q, k_p, v_p).flatten(2, 3)
        z_n = self._attend(q, k_n, v_n).flatten(2, 3)
        zp32 = z_p.float()
        zg = zp32 * self.scale - z_n.float() * (self.scale - 1.0)
        ratio = zg.abs().sum(-1, keepdim=True) / zp32.abs().sum(-1, keepdim=True).clamp_min(1e-6)
        zg = torch.where(ratio > self.tau, zg * (self.tau / ratio), zg)
        z = (self.alpha * zg + (1.0 - self.alpha) * zp32).to(q.dtype)
        self.calls += 1
        z = attn.to_out[0](z)
        return attn.to_out[1](z)


class NAGController:
    """--nag: negative prompts for few-step (guidance 1) runs at a fraction of CFG's cost (paper: +12%/step
    on Wan vs +100% for CFG). Encodes the negative once, feeds [pos; neg] text states to the transformer,
    and swaps every cross-attention ("attn2") processor for NAGWanAttnProcessor. Inactive while guidance > 1."""

    def __init__(self, pipe, denoiser, torch_mod, args):
        self.pipe, self.denoiser, self.torch, self.args = pipe, denoiser, torch_mod, args
        self.neg = None
        self._cat = (None, None, None)
        self.procs = []
        self.handle = None

    def install(self) -> bool:
        if self.denoiser is None or getattr(self.pipe, "encode_prompt", None) is None:
            return False
        try:
            from diffusers.models.attention_dispatch import dispatch_attention_fn as dispatch
        except Exception:
            dispatch = None
        for name, mod in self.denoiser.named_modules():
            if name.endswith("attn2") and getattr(mod, "processor", None) is not None:
                proc = NAGWanAttnProcessor(mod.processor, self.args.nag_scale, self.args.nag_tau,
                                           self.args.nag_alpha, self.torch, dispatch)
                if hasattr(mod, "set_processor"):
                    mod.set_processor(proc)
                else:
                    mod.processor = proc
                self.procs.append(proc)
        if not self.procs:
            return False
        ctrl, orig_encode = self, self.pipe.encode_prompt

        def nag_encode(*a, **kw):
            wanted_cfg = bool(kw.get("do_classifier_free_guidance", False))
            if "do_classifier_free_guidance" in kw:
                kw["do_classifier_free_guidance"] = True  # NAG needs the negative embeds
            out = orig_encode(*a, **kw)
            if isinstance(out, tuple) and len(out) >= 2 and out[1] is not None:
                ctrl.neg = out[1]
                if not wanted_cfg:
                    out = (out[0], None, *out[2:])
            return out

        nag_encode.__wrapped__ = getattr(orig_encode, "__wrapped__", orig_encode)
        self.pipe.encode_prompt = nag_encode

        def pre_hook(module, args, kwargs):
            enc = kwargs.get("encoder_hidden_states")
            hs = kwargs.get("hidden_states", args[0] if args else None)
            if (ctrl.neg is None or enc is None or hs is None or enc.shape[0] != hs.shape[0]
                    or float(getattr(ctrl.pipe, "_guidance_scale", 1.0) or 1.0) > 1.0):
                return None
            if ctrl._cat[0] is not enc or ctrl._cat[2] is not ctrl.neg:  # one concat per prompt pair
                neg = ctrl.neg.to(device=enc.device, dtype=enc.dtype)
                if neg.shape[0] != enc.shape[0]:
                    neg = neg[:1].expand(enc.shape[0], *neg.shape[1:])
                ctrl._cat = (enc, ctrl.torch.cat([enc, neg], dim=0), ctrl.neg)
            kwargs = dict(kwargs)
            kwargs["encoder_hidden_states"] = ctrl._cat[1]
            return args, kwargs

        self.handle = self.denoiser.register_forward_pre_hook(pre_hook, with_kwargs=True)
        return True

    def stats(self):
        return {"layers": len(self.procs), "nag_calls": sum(p.calls for p in self.procs),
                "scale": self.args.nag_scale, "tau": self.args.nag_tau, "alpha": self.args.nag_alpha,
                "negative": self.args.negative_prompt}


class StaticCrossAttnKVCache:
    """Lossless elimination of repeated cross-attention text K/V projections across denoising steps."""

    def __init__(self, denoiser):
        self.denoiser = denoiser
        self.hits = 0
        self.misses = 0
        self.wrapped_layers = 0
        self._patched = []

    def install(self) -> bool:
        if self.denoiser is None:
            return False
        targets = []
        for mod_name, mod in self.denoiser.named_modules():
            lower_name = mod_name.lower()
            # Denoisers re-project the (unchanged) prompt embeddings every forward, which hands
            # to_k/to_v a fresh tensor each step and defeats the identity cache below. Caching the
            # text projection itself keeps its output tensor stable across steps.
            if lower_name.endswith(("text_embedder", "caption_projection")) and callable(getattr(mod, "forward", None)):
                targets.append((None, "forward", mod))
                continue
            if not ("attn2" in lower_name or "cross" in lower_name):
                continue
            for proj_attr in ("to_k", "to_v", "add_k_proj", "add_v_proj"):
                proj = getattr(mod, proj_attr, None)
                if proj is not None and callable(getattr(proj, "forward", None)):
                    targets.append((mod, proj_attr, proj))
        if not targets:
            return False

        ctrl = self
        for _parent, _attr, proj in targets:
            orig_fwd = proj.forward
            local_cache = {}
            order = []

            def make_cached_proj(fn, cache_dict, key_order):
                def cached_proj(x, *a, **kw):
                    if a or kw or not hasattr(x, "data_ptr"):
                        return fn(x, *a, **kw)
                    k = (
                        x.data_ptr(),
                        x.storage_offset(),
                        _tensor_version(x),
                        tuple(x.shape),
                        str(x.device),
                        str(x.dtype),
                    )
                    entry = cache_dict.get(k)
                    if entry is not None and entry[0] is x:
                        ctrl.hits += 1
                        return entry[1]
                    ctrl.misses += 1
                    out = fn(x)
                    if len(key_order) >= 4:
                        old_k = key_order.pop(0)
                        cache_dict.pop(old_k, None)
                    cache_dict[k] = (x, out.detach() if hasattr(out, "detach") else out)
                    key_order.append(k)
                    return out

                return _compiler_opaque(cached_proj)

            proj.forward = make_cached_proj(orig_fwd, local_cache, order)
            self._patched.append((proj, orig_fwd))
            self.wrapped_layers += 1
        return self.wrapped_layers > 0

    def stats(self):
        return {
            "wrapped_projections": self.wrapped_layers,
            "hits": self.hits,
            "misses": self.misses,
        }


class StaticRoPECache:
    """Lossless cache for 3D Rotary Positional Embedding (cos, sin) tables across steps 1..N."""

    def __init__(self, denoiser):
        self.denoiser = denoiser
        self.hits = 0
        self.misses = 0
        self.wrapped_modules = 0

    def install(self) -> bool:
        if self.denoiser is None:
            return False
        candidates = []
        for name, mod in self.denoiser.named_modules():
            cls_name = type(mod).__name__.lower()
            if (name.endswith("rope") or "rotary" in cls_name or "rope" in cls_name) and callable(getattr(mod, "forward", None)):
                if all(mod is not existing for existing in candidates):
                    candidates.append(mod)
        if not candidates:
            return False

        ctrl = self
        for rope_mod in candidates:
            orig_fwd = rope_mod.forward
            cache_dict = {}
            order = []
            try:
                first_param = next(iter(inspect.signature(orig_fwd).parameters), None)
            except (TypeError, ValueError):
                first_param = None

            def is_tensor(v):
                return hasattr(v, "shape") and hasattr(v, "device") and hasattr(v, "dtype")

            def make_cached_rope(fn, cdict, korder, shape_only_first: bool):
                # Only `hidden_states` is keyed by shape (RoPE reads just its shape). Any other tensor
                # argument (e.g. LTX video_coords) carries values, so those calls bypass the cache.
                def cached_rope(*args, **kwargs):
                    sig_parts = []
                    for pos, a in enumerate(args):
                        if is_tensor(a):
                            if not (pos == 0 and shape_only_first):
                                return fn(*args, **kwargs)
                            sig_parts.append(("T", tuple(a.shape), str(a.device), str(a.dtype)))
                        elif a is None or isinstance(a, (int, float, str, bool, tuple)):
                            sig_parts.append(("S", a))
                        else:
                            return fn(*args, **kwargs)
                    for kw_k in sorted(kwargs.keys()):
                        v = kwargs[kw_k]
                        if is_tensor(v):
                            if kw_k != "hidden_states":
                                return fn(*args, **kwargs)
                            sig_parts.append((kw_k, "T", tuple(v.shape), str(v.device), str(v.dtype)))
                        elif v is None or isinstance(v, (int, float, str, bool, tuple)):
                            sig_parts.append((kw_k, "S", v))
                        else:
                            return fn(*args, **kwargs)
                    key = tuple(sig_parts)
                    if key in cdict:
                        ctrl.hits += 1
                        return cdict[key]
                    ctrl.misses += 1
                    out = fn(*args, **kwargs)
                    if len(korder) >= 4:
                        cdict.pop(korder.pop(0), None)
                    cdict[key] = out
                    korder.append(key)
                    return out

                return _compiler_opaque(cached_rope)

            rope_mod.forward = make_cached_rope(orig_fwd, cache_dict, order, first_param == "hidden_states")
            self.wrapped_modules += 1
        return self.wrapped_modules > 0

    def stats(self):
        return {
            "wrapped_modules": self.wrapped_modules,
            "hits": self.hits,
            "misses": self.misses,
        }


class MotionThrottleController:
    """Closed-loop latent velocity monitor that adjusts token/CFG skipping live."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.prev_latents = None
        self.velocities = []
        # 1.0 = neutral; < 1.0 = fast motion (tighten skipping); > 1.0 = calm scene (relax skipping)
        self.aggressiveness = 1.0

    def observe(self, latents, torch_mod):
        if latents is None:
            return
        cur = latents.detach()
        if self.prev_latents is not None and cur.shape == self.prev_latents.shape:
            diff = (cur.float() - self.prev_latents.float()).abs().mean()
            norm = self.prev_latents.float().abs().mean().clamp_min(1e-4)
            vel = float((diff / norm).item())
            self.velocities.append(vel)
            if self.enabled:
                if vel > 0.14:
                    self.aggressiveness = max(0.35, self.aggressiveness * 0.75)
                elif vel < 0.05:
                    self.aggressiveness = min(1.35, self.aggressiveness * 1.08)
                else:
                    self.aggressiveness = 0.85 * self.aggressiveness + 0.15 * 1.0
        self.prev_latents = cur

    def summary(self):
        if not self.velocities:
            return None
        return {
            "avg_velocity": round(sum(self.velocities) / len(self.velocities), 4),
            "final_throttle": round(self.aggressiveness, 3),
        }


class MotionGatedFFNController:
    """Innovation #1: Motion-gated 3D token skipping inside Transformer FFN/MLP layers.

    Finds the lowest-delta tokens between consecutive denoising steps and reuses their
    prior FFN output delta, cutting MLP compute (~60% of DiT flops) without RoPE distortion.
    """

    def __init__(self, torch_mod, denoiser, policy: str, throttle: MotionThrottleController):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.base_skip = 0.42 if policy == "aggressive" else 0.25
        self.throttle = throttle
        self.step_slot = "default"
        self.step_idx = 0
        self.hooks = []
        self.state = {}
        self.tokens_total = 0
        self.tokens_skipped = 0
        self.replica_ctrl = None
        # Bound reuse error: every block/slot recomputes all tokens at least every `max_stale` steps.
        self.max_stale = 4
        self.last_full = {}
        self._vram_step = None
        self._vram_ok = True

    def vram_ok(self, x) -> bool:
        """Free-VRAM check cached per step (cudaMemGetInfo per FFN call is a driver round-trip)."""
        if not getattr(x, "is_cuda", False):
            return True
        if self._vram_step != self.step_idx:
            self._vram_step = self.step_idx
            self._vram_ok = (self.torch.cuda.mem_get_info(x.device)[0] / GB) >= 3.0
        return self._vram_ok

    def install(self):
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        if blocks is None:
            return False
        installed = 0
        for b_idx, block in enumerate(blocks):
            ff_attr = next((a for a in ("ffn", "ff", "mlp") if getattr(block, a, None) is not None), None)
            if ff_attr is None:
                continue
            ff_mod = getattr(block, ff_attr)
            orig_fwd = ff_mod.forward
            ctrl = self

            def make_wrapped(bid: int, orig):
                def wrapped(x, *args, **kwargs):
                    key = (bid, ctrl.step_slot, x.shape[0]) if hasattr(x, "shape") and len(x.shape) > 0 else (bid, ctrl.step_slot, 0)
                    has_vram = ctrl.vram_ok(x)
                    if (
                        args
                        or kwargs
                        or ctrl.step_idx <= 1
                        or not hasattr(x, "ndim")
                        or x.ndim != 3
                        or x.shape[1] < 16
                    ):
                        out = orig(x, *args, **kwargs)
                        if not args and not kwargs and hasattr(x, "shape") and hasattr(out, "shape") and x.shape == out.shape:
                            if key in ctrl.state or has_vram:
                                ctrl.state[key] = (x[..., ::8].detach(), out.detach())
                                ctrl.last_full[key] = ctrl.step_idx
                        return out

                    prev = ctrl.state.get(key)
                    x_sig = x[..., ::8]
                    if (
                        prev is None
                        or prev[0].shape != x_sig.shape
                        or prev[1].shape != x.shape
                        or prev[0].device != x.device
                        or prev[1].device != x.device
                        or prev[1].dtype != x.dtype
                        or ctrl.step_idx - ctrl.last_full.get(key, ctrl.step_idx) >= ctrl.max_stale
                    ):
                        out = orig(x)
                        if (key in ctrl.state or has_vram) and hasattr(out, "shape") and out.shape == x.shape:
                            ctrl.state[key] = (x_sig.detach(), out.detach())
                            ctrl.last_full[key] = ctrl.step_idx
                        return out

                    prev_sig, prev_out = prev
                    eff_skip = min(0.58, max(0.0, ctrl.base_skip * ctrl.throttle.aggressiveness))
                    seq_len = x.shape[1]
                    k_active = max(4, min(seq_len, int(round(seq_len * (1.0 - eff_skip)))))
                    if eff_skip < 0.12 or k_active >= seq_len:
                        out = orig(x)
                        if key in ctrl.state or has_vram:
                            ctrl.state[key] = (x_sig.detach(), out.detach())
                            ctrl.last_full[key] = ctrl.step_idx
                        return out

                    delta = (x_sig - prev_sig).abs().mean(dim=-1).float()
                    if k_active <= 2048:
                        _, active_idx = ctrl.torch.topk(delta, k_active, dim=1, largest=True, sorted=False)
                    else:
                        active_idx = ctrl.torch.argsort(delta, dim=1, descending=True)[:, :k_active]
                    gather_idx = active_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                    x_active = ctrl.torch.gather(x.contiguous(), 1, gather_idx)
                    y_active = orig(x_active)
                    out = prev_out.clone()
                    if y_active.dtype != out.dtype:
                        y_active = y_active.to(out.dtype)
                    out.scatter_(1, gather_idx, y_active)

                    ctrl.tokens_total += x.shape[0] * seq_len
                    ctrl.tokens_skipped += x.shape[0] * (seq_len - k_active)
                    if key in ctrl.state or has_vram:
                        ctrl.state[key] = (x_sig.detach(), out.detach())
                    return out

                return wrapped

            ff_mod.forward = make_wrapped(b_idx, orig_fwd)
            self.hooks.append((ff_mod, ff_attr, orig_fwd))
            installed += 1
        return installed > 0

    def clear(self):
        self.state.clear()
        self.last_full.clear()
        if self.replica_ctrl is not None:
            self.replica_ctrl.clear()

    def stats(self):
        total = self.tokens_total + (self.replica_ctrl.tokens_total if self.replica_ctrl is not None else 0)
        skipped = self.tokens_skipped + (self.replica_ctrl.tokens_skipped if self.replica_ctrl is not None else 0)
        pct = round((skipped / max(1, total)) * 100.0, 1)
        return {"skipped_pct": pct, "tokens_skipped": skipped, "tokens_total": total}


class AsymmetricCfgWrapper:
    """Innovation #2: Training-free shallow negative-prompt CFG pass.

    During unconditional CFG calls (after warmup step 1), skips alternating middle DiT blocks
    while preserving exact block return shapes (single Tensor or (hidden, enc_hidden) tuple).
    """

    def __init__(self, denoiser, policy: str):
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.policy = policy
        self.blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
        self.skip_active = False
        self.block_origs = {}
        self.tuple_blocks = set()
        self.step_idx = 0
        self.last_t_key = None
        self.calls_in_step = 0
        self.shallow_uncond_calls = 0

        if self.blocks is not None and len(self.blocks) >= 3:
            n = len(self.blocks)
            mid = range(1, n - 1)
            stride = 1 if policy == "aggressive" else 2
            skip_ids = set(list(mid)[::stride])
            for idx in range(n):
                blk = self.blocks[idx]
                orig_blk_fwd = blk.forward
                self.block_origs[idx] = orig_blk_fwd
                is_skip_target = idx in skip_ids
                wrapper = self

                def make_blk_fwd(b_idx: int, orig_fn, skippable: bool):
                    def blk_fwd(*a, **kw):
                        if skippable and wrapper.skip_active and wrapper.step_idx >= 2:
                            hs = kw.get("hidden_states", a[0] if a else None)
                            ehs = kw.get("encoder_hidden_states", a[1] if len(a) > 1 else None)
                            if b_idx in wrapper.tuple_blocks and hs is not None:
                                return (hs, ehs)
                            if hs is not None and b_idx not in wrapper.tuple_blocks:
                                return hs
                        out = orig_fn(*a, **kw)
                        if isinstance(out, tuple):
                            wrapper.tuple_blocks.add(b_idx)
                        return out

                    return blk_fwd

                blk.forward = make_blk_fwd(idx, orig_blk_fwd, is_skip_target)

    def install(self):
        self.denoiser.forward = self

    def _t_key(self, t):
        return _timestep_key(t)

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        t_key = self._t_key(t)
        if t_key is not None and t_key != self.last_t_key:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        elif self.last_t_key is None:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        self.calls_in_step += 1

        is_seq_uncond = (
            not args
            and hs is not None
            and hs.shape[0] == 1
            and self.calls_in_step == 2
            and self.step_idx >= 2
            and self.blocks is not None
            and len(self.blocks) >= 3
        )
        if is_seq_uncond:
            self.shallow_uncond_calls += 1
            self.skip_active = True
            try:
                return self.orig(*args, **kwargs)
            finally:
                self.skip_active = False

        return self.orig(*args, **kwargs)


class LateCfgCacheWrapper:
    """Reuses the unconditional (negative-prompt) prediction on alternating late denoising steps."""

    def __init__(self, torch_mod, denoiser, total_steps: int, policy: str, throttle: MotionThrottleController):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.total_steps = max(1, int(total_steps))
        self.base_frac = 0.45 if policy == "aggressive" else 0.60
        self.throttle = throttle
        self.step_idx = 0
        self.last_t_key = None
        self.calls_in_step = 0
        self.cached_uncond = None
        self.cached_batch_half = None
        self.skipped_uncond = 0
        self.total_uncond = 0

    def install(self):
        self.denoiser.forward = self

    def _start_step(self) -> int:
        # Closed-loop throttle pushes warmup later on fast scenes and earlier on calm scenes.
        frac = min(0.85, max(0.35, self.base_frac / max(0.5, self.throttle.aggressiveness)))
        return max(2, int(self.total_steps * frac))

    def _t_key(self, t):
        return _timestep_key(t)

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        t_key = self._t_key(t)
        if t_key is not None and t_key != self.last_t_key:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        elif self.last_t_key is None:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        self.calls_in_step += 1
        start_step = self._start_step()

        # Case 1: sequential CFG (second forward at the same timestep is unconditional)
        if not args and hs is not None and hs.shape[0] == 1 and self.calls_in_step == 2:
            self.total_uncond += 1
            should_reuse = (
                self.cached_uncond is not None
                and self.step_idx >= start_step
                and (self.step_idx % 2 == 0)
                and self.cached_uncond.shape == hs.shape
            )
            if should_reuse:
                self.skipped_uncond += 1
                return self._last_uncond_rebuild(self.cached_uncond)
            out = self.orig(*args, **kwargs)
            sample, rebuild = _sample_parts(out)
            self.cached_uncond = sample.detach()
            self._last_uncond_rebuild = rebuild
            return out

        # Case 2: batched CFG (batch == 2; Diffusers puts [uncond, cond] -> slice 0 is uncond)
        if not args and hs is not None and hs.shape[0] == 2:
            self.total_uncond += 1
            should_reuse = (
                self.cached_batch_half is not None
                and self.step_idx >= start_step
                and (self.step_idx % 2 == 0)
            )
            if should_reuse:
                self.skipped_uncond += 1
                half_kw = _map_tensors(kwargs, lambda ten: ten[1:2] if ten.ndim > 0 and ten.shape[0] == 2 else ten)
                out_cond = self.orig(**half_kw)
                cond_s, rebuild = _sample_parts(out_cond)
                if self.cached_batch_half.shape == cond_s.shape:
                    return rebuild(self.torch.cat([self.cached_batch_half, cond_s], dim=0))
            out = self.orig(*args, **kwargs)
            s, _ = _sample_parts(out)
            if s.shape[0] == 2:
                self.cached_batch_half = s[0:1].detach()
            return out

        return self.orig(*args, **kwargs)


class MotionStepTracker:
    """Syncs step index & cond/uncond slot on MotionGatedFFNController around outer wrappers."""

    def __init__(self, denoiser, motion_ctrl: MotionGatedFFNController):
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.motion_ctrl = motion_ctrl
        self.last_t_key = None
        self.calls = 0

    def install(self):
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        key = _timestep_key(t)
        if key != self.last_t_key:
            self.motion_ctrl.step_idx += 1
            self.calls = 0
            self.last_t_key = key
        self.calls += 1
        self.motion_ctrl.step_slot = "uncond" if self.calls == 2 else "cond"
        return self.orig(*args, **kwargs)
