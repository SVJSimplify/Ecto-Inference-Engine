"""Attention backends, sparse attention, head pruning and attention patches."""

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
)
from .step_cache import (  # noqa: F401
    StepClock,
)

class SparseAttention:
    """Block-sparse video self-attention made of DENSE kernel calls (#3).

    FlexAttention/Triton can't use Turing's tensor cores (T4: 0.9 TFLOPS vs 13 for PyTorch's kernel), so
    sparsity is done the other way round: queries are cut into latent-frame chunks and each chunk runs
    PyTorch's own fast kernel against only the key frames it needs. Work shrinks with the kept fraction
    at full kernel speed.

    mode "local":   key frames within +-window of the query frame, plus the first `anchor_frames`.
    mode "learned": on the last dense step, measure (with sampled queries) how much attention each query
                    frame pays to each key frame, per layer; keep the smallest set of key frames holding
                    `keep_mass` of it, plus the local window and anchors. Reused for all later steps.
    The first `dense_steps` steps (where the layout forms) always use full attention.
    """

    def __init__(self, torch_mod, frame_tokens: int = 0, window: int = 1, anchor_frames: int = 1, mode: str = "local",
                 dense_steps: int = 0, keep_mass: float = 0.9, latent_frames: int = 0):
        self.torch = torch_mod
        self.frame_tokens, self.latent_frames = frame_tokens, latent_frames
        self.window, self.anchor_frames, self.mode = window, anchor_frames, mode
        self.dense_steps, self.keep_mass = dense_steps, keep_mass
        self.layer = None  # set by block pre-hooks
        self.step = 0      # set by the runner (local step of the current generation)
        self.learned = {}  # (layer, n_tokens) -> list of key-frame index lists
        self.kept_pairs, self.total_pairs = 0, 0
        self.sparse_calls, self.dense_calls = 0, 0

    def frames_of(self, n_tokens):
        if self.latent_frames and n_tokens % self.latent_frames == 0:
            return self.latent_frames, n_tokens // self.latent_frames
        if self.frame_tokens and n_tokens % self.frame_tokens == 0:
            return n_tokens // self.frame_tokens, self.frame_tokens
        return None, None

    def prepare(self, n_tokens, device=None):
        f, t = self.frames_of(n_tokens)
        if f is None:
            raise ValueError(f"{n_tokens} tokens don't split into latent frames")
        return f, t

    def local_sets(self, f):
        anchors = set(range(min(self.anchor_frames, f)))
        return [sorted(set(range(max(0, i - self.window), min(f, i + self.window + 1))) | anchors) for i in range(f)]

    def _learn(self, q, k, f, t, scale):
        """Attention mass from each query frame to each key frame (sampled queries, head by head)."""
        torch_mod = self.torch
        b, h, n, d = q.shape
        per = min(t, 64)
        idx = torch_mod.cat([torch_mod.arange(i * t, (i + 1) * t, max(1, t // per), device=q.device)[:per] for i in range(f)])
        mass = torch_mod.zeros(f, f, device=q.device, dtype=torch_mod.float32)
        for hh in range(h):
            s = (q[0, hh, idx].float() @ k[0, hh].float().T) * scale  # (f*per, n)
            p = s.softmax(dim=-1).view(f, per, f, t).sum(dim=(1, 3))  # query frame x key frame
            mass += p
        mass = mass / mass.sum(dim=1, keepdim=True)
        local = self.local_sets(f)
        sets = []
        for i in range(f):
            order = mass[i].argsort(descending=True).tolist()
            keep, acc = set(local[i]), 0.0
            for j in order:
                if acc >= self.keep_mass:
                    break
                keep.add(j)
                acc += float(mass[i, j])
            sets.append(sorted(keep))
        return sets

    def attend(self, q, k, v, scale=None, sdpa=None):
        torch_mod = self.torch
        sdpa = sdpa or torch_mod.nn.functional.scaled_dot_product_attention
        n = q.shape[-2]
        f, t = self.frames_of(n)
        scale = scale if scale is not None else q.shape[-1] ** -0.5
        if f is None or f < 3 or self.step < self.dense_steps:
            if f is not None and self.mode == "learned" and self.step == self.dense_steps - 1 and self.layer is not None:
                self.learned[(self.layer, n)] = self._learn(q, k, f, t, scale)
            self.dense_calls += 1
            return sdpa(q, k, v, scale=scale)
        sets = self.learned.get((self.layer, n)) if self.mode == "learned" else None
        sets = sets or self.local_sets(f)
        out = torch_mod.empty_like(q)
        for i, frames_i in enumerate(sets):
            qs = q[..., i * t:(i + 1) * t, :]
            if frames_i == list(range(frames_i[0], frames_i[-1] + 1)):  # contiguous: views, no copies
                ks = k[..., frames_i[0] * t:(frames_i[-1] + 1) * t, :]
                vs = v[..., frames_i[0] * t:(frames_i[-1] + 1) * t, :]
            else:
                ks = torch_mod.cat([k[..., j * t:(j + 1) * t, :] for j in frames_i], dim=-2)
                vs = torch_mod.cat([v[..., j * t:(j + 1) * t, :] for j in frames_i], dim=-2)
            out[..., i * t:(i + 1) * t, :] = sdpa(qs, ks, vs, scale=scale)
            self.kept_pairs += len(frames_i)
        self.total_pairs += f * f
        self.sparse_calls += 1
        return out

    def stats(self):
        return {"mode": self.mode, "window": self.window, "anchor_frames": self.anchor_frames, "dense_steps": self.dense_steps,
                "sparse_calls": self.sparse_calls, "dense_calls": self.dense_calls,
                "kept_pair_pct": round(100 * self.kept_pairs / self.total_pairs, 1) if self.total_pairs else None,
                "learned_layers": len(self.learned)}


class HeadPruner:
    """#7: skip the least important attention heads in self-attention.

    Importance of head h in a block = ||W_out[:, h]|| * ||W_v[h, :]|| (how much it can contribute to the
    block's output; weights only, no data needed). The lowest `fraction` of heads across all blocks get
    no attention computed (their output is zero), at most half of any one block. Attention cost drops
    in proportion. Approximate by design: blind-test before trusting it."""

    def __init__(self, torch_mod, denoiser, fraction: float):
        self.torch = torch_mod
        self.layer = None
        self.keep = {}  # layer -> LongTensor of kept head indices
        self.pruned = 0
        blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) or []
        scores = []
        for li, blk in enumerate(blocks):
            attn = getattr(blk, "attn1", None)
            heads = getattr(attn, "heads", None)
            if attn is None or not heads:
                continue
            wo, wv = attn.to_out[0], attn.to_v
            # w8a8 layers keep int8 weights + a per-row scale: dequantize for the importance score
            wo = wo.weight.float() * (wo.w_scale.float()[:, None] if hasattr(wo, "w_scale") else 1.0)
            wv = wv.weight.float() * (wv.w_scale.float()[:, None] if hasattr(wv, "w_scale") else 1.0)
            d = wo.shape[1] // heads
            for hh in range(heads):
                imp = wo[:, hh * d:(hh + 1) * d].norm() * wv[hh * d:(hh + 1) * d].norm()
                scores.append((float(imp), li, hh, heads))
        if not scores:
            return
        scores.sort()
        budget = int(len(scores) * max(0.0, min(0.5, fraction)))
        removed = {}
        for _imp, li, hh, heads in scores:
            if self.pruned >= budget:
                break
            if removed.get(li, 0) >= heads // 2:
                continue
            removed[li] = removed.get(li, 0) + 1
            self.keep.setdefault(li, set(range(heads))).discard(hh)
            self.pruned += 1
        self.keep = {li: torch_mod.tensor(sorted(s)) for li, s in self.keep.items()}
        self.total = len(scores)

    def kept(self, n_heads):
        idx = self.keep.get(self.layer)
        if idx is None or len(idx) == n_heads:
            return None
        return idx

    def stats(self):
        return {"pruned_heads": self.pruned, "total_heads": getattr(self, "total", 0)}


def install_block_layer_hooks(denoiser, ctrls):
    """Tell attention controllers which transformer block is running (robust to skipped blocks)."""
    blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) or []
    handles = []
    for li, blk in enumerate(blocks):
        def pre(_m, _a, li=li):
            for c in ctrls:
                c.layer = li
        handles.append(blk.register_forward_pre_hook(pre))
    return handles


@contextmanager
def ecto_attention_patch(torch_mod, sparse=None, pruner=None):
    """Route video self-attention (query length == key length, splits into frames) through the sparse
    and/or head-pruning controllers; everything else (cross-attention, masks) goes to the normal kernel.
    Wraps whatever F.scaled_dot_product_attention currently is (e.g. SageAttention)."""
    import torch.nn.functional as F

    if sparse is None and pruner is None:
        yield
        return
    inner = F.scaled_dot_product_attention

    def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
        if (attn_mask is None and not is_causal and dropout_p == 0.0 and not kw.get("enable_gqa") and query.dim() == 4
                and query.shape[-2] == key.shape[-2] and query.shape[-2] >= 256):
            q, k, v = query, key, value
            idx = pruner.kept(q.shape[1]) if pruner is not None else None
            if idx is not None:
                idx = idx.to(q.device)
                q, k, v = q.index_select(1, idx), k.index_select(1, idx), v.index_select(1, idx)
            if sparse is not None and getattr(sparse, "base", None) is not None:
                sparse.step = StepClock.value - sparse.base
            if sparse is not None and sparse.frames_of(q.shape[-2])[0]:
                o = sparse.attend(q, k, v, scale=scale, sdpa=inner)
            else:
                o = inner(q, k, v, scale=scale)
            if idx is None:
                return o
            out = query.new_zeros(query.shape[:-1] + (value.shape[-1],))
            out.index_copy_(1, idx, o)
            return out
        return inner(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)

    try:  # Python control flow (frame chunks, step checks): keep it out of torch.compile graphs
        patched = torch_mod.compiler.disable(patched)
    except Exception as _exc:
        _quiet(_exc, "ecto_attention_patch")
    F.scaled_dot_product_attention = patched
    try:
        yield
    finally:
        F.scaled_dot_product_attention = inner
