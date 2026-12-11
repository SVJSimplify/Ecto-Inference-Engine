"""Schedules, coarse-to-fine refinement, init video, judging and draft-then-refine."""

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
    TEXT_ENCODER_ATTRS,
    log,
)
from .guidance import (  # noqa: F401
    NAG_BASE_NEGATIVE,
)
from .loading import (  # noqa: F401
    snap_dim,
)
from .output import (  # noqa: F401
    resolve_ffmpeg_bin,
)
from .state import (  # noqa: F401
    park_text_encoders,
)
from .vae import (  # noqa: F401
    _taew21_path,
    build_taew21_decoder,
)

# ---------------------------------------------------------------- multi-phase generation (#1, #2)


def _x0_capture(pipe, torch_mod):
    """Wrap scheduler.step to remember the latest clean-video estimate. For flow matching (Wan) the model
    predicts v with x_t = (1 - s) x0 + s eps, so x0 = x_t - s * v at the step's sigma s."""
    sched = pipe.scheduler
    orig = sched.step
    box = {"count": 0}

    def step(model_output, timestep, sample, *a, **kw):
        idx = getattr(sched, "step_index", None)
        if idx is None:
            try:
                idx = sched.index_for_timestep(timestep)
            except Exception:
                idx = 0
        sigma = float(sched.sigmas[idx])
        box["x0"] = sample.float() - sigma * model_output.float()
        box["count"] += 1
        return orig(model_output, timestep, sample, *a, **kw)

    step._ecto_step_clock = getattr(orig, "_ecto_step_clock", False)  # StepClock stays in the chain
    sched.step = step

    def undo():
        sched.step = orig

    return box, undo


def _start_schedule_at(sched, n_skip: int):
    """Make the next set_timesteps() drop its first n_skip steps (continue a schedule mid-way)."""
    base = sched.set_timesteps

    def set_ts(*a, **kw):
        out = base(*a, **kw)
        sched.timesteps = sched.timesteps[n_skip:]
        sched.sigmas = sched.sigmas[n_skip:]
        if hasattr(sched, "num_inference_steps"):
            sched.num_inference_steps = len(sched.timesteps)
        for attr in ("_step_index", "_begin_index"):
            if hasattr(sched, attr):
                setattr(sched, attr, None)
        return out

    sched.set_timesteps = set_ts

    def undo():
        sched.set_timesteps = base

    return undo


def refine_raw_sigmas(strength: float, steps: int, shift: float) -> list:
    """K steps from noise level `strength` down to 0 on the base model's shifted grid (before the shift;
    diffusers' FlowMatchEuler applies it)."""
    t0 = strength / (shift - (shift - 1.0) * strength)  # inverse of the shift warp
    return [t0 * (1.0 - i / steps) for i in range(steps)]


class BaseWeights:
    """Snapshot of the denoiser before a few-step LoRA/checkpoint changes it, so draft-and-refine can switch
    back to the original model for the refine steps. ~2.6 GB of RAM for Wan 1.3B."""

    def __init__(self, pipe, weights: bool = True):
        tr = pipe.transformer
        self.params = {k: v.detach().to("cpu", copy=True) for k, v in tr.state_dict().items()} if weights else {}
        self.scheduler = pipe.scheduler
        proj = getattr(getattr(tr, "condition_embedder", None), "timesteps_proj", None)
        self.proj = proj
        self.proj_had_forward = proj is not None and "forward" in proj.__dict__

    def restore(self, pipe, torch_mod):
        tr = pipe.transformer
        named = dict(tr.named_parameters())
        named.update(dict(tr.named_buffers()))
        restored, missing = 0, []
        with torch_mod.no_grad():
            for k, src in self.params.items():
                p = named.get(k)
                if p is None and "." in k:  # a LoRA loaded through peft renames x.weight -> x.base_layer.weight
                    mod, _, leaf = k.rpartition(".")
                    p = named.get(f"{mod}.base_layer.{leaf}")
                if p is None:
                    missing.append(k)
                    continue
                restored += 1
                p.data.copy_(src)
                host = getattr(p, "_ecto_host", None)  # low-VRAM streamer keeps a pinned host copy
                if host is not None and host is not p.data:
                    host.copy_(src)
        if self.params:
            log(f"Refine: original weights restored ({restored}/{len(self.params)} tensors"
                f"{'; not found: ' + ', '.join(missing[:3]) if missing else ''}).")
            if missing:
                raise RuntimeError(f"refine could not restore {len(missing)} original weights; refusing to refine with a mixed model")
        if self.proj is not None and not self.proj_had_forward:
            self.proj.__dict__.pop("forward", None)  # back to diffusers' timestep embedding
        pipe.scheduler = self.scheduler


def _resize_latents(x, size_hw, torch_mod):
    if tuple(x.shape[-2:]) == tuple(size_hw):
        return x
    return torch_mod.nn.functional.interpolate(x, size=(x.shape[2], *size_hw), mode="trilinear", align_corners=False)


def _renoise(x0, sigma, seed, torch_mod, gen_device):
    gen = torch_mod.Generator(device=gen_device).manual_seed(seed)
    eps = torch_mod.randn(x0.shape, generator=gen, device=gen_device, dtype=torch_mod.float32).to(x0.device)
    return (1.0 - sigma) * x0 + sigma * eps


def run_coarse_to_fine(call_pipe, pipe, kw, args, torch_mod, res_mult, gen_device, reset_caches, info):
    """#1 low resolution first: the first `coarse_steps` steps (where only the layout forms) run at
    `coarse_scale` x the size; their clean-video estimate is enlarged, re-noised to the next noise level
    and the remaining steps run at full size."""
    n = int(args.coarse_steps)
    full_h, full_w = kw["height"], kw["width"]
    h, w = snap_dim(int(full_h * args.coarse_scale), res_mult), snap_dim(int(full_w * args.coarse_scale), res_mult)
    box, undo = _x0_capture(pipe, torch_mod)
    prev_cb = kw.get("callback_on_step_end")

    def stop_after(p, i, t, cbk):
        out = prev_cb(p, i, t, cbk) if prev_cb else cbk
        if i >= n - 1:
            p._interrupt = True  # remaining steps are skipped by the pipeline loop
        return out

    t0 = time.perf_counter()
    try:
        call_pipe(dict(kw, height=h, width=w, output_type="latent", callback_on_step_end=stop_after))
        sigma_next = float(pipe.scheduler.sigmas[n])
    finally:
        undo()
    vs = getattr(pipe, "vae_scale_factor_spatial", 8)
    x0 = _resize_latents(box["x0"], (full_h // vs, full_w // vs), torch_mod)
    latents = _renoise(x0, sigma_next, args.seed + 7919, torch_mod, gen_device)
    info.update(coarse={"steps": n, "size": f"{w}x{h}", "s": round(time.perf_counter() - t0, 2), "sigma_switch": round(sigma_next, 4)})
    reset_caches()
    undo_start = _start_schedule_at(pipe.scheduler, n)
    try:
        return call_pipe(dict(kw, latents=latents))
    finally:
        undo_start()


def read_video_rgb(path: str, width: int, height: int, max_frames: int, np_mod):
    """Decode up to max_frames RGB frames, resized to width x height, with ffmpeg."""
    ffmpeg_bin = resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError("--init-video needs ffmpeg")
    cmd = [ffmpeg_bin, "-v", "error", "-i", str(path), "-vf", f"scale={width}:{height}:flags=bicubic",
           "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (width * height * 3)
    if n == 0:
        raise RuntimeError(f"no frames read from {path}")
    return np_mod.frombuffer(raw[: n * width * height * 3], dtype=np_mod.uint8).reshape(n, height, width, 3)


def run_from_init_video(call_pipe, pipe, kw, args, torch_mod, gen_device, info, np_mod):
    """--init-video: warm start (SDEdit). Encode a previous clip with the VAE, re-noise it to the schedule's
    noise level nearest --init-strength and run only the remaining steps with the new prompt. A chat edit
    ("make it slower", "at night") then costs a fraction of a fresh clip and keeps the scene."""
    t0 = time.perf_counter()
    w, h, n_frames = int(kw["width"]), int(kw["height"]), int(kw.get("num_frames") or args.frames)
    frames = read_video_rgb(args.init_video, w, h, n_frames, np_mod)
    if frames.shape[0] < n_frames:  # hold the last frame
        frames = np_mod.concatenate([frames, np_mod.repeat(frames[-1:], n_frames - frames.shape[0], axis=0)])
    vae = pipe.vae
    p0 = next(vae.parameters())
    x = torch_mod.from_numpy(frames.copy()).to(p0.device).permute(3, 0, 1, 2).unsqueeze(0)
    x = x.to(p0.dtype).div(127.5).sub(1.0)
    if x.is_cuda:
        park_text_encoders(pipe, torch_mod)  # the prompt is already encoded
    big = n_frames * w * h >= 33 * 480 * 832  # long or large clips: encode in tiles (also avoids a no-kernel path)
    if big and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()
    try:
        with torch_mod.inference_mode():
            z = vae.encode(x).latent_dist.mode().float()
    except (torch_mod.OutOfMemoryError, NotImplementedError):
        log("VAE encode ran out of video memory; retrying in tiles with the text encoder moved to RAM.")
        parked = []
        for name in TEXT_ENCODER_ATTRS:
            te = getattr(pipe, name, None)
            if te is not None and getattr(next(te.parameters(), None), "is_cuda", False):
                parked.append((te, next(te.parameters()).device))
                te.to("cpu")
        torch_mod.cuda.empty_cache()
        tiled = hasattr(vae, "enable_tiling")
        if tiled:
            vae.enable_tiling()
        try:
            with torch_mod.inference_mode():
                z = vae.encode(x).latent_dist.mode().float()
        finally:
            if tiled and hasattr(vae, "disable_tiling"):
                vae.disable_tiling()
            for te, dev in parked:
                te.to(dev)
    if big and hasattr(vae, "disable_tiling"):
        vae.disable_tiling()
    del x
    cfg = vae.config
    mean = torch_mod.tensor(cfg.latents_mean, device=z.device).view(1, -1, 1, 1, 1)
    std = torch_mod.tensor(cfg.latents_std, device=z.device).view(1, -1, 1, 1, 1)
    x0 = (z - mean) / std  # the pipeline's normalized latent space
    steps = int(kw.get("num_inference_steps") or args.steps)
    pipe.scheduler.set_timesteps(steps, device=z.device)
    sigmas = [float(v) for v in pipe.scheduler.sigmas[:steps]]
    strength = float(args.init_strength)
    n = next((i for i, sg in enumerate(sigmas) if sg <= strength + 1e-6), steps - 1)
    n = min(max(n, 0), steps - 1)
    latents = _renoise(x0, sigmas[n], int(args.seed) + 15485863, torch_mod, gen_device)
    undo = _start_schedule_at(pipe.scheduler, n)
    try:
        out = call_pipe(dict(kw, latents=latents))
    finally:
        undo()
    info["init_video"] = {"path": str(args.init_video), "strength": strength, "skipped_steps": n,
                          "sigma_start": round(sigmas[n], 4), "s": round(time.perf_counter() - t0, 2)}
    log(f"Warm start from {Path(args.init_video).name}: skipped {n} of {steps} steps (noise {sigmas[n]:.3f}).")
    return out


# ---------------------------------------------------------------- judges

DEFAULT_JUDGE = "google/siglip-so400m-patch14-384"  # Apache-2.0; much stronger zero-shot than CLIP B/32


class Judge:
    """Scores frames against the prompt and against unwanted concepts with a SigLIP (or CLIP) model.
    SigLIP gives an absolute match probability per image-text pair (sigmoid), so "is there a person?" is a
    yes/no reading rather than a ranking. score = prompt match - strongest unwanted concept."""

    def __init__(self, torch_mod, model_id: str, local_only: bool = False):
        from transformers import AutoModel, AutoProcessor

        self.torch = torch_mod
        self.dev = "cuda" if torch_mod.cuda.is_available() else "cpu"
        self.dtype = torch_mod.float16 if self.dev == "cuda" else torch_mod.float32
        self.proc = AutoProcessor.from_pretrained(model_id, local_files_only=local_only)
        self.model = AutoModel.from_pretrained(model_id, torch_dtype=self.dtype, local_files_only=local_only).to(self.dev).eval()
        self.siglip = "siglip" in str(getattr(self.model.config, "model_type", "")).lower()
        self._text = {}

    def _vec(self, out):
        """get_*_features returns a tensor in older transformers and a model output (pooler_output) in newer ones."""
        if hasattr(out, "float"):
            return out.float()
        for name in ("pooler_output", "image_embeds", "text_embeds"):
            v = getattr(out, name, None)
            if v is not None:
                return v.float()
        return out[1].float() if isinstance(out, (tuple, list)) and len(out) > 1 else out[0].float()

    def _text_feats(self, texts):
        key = tuple(texts)
        if key not in self._text:
            kw = dict(padding="max_length", max_length=64) if self.siglip else dict(padding=True, max_length=77)
            tok = self.proc(text=list(texts), return_tensors="pt", truncation=True, **kw).to(self.dev)
            with self.torch.inference_mode():
                f = self._vec(self.model.get_text_features(**tok))
            self._text[key] = f / f.norm(dim=-1, keepdim=True)
        return self._text[key]

    def probs(self, images_u8, texts):
        """(n_images, n_texts) match readings in [0, 1]."""
        pix = self.proc(images=list(images_u8), return_tensors="pt")["pixel_values"].to(self.dev, self.dtype)
        with self.torch.inference_mode():
            f = self._vec(self.model.get_image_features(pixel_values=pix))
        f = f / f.norm(dim=-1, keepdim=True)
        cos = f @ self._text_feats(texts).T
        if self.siglip:
            return self.torch.sigmoid(cos * self.model.logit_scale.exp().float() + self.model.logit_bias.float())
        return (cos * 100.0).softmax(dim=-1) if len(texts) > 1 else cos  # CLIP: relative only

    def judge(self, images_u8, prompt: str, unwanted):
        texts = [str(prompt)] + [f"a photo of {u}" for u in unwanted]
        p = self.probs(images_u8, texts)
        match = float(p[:, 0].mean())
        worst = float(p[:, 1:].mean(0).max()) if len(unwanted) else 0.0
        worst_name = unwanted[int(p[:, 1:].mean(0).argmax())] if len(unwanted) else ""
        return {"match": round(match, 4), "unwanted": round(worst, 4), "unwanted_what": worst_name,
                "score": round(match - worst, 4)}

    def close(self):
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def unwanted_concepts(negative_prompt: str):
    """Things to keep out (from the negative prompt), minus pure quality words like 'blurry'."""
    quality_words = {w.strip() for w in NAG_BASE_NEGATIVE.split(",")}
    out = []
    for w in str(negative_prompt or "").split(","):
        w = w.strip()
        if w and w not in quality_words and w not in out:
            out.append(w)
    return out[:8]


def _preview_frames(x0, decode_ntchw, dec, torch_mod, n=3):
    """A few RGB frames (uint8 HWC) from a clean-latent estimate, via the tiny VAE."""
    t = x0.shape[2]
    pick = sorted({0, t // 2, t - 1})[:n]
    with torch_mod.inference_mode():
        dec.to(x0.device, torch_mod.float16 if x0.is_cuda else torch_mod.float32)
        z = x0[:, :, pick].to(next(dec.parameters()).dtype).transpose(1, 2)  # NTCHW, normalized latents
        rgb = decode_ntchw(z)  # [0,1]
        frames = rgb.reshape(-1, *rgb.shape[2:]).float().clamp(0, 1)
    return [(f.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8") for f in frames]


def pick_best_draft(call_pipe, pipe, kw, args, torch_mod, gen_device, reset_caches, info):
    """--drafts N with early rejection: run each seed only for its first k steps, preview the model's
    clean-video estimate with the tiny VAE, judge it (prompt match minus unwanted concepts) and return the
    winner's seed plus its latents at step k, so the final render resumes from there instead of restarting.
    Rejecting a seed costs k steps, not a whole clip."""
    n = int(args.drafts)
    steps = int(kw.get("num_inference_steps") or args.steps)
    k = int(getattr(args, "draft_steps", 0) or 0) or max(1, min(3, round(steps * 0.1)))
    k = max(1, min(k, steps - 1)) if steps > 1 else 1
    t0 = time.perf_counter()
    dec, decode_ntchw = build_taew21_decoder(torch_mod, _taew21_path(args, getattr(args, "local_files_only", False)))
    judge = Judge(torch_mod, getattr(args, "draft_judge", "") or DEFAULT_JUDGE, getattr(args, "local_files_only", False))
    unwanted = unwanted_concepts(getattr(args, "negative_prompt", ""))
    prev_cb = kw.get("callback_on_step_end")
    cands = []
    for i in range(n):
        seed = int(args.seed) + i
        reset_caches()
        box, undo = _x0_capture(pipe, torch_mod)

        def stop_after(p, j, t, cbk):
            out = prev_cb(p, j, t, cbk) if prev_cb else cbk
            if j >= k - 1:
                p._interrupt = True
            return out

        try:
            out = call_pipe(dict(kw, output_type="latent", callback_on_step_end=stop_after,
                                 generator=torch_mod.Generator(device=gen_device).manual_seed(seed)))
        finally:
            undo()
        lat = out.frames if hasattr(out, "frames") else out[0]
        verdict = judge.judge(_preview_frames(box["x0"], decode_ntchw, dec, torch_mod), args.prompt, unwanted)
        cands.append((verdict["score"], seed, lat, verdict))
        extra = f", unwanted '{verdict['unwanted_what']}' {verdict['unwanted']:.2f}" if unwanted else ""
        log(f"Draft {i + 1}/{n}: seed {seed}, prompt match {verdict['match']:.3f}{extra} (after {k} of {steps} steps)")
    judge.close()
    del dec
    best = max(cands, key=lambda c: c[0])
    info["drafts"] = {"n": n, "judged_after_steps": k, "picked_seed": best[1], "judge": getattr(args, "draft_judge", "") or DEFAULT_JUDGE,
                      "verdicts": [dict(c[3], seed=c[1]) for c in cands], "s": round(time.perf_counter() - t0, 2)}
    log(f"Best draft: seed {best[1]} (score {best[0]:.3f}); finishing it from step {k}.")
    reset_caches()
    return best[1], best[2], k


def run_draft_and_refine(call_pipe, pipe, kw, args, torch_mod, diffusers_mod, res_mult, gen_device, reset_caches,
                         base_weights, info):
    """#2 draft and refine: a few-step draft (optionally at reduced size), then the ORIGINAL model polishes
    it for `refine_steps` steps starting from noise level `refine_strength`, with full guidance."""
    full_h, full_w = kw["height"], kw["width"]
    scale = float(getattr(args, "refine_draft_scale", 1.0) or 1.0)
    h, w = (snap_dim(int(full_h * scale), res_mult), snap_dim(int(full_w * scale), res_mult)) if scale < 1 else (full_h, full_w)
    t0 = time.perf_counter()
    draft = call_pipe(dict(kw, height=h, width=w, output_type="latent"))
    x0 = draft.frames if hasattr(draft, "frames") else draft[0]
    x0 = x0.float()
    info["draft"] = {"size": f"{w}x{h}", "steps": kw.get("num_inference_steps"), "s": round(time.perf_counter() - t0, 2)}
    vs = getattr(pipe, "vae_scale_factor_spatial", 8)
    x0 = _resize_latents(x0, (full_h // vs, full_w // vs), torch_mod)
    if base_weights is not None:
        base_weights.restore(pipe, torch_mod)
    cfg = getattr(pipe.scheduler, "config", {}) or {}
    shift = float(cfg.get("flow_shift") or cfg.get("shift") or 3.0)  # the base model's own schedule shift
    sched = diffusers_mod.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
    base_set = sched.set_timesteps
    k_steps, strength = int(args.refine_steps), float(args.refine_strength)

    def set_timesteps(num_inference_steps=None, device=None, **_kw):
        return base_set(sigmas=refine_raw_sigmas(strength, k_steps, shift), device=device)

    sched.set_timesteps = set_timesteps
    refine_sched_owner = pipe.scheduler
    pipe.scheduler = sched
    sched.set_timesteps(k_steps)
    sigma0 = float(sched.sigmas[0])
    latents = _renoise(x0, sigma0, args.seed + 104729, torch_mod, gen_device)
    reset_caches()
    t1 = time.perf_counter()
    try:
        out = call_pipe(dict(kw, latents=latents, num_inference_steps=k_steps,
                             guidance_scale=float(args.refine_guidance)))
    finally:
        pipe.scheduler = refine_sched_owner
    info["refine"] = {"steps": k_steps, "strength": strength, "sigma0": round(sigma0, 4), "guidance": float(args.refine_guidance),
                      "shift": shift, "base_model": base_weights is not None, "s": round(time.perf_counter() - t1, 2)}
    return out
