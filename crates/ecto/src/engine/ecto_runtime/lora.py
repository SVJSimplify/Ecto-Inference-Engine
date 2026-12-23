"""LoRAs, extra weights and schedulers."""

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
    ecto_home,
    log,
)

def _bypass_incompatible_torchao():
    """peft refuses to inject ANY LoRA when an old torchao is merely installed (e.g. Kaggle ships
    0.10; peft wants >0.16). Ecto never applies LoRA to torchao-quantized layers, so tell peft
    torchao is unavailable instead of failing."""
    try:
        import peft.import_utils as piu

        piu.is_torchao_available()
    except ImportError as exc:
        if "torchao" not in str(exc):
            return
        log(f"Ignoring incompatible torchao for LoRA loading ({exc}).")
        unavailable = lambda: False
        piu.is_torchao_available = unavailable
        try:
            import peft.tuners.lora.torchao as plt

            plt.is_torchao_available = unavailable
        except Exception as _exc:
            _quiet(_exc, "_bypass_incompatible_torchao")
    except Exception:
        return


def lora_specs(args):
    """[(ref, scale), ...] from --lora "a,b" (or a JSON list) and --lora-scale "0.8,0.5" (or one value for all)."""
    loras = getattr(args, "lora", "") or []
    if isinstance(loras, str):
        loras = [x.strip() for x in loras.split(",") if x.strip()]
    scales = getattr(args, "lora_scale", 1.0)
    if isinstance(scales, str):
        scales = [float(x) for x in scales.split(",") if x.strip()]
    elif not isinstance(scales, (list, tuple)):
        scales = [float(scales)]
    scales = [float(x) for x in scales] or [1.0]
    if len(scales) == 1:
        scales = scales * len(loras)
    if len(scales) != len(loras):
        raise SystemExit(f"[ecto video] {len(loras)} LoRA(s) but {len(scales)} --lora-scale values.")
    return list(zip(loras, scales))


def resolve_lora_ref(ref: str):
    """Returns (source, weight_name). Accepts a library name (~/.ecto/loras), a URL (downloaded into the
    library once), owner/repo::file.safetensors, a local file or a Hugging Face repo id."""
    lib = ecto_home() / "loras"
    if ref.startswith(("http://", "https://")):
        fname = re.sub(r"[^A-Za-z0-9._-]", "_", ref.split("?")[0].rstrip("/").rsplit("/", 1)[-1]) or "lora.safetensors"
        dest = lib / fname
        if not dest.is_file():
            import urllib.request

            lib.mkdir(parents=True, exist_ok=True)
            log(f"Downloading LoRA {ref} -> {dest}")
            tmp = dest.with_suffix(dest.suffix + ".part")
            urllib.request.urlretrieve(ref, tmp)
            tmp.replace(dest)
        return str(dest), None
    for cand in (lib / ref, lib / f"{ref}.safetensors"):
        if cand.is_file():
            return str(cand), None
    repo, _, weight = ref.partition("::")
    return (repo, weight) if weight else (ref, None)


def _torch_of(_pipe):
    import torch

    return torch


def fetch_weight_file(ref: str, local_only: bool = False) -> Path:
    """A local file, or 'owner/repo::path/in/repo.safetensors' from the Hugging Face Hub (cached)."""
    if Path(ref).expanduser().is_file():
        return Path(ref).expanduser()
    repo, _, fname = ref.partition("::")
    if not fname:
        raise ValueError(f"'{ref}' is neither a file nor 'owner/repo::file'")
    from huggingface_hub import hf_hub_download
    try:
        return Path(hf_hub_download(repo, fname, local_files_only=local_only))
    except Exception:
        if not local_only:
            raise
        log(f"'{ref}' is not cached locally; downloading it once.")
        return Path(hf_hub_download(repo, fname))


def _sibling_json(ref: str, weight_path: Path, name: str, local_only: bool):
    """Read e.g. adapter_config.json that sits next to a weight file (locally or in the same repo folder)."""
    cand = weight_path.parent / name
    if not cand.is_file() and "::" in ref:
        repo, _, fname = ref.partition("::")
        folder = fname.rsplit("/", 1)[0] + "/" if "/" in fname else ""
        try:
            cand = fetch_weight_file(f"{repo}::{folder}{name}", local_only)
        except Exception:
            return None
    try:
        return json.loads(Path(cand).read_text())
    except Exception:
        return None


def fuse_lora_direct(transformer, ref: str, scale: float, torch_mod, local_only: bool = False) -> int:
    """Fuse a plain LoRA file ('<module>.lora_A.weight' / '<module>.lora_B.weight' pairs) straight into the
    weights: W += scale * (alpha / rank) * B @ A, in fp32. For adapters diffusers' loader doesn't recognise.
    rank/alpha come from an adapter_config.json next to the file (r, lora_alpha); default alpha = rank."""
    from safetensors.torch import load_file

    path = fetch_weight_file(ref, local_only)
    sd = load_file(str(path))
    cfg = _sibling_json(ref, path, "adapter_config.json", local_only) or {}
    prefixes = ("transformer.", "diffusion_model.", "model.", "base_model.model.")
    fused = 0
    for key, a in sd.items():
        if ".lora_A." not in key:
            continue
        b = sd.get(key.replace(".lora_A.", ".lora_B."))
        if b is None:
            continue
        mod_name = key.split(".lora_A.", 1)[0]
        for pre in prefixes:
            if mod_name.startswith(pre):
                mod_name = mod_name[len(pre):]
        try:
            mod = transformer.get_submodule(mod_name)
        except AttributeError:
            continue
        w = getattr(mod, "weight", None)
        if w is None or w.shape != (b.shape[0], a.shape[1]):
            continue
        rank = int(cfg.get("r", a.shape[0]))
        alpha = float(cfg.get("lora_alpha", rank))
        delta = (b.float() @ a.float()) * (scale * alpha / rank)
        w.data = (w.data.float() + delta.to(w.device)).to(w.dtype)
        fused += 1
    return fused


def load_transformer_weights(transformer, ref: str, torch_mod, local_only: bool = False) -> int:
    """--transformer-weights: replace every weight of the denoiser with a distilled checkpoint (same
    architecture, diffusers key names). Refuses partial matches: a half-replaced model is silently broken."""
    from safetensors.torch import load_file

    path = fetch_weight_file(ref, local_only)
    log(f"Loading transformer weights from {path.name} ...")
    sd = load_file(str(path))
    for pre in ("transformer.", "model."):
        if sd and all(k.startswith(pre) for k in sd):
            sd = {k[len(pre):]: v for k, v in sd.items()}
    own = transformer.state_dict()
    missing = [k for k in own if k not in sd]
    unexpected = [k for k in sd if k not in own]
    # FastWan was trained with video sparse attention; its gate weights have no use in dense attention.
    unused = [k for k in unexpected if ".to_gate_compress." in k]
    if unused:
        log(f"Ignoring {len(unused)} sparse-attention gate weights (Ecto runs attention dense).")
        unexpected = [k for k in unexpected if k not in unused]
        sd = {k: v for k, v in sd.items() if k not in unused}
    bad_shape = [k for k in sd if k in own and tuple(sd[k].shape) != tuple(own[k].shape)]
    if missing or unexpected or bad_shape:
        raise RuntimeError(
            f"--transformer-weights {ref} doesn't fit {type(transformer).__name__}: {len(missing)} missing, "
            f"{len(unexpected)} unexpected, {len(bad_shape)} wrong-shape keys (e.g. {(missing + unexpected + bad_shape)[:3]})")
    with torch_mod.no_grad():
        for k, v in sd.items():
            own[k].copy_(v.to(own[k].dtype))
    return len(sd)


def use_wan_timestep_embedding(transformer, torch_mod) -> bool:
    """Original-Wan sinusoidal timestep embedding (computed in float64, [cos, sin]). Checkpoints distilled in
    the original Wan code base expect it; diffusers' Timesteps differs by float32 rounding (~3e-5)."""
    proj = getattr(getattr(transformer, "condition_embedder", None), "timesteps_proj", None)
    if proj is None:
        return False
    dim = int(getattr(proj, "num_channels", 256))
    half = dim // 2

    def wan_sinusoidal(timesteps):
        pos = timesteps.to(torch_mod.float64).reshape(-1)
        freqs = torch_mod.pow(torch_mod.tensor(10000.0, dtype=torch_mod.float64, device=pos.device),
                              -torch_mod.arange(half, dtype=torch_mod.float64, device=pos.device) / half)
        ang = pos[:, None] * freqs[None, :]
        return torch_mod.cat([ang.cos(), ang.sin()], dim=1).float()

    proj.forward = wan_sinusoidal
    return True


def flow_euler_raw_sigmas(num_steps: int, shift: float, max_sigma: float = 0.999) -> list:
    """Sigma grid for few-step distilled Wan students: knots spaced evenly from 1 to 0, warped by
    shift * t / (1 + (shift - 1) * t), first knot capped at max_sigma. Returned *before* the shift
    (diffusers' FlowMatchEulerDiscreteScheduler applies the shift itself and appends the final 0)."""
    raw = [1.0 - i / num_steps for i in range(num_steps)]
    out = []
    for t in raw:
        sigma = min(shift * t / (1.0 + (shift - 1.0) * t), max_sigma)
        out.append(sigma / (shift - (shift - 1.0) * sigma))  # inverse of the shift warp
    return out


def seed_dmd_noise(sched, seed: int, torch_mod):
    """DMD students predict the clean video, then add fresh noise down to the next level. Diffusers does that with
    stochastic_sampling, but draws the noise unseeded (its pipelines pass no generator): seed it per generation."""
    sched._ecto_seed = int(seed)
    base_set, base_step = sched.set_timesteps, sched.step
    gen = torch_mod.Generator(device="cpu")

    def set_timesteps(*a, **kw):
        gen.manual_seed(sched._ecto_seed + 104729)
        return base_set(*a, **kw)

    def step(*a, **kw):
        kw.setdefault("generator", gen)
        return base_step(*a, **kw)

    sched.set_timesteps, sched.step = set_timesteps, step


def apply_lora_and_scheduler(pipe, diffusers_mod, args):
    """Wave 3: Optional few-step distilled LoRA fusing + fast scheduler override."""
    lora_label = None
    sched_label = None
    local_only = getattr(args, "local_files_only", False)
    tw = getattr(args, "transformer_weights", "") or ""
    if tw:
        n = load_transformer_weights(pipe.transformer, tw, _torch_of(pipe), local_only)
        log(f"Transformer weights replaced from {tw} ({n} tensors).")
    if getattr(args, "timestep_embedding", "diffusers") == "wan":
        if use_wan_timestep_embedding(pipe.transformer, _torch_of(pipe)):
            log("Timestep embedding: original Wan (float64) formulation.")
    specs = lora_specs(args)
    direct = []
    if specs:
        _bypass_incompatible_torchao()
        names = []
        for i, (ref, scale) in enumerate(specs):
            name = f"ecto{i}"
            src, weight = resolve_lora_ref(ref)
            try:
                kw = {"adapter_name": name}
                if weight:  # "owner/repo::file.safetensors" picks one file from a multi-LoRA repo
                    kw.update(weight_name=weight, local_files_only=getattr(args, "local_files_only", False))
                try:
                    pipe.load_lora_weights(src, **kw)
                except Exception:
                    if not kw.get("local_files_only"):
                        raise
                    # --local-files-only but this LoRA was never downloaded (e.g. a preset's CausVid on a fresh
                    # machine): LoRAs are small, so fetch it once instead of failing the whole run.
                    log(f"LoRA '{ref}' is not cached locally; downloading it once.")
                    kw["local_files_only"] = False
                    pipe.load_lora_weights(src, **kw)
                hits = sum(1 for m in pipe.transformer.modules() if name in (getattr(m, "lora_A", None) or {}))
                load_err = None
            except Exception as exc:
                hits, load_err = 0, exc
            if hits == 0:
                # Not a format diffusers knows (e.g. plain '<module>.lora_A.weight' pairs): fuse it directly.
                try:
                    if load_err is None:
                        pipe.delete_adapters(name)
                except Exception as _exc:
                    _quiet(_exc, "apply_lora_and_scheduler")
                try:
                    file_ref = f"{src}::{weight}" if weight else src
                    n_direct = fuse_lora_direct(pipe.transformer, file_ref, float(scale), _torch_of(pipe), local_only)
                except Exception as exc2:
                    n_direct, load_err = 0, load_err or exc2
                if n_direct == 0:
                    # A requested LoRA that silently fails turns a few-step distilled run into a broken video
                    # that still looks "fast"; fail loudly instead.
                    why = f" ({load_err})" if load_err else ""
                    raise RuntimeError(f"LoRA '{ref}' matched no layers of {type(pipe.transformer).__name__}{why}: "
                                       f"it was made for a different model, or peft is missing.")
                direct.append((ref, scale))
                log(f"LoRA '{ref}' @ {scale}: fused directly into {n_direct} layers.")
                continue
            names.append(name)
            log(f"LoRA '{ref}' @ {scale}: {hits} layers.")
        dspecs = [(r, sc) for r, sc in specs if (r, sc) not in direct]
        if len(names) == 1:
            pipe.fuse_lora(lora_scale=float(dspecs[0][1]))
        elif names:
            pipe.set_adapters(names, adapter_weights=[float(sc) for _, sc in dspecs])
            pipe.fuse_lora(adapter_names=names, lora_scale=1.0)
        lora_label = " + ".join(f"{ref}@{scale}" for ref, scale in specs)

    req_sched = getattr(args, "scheduler", "auto")
    if req_sched in ("flow-euler", "flow-dmd") and getattr(pipe, "scheduler", None) is not None:
        shift = float(getattr(args, "flow_shift", 5.0))
        dmd = req_sched == "flow-dmd"
        sched = diffusers_mod.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift, stochastic_sampling=dmd)
        if dmd:
            seed_dmd_noise(sched, args.seed, _torch_of(pipe))
        base_set = sched.set_timesteps

        explicit = [float(v) for v in str(getattr(args, "flow_sigmas", "") or "").replace(" ", "").split(",") if v]

        def set_timesteps(num_inference_steps=None, device=None, **_kw):
            if explicit and int(num_inference_steps) == len(explicit):
                # --flow-sigmas: the distilled model's own noise levels (after the shift), first capped at 0.999
                raw = [min(sg, 0.999) / (shift - (shift - 1.0) * min(sg, 0.999)) for sg in explicit]
                return base_set(sigmas=raw, device=device)
            return base_set(sigmas=flow_euler_raw_sigmas(int(num_inference_steps), shift), device=device)

        sched.set_timesteps = set_timesteps
        pipe.scheduler = sched
        return lora_label, f"{req_sched}(shift={shift}{', sigmas=' + ','.join(map(str, explicit)) if explicit else ''})"
    if req_sched != "auto" and getattr(pipe, "scheduler", None) is not None:
        sched_map = {
            "unipc": "UniPCMultistepScheduler",
            "euler": "EulerDiscreteScheduler",
            "lcm": "LCMScheduler",
            "dpm": "DPMSolverMultistepScheduler",
        }
        cls_name = sched_map.get(req_sched)
        cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
        if cls is not None:
            try:
                pipe.scheduler = cls.from_config(pipe.scheduler.config)
                sched_label = req_sched
            except Exception as exc:
                log(f"Scheduler '{req_sched}' skipped: {exc}")
    return lora_label, sched_label
