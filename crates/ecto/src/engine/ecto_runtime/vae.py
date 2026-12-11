"""Faster VAE decoders: tiny TAEW, LightVAE and fp16 VAE."""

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
    _sample_parts,
    log,
)

# ---------------------------------------------------------------- tiny VAE (TAEW2.1)
# Decoder half of TAEHV by Ollin Boer Bohan (MIT License, https://github.com/madebyollin/taehv),
# trimmed to the Wan 2.1 latent space (16 channels, 8x space / 4x time). Layer order matches the
# released taew2_1 checkpoint so its "decoder.*" weights load unchanged.
TAEW21_URL = "https://raw.githubusercontent.com/madebyollin/taehv/main/safetensors/taew2_1.safetensors"


def _taew21_path(args, local_only: bool) -> Path:
    explicit = getattr(args, "tiny_vae_path", "") or os.environ.get("ECTO_TAEW21", "")
    if explicit:
        return Path(explicit)
    dst = Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "models" / "taehv" / "taew2_1.safetensors"
    if dst.is_file():
        return dst
    if local_only:
        raise SystemExit(f"[ecto video] --vae tiny needs {dst} (or --tiny-vae-path); offline mode cannot download it.")
    import urllib.request

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    log(f"Downloading tiny VAE (22 MB) from {TAEW21_URL} ...")
    urllib.request.urlretrieve(TAEW21_URL, tmp)
    tmp.replace(dst)
    return dst


def build_taew21_decoder(torch_mod, weights_path):
    nn = torch_mod.nn
    F = torch_mod.nn.functional

    def conv(n_in, n_out, **kw):
        return nn.Conv2d(n_in, n_out, 3, padding=1, **kw)

    class Clamp(nn.Module):
        def forward(self, x):
            return torch_mod.tanh(x / 3) * 3

    class MemBlock(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.conv = nn.Sequential(conv(n_in * 2, n_out), nn.ReLU(inplace=True), conv(n_out, n_out), nn.ReLU(inplace=True), conv(n_out, n_out))
            self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
            self.act = nn.ReLU(inplace=True)

        def forward(self, x, past):
            return self.act(self.conv(torch_mod.cat([x, past], 1)) + self.skip(x))

    class TGrow(nn.Module):
        def __init__(self, n_f, stride):
            super().__init__()
            self.stride = stride
            self.conv = nn.Conv2d(n_f, n_f * stride, 1, bias=False)

        def forward(self, x):
            _nt, c, h, w = x.shape
            return self.conv(x).reshape(-1, c, h, w)

    n_f = [256, 128, 64, 64]
    t_up = (1, 2, 2)  # (False, True, True): 4x temporal upscale
    layers = [Clamp(), conv(16, n_f[0]), nn.ReLU(inplace=True)]
    for i in range(3):
        layers += [MemBlock(n_f[i], n_f[i]) for _ in range(3)]
        layers += [nn.Upsample(scale_factor=2), TGrow(n_f[i], t_up[i]), conv(n_f[i], n_f[i + 1], bias=False)]
    layers += [nn.ReLU(inplace=True), conv(n_f[3], 3)]
    dec = nn.Sequential(*layers)

    from safetensors.torch import load_file

    sd = {k[len("decoder."):]: v for k, v in load_file(str(weights_path)).items() if k.startswith("decoder.")}
    dec.load_state_dict(sd)
    dec.eval().requires_grad_(False)

    def decode_ntchw(x):
        """Normalized NTCHW latents -> NTCHW RGB in [0, 1] (parallel over time)."""
        n, t, c, h, w = x.shape
        x = x.reshape(n * t, c, h, w)
        for b in dec:
            if isinstance(b, MemBlock):
                nt, c2, h2, w2 = x.shape
                tt = nt // n
                past = F.pad(x.reshape(n, tt, c2, h2, w2), (0, 0, 0, 0, 0, 0, 1, 0))[:, :tt].reshape(x.shape)
                x = b(x, past)
            else:
                x = b(x)
        nt, c2, h2, w2 = x.shape
        x = x.view(n, nt // n, c2, h2, w2).clamp_(0, 1)
        return x[:, 3:]  # frames_to_trim = 4x temporal upscale - 1

    return dec, decode_ntchw


def install_fp16_vae(pipe, args, hw, torch_mod) -> str | None:
    """Decode the full VAE in fp16 on tensor-core GPUs (sm_70+); retry in fp32 if fp16 overflows.

    Kaggle T4: the fp32 Wan VAE took 64 s per 33-frame decode; WanGP decodes the same VAE in fp16 in 11 s.
    """
    vae = getattr(pipe, "vae", None)
    want = getattr(args, "vae_precision", "auto")
    if vae is None or want == "fp32" or getattr(args, "vae", "full") == "tiny":
        return None
    if want == "auto" and not (hw["device"] == "cuda" and hw["cc"] and hw["cc"][0] >= 7):
        return None
    if getattr(vae, "dtype", None) != torch_mod.float32:
        return None
    vae.to(dtype=torch_mod.float16)
    orig_decode = vae.decode
    state = {"fallback": False}

    def decode(z, *a, **kw):
        if not state["fallback"]:
            try:
                out = orig_decode(z.to(torch_mod.float16), *a, **kw)
                px, _ = _sample_parts(out)
                if bool(torch_mod.isfinite(px).all()):
                    return out
                reason = "non-finite pixels"
            except RuntimeError as exc:
                reason = str(exc).splitlines()[0][:120]
            log(f"fp16 VAE decode failed ({reason}); decoding in fp32 from now on.")
            state["fallback"] = True
            vae.to(dtype=torch_mod.float32)
        return orig_decode(z.to(torch_mod.float32), *a, **kw)

    vae.decode = decode
    return "full-fp16"


LIGHTVAE_GIT = "git+https://github.com/ModelTC/LightVAE@4359cdfac1a27c22e21f57bb92802b18f8d98f70"


LIGHTVAE_REPO, LIGHTVAE_PRO_WAN21 = "lightx2v/LightVAE", "lightvae-pro-wan21-decoder.safetensors"


def _import_lightvae(local_only: bool):
    try:
        import lightvae  # noqa: F401
        from lightvae.wan21_lightvae_decoder import Decoder
        return lightvae, Decoder
    except ImportError:
        if local_only:
            raise
    log("Installing the LightVAE package (ModelTC, pinned commit) for --vae light ...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", LIGHTVAE_GIT], check=True)
    import importlib

    importlib.invalidate_caches()
    import lightvae
    from lightvae.wan21_lightvae_decoder import Decoder
    return lightvae, Decoder


def install_light_vae(pipe, args, family, hw, torch_mod) -> str | None:
    """--vae light: LightVAE-Pro decoder for Wan 2.1 latents (lightx2v/LightVAE, weights Apache-2.0).
    Paper (arXiv 2610.14726, H100): about 2x the full VAE's decode speed at PSNR within 0.1 dB. Decoder only:
    the Wan encoder is untouched. fp16 on GPUs without bf16; falls back to fp32 if fp16 gives non-finite
    pixels, and to the full VAE if the package or weights can't be loaded."""
    if getattr(args, "vae", "full") != "light":
        return None
    vae = getattr(pipe, "vae", None)
    z_dim = getattr(getattr(vae, "config", None), "z_dim", None)
    if family != "wan" or vae is None or z_dim != 16:
        log(f"--vae light supports Wan 2.1-latent models only (family={family}, z_dim={z_dim}); using the full VAE.")
        args.vae = "full"
        return None
    local_only = bool(getattr(args, "local_files_only", False))
    try:
        lightvae_mod, Decoder = _import_lightvae(local_only)
        from huggingface_hub import hf_hub_download

        weights = getattr(args, "light_vae_path", "") or hf_hub_download(
            LIGHTVAE_REPO, LIGHTVAE_PRO_WAN21, local_files_only=local_only)
        cfg_path = Path(lightvae_mod.__file__).parent / "config" / "lightvae-pro-wan21.json"
        dec = Decoder(json.loads(cfg_path.read_text()), weights)
        dec.input_is_normalized = False  # diffusers pipelines hand the VAE un-normalized latents
    except Exception as exc:
        log(f"--vae light unavailable ({str(exc).splitlines()[0][:160]}); using the full VAE.")
        args.vae = "full"
        return None
    cuda_fp16 = hw["device"] == "cuda"
    state = {"dtype": torch_mod.float16 if cuda_fp16 else torch_mod.float32, "placed": None}

    def run(z):
        dev = z.device
        if state["placed"] != (dev, state["dtype"]):
            dec.to(device=dev, dtype=state["dtype"])
            state["placed"] = (dev, state["dtype"])
        with torch_mod.inference_mode():
            return dec(z.to(state["dtype"]))

    def light_decode(z, return_dict=True, **_kw):
        frames = run(z)
        if state["dtype"] == torch_mod.float16 and not bool(torch_mod.isfinite(frames).all()):
            log("LightVAE fp16 decode gave non-finite pixels; decoding in fp32 from now on.")
            state["dtype"] = torch_mod.float32
            frames = run(z)
        frames = frames.float().clamp(-1, 1)
        if not return_dict:
            return (frames,)
        from types import SimpleNamespace

        return SimpleNamespace(sample=frames)

    vae.decode = light_decode
    args.split_vae = "off"  # the full-VAE replica on GPU 2 would bypass this decoder
    log("LightVAE-Pro decoding enabled (lightx2v/LightVAE; weights Apache-2.0, code from ModelTC/LightVAE).")
    return "lightvae-pro"


def install_tiny_vae(pipe, args, family, torch_mod) -> str | None:
    """--vae tiny: replace Wan 2.1's VAE decode with TAEW2.1 (~50x faster, lower fine detail)."""
    if getattr(args, "vae", "full") != "tiny":
        return None
    vae = getattr(pipe, "vae", None)
    z_dim = getattr(getattr(vae, "config", None), "z_dim", None)
    if family != "wan" or vae is None or z_dim != 16:
        log(f"--vae tiny supports Wan 2.1-latent models only (family={family}, z_dim={z_dim}); using the full VAE.")
        return None
    dec, decode_ntchw = build_taew21_decoder(torch_mod, _taew21_path(args, getattr(args, "local_files_only", False)))
    cfg = vae.config
    mean = torch_mod.tensor(cfg.latents_mean).view(1, 16, 1, 1, 1)
    inv_std = 1.0 / torch_mod.tensor(cfg.latents_std).view(1, 16, 1, 1, 1)

    def tiny_decode(z, return_dict=True, **_kw):
        dev = z.device
        dt = torch_mod.float16 if dev.type == "cuda" else torch_mod.float32
        dec.to(dev, dt)
        # Pipelines un-normalize latents for the full VAE; TAEHV works on the normalized ones.
        zn = (z.float() - mean.to(dev)) * inv_std.to(dev)
        with torch_mod.inference_mode():
            frames = decode_ntchw(zn.to(dt).transpose(1, 2)).transpose(1, 2)
        frames = frames.float().mul(2).sub(1)  # [0,1] -> diffusers' [-1,1], NCTHW
        if not return_dict:
            return (frames,)
        from types import SimpleNamespace

        return SimpleNamespace(sample=frames)

    vae.decode = tiny_decode
    args.split_vae = "off"  # the full-VAE replica on GPU 2 would bypass the tiny decoder
    log("Tiny VAE (TAEW2.1) decoding enabled: much faster decode, softer fine detail.")
    return "taew2_1"


# ---------------------------------------------------------------- model loading & family


def _dtype_kwarg(diffusers_mod, dtype):
    try:
        parts = [int(x) for x in re.findall(r"\d+", getattr(diffusers_mod, "__version__", "0.0"))[:2]]
        if tuple(parts) >= (0, 35):
            return {"dtype": dtype}
    except Exception as _exc:
        _quiet(_exc, "_dtype_kwarg")
    return {"torch_dtype": dtype}
