#!/usr/bin/env python3
"""Ecto video runtime: runs real text-to-video diffusion models through Diffusers.

What Ecto adds on top of a plain Diffusers call:
- Per-family rules (Wan, LTX-Video, CogVideoX, HunyuanVideo, Mochi): valid frame counts,
  resolution multiples, native fps and T4/RTX defaults.
- Hardware-tuned precision policy: bf16 on Ampere/Ada/Blackwell (sm_80+), fp16 on Turing/T4
  (never slow emulated bf16), fp32 on non-P100 Pascal, plus optional --adaptive-precision.
- Smart memory plans ("none", "resident", "model", "group", "sequential"):
  "resident" runs text encoders on GPU once, evicts them to CPU, and keeps denoiser + VAE GPU-resident.
- Ecosystem kernel stack: optional SageAttention INT8/FP4 (--attn sage), Radial/SDPA dispatch,
  torchao int8/fp8 weight-only quantization (--quantize), torch.compile CUDA Graphs (--compile),
  and Diffusers step caching (First-Block Cache, TaylorSeer, PAB).
- Ecto original optimizations:
  - Motion-gated MLP token skipping (--motion-merge) to cut 60%+ FFN flops on static regions
  - Training-free asymmetric shallow negative CFG (--asymmetric-cfg)
  - Closed-loop latent velocity auto-throttle (--auto-throttle)
  - 2-GPU dual-device CFG, block-sharded pipeline model parallelism, sequence-split FFN & split 3D VAE decode (--mode max, --parallel-mode, --split-vae)
- Non-blocking stage profiler + NaN/Inf guard + SSIM/PSNR comparison (--compare).
"""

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
    except Exception:
        pass
    return {"torch_dtype": dtype}


def _find_local_model_candidates(model_ref: str):
    """Collect candidate local directories/files on disk without triggering Hugging Face network calls."""
    cands = []
    p = Path(model_ref)
    if p.exists():
        cands.append(p)

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "--", model_ref.strip("/"))
    short_name = model_ref.split("/")[-1]
    for d in (ecto_home / "models" / short_name, ecto_home / "models" / safe_slug):
        if d.exists() and d not in cands:
            cands.append(d)

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for d in (kaggle_input / short_name, kaggle_input / short_name.lower()):
            if d.exists() and d not in cands:
                cands.append(d)

    if "/" in model_ref and not model_ref.startswith(("http://", "https://")):
        hub_env = os.environ.get("HF_HUB_CACHE")
        if not hub_env and os.environ.get("HF_HOME"):
            hub_env = str(Path(os.environ["HF_HOME"]) / "hub")
        hub_dir = Path(hub_env) if hub_env else (Path.home() / ".cache" / "huggingface" / "hub")
        repo_cache = hub_dir / ("models--" + model_ref.strip("/").replace("/", "--"))
        if repo_cache.is_dir():
            ref_main = repo_cache / "refs" / "main"
            snaps_dir = repo_cache / "snapshots"
            if ref_main.is_file() and snaps_dir.is_dir():
                rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
                if rev and (snaps_dir / rev).is_dir() and (snaps_dir / rev) not in cands:
                    cands.append(snaps_dir / rev)
            if snaps_dir.is_dir():
                for sd in sorted(snaps_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
                    if sd.is_dir() and sd not in cands:
                        cands.append(sd)
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(repo_id=model_ref, local_files_only=True))
            if snap.exists() and snap not in cands:
                cands.append(snap)
        except Exception:
            pass
    return cands


def _check_safetensors_header(path: Path) -> tuple[bool, str]:
    try:
        fsize = path.stat().st_size
        if fsize <= 16:
            return False, f"empty or truncated safetensors: {path.name}"
        with open(path, "rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            if hdr_len <= 0 or hdr_len > 100_000_000 or 8 + hdr_len > fsize:
                return False, f"corrupt safetensors header length: {path.name}"
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, f"invalid safetensors header JSON: {path.name}"
        base = 8 + hdr_len
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            offsets = meta.get("data_offsets")
            if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
                if base + int(offsets[1]) > fsize:
                    return False, f"truncated tensor payload in {path.name} ({key})"
        return True, "ok"
    except Exception as exc:
        return False, f"unreadable safetensors {path.name}: {exc}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_local_model_artifacts(model_path: Path, verify_hashes: bool = True) -> tuple[bool, str, dict]:
    """Verify local Diffusers/checkpoint completeness, safetensors headers, and SHA-256 hash integrity."""
    stats = {"artifacts": 0, "total_gb": 0.0, "reused_receipt": 0, "hashed_now": 0}
    if not model_path.exists():
        return False, "path does not exist", stats

    artifacts = []
    if model_path.is_file():
        if model_path.stat().st_size <= 0:
            return False, f"empty model file: {model_path.name}", stats
        if model_path.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(model_path)
            if not ok:
                return False, msg, stats
        artifacts.append(model_path)
        root_dir = model_path.parent
    else:
        root_dir = model_path
        idx_path = model_path / "model_index.json"
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"corrupt model_index.json: {exc}", stats
            artifacts.append(idx_path)
            for comp, spec_val in idx_data.items():
                if comp.startswith("_") or not isinstance(spec_val, list) or not spec_val or spec_val[0] is None:
                    continue
                sub_dir = model_path / comp
                if not sub_dir.is_dir():
                    return False, f"missing pipeline component directory: {comp}", stats
                index_files = sorted(list(sub_dir.glob("*.safetensors.index.json")) + list(sub_dir.glob("*.bin.index.json")))
                if index_files:
                    for idxf in index_files:
                        artifacts.append(idxf)
                        try:
                            wmap = json.loads(idxf.read_text(encoding="utf-8")).get("weight_map") or {}
                        except Exception as exc:
                            return False, f"corrupt shard index {comp}/{idxf.name}: {exc}", stats
                        for shard_name in sorted(set(wmap.values())):
                            shard_p = sub_dir / shard_name
                            if not shard_p.is_file() or shard_p.stat().st_size <= 0:
                                return False, f"missing/empty shard: {comp}/{shard_name}", stats
                            artifacts.append(shard_p)
                else:
                    weight_files = sorted(
                        list(sub_dir.glob("*.safetensors")) + list(sub_dir.glob("*.bin")) + list(sub_dir.glob("*.pt"))
                    )
                    if weight_files:
                        artifacts.extend(weight_files)
                    elif comp not in ("scheduler", "tokenizer", "tokenizer_2", "tokenizer_3", "feature_extractor", "image_processor"):
                        return False, f"missing weight files in component: {comp}", stats
                for cfg_name in ("config.json", "tokenizer_config.json", "scheduler_config.json"):
                    cp = sub_dir / cfg_name
                    if cp.is_file():
                        artifacts.append(cp)
        else:
            weight_files = sorted(list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin")))
            if not weight_files:
                return False, "missing model_index.json and weight files", stats
            artifacts.extend(weight_files)
            if (model_path / "config.json").is_file():
                artifacts.append(model_path / "config.json")

    dedup = []
    seen = set()
    for art in artifacts:
        key_str = str(art)
        if key_str not in seen:
            seen.add(key_str)
            dedup.append(art)
    artifacts = dedup

    total_bytes = 0
    for art in artifacts:
        if not art.is_file() or art.stat().st_size <= 0:
            return False, f"missing/empty artifact: {art.name}", stats
        total_bytes += art.stat().st_size
        if art.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(art)
            if not ok:
                return False, msg, stats

    stats["artifacts"] = len(artifacts)
    stats["total_gb"] = round(total_bytes / (1024 ** 3), 2)
    if not verify_hashes:
        return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, structural)", stats

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    integrity_dir = ecto_home / "integrity"
    snap_id = hashlib.sha256(str(model_path.resolve()).encode("utf-8")).hexdigest()[:16]
    receipt_path = integrity_dir / f"{snap_id}.json"
    receipt = {}
    if receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                receipt = loaded
        except Exception:
            receipt = {}

    updated_receipt = {}
    for art in artifacts:
        try:
            rel = str(art.relative_to(root_dir))
        except Exception:
            rel = art.name
        st = art.stat()
        expected_blob_sha256 = None
        if art.is_symlink():
            try:
                resolved = art.resolve()
                if resolved.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{64}", resolved.name):
                    expected_blob_sha256 = resolved.name
            except Exception:
                expected_blob_sha256 = None

        rec = receipt.get(rel)
        if (
            isinstance(rec, dict)
            and rec.get("size") == st.st_size
            and rec.get("mtime_ns") == st.st_mtime_ns
            and isinstance(rec.get("sha256"), str)
        ):
            if expected_blob_sha256 is not None and rec["sha256"] != expected_blob_sha256:
                return False, f"hash mismatch vs HF blob for {rel}", stats
            updated_receipt[rel] = rec
            stats["reused_receipt"] += 1
            continue

        actual_sha256 = _sha256_file(art)
        stats["hashed_now"] += 1
        if expected_blob_sha256 is not None and actual_sha256 != expected_blob_sha256:
            return False, f"sha256 mismatch on {rel} (got {actual_sha256[:12]}, expected {expected_blob_sha256[:12]})", stats
        updated_receipt[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": actual_sha256}

    try:
        integrity_dir.mkdir(parents=True, exist_ok=True)
        tmp_rec = integrity_dir / f".{snap_id}.{os.getpid()}.tmp"
        tmp_rec.write_text(json.dumps(updated_receipt, sort_keys=True), encoding="utf-8")
        os.replace(tmp_rec, receipt_path)
    except Exception:
        pass

    mode_tag = "receipt-cached" if stats["hashed_now"] == 0 else f"sha256-verified {stats['hashed_now']} file(s)"
    return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, {mode_tag})", stats


def _resolve_local_model_dir(model_ref: str, local_only: bool = False, verify_hashes: bool = False) -> tuple[str, bool]:
    """Resolve model_ref to an existing verified local folder/file without network hits whenever already cached."""
    p = Path(model_ref)
    if p.exists():
        return str(p), True

    for cand in _find_local_model_candidates(model_ref):
        ok, _reason, _stats = verify_local_model_artifacts(cand, verify_hashes=verify_hashes)
        if ok:
            return str(cand), True

    if local_only:
        raise FileNotFoundError(
            f"Verified local cached snapshot not found for '{model_ref}'. Run once without --local-files-only to download."
        )
    return model_ref, False


def _available_system_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _model_disk_gb(model_ref: str) -> float:
    """On-disk size of the weights a run loads (0 if the model isn't downloaded yet)."""
    try:
        root, is_local = _resolve_local_model_dir(model_ref, local_only=True)
    except Exception:
        return 0.0
    root = Path(root)
    if not is_local or not root.is_dir():
        return 0.0
    total = 0
    for sub in root.iterdir():
        if sub.is_dir():
            total += sum(f.stat().st_size for f in sub.iterdir() if f.is_file() and f.suffix.lower() in (".safetensors", ".bin"))
    return total / GB


def _analyze_and_prefetch_model_shards(model_dir: str, skip_attrs=None, fast_shards: bool = True):
    """Inspect component safetensors footprints and safely warm compact active shards into OS page cache."""
    root = Path(model_dir)
    if not root.is_dir():
        return {}
    skip_set = set(skip_attrs.keys()) if isinstance(skip_attrs, dict) else set()
    comp_gb = {}
    shard_paths = []
    avail_ram_gb = _available_system_ram_gb()
    warm_budget_gb = (avail_ram_gb * 0.35) if avail_ram_gb > 0 else 8.0
    warmed_gb = 0.0
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        files = [f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in (".safetensors", ".bin")]
        if not files:
            continue
        total_b = sum(f.stat().st_size for f in files)
        sub_gb = round(total_b / GB, 2)
        comp_gb[sub.name] = sub_gb
        if sub.name not in skip_set:
            # Skip pre-reading giant >=8GB components (e.g. 21GB UMT5 text_encoder) on <=32GB RAM VMs so mmap loads directly without thrashing page cache.
            if sub_gb <= 8.0 and (warmed_gb + sub_gb) <= warm_budget_gb:
                shard_paths.extend(f for f in files if f.suffix.lower() == ".safetensors")
                warmed_gb += sub_gb

    if comp_gb:
        summary = ", ".join(
            f"{k}={v}GB{'(skipped)' if k in skip_set else ''}"
            for k, v in comp_gb.items()
        )
        log(f"Weight profile: {summary}")

    if fast_shards and shard_paths:
        log(f"Fast-warming {len(shard_paths)} active shard(s) ({warmed_gb:.2f} GB)...")
        def _warm_file(fp: Path):
            try:
                with fp.open("rb") as fh:
                    while fh.read(4 * 1024 * 1024):
                        pass
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=min(4, len(shard_paths))) as pool:
            list(pool.map(_warm_file, shard_paths))
    return comp_gb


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
        except Exception:
            pass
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
        if p is not None and p.is_cuda:
            te.to("cpu")
            moved = True
    if moved and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    return moved


def park_serve_components(torch_mod):
    """Between jobs: strip accelerate offload hooks from cached text encoders and keep them in CPU RAM."""
    for comps in SERVE_STATE["te_cache"].values():
        for mod in comps.values():
            try:
                from accelerate.hooks import remove_hook_from_module

                remove_hook_from_module(mod, recurse=True)
            except Exception:
                pass
            try:
                mod.to("cpu")
            except Exception:
                pass
    gc.collect()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()


def load_pipeline(diffusers_mod, model_ref: str, dtype, skip_attrs=None, local_files_only: bool = False, fast_shards: bool = True):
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
                except Exception:
                    pass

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
            except Exception:
                pass
        except Exception:
            pass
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
    height = snap_dim(args.height, spec["res_mult"]) if args.height > 0 else h
    width = snap_dim(args.width, spec["res_mult"]) if args.width > 0 else w
    frames = snap_frames(args.frames, spec["frame_mult"]) if args.frames > 0 else spec["default_frames"]
    notes = []
    if args.frames > 0 and frames != args.frames:
        notes.append(f"frames {args.frames}->{frames} (must be {spec['frame_mult']}k+1)")
    if args.height > 0 and height != args.height:
        notes.append(f"height {args.height}->{height}")
    if args.width > 0 and width != args.width:
        notes.append(f"width {args.width}->{width} (multiple of {spec['res_mult']})")
    return frames, height, width, ", ".join(notes) or None


# ---------------------------------------------------------------- quantization & attention stack


def maybe_quantize_module(mod, method: str, label: str) -> str | None:
    if mod is None or method == "off":
        return None
    try:
        from torchao.quantization import float8_weight_only, int8_weight_only, quantize_
    except Exception as exc:
        log(f"Quantization '{method}' skipped for {label} (install torchao to enable): {exc}")
        return None
    try:
        qcfg = float8_weight_only() if method == "fp8" else int8_weight_only()
        quantize_(mod, qcfg)
        return method
    except Exception as exc:
        log(f"Quantization '{method}' failed for {label}: {exc}")
        return None


def _w8a8_linear_cls(torch_mod):
    nn, F = torch_mod.nn, torch_mod.nn.functional

    class W8A8Linear(nn.Module):
        """int8 x int8 matmul on tensor cores (Turing+), int32 accumulate.

        Weights: int8 + one fp32 scale per output row (quantized once). Activations: quantized per
        token (row) on every call. y = (Xq @ Wq^T) * x_scale * w_scale + bias. Tiny batches or shapes
        the int8 kernel can't take fall back to a dequantized fp16 matmul (same result, no speedup)."""

        def __init__(self, lin):
            super().__init__()
            w = lin.weight.detach().float()
            scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
            self.in_features, self.out_features = lin.in_features, lin.out_features
            self.weight = nn.Parameter((w / scale[:, None]).round().clamp(-127, 127).to(torch_mod.int8), requires_grad=False)
            self.w_scale = nn.Parameter(scale, requires_grad=False)
            self.bias = lin.bias
            self.int8_ok = self.in_features % 8 == 0 and self.out_features % 8 == 0

        def forward(self, x):
            shp = x.shape
            x2 = x.reshape(-1, shp[-1])
            if not self.int8_ok or x2.shape[0] <= 16:
                w = self.weight.to(x.dtype) * self.w_scale.to(x.dtype)[:, None]
                return F.linear(x, w, self.bias)
            xf = x2.float()
            xs = xf.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            xq = (xf / xs).round().clamp(-127, 127).to(torch_mod.int8)
            y = torch_mod._int_mm(xq, self.weight.t()).float() * xs * self.w_scale[None, :]
            if self.bias is not None:
                y = y + self.bias.float()
            return y.to(x.dtype).reshape(*shp[:-1], self.out_features)

    return W8A8Linear


def quantize_denoiser_w8a8(denoiser, torch_mod, hw) -> str | None:
    """Swap every nn.Linear inside the repeated transformer blocks for W8A8Linear. Embeddings, the
    timestep MLP and the output head stay fp16 (small, and most sensitive)."""
    blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
    if blocks is None:
        log("w8a8 skipped: no transformer blocks found.")
        return None
    dev = "cuda" if hw["device"] == "cuda" else "cpu"
    if dev == "cuda":
        if hw.get("cc") and tuple(hw["cc"]) < (7, 5):
            log(f"w8a8 skipped: int8 tensor cores need sm_75+ (this GPU is sm_{hw['cc'][0]}{hw['cc'][1]}).")
            return None
        try:  # the int8 kernel must actually run here (driver/cuBLAS support), else stay fp16
            a = torch_mod.ones(32, 64, dtype=torch_mod.int8, device=dev)
            torch_mod._int_mm(a, torch_mod.ones(64, 32, dtype=torch_mod.int8, device=dev))
        except Exception as exc:
            log(f"w8a8 skipped: int8 matmul unavailable on this GPU ({str(exc).splitlines()[0][:120]}).")
            return None
    W8A8Linear = _w8a8_linear_cls(torch_mod)
    swapped = 0
    for blk in blocks:
        for name, mod in list(blk.named_modules()):
            for child_name, child in list(mod.named_children()):
                if type(child) is torch_mod.nn.Linear:
                    setattr(mod, child_name, W8A8Linear(child))
                    swapped += 1
    log(f"w8a8: {swapped} linear layers in {len(blocks)} blocks now run int8 x int8 (weights {module_gb(denoiser):.2f} GB).")
    return f"w8a8({swapped} layers)" if swapped else None


def supports_sage_auto(hw) -> bool:
    """SageAttention INT8 Triton kernels require Ampere+ (sm_80+); T4 (sm_75) hits MLIR lowering bugs."""
    cc = hw.get("cc")
    return hw.get("device") == "cuda" and cc is not None and cc[0] >= 8


# ---------------------------------------------------------------- doctor: per-PC profile

GPU_FAMILIES = [  # (min compute capability, family, notes)
    ((12, 0), "blackwell", "bf16, FP8/FP4; FlashAttention via SDPA"),
    ((9, 0), "hopper", "bf16, FP8; FlashAttention-3 class kernels"),
    ((8, 9), "ada", "bf16, FP8 weights; SageAttention 2"),
    ((8, 0), "ampere", "bf16; FlashAttention-2 via SDPA; SageAttention INT8"),
    ((7, 5), "turing", "fp16 tensor cores, no bf16; memory-efficient SDPA; optional fa-turing; int8 matmul"),
    ((7, 0), "volta", "fp16 tensor cores; needs PyTorch <= 2.14 (CUDA 12.6 wheels)"),
    ((6, 0), "pascal", "slow fp16 on consumer cards: fp32 maths; needs PyTorch <= 2.14 (CUDA 12.6 wheels)"),
    ((0, 0), "maxwell-or-older", "fp32 maths; needs PyTorch <= 2.14 (CUDA 12.6 wheels); draft preset at low resolution"),
]


def _bench_ms(torch_mod, fn, reps: int = 5) -> float:
    fn()
    torch_mod.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch_mod.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1000.0


def run_doctor(torch_mod, out_path: Path) -> dict:
    """`ecto doctor`: what this PC is and what is fast on it, measured in about a minute. Writes
    ~/.ecto/profile.json, which `--attn auto` reads to pick the fastest working attention kernel."""
    import platform

    prof = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch_mod.__version__,
            "python": platform.python_version(), "os": platform.platform()}
    try:
        import psutil

        prof["ram_gb"] = round(psutil.virtual_memory().total / 1e9, 1)
    except Exception:
        pass
    if not torch_mod.cuda.is_available():
        mps = getattr(torch_mod.backends, "mps", None)
        prof["device"] = "mps" if (mps and mps.is_available()) else "cpu"
        prof["advice"] = ["No CUDA GPU found: expect minutes per clip; use --preset draft --size 360p."]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(prof, indent=2))
        return prof
    F = torch_mod.nn.functional
    cc = torch_mod.cuda.get_device_capability(0)
    fam = next(f for f in GPU_FAMILIES if cc >= f[0])
    props = torch_mod.cuda.get_device_properties(0)
    prof.update(device="cuda", gpu=props.name, gpus=torch_mod.cuda.device_count(), cc=f"{cc[0]}.{cc[1]}",
                family=fam[1], family_notes=fam[2], vram_gb=round(props.total_memory / 1e9, 1),
                bf16=bool(torch_mod.cuda.is_bf16_supported()) and cc >= (8, 0))
    bench = {}
    n = 4096
    for name, dt in [("fp32", torch_mod.float32), ("fp16", torch_mod.float16)] + ([("bf16", torch_mod.bfloat16)] if prof["bf16"] else []):
        a = torch_mod.randn(n, n, device="cuda", dtype=dt)
        ms = _bench_ms(torch_mod, lambda: a @ a)
        bench[f"matmul_{name}_tflops"] = round(2 * n ** 3 / (ms / 1000) / 1e12, 1)
    try:
        a8 = torch_mod.randint(-8, 8, (n, n), device="cuda", dtype=torch_mod.int8)
        ms = _bench_ms(torch_mod, lambda: torch_mod._int_mm(a8, a8))
        bench["matmul_int8_tops"] = round(2 * n ** 3 / (ms / 1000) / 1e12, 1)
    except Exception:
        bench["matmul_int8_tops"] = None
    # attention at Wan 1.3B's real shape: 33 frames at 832x480 = 14,040 tokens, 12 heads of 128
    dt = torch_mod.float16
    q = torch_mod.randn(1, 12, 14040, 128, device="cuda", dtype=dt)
    attn = {"sdpa": _bench_ms(torch_mod, lambda: F.scaled_dot_product_attention(q, q, q), reps=3)}
    ref = F.scaled_dot_product_attention(q, q, q).float()
    try:
        from sageattention import sageattn

        o = sageattn(q, q, q, tensor_layout="HND", is_causal=False)
        if float((o.float() - ref).norm() / ref.norm()) < 0.05:
            attn["sage"] = _bench_ms(torch_mod, lambda: sageattn(q, q, q, tensor_layout="HND", is_causal=False), reps=3)
    except Exception:
        pass
    try:
        sys.path.insert(0, str(Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "tools" / "flash-attention-turing"))
        from flash_attention_interface import flash_attn_func

        qt = q.transpose(1, 2).contiguous()
        o = flash_attn_func(qt, qt, qt).transpose(1, 2)
        if float((o.float() - ref).norm() / ref.norm()) < 0.01:
            attn["fa-turing"] = _bench_ms(torch_mod, lambda: flash_attn_func(qt, qt, qt), reps=3)
    except Exception:
        pass
    bench["attention_ms_14k_tokens"] = {k: round(v, 1) for k, v in attn.items()}
    best = min(attn, key=attn.get)
    prof["best_attn"] = best
    prof["bench"] = bench
    vram = prof["vram_gb"]
    advice = [f"Attention: {best} is fastest here ({attn[best]:.0f} ms per call at 14k tokens)."]
    if vram < 6:
        advice.append("Under 6 GB: use --preset draft (or fast) at 480p or lower; Ecto streams the model from RAM.")
    elif vram < 12:
        advice.append("6-12 GB: all presets fit at 480p; 720p works with streaming.")
    else:
        advice.append("12 GB or more: all presets; 720p and 1080p (upscaled) are fine.")
    if fam[1] in ("volta", "pascal", "maxwell-or-older"):
        advice.append("This GPU needs PyTorch 2.14 or older: newer PyTorch wheels no longer support it.")
    if prof["gpus"] > 1:
        advice.append(f"{prof['gpus']} GPUs: use `ecto serve --workers auto` to run one clip per GPU.")
    prof["advice"] = advice
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(prof, indent=2))
    return prof


def load_profile() -> dict:
    try:
        return json.loads((Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "profile.json").read_text())
    except Exception:
        return {}


@contextmanager
def fast_attention_context(torch_mod, hw, attn_mode: str):
    """Prefer SageAttention INT8 (Ampere+ sm_80+, or explicit --attn sage) with safe CUDA SDPA fallback."""
    if hw["device"] != "cuda":
        yield "cpu-sdpa"
        return

    import torch.nn.functional as F

    patched_sage = False
    orig_sdpa = F.scaled_dot_product_attention
    active_label = "sdpa"

    if attn_mode == "auto":
        prof = load_profile()
        if prof.get("best_attn") in ("fa-turing", "sage") and prof.get("gpu") == hw.get("name"):
            attn_mode = prof["best_attn"]  # measured fastest by `ecto doctor` on this GPU
            log(f"Attention: {attn_mode} (fastest in this PC's ecto doctor profile).")
    if attn_mode == "auto" and not supports_sage_auto(hw):
        cc = hw.get("cc")
        if cc is not None:
            log(f"Attention: using CUDA SDPA (SageAttention INT8 auto-skipped on sm_{cc[0]}{cc[1]}; requires sm_80+).")
    elif attn_mode in ("auto", "sage"):
        try:
            from sageattention import sageattn

            sage_disabled = False

            def ecto_sage_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
                nonlocal sage_disabled
                if (
                    not sage_disabled
                    and attn_mask is None
                    and dropout_p == 0.0
                    and query.is_cuda
                    and query.dtype in (torch_mod.float16, torch_mod.bfloat16)
                    and query.shape[-1] in (64, 96, 128)
                ):
                    try:
                        return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        sage_disabled = True
                        log(f"SageAttention failed ({exc}); falling back to PyTorch SDPA.")
                return orig_sdpa(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kwargs,
                )

            F.scaled_dot_product_attention = ecto_sage_sdpa
            patched_sage = True
            active_label = "sage-int8"
        except Exception:
            if attn_mode == "sage":
                log("SageAttention not installed; falling back to PyTorch SDPA (pip install sageattention).")

    if attn_mode == "fa-turing":
        try:
            try:
                from flash_attention_interface import flash_attn_func as fa_turing
            except ImportError:
                # pip installs only the compiled kernel; its Python wrapper stays in the source folder.
                sys.path.insert(0, str(Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "tools" / "flash-attention-turing"))
                from flash_attention_interface import flash_attn_func as fa_turing

            fa_disabled = False
            prev_sdpa = F.scaled_dot_product_attention

            def ecto_fa_turing_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
                nonlocal fa_disabled
                if (not fa_disabled and attn_mask is None and dropout_p == 0.0 and query.is_cuda and not kwargs
                        and query.dtype == torch_mod.float16 and key.dtype == torch_mod.float16
                        and query.dim() == 4 and query.shape[-1] in (64, 96, 128)
                        and key.shape[1] == query.shape[1]):
                    try:
                        # SDPA layout is (B, H, L, D); this kernel takes (B, L, H, D).
                        out = fa_turing(query.transpose(1, 2).contiguous(), key.transpose(1, 2).contiguous(),
                                        value.transpose(1, 2).contiguous(), softmax_scale=scale, causal=is_causal)
                        return out.transpose(1, 2)
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        fa_disabled = True
                        log(f"flash-attention-turing failed ({str(exc).splitlines()[0][:120]}); falling back to SDPA.")
                return prev_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                                 is_causal=is_causal, scale=scale, **kwargs)

            F.scaled_dot_product_attention = ecto_fa_turing_sdpa
            patched_sage = True  # restored on exit like the Sage patch
            active_label = "fa-turing"
        except Exception:
            log("flash-attention-turing not installed (bash bench/install_fa_turing.sh); using PyTorch SDPA.")

    if attn_mode == "radial":
        active_label = "radial-sdpa"

    ctx = nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        if not hw["pascal_safe"]:
            backends.insert(0, SDPBackend.FLASH_ATTENTION)
        ctx = sdpa_kernel(backends)
    except Exception:
        ctx = nullcontext()

    try:
        with ctx:
            yield active_label
    finally:
        if patched_sage:
            F.scaled_dot_product_attention = orig_sdpa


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
    except Exception:
        pass
    F.scaled_dot_product_attention = patched
    try:
        yield
    finally:
        F.scaled_dot_product_attention = inner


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


# ---------------------------------------------------------------- memory plan


def module_gb(mod) -> float:
    if mod is None or not hasattr(mod, "parameters"):
        return 0.0
    # Buffers count too: int8 layers keep their weights as buffers (missing them hid ~5.7 GB of UMT5).
    tensors = list(mod.parameters()) + list(mod.buffers()) if hasattr(mod, "buffers") else list(mod.parameters())
    return sum(t.numel() * t.element_size() for t in tensors) / GB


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
    except Exception:
        pass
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
            except Exception:
                pass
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


def _install_resident_hooks(pipe, torch_mod, device: str):
    """Run text encoders on GPU once during encode_prompt, then keep only denoiser + VAE on GPU."""
    _move_attrs(pipe, (*DENOISER_ATTRS, "vae"), device)
    if torch_mod.device(device).type == "cuda":
        _pin_execution_device(pipe, torch_mod, device)
    orig_encode = getattr(pipe, "encode_prompt", None)
    if orig_encode is not None:
        def resident_encode(*a, **kw):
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
                            except Exception:
                                pass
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
            free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
            offloaded_for_vae = False
            if free_gb < 5.5:
                _move_attrs(pipe, DENOISER_ATTRS, "cpu")
                torch_mod.cuda.empty_cache()
                offloaded_for_vae = True
            try:
                return orig_decode(*a, **kw)
            finally:
                if offloaded_for_vae:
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
            _install_resident_hooks(pipe, torch_mod, device)
            return "resident"
    if plan == "resident":
        _install_resident_hooks(pipe, torch_mod, device)
        return plan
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


# ---------------------------------------------------------------- step caching & Ecto speed innovations


def compile_blocks_regional(torch_mod, denoiser, mode: str) -> int:
    """torch.compile each repeated transformer block's own forward. Returns blocks compiled (0 = none)."""
    blocks = None
    for name in ("blocks", "transformer_blocks", "single_transformer_blocks"):
        cand = getattr(denoiser, name, None)
        if isinstance(cand, torch_mod.nn.ModuleList) and len(cand):
            blocks = cand
            break
    if blocks is None:
        return 0
    try:
        import torch._dynamo as dynamo

        # 30 identical blocks share one graph; leave headroom so none fall back to eager.
        dynamo.config.cache_size_limit = max(dynamo.config.cache_size_limit, len(blocks) + 8)
        for blk in blocks:
            if hasattr(blk, "_ecto_inner_forward"):
                # Streamed block (low-VRAM prefetch): compile only the math, not the weight loading.
                blk._ecto_inner_forward = torch_mod.compile(blk._ecto_inner_forward, mode=mode, dynamic=False)
            else:
                blk.forward = torch_mod.compile(blk.forward, mode=mode, dynamic=False)
    except Exception as exc:
        log(f"Per-block torch.compile('{mode}') skipped: {exc}")
        return 0
    return len(blocks)


def enable_step_cache(pipe, denoiser, method: str, threshold: float, diffusers_mod, torch_mod, schedule_aware: bool = True, total_steps: int = 30):
    """Attach a Diffusers cache hook to a denoiser. Returns (label, schedule_controller)."""
    if method == "off":
        return None, None
    if denoiser is None or not hasattr(denoiser, "enable_cache"):
        log("Step cache skipped: this diffusers version or model has no cache hooks.")
        return None, None
    try:
        cfg = None
        if method == "fbc":
            cfg = diffusers_mod.FirstBlockCacheConfig(threshold=threshold)
            label = f"first-block-cache(threshold={threshold}{', schedule=cosine' if schedule_aware else ''})"
        elif method == "taylorseer":
            cfg = diffusers_mod.TaylorSeerCacheConfig(taylor_factors_dtype=torch_mod.float32)
            label = "taylorseer"
        elif method == "pab":
            cfg = diffusers_mod.PyramidAttentionBroadcastConfig(
                spatial_attention_block_skip_range=2,
                spatial_attention_timestep_skip_range=(100, 800),
                current_timestep_callback=lambda: pipe.current_timestep,
            )
            label = "pyramid-attention-broadcast"
        else:
            raise ValueError(f"unknown cache method {method}")
        denoiser.enable_cache(cfg)
        sched_ctrl = None
        if method == "fbc" and schedule_aware and hasattr(cfg, "threshold"):
            sched_ctrl = ScheduleAwareCacheWrapper(denoiser, cfg, threshold, total_steps)
            sched_ctrl.install()
        return label, sched_ctrl
    except Exception as exc:
        log(f"Step cache '{method}' not applied: {exc}")
        return None, None


class StepProfiler:
    """--profile: where the GPU time of a denoising step goes.

    Profiles a few steps after warm-up (compile and caches settle in the first steps), then groups
    GPU kernel time into attention / matmul (linear layers) / memory copies (weight streaming) /
    other (norms, modulation, residual adds, RoPE, fused Triton kernels...)."""

    ATTN = ("attention", "fmha", "flash", "sdpa", "qattn", "sage", "attn_fwd", "_attn", "flex")
    # triton_tem = Inductor matmul templates; cutlass/xmma/gemm = cuBLAS/CUTLASS GEMMs (fp16 and int8)
    MATMUL = ("gemm", "_int_mm", "triton_tem", "aten::mm", "aten::addmm", "aten::bmm", "aten::linear", "aten::matmul", "cutlass", "xmma")
    COPY = ("memcpy", "memset", "aten::copy_", "aten::_to_copy")

    def __init__(self, torch_mod, pipe, device: str, start_step: int = 3, active: int = 3):
        self.torch, self.pipe, self.is_cuda = torch_mod, pipe, device == "cuda"
        self.start_step, self.active = start_step, active
        self.step = 0
        self.prof = None
        self.result = None
        self._orig_step = None

    def install(self) -> bool:
        sched = getattr(self.pipe, "scheduler", None)
        if sched is None or not hasattr(sched, "step"):
            return False
        self._orig_step = sched.step
        prof_ctl = self

        def profiled_step(*a, **kw):
            out = prof_ctl._orig_step(*a, **kw)
            prof_ctl.step += 1
            if prof_ctl.step == prof_ctl.start_step:
                prof_ctl._start()
            elif prof_ctl.prof is not None and prof_ctl.step == prof_ctl.start_step + prof_ctl.active:
                prof_ctl._stop()
            return out

        profiled_step._ecto_step_clock = getattr(self._orig_step, "_ecto_step_clock", False)  # clock stays in the chain
        sched.step = profiled_step
        return True

    def _start(self):
        from torch.profiler import ProfilerActivity, profile
        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if self.is_cuda else [])
        self.prof = profile(activities=acts)
        if self.is_cuda:
            self.torch.cuda.synchronize()
        self.prof.start()

    def _stop(self):
        if self.is_cuda:
            self.torch.cuda.synchronize()
        self.prof.stop()
        n_steps = self.step - self.start_step
        cats = {"attention": 0.0, "matmul": 0.0, "copy": 0.0, "other": 0.0}
        rows = []
        for evt in self.prof.key_averages():
            name = evt.key
            if self.is_cuda:
                # Only the GPU-side events (kernels, memcpy). CPU ops also carry their kernels' time,
                # so counting both would double it.
                if not str(getattr(evt, "device_type", "")).upper().endswith("CUDA"):
                    continue
                t = getattr(evt, "self_device_time_total", None)
                if t is None:
                    t = getattr(evt, "self_cuda_time_total", 0)
            else:
                if not name.startswith("aten::"):
                    continue
                t = evt.self_cpu_time_total
            if not t or t <= 0:
                continue
            low = name.lower()
            cat = ("attention" if any(k in low for k in self.ATTN) else
                   "matmul" if any(k in low for k in self.MATMUL) else
                   "copy" if any(k in low for k in self.COPY) else "other")
            cats[cat] += t
            rows.append((t, cat, name))
        total = sum(cats.values()) or 1.0
        rows.sort(reverse=True)
        self.result = {
            "steps_profiled": n_steps,
            "gpu_ms_per_step" if self.is_cuda else "cpu_ms_per_step": round(total / 1000 / max(1, n_steps), 1),
            **{f"{k}_pct": round(100 * v / total, 1) for k, v in cats.items()},
            "top_kernels": [{"name": n[:90], "cat": c, "ms_per_step": round(t / 1000 / max(1, n_steps), 2)} for t, c, n in rows[:8]],
        }
        self.prof = None
        r = self.result
        log(f"Profile ({n_steps} steps, {'GPU' if self.is_cuda else 'CPU'} time): attention {r['attention_pct']}% | "
            f"matmul {r['matmul_pct']}% | other (norms/elementwise) {r['other_pct']}% | copies {r['copy_pct']}%")
        for row in r["top_kernels"]:
            log(f"  {row['ms_per_step']:>8} ms/step  [{row['cat']}] {row['name']}")

    def finish(self):
        if self.prof is not None:  # run ended inside the window
            self._stop()
        sched = getattr(self.pipe, "scheduler", None)
        if self._orig_step is not None and sched is not None:
            sched.step = self._orig_step
        return self.result


class StepClock:
    """Sync-free denoising step counter.

    Wraps ``scheduler.step`` (called exactly once per denoising step) so wrappers can detect
    step boundaries without reading the timestep tensor back to the host (``.item()`` forces a
    GPU sync on every forward and breaks torch.compile graphs).
    """

    value = 0
    installed = False

    @classmethod
    def install(cls, pipe) -> bool:
        sched = getattr(pipe, "scheduler", None)
        step_fn = getattr(sched, "step", None)
        if step_fn is None:
            cls.installed = False
            return False
        if getattr(step_fn, "_ecto_step_clock", False):
            cls.installed = True
            return True

        def clocked_step(*a, **kw):
            try:
                return step_fn(*a, **kw)
            finally:
                cls.value += 1

        clocked_step._ecto_step_clock = True
        sched.step = clocked_step
        cls.installed = True
        return True


def _timestep_key(t):
    """Step identity for wrapper bookkeeping; uses StepClock when installed (no GPU sync)."""
    if StepClock.installed:
        return StepClock.value
    if t is None:
        return None
    try:
        if hasattr(t, "detach"):
            flat = t.detach().flatten()
            return round(float(flat[0].item()), 6) if flat.numel() > 0 else None
        return round(float(t), 6)
    except Exception:
        return str(t)


def _fbc_head_hooks(denoiser):
    """Diffusers' FirstBlockCache copies `threshold` into its leader hook at enable time,
    so mutating the config afterwards has no effect. Return the live hooks to update instead."""
    hooks = []
    for mod in denoiser.modules():
        registry = getattr(mod, "_diffusers_hook", None)
        get_hook = getattr(registry, "get_hook", None)
        if get_hook is None:
            continue
        hook = get_hook("fbc_leader_block_hook")
        if hook is not None and hasattr(hook, "threshold"):
            hooks.append(hook)
    return hooks


class CalibratedStepCache:
    """Step skipping with a per-model calibration (TeaCache/MagCache idea, measured by Ecto itself).

    Every step runs block 0. Its residual change r (vs the previous step) is cheap to measure, but how
    much the *output* changes for a given r depends on where we are in the schedule. A calibration run
    (computes every step) records, per step position, ratio = output-residual change / r. At run time:
        estimated output drift  = ratio(step) * r
        accumulated drift      += estimated drift
        skip blocks 1..N (reuse the cached residual) while accumulated drift < threshold.
    Early steps (layout forms there), the last step, and runs of more than `max_skips` are never skipped.
    State is per call within a step (call 0 = cond, call 1 = uncond), so each CFG branch keeps its own.
    """

    BINS = 20

    def __init__(self, torch_mod, denoiser, model_key: str, threshold: float, total_steps: int, calibrate: bool,
                 max_skips: int = 3):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.threshold = float(threshold)
        self.total_steps = max(1, int(total_steps))
        self.calibrate = calibrate
        self.max_skips = max_skips
        self.warmup = max(2, int(round(0.1 * self.total_steps)))
        self.path = self.path_for(model_key)
        self.model_key = model_key
        self.curve = None if calibrate else self.load_curve(self.path)
        self.states = {}
        self.samples = []  # (step_frac, r, o) from calibration
        self.skipped = 0
        self.computed = 0
        self._orig = []
        self._step = None
        self._base = None
        self._call = 0
        self.cur = None

    @staticmethod
    def path_for(model_key: str) -> Path:
        return ecto_home() / "cache" / "step_calibration" / (hashlib.sha1(model_key.encode()).hexdigest()[:16] + ".json")

    @staticmethod
    def load_curve(path):
        try:
            data = json.loads(Path(path).read_text())
            ratio = [float(x) for x in data["ratio"]]
            return ratio if len(ratio) == CalibratedStepCache.BINS else None
        except Exception:
            return None

    @property
    def label(self) -> str:
        if self.calibrate:
            return "calibrating(step-skip, computes every step)"
        return f"calibrated-skip(threshold={self.threshold})"

    def _blocks(self):
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        return list(blocks) if blocks is not None and len(blocks) >= 3 else None

    def install(self) -> bool:
        blocks = self._blocks()
        if blocks is None or (not self.calibrate and self.curve is None):
            return False
        ctrl = self
        outer = self.denoiser.forward

        def tracked_forward(*a, **kw):
            # StepClock counts forever; make the step local to this generation. A new pipe call
            # (e.g. the next --extend chunk) starts again from step 0 with fresh state.
            if ctrl._base is None or StepClock.value - ctrl._base >= ctrl.total_steps:
                ctrl._base, ctrl._step, ctrl.states = StepClock.value, None, {}
            step = StepClock.value - ctrl._base
            if step != ctrl._step:
                ctrl._step, ctrl._call = step, 0
            else:
                ctrl._call += 1
            ctrl.cur = ctrl.states.setdefault(ctrl._call, {"acc": 0.0, "run": 0, "prev_r0": None, "R": None, "prevR": None, "r": None})
            ctrl.cur["step"] = step
            ctrl.cur.pop("h0", None)
            try:
                return outer(*a, **kw)
            finally:
                ctrl.cur = None

        def head(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                out = inner(hidden_states, *a, **kw)
                if st is None:  # blocks called outside the tracked forward: just compute
                    return out
                res0 = out - hidden_states  # kept in model dtype (half the memory); measured in fp32
                r = None
                if st["prev_r0"] is not None:
                    prev = st["prev_r0"].float()
                    r = float((res0.float() - prev).abs().mean() / (prev.abs().mean() + 1e-8))
                st["prev_r0"], st["h0"], st["r"] = res0, out, r
                st["skip"] = (not ctrl.calibrate) and ctrl._should_skip(st, r)
                return out
            return fwd

        def middle(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                return hidden_states if (st is not None and st.get("skip")) else inner(hidden_states, *a, **kw)
            return fwd

        def tail(inner):
            def fwd(hidden_states, *a, **kw):
                st = ctrl.cur
                if st is None or "h0" not in st:
                    return inner(hidden_states, *a, **kw)
                if st["skip"]:
                    ctrl.skipped += 1
                    # From block 0's output, not `hidden_states`: models like VACE add control hints
                    # between blocks, and those are already inside the cached residual R.
                    return st["h0"] + st["R"]
                out = inner(hidden_states, *a, **kw)
                R = out - st["h0"]
                if ctrl.calibrate and st["R"] is not None and st["r"]:
                    prev = st["R"].float()
                    o = float((R.float() - prev).abs().mean() / (prev.abs().mean() + 1e-8))
                    ctrl.samples.append((ctrl._frac(st["step"]), st["r"], o))
                st["R"] = R
                st["acc"], st["run"] = 0.0, 0
                ctrl.computed += 1
                return out
            return fwd

        wrapped = [(self.denoiser, outer, tracked_forward), (blocks[0], blocks[0].forward, head(blocks[0].forward))]
        wrapped += [(b, b.forward, middle(b.forward)) for b in blocks[1:-1]]
        wrapped.append((blocks[-1], blocks[-1].forward, tail(blocks[-1].forward)))
        for mod, _orig, new in wrapped:
            mod.forward = new
        self._orig = wrapped
        return True

    def _frac(self, step) -> float:
        return min(1.0, max(0.0, step / max(1, self.total_steps - 1)))

    def _ratio(self, frac: float) -> float:
        i = min(self.BINS - 1, int(frac * self.BINS))
        return self.curve[i]

    def _should_skip(self, st, r) -> bool:
        step = st["step"]
        if r is None or st["R"] is None or step < self.warmup or step >= self.total_steps - 1 or st["run"] >= self.max_skips:
            return False
        est = self._ratio(self._frac(step)) * r
        if st["acc"] + est < self.threshold:
            st["acc"] += est
            st["run"] += 1
            return True
        return False

    def finish(self):
        """Restore the original forwards; after a calibration run, save (merge) the curve."""
        for mod, orig, ours in reversed(self._orig):
            if mod.forward is ours:  # something wrapped on top of us later: leave that chain intact
                mod.forward = orig
        self._orig = []
        self.states = {}  # free cached residuals
        if not self.calibrate or not self.samples or getattr(self, "samples_disabled", False):
            return
        sums, counts = [0.0] * self.BINS, [0] * self.BINS
        for frac, r, o in self.samples:
            if r > 1e-6:
                i = min(self.BINS - 1, int(frac * self.BINS))
                sums[i] += o / r
                counts[i] += 1
        old = {}
        try:
            old = json.loads(self.path.read_text())
        except Exception:
            pass
        o_sums = old.get("sums", [0.0] * self.BINS)
        o_counts = old.get("counts", [0] * self.BINS)
        sums = [a + b for a, b in zip(sums, o_sums)]
        counts = [a + b for a, b in zip(counts, o_counts)]
        # Empty bins (e.g. warm-up steps) take the nearest filled neighbour.
        ratio = [s / c if c else None for s, c in zip(sums, counts)]
        filled = [i for i, v in enumerate(ratio) if v is not None]
        if not filled:
            return
        ratio = [ratio[i] if ratio[i] is not None else ratio[min(filled, key=lambda j: abs(j - i))] for i in range(self.BINS)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"model": self.model_key, "bins": self.BINS, "ratio": [round(x, 5) for x in ratio],
                                         "sums": sums, "counts": counts, "runs": int(old.get("runs", 0)) + 1}))
        log(f"Step-skip calibration saved ({len(self.samples)} samples, {int(old.get('runs', 0)) + 1} run(s)): {self.path}")

    def stats(self):
        return {"skipped_block_passes": self.skipped, "computed_block_passes": self.computed,
                "calibrating": self.calibrate, "threshold": None if self.calibrate else self.threshold}


class ExtrapolatedFBC:
    """First-Block Cache that *predicts* skipped steps instead of repeating the last one.

    Stock FBC reuses the last computed tail residual (blocks 2..N) unchanged on a skipped step.
    The residual drifts smoothly across denoising steps, so we extrapolate it linearly from the
    last two computed steps: r_k = r1 + beta * (k - k1) / (k1 - k0) * (r1 - r0). beta=0 is stock FBC.
    State is per cache context (cond / uncond), so each CFG branch keeps its own history.
    """

    def __init__(self, torch_mod, denoiser, beta: float):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.beta = float(beta)
        self.predicted = 0

    def _hooks(self):
        head = tail = None
        for mod in self.denoiser.modules():
            get_hook = getattr(getattr(mod, "_diffusers_hook", None), "get_hook", None)
            if get_hook is None:
                continue
            h = get_hook("fbc_leader_block_hook")
            if h is not None:
                head = h
            b = get_hook("fbc_block_hook")
            if b is not None and getattr(b, "is_tail", False):
                tail = b
        return head, tail

    def install(self) -> bool:
        head, tail = self._hooks()
        if head is None or tail is None or self.beta <= 0:
            return False
        ctrl = self
        head_fwd, tail_fwd = head.fn_ref.forward, tail.fn_ref.forward

        def head_forward(*a, **kw):
            st = head.state_manager.get_state()
            if st.tail_block_residuals is None:  # fresh run / reset: forget history
                st._ecto_hist, st._ecto_k = [], -1
            st._ecto_k = getattr(st, "_ecto_k", -1) + 1
            hist = getattr(st, "_ecto_hist", [])
            if len(hist) == 2 and st.tail_block_residuals is not None and st.tail_block_residuals[0] is not None:
                (k0, r0), (k1, r1) = hist
                d = min(2.0, (st._ecto_k - k1) / max(1, k1 - k0))
                pred = r1 + (r1 - r0) * (ctrl.beta * d)
                st.tail_block_residuals = (pred, *st.tail_block_residuals[1:])
            out = head_fwd(*a, **kw)
            if not st.should_compute and len(hist) == 2:
                ctrl.predicted += 1
            return out

        def tail_forward(*a, **kw):
            out = tail_fwd(*a, **kw)
            st = tail.state_manager.get_state()
            if st.should_compute and st.tail_block_residuals is not None and st.tail_block_residuals[0] is not None:
                hist = getattr(st, "_ecto_hist", [])
                hist.append((getattr(st, "_ecto_k", 0), st.tail_block_residuals[0]))
                st._ecto_hist = hist[-2:]
            return out

        head.fn_ref.forward = head_forward
        tail.fn_ref.forward = tail_forward
        return True


class ScheduleAwareCacheWrapper:
    """Adjusts FirstBlockCache threshold along a cosine progress curve (strict early, relaxed late)."""

    def __init__(self, denoiser, cache_cfg, base_threshold: float, total_steps: int):
        self.denoiser = denoiser
        self.cache_cfg = cache_cfg
        self.base_threshold = float(base_threshold)
        self.total_steps = max(1, int(total_steps))
        self.orig = denoiser.forward
        self.step_idx = 0
        self.last_t_key = None
        self.updates = 0
        self.min_thresh = self.base_threshold
        self.max_thresh = self.base_threshold
        self.live_hooks = []

    def install(self):
        self.live_hooks = _fbc_head_hooks(self.denoiser)
        if not self.live_hooks:
            log("Schedule-aware cache: no live FirstBlockCache hook found; using a fixed threshold.")
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        key = _timestep_key(t)
        if key != self.last_t_key:
            self.step_idx += 1
            self.last_t_key = key
            progress = min(1.0, max(0.0, (self.step_idx - 1) / max(1, self.total_steps - 1)))
            if progress < 0.25:
                scale = 0.40
            elif progress >= 0.70:
                scale = 1.35
            else:
                # Smooth cosine ramp from 0.75 to 1.15 in middle trajectory
                mid_p = (progress - 0.25) / 0.45
                scale = 0.75 + 0.40 * (0.5 * (1.0 - math.cos(math.pi * mid_p)))
            cur_thresh = min(0.25, max(0.005, round(self.base_threshold * scale, 5)))
            try:
                self.cache_cfg.threshold = cur_thresh
                for hook in self.live_hooks:
                    hook.threshold = cur_thresh
                if self.live_hooks:
                    self.updates += 1
                self.min_thresh = min(self.min_thresh, cur_thresh)
                self.max_thresh = max(self.max_thresh, cur_thresh)
            except Exception:
                pass
        return self.orig(*args, **kwargs)

    def stats(self):
        return {
            "base_threshold": self.base_threshold,
            "min_threshold": round(self.min_thresh, 5),
            "max_threshold": round(self.max_thresh, 5),
            "updates": self.updates,
        }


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


def _sample_parts(out):
    if isinstance(out, tuple):
        return out[0], lambda s: (s,) + tuple(out[1:])
    if hasattr(out, "sample"):
        return out.sample, lambda s: out.__class__(sample=s)
    return out, lambda s: s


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


# ---------------------------------------------------------------- max mode: two-device guidance & split VAE


def _map_tensors(obj, fn):
    if hasattr(obj, "to") and hasattr(obj, "shape"):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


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
    replica = copy.deepcopy(denoiser).to(dev2)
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

    vae2 = copy.deepcopy(vae).to(dev2)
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
                rep = copy.deepcopy(blk, memo).to(self.dev2)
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
            rep = copy.deepcopy(ff_mod).to(self.dev2)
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


def _pack_tensors_cpu(obj, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_pack_tensors_cpu(x, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_pack_tensors_cpu(x, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _pack_tensors_cpu(v, torch_mod) for k, v in obj.items()}
    return obj


def _unpack_tensors_device(obj, target_dev, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(target_dev)
    if isinstance(obj, tuple):
        return tuple(_unpack_tensors_device(x, target_dev, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_unpack_tensors_device(x, target_dev, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _unpack_tensors_device(v, target_dev, torch_mod) for k, v in obj.items()}
    return obj


def _normalize_prompt_key(text: str) -> str:
    if os.environ.get("ECTO_GLOBAL_CACHE", "1") == "0":
        return text
    return " ".join((text or "").strip().split())


def _prompt_cache_dir() -> Path:
    base_dir = os.environ.get("ECTO_PROMPT_CACHE_DIR") or str(
        Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto"))) / "prompt_cache"
    )
    return Path(base_dir)


def _update_prompt_index(cache_dir: Path, entry_key: str, meta: dict):
    index_path = cache_dir / "prompt_index.json"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        data = {}
        if index_path.is_file():
            try:
                loaded = json.loads(index_path.read_text())
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        existing = data.get(entry_key) or {}
        hits = int(existing.get("hits", 0)) + int(meta.pop("hit_inc", 0))
        data[entry_key] = {**existing, **meta, "hits": hits, "updated_at": int(time.time())}
        tmp_path = cache_dir / f".prompt_index.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps(data, indent=2))
        os.replace(tmp_path, index_path)
    except Exception:
        pass


def _prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_prompt = _normalize_prompt_key(args.prompt)
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "prompt": norm_prompt,
            "negative_prompt": norm_neg,
            "guidance_scale": float(args.guidance_scale),
            "te": getattr(args, "_te_variant", "fp"),
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid prompt cache key")
    return cache_dir / f"{key}.pt", key


def _neg_prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "kind": "neg_prompt",
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "negative_prompt": norm_neg,
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid negative prompt cache key")
    return cache_dir / f"neg_{key}.pt", key


# ---------------------------------------------------------------- int8 text encoder (low VRAM / low RAM)

_TE_LINEAR_SUFFIXES = (".q.weight", ".k.weight", ".v.weight", ".o.weight", ".wi.weight", ".wi_0.weight", ".wi_1.weight", ".wo.weight")


def _int8_linear_cls(torch_mod):
    nn, F = torch_mod.nn, torch_mod.nn.functional

    class Int8Linear(nn.Module):
        """Weight-only int8 linear: int8 weights + one fp16 scale per output row, dequantized per call."""

        def __init__(self, in_features, out_features):
            super().__init__()
            self.in_features, self.out_features = in_features, out_features
            self.register_buffer("weight", torch_mod.empty(out_features, in_features, dtype=torch_mod.int8))
            self.register_buffer("int8_scale", torch_mod.empty(out_features, dtype=torch_mod.float16))

        def forward(self, x):
            w = self.weight.to(x.dtype) * self.int8_scale.to(x.dtype)[:, None]
            return F.linear(x, w)

    return Int8Linear


def _text_encoder_dir(args) -> Path:
    resolved, is_local = _resolve_local_model_dir(args.model, local_only=getattr(args, "local_files_only", False))
    if is_local and (Path(resolved) / "text_encoder").is_dir():
        return Path(resolved) / "text_encoder"
    from huggingface_hub import snapshot_download

    root = snapshot_download(args.model, allow_patterns=["text_encoder/*"], local_files_only=getattr(args, "local_files_only", False))
    return Path(root) / "text_encoder"


def build_int8_text_encoder(args, torch_mod):
    """Quantize the text encoder to int8 once (streamed shard by shard, so peak RAM stays near the int8 size),
    cache it under ~/.ecto/cache/te_int8, and build the model directly from the cache on later runs."""
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, T5EncoderModel, UMT5EncoderModel

    te_dir = _text_encoder_dir(args)
    cfg = AutoConfig.from_pretrained(te_dir)
    cls = UMT5EncoderModel if cfg.model_type == "umt5" else T5EncoderModel
    key = hashlib.sha256(f"v1|{args.model}|{te_dir.resolve()}".encode()).hexdigest()[:24]
    cache = ecto_home() / "cache" / "te_int8" / f"{key}.safetensors"
    if not cache.is_file():
        t0 = time.perf_counter()
        log(f"Quantizing text encoder to int8 once ({te_dir}) -> {cache}")
        out = {}
        for shard in sorted(te_dir.glob("*.safetensors")):
            with safe_open(str(shard), "pt") as sf:
                for k in sf.keys():
                    t = sf.get_tensor(k)
                    if t.ndim == 2 and k.endswith(_TE_LINEAR_SUFFIXES):
                        w = t.float()
                        scale = w.abs().amax(dim=1).clamp_min(1e-8) / 127.0
                        out[k] = torch_mod.round(w / scale[:, None]).clamp_(-127, 127).to(torch_mod.int8).contiguous()
                        out[k[: -len("weight")] + "int8_scale"] = scale.to(torch_mod.float16)
                        del w
                    else:
                        out[k] = t.to(torch_mod.float16).contiguous()
                    del t
        if not out:
            raise RuntimeError(f"no safetensors weights in {te_dir}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".part")
        save_file(out, str(tmp))
        tmp.replace(cache)
        del out
        log(f"int8 text encoder cached in {time.perf_counter() - t0:.0f}s ({cache.stat().st_size / GB:.2f} GB).")
    from accelerate import init_empty_weights

    Int8Linear = _int8_linear_cls(torch_mod)
    sd = load_file(str(cache))
    with init_empty_weights():
        model = cls(cfg)
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, torch_mod.nn.Linear) and f"{full}.int8_scale" in sd:
                setattr(mod, child_name, Int8Linear(child.in_features, child.out_features))
    model.load_state_dict(sd, strict=False, assign=True)
    model.tie_weights()
    left = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if left:
        raise RuntimeError(f"int8 text encoder missing weights: {left[:4]}")
    model.eval()
    return model


_TEXT_ENCODER_KEY_HINTS = ("text_encoder", "lora_te", "encoder.block.", "shared.weight")


def _loras_touch_text_encoder(args) -> bool:
    """True unless every LoRA is already on disk and has no text-encoder weights. Video LoRAs (CausVid,
    Lightning) only patch the denoiser, so a cached prompt can skip the 6 GB text encoder for them too."""
    try:
        from safetensors import safe_open
    except Exception:
        return True
    for ref, _scale in lora_specs(args):
        try:
            src, weight = resolve_lora_ref(ref)
            path = Path(src) if Path(src).is_file() else fetch_weight_file(f"{src}::{weight}", local_only=True) if weight else None
            if path is None or not Path(path).is_file():
                return True
            with safe_open(str(path), framework="pt") as f:
                if any(h in k.lower() for k in f.keys() for h in _TEXT_ENCODER_KEY_HINTS):
                    return True
        except Exception:
            return True
    return False


def _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype):
    if getattr(args, "prompt_cache", "auto") == "off":
        return None
    if getattr(args, "lora", "") and _loras_touch_text_encoder(args):
        return None
    p = Path(args.model)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        return None
    try:
        resolved_ref, is_local = _resolve_local_model_dir(args.model, local_only=getattr(args, "local_files_only", False))
        cfg = diffusers_mod.DiffusionPipeline.load_config(resolved_ref, local_files_only=(getattr(args, "local_files_only", False) or is_local))
        pipe_name = cfg.get("_class_name")
        if not pipe_name:
            return None
        cache_path, _ = _prompt_cache_path(args.model, pipe_name, dtype, args)
        if not cache_path.is_file():
            return None
        # Verify the cached prompt tensor file loads cleanly before skipping text_encoder shards.
        loaded = torch_mod.load(str(cache_path), map_location="cpu", weights_only=True)
        # A refine pass runs with guidance: it needs negative embeds a no-guidance cache entry lacks.
        needs_neg = getattr(args, "nag", "off") == "on" or float(getattr(args, "guidance_scale", 0) or 0) > 1.0 or (
            int(getattr(args, "refine_steps", 0) or 0) > 0 and float(getattr(args, "refine_guidance", 0) or 0) > 1.0)
        if needs_neg and isinstance(loaded, tuple) and len(loaded) in (2, 4) and loaded[1 if len(loaded) == 2 else 2] is None:
            neg_path, _ = _neg_prompt_cache_path(args.model, pipe_name, dtype, args)
            if not neg_path.is_file():
                return None
        skip = {attr: None for attr in TEXT_ENCODER_ATTRS if attr in cfg}
        return skip or None
    except Exception:
        return None


class PromptEmbeddingCache:
    """Wave 3: Caches normalized global text-encoder embeddings (full + cross-prompt negative embeddings) on disk."""

    def __init__(self, pipe, torch_mod, model_ref: str, dtype, default_device: str, args):
        self.pipe = pipe
        self.torch = torch_mod
        self.model_ref = model_ref
        self.prompt_preview = _normalize_prompt_key(args.prompt)[:80]
        self.default_device = default_device
        self.hit = False
        self.neg_hit = False
        self.saved = False
        pipe_name = type(pipe).__name__
        self.cache_path, self.key = _prompt_cache_path(model_ref, pipe_name, dtype, args)
        self.neg_cache_path, self.neg_key = _neg_prompt_cache_path(model_ref, pipe_name, dtype, args)
        self.cache_dir = self.cache_path.parent

    def _with_negative(self, loaded, kw):
        """A cache entry written by a no-guidance run (e.g. a few-step draft) holds no negative embeds.
        When this call needs them (guidance on, e.g. a refine pass), fill them from the negative cache,
        or return None so the caller encodes for real."""
        if not kw.get("do_classifier_free_guidance") or not isinstance(loaded, tuple) or len(loaded) not in (2, 4):
            return loaded
        neg_i = 1 if len(loaded) == 2 else 2
        if loaded[neg_i] is not None:
            return loaded
        try:
            if self.neg_cache_path.is_file():
                neg = self.torch.load(str(self.neg_cache_path), map_location="cpu", weights_only=True)
                if isinstance(neg, dict) and neg.get("negative_prompt_embeds") is not None:
                    out = list(loaded)
                    out[neg_i] = neg["negative_prompt_embeds"]
                    if len(out) == 4:
                        if neg.get("negative_prompt_attention_mask") is None:
                            return None
                        out[3] = neg["negative_prompt_attention_mask"]
                    self.neg_hit = True
                    return tuple(out)
        except Exception:
            pass
        return None

    def install(self):
        orig_encode = getattr(self.pipe, "encode_prompt", None)
        if orig_encode is None:
            return False
        raw_fn = orig_encode
        while hasattr(raw_fn, "__wrapped__"):
            raw_fn = raw_fn.__wrapped__
        try:
            orig_params = set(inspect.signature(raw_fn).parameters)
        except Exception:
            orig_params = set()
        cache = self

        def cached_encode(*a, **kw):
            target_dev = kw.get("device") or getattr(cache.pipe, "_execution_device", None) or cache.default_device
            if cache.cache_path.is_file():
                try:
                    loaded = cache.torch.load(str(cache.cache_path), map_location="cpu", weights_only=True)
                    loaded = cache._with_negative(loaded, kw)
                    if loaded is None:
                        raise LookupError("cached prompt has no negative embeds and this call needs them")
                    cache.hit = True
                    _update_prompt_index(
                        cache.cache_dir,
                        cache.key,
                        {
                            "prompt_preview": cache.prompt_preview,
                            "model": str(cache.model_ref),
                            "bytes": cache.cache_path.stat().st_size,
                            "hit_inc": 1,
                        },
                    )
                    return _unpack_tensors_device(loaded, target_dev, cache.torch)
                except Exception:
                    pass

            injected_keys = []
            if (
                "negative_prompt_embeds" in orig_params
                and kw.get("negative_prompt_embeds") is None
                and cache.neg_cache_path.is_file()
            ):
                try:
                    neg_payload = cache.torch.load(str(cache.neg_cache_path), map_location="cpu", weights_only=True)
                    if isinstance(neg_payload, dict) and neg_payload and all(
                        k in orig_params and kw.get(k) is None for k in neg_payload
                    ):
                        for k, v in neg_payload.items():
                            kw[k] = _unpack_tensors_device(v, target_dev, cache.torch)
                            injected_keys.append(k)
                        cache.neg_hit = True
                except Exception:
                    for k in injected_keys:
                        kw.pop(k, None)
                    injected_keys.clear()

            try:
                out = orig_encode(*a, **kw)
            except Exception:
                if injected_keys:
                    for k in injected_keys:
                        kw.pop(k, None)
                    cache.neg_hit = False
                    out = orig_encode(*a, **kw)
                else:
                    raise

            try:
                cache.cache_dir.mkdir(parents=True, exist_ok=True)
                packed = _pack_tensors_cpu(out, cache.torch)
                cache.torch.save(packed, str(cache.cache_path))
                cache.saved = True
                _update_prompt_index(
                    cache.cache_dir,
                    cache.key,
                    {
                        "prompt_preview": cache.prompt_preview,
                        "model": str(cache.model_ref),
                        "bytes": cache.cache_path.stat().st_size,
                        "hit_inc": 0,
                    },
                )
                if not cache.neg_cache_path.is_file() and isinstance(packed, tuple):
                    neg_payload = None
                    if len(packed) == 2 and packed[1] is not None:
                        neg_payload = {"negative_prompt_embeds": packed[1]}
                    elif (
                        len(packed) == 4
                        and packed[2] is not None
                        and packed[3] is not None
                        and "negative_prompt_attention_mask" in orig_params
                    ):
                        neg_payload = {
                            "negative_prompt_embeds": packed[2],
                            "negative_prompt_attention_mask": packed[3],
                        }
                    if neg_payload is not None:
                        cache.torch.save(neg_payload, str(cache.neg_cache_path))
            except Exception:
                pass
            return out

        cached_encode.__wrapped__ = raw_fn
        self.pipe.encode_prompt = cached_encode
        return True

    def stats(self):
        return {
            "enabled": True,
            "hit": self.hit,
            "neg_hit": self.neg_hit,
            "saved": self.saved,
            "key_prefix": self.key[:12],
        }


def apply_fp16_storage(pipe, args, hw, dtype, torch_mod):
    """Keep denoiser weights in fp16 but compute each layer in fp32 (diffusers layerwise casting).

    For GPUs whose fp16 math is slow (Maxwell, consumer Pascal) Ecto computes in fp32, which
    doubles weight memory. fp16 storage halves it again, so a 4-8 GB card can hold the denoiser.
    auto = on for CUDA runs that compute in fp32; fp16 = force on; off = disable.
    """
    mode = getattr(args, "storage_dtype", "auto")
    if mode == "off" or dtype != torch_mod.float32:
        return None
    if mode == "auto" and hw.get("device") != "cuda":
        return None
    applied = []
    for attr in DENOISER_ATTRS:
        mod = getattr(pipe, attr, None)
        if mod is None or not hasattr(mod, "enable_layerwise_casting"):
            continue
        mod.enable_layerwise_casting(storage_dtype=torch_mod.float16, compute_dtype=torch_mod.float32)
        # Pipelines take their latent dtype from module.dtype (now fp16); feed fp32 into fp32 compute.
        orig_forward = mod.forward

        def fp32_inputs(*a, _orig=orig_forward, **kw):
            cast = lambda t: t.float() if hasattr(t, "is_floating_point") and t.is_floating_point() else t
            return _orig(*[_map_tensors(x, cast) for x in a], **{k: _map_tensors(v, cast) for k, v in kw.items()})

        mod.forward = fp32_inputs
        applied.append(attr)
    if applied:
        log(f"fp16 weight storage + fp32 compute on {', '.join(applied)} (halves weight VRAM on fp32 GPUs).")
        return "fp16-storage/fp32-compute"
    return None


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
        except Exception:
            pass
    except Exception:
        return


def ecto_home() -> Path:
    return Path(os.environ.get("ECTO_HOME") or Path.home() / ".ecto")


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
                except Exception:
                    pass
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
    if req_sched == "flow-euler" and getattr(pipe, "scheduler", None) is not None:
        shift = float(getattr(args, "flow_shift", 5.0))
        sched = diffusers_mod.FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000, shift=shift)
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
        return lora_label, f"flow-euler(shift={shift}{', sigmas=' + ','.join(map(str, explicit)) if explicit else ''})"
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


# ---------------------------------------------------------------- profiling


class StageTimer:
    def __init__(self, torch_mod, device: str, sync_steps: bool = False, total_steps: int = 30, adaptive_precision: bool = False, throttle: MotionThrottleController | None = None):
        self.torch = torch_mod
        self.cuda = device == "cuda"
        self.sync_steps = sync_steps
        self.total_steps = max(1, total_steps)
        self.adaptive_precision = adaptive_precision
        self.throttle = throttle
        self.totals = {}
        self.ends = {}
        self.step_marks = []
        # Few-step runs: sync each step so per-step times are exact (2-8 syncs cost nothing).
        self.sync_steps = sync_steps or total_steps <= 8
        self.orig_fp16_red = getattr(torch_mod.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True) if self.cuda else True

    def sync(self):
        if self.cuda:
            for dev_idx in range(max(1, self.torch.cuda.device_count())):
                self.torch.cuda.synchronize(dev_idx)

    def wrap(self, obj, attr, stage):
        fn = getattr(obj, attr, None)
        if fn is None:
            return

        def timed(*a, **kw):
            self.sync()
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            self.sync()
            self.ends[stage] = time.perf_counter()
            self.totals[stage] = self.totals.get(stage, 0.0) + self.ends[stage] - t0
            return out

        setattr(obj, attr, timed)

    def step_callback(self, state):
        if self.adaptive_precision and self.cuda:
            self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

        def cb(pipe, step_index, timestep, callback_kwargs):
            if SERVE_STATE["active"]:
                serve_event("step", step=step_index + 1, total=getattr(pipe, "_num_timesteps", None))
                if serve_cancel_requested():
                    pipe._interrupt = True  # diffusers skips the remaining steps
                job = SERVE_STATE.get("job") or {}
                if job.get("preview") and callback_kwargs.get("latents") is not None:
                    emit_step_preview(callback_kwargs["latents"], step_index + 1, self.torch)
            if self.sync_steps:
                self.sync()
            self.step_marks.append(time.perf_counter())
            latents = callback_kwargs.get("latents")
            if latents is not None and not bool(self.torch.isfinite(latents).all()):
                state["non_finite_step"] = step_index
            if self.throttle is not None:
                self.throttle.observe(latents, self.torch)
            cfg_steps = getattr(self, "cfg_steps", 0)
            if cfg_steps and step_index + 1 == cfg_steps and getattr(pipe, "_guidance_scale", 0) > 1.0:
                # Layout is settled; later steps only refine detail, so drop the uncond pass (2x -> 1x cost).
                pipe._guidance_scale = 1.0
                state["cfg_cut_at"] = cfg_steps
            if self.adaptive_precision and self.cuda and step_index + 1 >= int(self.total_steps * 0.65):
                # Switch to strict higher-precision accumulation for the final 35% sharpening steps.
                self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            return callback_kwargs

        return cb

    def restore(self):
        if self.adaptive_precision and self.cuda:
            self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = self.orig_fp16_red


# ---------------------------------------------------------------- frames & export


# ---------------------------------------------------------------- image-to-video / continuation


def load_rgb_image(path_or_url: str, pil_image_mod):
    if str(path_or_url).startswith(("http://", "https://")):
        import io
        import urllib.request

        with urllib.request.urlopen(path_or_url, timeout=60) as r:
            return pil_image_mod.open(io.BytesIO(r.read())).convert("RGB")
    return pil_image_mod.open(path_or_url).convert("RGB")


def fit_image(img, width: int, height: int, pil_image_mod):
    """Center-crop to the target aspect, then resize (keeps the subject undistorted)."""
    w, h = img.size
    target = width / height
    if w / h > target:
        nw = int(round(h * target))
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(round(w / target))
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    resample = getattr(getattr(pil_image_mod, "Resampling", pil_image_mod), "LANCZOS")
    return img.resize((width, height), resample)


def to_conditioning_pipeline(pipe, diffusers_mod, vace_only: bool = False):
    """Return a pipeline that accepts an input image (or VACE conditioning), sharing all loaded weights.
    Raises SystemExit with a clear message for models that cannot be conditioned on an image."""
    name = type(pipe).__name__
    if name in ("WanImageToVideoPipeline", "WanVACEPipeline", "LTXImageToVideoPipeline", "LTXConditionPipeline"):
        return pipe
    if vace_only and name != "WanVACEPipeline":
        raise SystemExit("[ecto video] Making a clip longer and removing or adding things need the VACE model (--preset vace).")
    if name == "WanPipeline":
        tr = getattr(pipe, "transformer", None)
        in_ch = int(getattr(getattr(tr, "config", None), "in_channels", 16) or 16)
        if getattr(pipe.config, "expand_timesteps", False) or in_ch == 36:
            return diffusers_mod.WanImageToVideoPipeline.from_pipe(pipe)
        raise SystemExit(
            "[ecto video] This Wan model is text-to-video only (Wan2.1 T2V). For --image / --extend use "
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers (image-to-video on 16 GB) or Wan-AI/Wan2.1-VACE-1.3B-diffusers (low VRAM)."
        )
    if name == "LTXPipeline":
        return diffusers_mod.LTXImageToVideoPipeline.from_pipe(pipe)
    raise SystemExit(f"[ecto video] {name} cannot take an input image.")


def set_conditioning(pipe, call_kwargs, cond_frames, total_frames: int, width: int, height: int, pil_image_mod):
    """Condition the next generation on cond_frames (PIL list). Image-to-video pipelines use the last frame;
    VACE keeps all of them (better motion continuity) and generates the rest."""
    if type(pipe).__name__ == "WanVACEPipeline":
        k = max(1, min(len(cond_frames), (total_frames - 1) // 4))  # keep ~1/4 of the chunk as overlap
        gray = pil_image_mod.new("RGB", (width, height), (127, 127, 127))
        keep = pil_image_mod.new("L", (width, height), 0)
        gen = pil_image_mod.new("L", (width, height), 255)
        call_kwargs["video"] = list(cond_frames[-k:]) + [gray] * (total_frames - k)
        call_kwargs["mask"] = [keep] * k + [gen] * (total_frames - k)
        return k
    call_kwargs["image"] = cond_frames[-1]
    return 1


# ---------------------------------------------------------------- post-processing


def quality_report(frames_u8, np_mod, max_frames: int = 17):
    """Cheap, model-free checks on the finished frames: sharpness (variance of the Laplacian), burnt or
    crushed pixels, colour saturation, and frame-to-frame jumps (flicker or cuts). Returns numbers plus
    plain-language warnings; thresholds are conservative so a warning means something is likely wrong."""
    if not frames_u8:
        return None
    idx = np_mod.linspace(0, len(frames_u8) - 1, min(max_frames, len(frames_u8))).round().astype(int)
    fr = np_mod.stack([frames_u8[i] for i in idx]).astype(np_mod.float32)
    gray = fr @ np_mod.array([0.299, 0.587, 0.114], dtype=np_mod.float32)
    lap = (-4 * gray[:, 1:-1, 1:-1] + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1] + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:])
    sharp = float(lap.reshape(len(fr), -1).var(axis=1).mean())
    clipped = float(((fr >= 254) | (fr <= 1)).all(axis=-1).mean())
    mx, mn = fr.max(axis=-1), fr.min(axis=-1)
    sat = float(np_mod.where(mx > 0, (mx - mn) / np_mod.maximum(mx, 1e-6), 0).mean())
    diffs = np_mod.abs(np_mod.diff(np_mod.stack([f.astype(np_mod.float32) for f in frames_u8]).mean(axis=-1), axis=0)).mean(axis=(1, 2))
    med = float(np_mod.median(diffs)) if len(diffs) else 0.0
    jumps = [int(i) + 1 for i, d in enumerate(diffs) if med > 0 and d > 4.0 * med and d > 8.0]
    warn, issues = [], []
    if clipped > 0.05:
        warn.append(f"{100 * clipped:.0f}% of pixels are pure white or black (burnt or crushed)")
        issues.append("burnt")
    if sat > 0.75:
        warn.append(f"very saturated colours (mean saturation {sat:.2f})")
        issues.append("saturated")
    if sharp < 15.0:
        warn.append(f"soft image (sharpness {sharp:.0f}); try --vae full or light, or a higher-step preset")
        issues.append("soft")
    if jumps:
        warn.append(f"sudden change at frame {', '.join(map(str, jumps[:5]))} (flicker or a cut)")
        issues.append("jumps")
    if med < 0.3 and len(frames_u8) > 8:
        warn.append("almost no motion")
        issues.append("static")
    return {"sharpness": round(sharp, 1), "clipped_pct": round(100 * clipped, 2), "saturation": round(sat, 3),
            "motion": round(med, 2), "jumps": jumps, "warnings": warn, "issues": issues}


# One-click fixes for Studio: each issue maps to a plain label and the job changes that address it.
# "negative_add" is appended to the negative prompt, "prompt_add" to the prompt; "sharpen" re-decodes saved latents.
QUALITY_FIXES = {
    "burnt": {"title": "Too bright in places", "label": "Tone it down",
              "change": {"negative_add": "overexposed, blown-out highlights, crushed shadows"}},
    "saturated": {"title": "Colours look overdone", "label": "Calmer colours",
                  "change": {"negative_add": "oversaturated, neon colours"}},
    "soft": {"title": "A bit blurry", "label": "Sharpen", "change": {"sharpen": "full"}},
    "jumps": {"title": "Sudden jump or flicker", "label": "Try another take", "change": {"seed_add": 1}},
    "static": {"title": "Almost no movement", "label": "More motion",
               "change": {"prompt_add": "with gentle, continuous motion", "negative_add": "static, frozen"}},
    "unwanted": {"title": "Something you didn't ask for", "label": "Keep it out", "change": {"negative_add": "{what}"}},
}


def quality_fixes(report: dict | None) -> list:
    """Structured fix suggestions for the issues in a quality report (Studio shows them as buttons)."""
    if not report:
        return []
    out = []
    for issue in report.get("issues", []):
        fix = QUALITY_FIXES.get(issue)
        if fix:
            out.append({"issue": issue, **json.loads(json.dumps(fix))})
    j = report.get("judge") or {}
    if j.get("unwanted_what") and float(j.get("unwanted", 0)) >= 0.5:
        what = str(j["unwanted_what"])
        fix = json.loads(json.dumps(QUALITY_FIXES["unwanted"]).replace("{what}", what))
        fix["title"] = f"{what.capitalize()} appeared"
        fix["label"] = f"Keep {what} out"
        out.append({"issue": "unwanted", **fix})
    return out


def interpolate_frames(frames_u8, factor: int, method: str, np_mod):
    """Insert factor-1 frames between each pair. 'flow' warps both neighbours along OpenCV DIS optical
    flow and blends them (motion-aware); 'blend' cross-fades (cheap, ghosts on fast motion)."""
    if factor <= 1 or len(frames_u8) < 2:
        return frames_u8, None
    cv2 = None
    if method == "flow":
        try:
            import cv2  # noqa: F811
        except Exception:
            log("OpenCV not available; frame interpolation falls back to blending.")
            method = "blend"
    out = []
    if method == "flow":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        h, w = frames_u8[0].shape[:2]
        gx, gy = np_mod.meshgrid(np_mod.arange(w, dtype=np_mod.float32), np_mod.arange(h, dtype=np_mod.float32))
    for a, b in zip(frames_u8, frames_u8[1:]):
        out.append(a)
        if method == "flow":
            ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
            f_ab, f_ba = dis.calc(ga, gb, None), dis.calc(gb, ga, None)
        for k in range(1, factor):
            t = k / factor
            if method == "flow":
                wa = cv2.remap(a, gx - t * f_ab[..., 0], gy - t * f_ab[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                wb = cv2.remap(b, gx - (1 - t) * f_ba[..., 0], gy - (1 - t) * f_ba[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                mid = (1 - t) * wa.astype(np_mod.float32) + t * wb.astype(np_mod.float32)
            else:
                mid = (1 - t) * a.astype(np_mod.float32) + t * b.astype(np_mod.float32)
            out.append(np_mod.clip(mid + 0.5, 0, 255).astype(np_mod.uint8))
    out.append(frames_u8[-1])
    return out, method


def finish_frames(frames_u8, grain: float, sharpen: float, np_mod, pil_image_mod, seed: int = 0):
    """Optional unsharp mask and film grain (hides the over-smooth AI look)."""
    if sharpen > 0:
        from PIL import ImageFilter

        f = ImageFilter.UnsharpMask(radius=1.6, percent=int(60 + 140 * min(1.0, sharpen)), threshold=2)
        frames_u8 = [np_mod.asarray(pil_image_mod.fromarray(x).filter(f)) for x in frames_u8]
    if grain > 0:
        rng = np_mod.random.default_rng(seed)
        amp = 14.0 * min(1.0, grain)
        frames_u8 = [
            np_mod.clip(x.astype(np_mod.float32) + rng.normal(0, amp, x.shape[:2])[..., None], 0, 255).astype(np_mod.uint8)
            for x in frames_u8
        ]
    return frames_u8


MMAUDIO_REPO = "https://github.com/hkchengrex/MMAudio.git"


def add_audio_mmaudio(video_path: str, prompt: str, duration_s: float) -> dict:
    """Generate a soundtrack for the finished video with MMAudio (code MIT; weights CC-BY-NC 4.0, so
    non-commercial only) and mux it into the MP4. Installs MMAudio into ~/.ecto/tools on first use.
    Never fails the job: on error the silent video is kept and the reason is returned."""
    import shutil
    import tempfile

    repo = ecto_home() / "tools" / "MMAudio"
    t0 = time.perf_counter()
    try:
        if not (repo / "demo.py").is_file():
            log("Installing MMAudio (first use; weights are CC-BY-NC 4.0: non-commercial use only)...")
            repo.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "-q", "--depth", "1", MMAUDIO_REPO, str(repo)], check=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True)
        outdir = Path(tempfile.mkdtemp(prefix="ecto_audio_"))
        cmd = [sys.executable, "demo.py", f"--duration={duration_s:.2f}", f"--video={Path(video_path).resolve()}",
               "--prompt", prompt, "--output", str(outdir)]
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1][:200] if (r.stderr or r.stdout) else f"exit {r.returncode}")
        made = sorted(outdir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if not made:
            raise RuntimeError("MMAudio produced no video")
        shutil.move(str(made[-1]), video_path)
        shutil.rmtree(outdir, ignore_errors=True)
        return {"method": "mmaudio", "seconds": round(time.perf_counter() - t0, 2), "license": "CC-BY-NC-4.0 weights"}
    except Exception as exc:
        log(f"Audio generation skipped ({exc}); keeping the silent video.")
        return {"method": None, "error": str(exc)[:200]}


REALESRGAN_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
_UPSCALER_CACHE = {}


def _build_srvgg_compact(torch_mod, num_feat=64, num_conv=32, scale=4):
    """Real-ESRGAN 'realesr-general-x4v3' (SRVGGNetCompact, BSD-3): conv+PReLU stack, pixel shuffle,
    plus a nearest-upsampled skip. Key layout matches the released checkpoint (body.0 .. body.66)."""
    nn, F = torch_mod.nn, torch_mod.nn.functional

    class SRVGGNetCompact(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = scale
            body = [nn.Conv2d(3, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            for _ in range(num_conv):
                body += [nn.Conv2d(num_feat, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)]
            body.append(nn.Conv2d(num_feat, 3 * scale * scale, 3, 1, 1))
            self.body = nn.ModuleList(body)
            self.upsampler = nn.PixelShuffle(scale)

        def forward(self, x):
            out = x
            for layer in self.body:
                out = layer(out)
            return self.upsampler(out) + F.interpolate(x, scale_factor=self.scale, mode="nearest")

    return SRVGGNetCompact()


def _load_realesrgan(torch_mod, device):
    key = ("esrgan", str(device))
    if key in _UPSCALER_CACHE:
        return _UPSCALER_CACHE[key]
    path = Path(os.environ.get("ECTO_REALESRGAN") or Path.home() / ".ecto" / "models" / "realesrgan" / "realesr-general-x4v3.pth")
    if not path.is_file():
        import urllib.request

        path.parent.mkdir(parents=True, exist_ok=True)
        log(f"Downloading Real-ESRGAN compact upscaler (~5 MB) -> {path}")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(REALESRGAN_URL, tmp)
        tmp.replace(path)
    ckpt = torch_mod.load(str(path), map_location="cpu", weights_only=True)  # tensors only, no code
    sd = ckpt.get("params_ema") or ckpt.get("params") or ckpt
    net = _build_srvgg_compact(torch_mod)
    net.load_state_dict(sd, strict=True)
    dtype = torch_mod.float16 if str(device).startswith("cuda") else torch_mod.float32
    net = net.eval().to(device=device, dtype=dtype)
    _UPSCALER_CACHE[key] = (net, dtype)
    return net, dtype


def upscale_frames(frames_u8, out_h: int, out_w: int, method: str, torch_mod, np_mod, pil_image_mod, device: str):
    """Upscale generated frames to the requested size. Returns (frames, method_used)."""
    if method == "esrgan":
        try:
            net, dtype = _load_realesrgan(torch_mod, device)
            F = torch_mod.nn.functional
            out = []
            with torch_mod.inference_mode():
                for i in range(0, len(frames_u8), 8):
                    x = torch_mod.from_numpy(np_mod.stack(frames_u8[i : i + 8])).to(device)
                    x = x.permute(0, 3, 1, 2).to(dtype) / 255.0
                    y = net(x).float().clamp_(0, 1)
                    y = F.interpolate(y, size=(out_h, out_w), mode="area")  # x4 -> target, antialiased
                    y = (y * 255.0 + 0.5).clamp_(0, 255).to(torch_mod.uint8).permute(0, 2, 3, 1).cpu().numpy()
                    out.extend(y[j] for j in range(y.shape[0]))
            return out, "esrgan-x4v3"
        except Exception as exc:
            log(f"Real-ESRGAN upscale unavailable ({str(exc).splitlines()[0][:120]}); using Lanczos.")
    resample = getattr(getattr(pil_image_mod, "Resampling", pil_image_mod), "LANCZOS")
    return [np_mod.asarray(pil_image_mod.fromarray(f).resize((out_w, out_h), resample)) for f in frames_u8], "lanczos"


def _result_frames(result):
    raw = getattr(result, "frames", None)
    if raw is None:
        raw = getattr(result, "images", None)
    return result[0] if raw is None else raw


def frames_to_uint8_list(frames_obj, np_mod, pil_image_mod):
    if isinstance(frames_obj, list):
        if len(frames_obj) > 0 and isinstance(frames_obj[0], list):
            frames_obj = frames_obj[0]
        elif len(frames_obj) == 1 and hasattr(frames_obj[0], "shape") and frames_obj[0].ndim == 4:
            frames_obj = frames_obj[0]

    def to_u8(arr):
        if arr.dtype != np_mod.uint8:
            arr = np_mod.nan_to_num(arr)
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return arr

    if isinstance(frames_obj, list):
        out = []
        for f in frames_obj:
            if isinstance(f, pil_image_mod.Image):
                out.append(np_mod.array(f.convert("RGB"), dtype=np_mod.uint8))
            elif hasattr(f, "shape"):
                arr = np_mod.asarray(f)
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np_mod.transpose(arr, (1, 2, 0))
                out.append(to_u8(arr))
        return out
    arr = np_mod.asarray(frames_obj)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim == 4:
        if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (0, 2, 3, 1))
        arr = to_u8(arr)
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (1, 2, 0))
        return [to_u8(arr)]
    return []


def resolve_ffmpeg_bin() -> str | None:
    system_ff = shutil.which("ffmpeg")
    if system_ff:
        return system_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def has_nvenc(ffmpeg_bin: str) -> bool:
    if ffmpeg_bin in _NVENC_CACHE:
        return _NVENC_CACHE[ffmpeg_bin]
    _NVENC_CACHE[ffmpeg_bin] = _probe_nvenc(ffmpeg_bin)
    return _NVENC_CACHE[ffmpeg_bin]


def _probe_nvenc(ffmpeg_bin: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg_bin, "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL, text=True)
        return "h264_nvenc" in out
    except Exception:
        return False


def latents_path_for(video_path: str) -> str:
    v = Path(video_path)
    return str(v.with_name(v.stem + ".latents.pt"))


def save_clip_latents(z, video_path: str, args, family, fps: int, torch_mod) -> str:
    """Store the decoder's input next to the clip: Sharpen re-decodes exactly this, so the scene can't change."""
    out = latents_path_for(video_path)
    torch_mod.save({
        "format": "ecto-latents-1", "latents": z.to(torch_mod.float16), "model": args.model, "family": family,
        "fps": int(fps), "prompt": args.prompt, "seed": int(args.seed), "vae": getattr(args, "vae", "full"),
        "preset": getattr(args, "preset", "") or "",
    }, out)
    return out


def _clip_seconds(ffmpeg_bin: str, path: str):
    """Clip length in seconds from ffmpeg's header read, or None if it can't be told."""
    try:
        err = subprocess.run([ffmpeg_bin, "-hide_banner", "-i", str(path)], capture_output=True, text=True, timeout=30).stderr
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    except Exception:
        return None


def run_trim_only(args):
    """Trim and/or re-time a finished clip with ffmpeg: no model is loaded. Instant, for Studio's Trim and Speed."""
    ffmpeg_bin = resolve_ffmpeg_bin()
    if not ffmpeg_bin:
        raise RuntimeError("trimming needs ffmpeg")
    src = str(args.trim_video)
    if not Path(src).exists():
        raise ValueError(f"The clip to trim is no longer on this machine ({Path(src).name}).")
    cmd = [ffmpeg_bin, "-y", "-v", "error"]
    start = end = None
    if args.trim:
        try:
            start, end = (float(v) for v in str(args.trim).split(","))
        except ValueError:
            raise ValueError("Trim must be START,END in seconds, e.g. 0.5,2.0.") from None
        if end <= start:
            raise ValueError("Trim: the end must be after the start.")
        length = _clip_seconds(ffmpeg_bin, src)
        if length is not None and start >= length - 0.02:
            raise ValueError(f"Trim: the clip is only {length:.2f} s long, so it can't start at {start:.2f} s.")
        cmd += ["-ss", f"{max(0.0, start):.3f}", "-to", f"{end:.3f}"]
    cmd += ["-i", src]
    speed = float(args.speed or 1.0)
    if not 0.25 <= speed <= 4.0:
        raise ValueError("Speed must be between 0.25x and 4x.")
    if speed != 1.0:
        cmd += ["-filter:v", f"setpts=PTS/{speed:.4f}", "-an"]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("Trimming failed: " + ((proc.stderr or "").strip().splitlines() or ["ffmpeg error"])[-1])
    if not out.exists() or out.stat().st_size < 1024:
        raise ValueError("Trim: nothing was left of the clip. Pick a start and end inside it.")
    log(f"Trimmed {Path(src).name}"
        + (f" to {start:.2f}-{end:.2f} s" if start is not None else "")
        + (f" at {speed:g}x speed" if speed != 1.0 else "") + f" in {time.perf_counter() - t0:.2f}s -> {out}")
    return {"mode": "trim", "saved_path": str(out), "trim": args.trim or None, "speed": speed}


def run_decode_only(args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod) -> dict:
    """--decode-latents: load only the VAE and decode saved latents (Sharpen a preview without re-rendering)."""
    from types import SimpleNamespace

    t0 = time.perf_counter()
    try:
        blob = torch_mod.load(args.decode_latents, map_location="cpu", weights_only=False)
    except Exception:
        blob = None
    if not isinstance(blob, dict) or blob.get("format") != "ecto-latents-1":
        raise SystemExit(f"[ecto video] {args.decode_latents} is not an Ecto latents file.")
    model = blob.get("model") or args.model
    if blob.get("family") not in (None, "wan"):
        raise SystemExit("[ecto video] Sharpen supports Wan 2.1-latent models only for now.")
    device = "cuda" if hw["device"] == "cuda" else "cpu"
    local_only = bool(getattr(args, "local_files_only", False))
    resolved, is_local = _resolve_local_model_dir(model, local_only=local_only)
    vae = diffusers_mod.AutoencoderKLWan.from_pretrained(
        resolved, subfolder="vae", torch_dtype=torch_mod.float32, local_files_only=(local_only or is_local)).to(device)
    vae.eval()
    holder = SimpleNamespace(vae=vae)
    used = install_light_vae(holder, args, "wan", hw, torch_mod) or install_tiny_vae(holder, args, "wan", torch_mod) or "full"
    z = blob["latents"].to(device)
    t_dec = time.perf_counter()
    with torch_mod.inference_mode():
        if used == "full":
            dt = torch_mod.float16 if device == "cuda" and getattr(args, "vae_precision", "auto") != "fp32" else torch_mod.float32
            vae.to(dt)
            frames = vae.decode(z.to(dt), return_dict=False)[0]
            if dt == torch_mod.float16 and not bool(torch_mod.isfinite(frames).all()):
                log("fp16 decode gave non-finite pixels; decoding in fp32.")
                vae.to(torch_mod.float32)
                frames = vae.decode(z.float(), return_dict=False)[0]
        else:
            frames = vae.decode(z, return_dict=False)[0]
    if device == "cuda":
        torch_mod.cuda.synchronize()
    decode_s = time.perf_counter() - t_dec
    vid = (frames.float().clamp(-1, 1)[0].permute(1, 2, 3, 0) + 1) * 127.5  # NCTHW -> THWC in [0, 255]
    frames_u8 = [f for f in vid.round().to(torch_mod.uint8).cpu().numpy()]
    fps = int(blob.get("fps") or 16)
    saved = write_video(frames_u8, args.output, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
    res = {"mode": "decode-only", "source": args.decode_latents, "vae": used if used != "full" else "full",
           "decode_s": round(decode_s, 2), "total_s": round(time.perf_counter() - t0, 2), "frames": len(frames_u8),
           "fps": fps, "saved_path": saved}
    log(f"Sharpened {args.decode_latents} with the {res['vae']} decoder in {res['decode_s']}s -> {saved}")
    return res


_NVENC_CACHE: dict = {}


def write_video(frames_u8, out_path: str, fps: int, pil_image_mod, prefer_nvenc: bool = True):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames_u8:
        raise RuntimeError("Pipeline produced 0 output frames")

    if out.suffix.lower() in IMAGE_EXTS:
        pil_image_mod.fromarray(frames_u8[0]).save(str(out))
        return str(out)

    h, w, _ = frames_u8[0].shape
    w_even, h_even = w - (w % 2), h - (h % 2)
    ffmpeg_bin = resolve_ffmpeg_bin()
    # The GPU video encoder needs a little free GPU memory for its own context; PyTorch's cache can hold it all.
    _torch = sys.modules.get("torch")
    if prefer_nvenc and _torch is not None and _torch.cuda.is_available():
        _torch.cuda.empty_cache()
    if ffmpeg_bin and out.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
        use_nvenc = prefer_nvenc and out.suffix.lower() == ".mp4" and has_nvenc(ffmpeg_bin)
        codec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
            if use_nvenc
            else ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast"]
        )
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w_even}x{h_even}", "-r", str(max(1, fps)), "-i", "-",
            *codec_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            import numpy as _np

            proc.stdin.write(_np.ascontiguousarray(_np.stack([f[:h_even, :w_even, :3] for f in frames_u8])).tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        if proc.wait() == 0 and out.exists():
            return str(out)
        if use_nvenc:
            _NVENC_CACHE[ffmpeg_bin] = False  # this GPU/driver can't use it: don't try again for later clips
            return write_video(frames_u8, out_path, fps, pil_image_mod, prefer_nvenc=False)

    gif_path = out if out.suffix.lower() == ".gif" else out.with_suffix(".gif")
    if gif_path != out:
        log(f"ffmpeg unavailable for {out.suffix}; writing {gif_path.name} instead.")
    pil_frames = [pil_image_mod.fromarray(f) for f in frames_u8]
    pil_frames[0].save(
        str(gif_path), save_all=True, append_images=pil_frames[1:],
        duration=max(20, int(1000 / max(1, fps))), loop=0,
    )
    return str(gif_path)


def compute_motion_score(frames_u8, np_mod) -> float:
    if len(frames_u8) < 2:
        return 0.0
    diffs = [
        float(np_mod.mean(np_mod.abs(frames_u8[i].astype(np_mod.float32) - frames_u8[i + 1].astype(np_mod.float32))))
        for i in range(len(frames_u8) - 1)
    ]
    return round(sum(diffs) / len(diffs), 2)


def compute_video_metrics(base_frames, ecto_frames, np_mod):
    """Mean SSIM (%) and PSNR (dB) across frames.

    SSIM is the standard windowed SSIM (scikit-image, 7x7 windows, colour). Before 2026-12-06 Ecto used a
    single global window per frame, which is far more lenient (99% global ~ 80-90% windowed on Wan videos);
    numbers from that metric are not comparable with other tools' SSIM.
    """
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        structural_similarity = None
    if structural_similarity is not None:
        n = min(len(base_frames), len(ecto_frames))
        ssims, psnrs = [], []
        for i in range(n):
            a, b = base_frames[i], ecto_frames[i]
            if a.shape != b.shape:
                continue
            ssims.append(structural_similarity(a, b, channel_axis=2, data_range=255))
            mse = float(np_mod.mean((a.astype(np_mod.float32) / 255.0 - b.astype(np_mod.float32) / 255.0) ** 2))
            psnrs.append(50.0 if mse < 1e-8 else 10.0 * math.log10(1.0 / mse))
        if ssims:
            return round(float(np_mod.mean(ssims)) * 100.0, 2), round(sum(psnrs) / len(psnrs), 2)
    log("scikit-image missing: reporting the lenient global SSIM instead of windowed SSIM.")
    n = min(len(base_frames), len(ecto_frames))
    psnrs, ssims = [], []
    c1, c2 = 0.01**2, 0.03**2
    for i in range(n):
        a = base_frames[i].astype(np_mod.float32) / 255.0
        b = ecto_frames[i].astype(np_mod.float32) / 255.0
        if a.shape != b.shape:
            continue
        mse = float(np_mod.mean((a - b) ** 2))
        psnrs.append(50.0 if mse < 1e-8 else 10.0 * math.log10(1.0 / mse))
        mu_a, mu_b = float(a.mean()), float(b.mean())
        va, vb = float(((a - mu_a) ** 2).mean()), float(((b - mu_b) ** 2).mean())
        cov = float(((a - mu_a) * (b - mu_b)).mean())
        ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
        ssims.append(max(0.0, min(1.0, ssim)))
    if not ssims:
        return None, None
    return round(sum(ssims) / len(ssims) * 100.0, 2), round(sum(psnrs) / len(psnrs), 2)


# ---------------------------------------------------------------- one generation pass


def parse_vace_box(box) -> tuple:
    """"x,y,w,h" as fractions of the frame -> clamped (x, y, w, h). Clear errors for a box that can't work."""
    try:
        bx, by, bw, bh = (float(v) for v in str(box).split(","))
    except ValueError:
        raise ValueError("The edit area must be 4 numbers: x,y,width,height (fractions of the frame, e.g. 0.25,0.25,0.5,0.5).") from None
    x0, y0 = max(0.0, bx), max(0.0, by)
    x1, y1 = min(1.0, bx + bw), min(1.0, by + bh)
    if x1 - x0 < 0.03 or y1 - y0 < 0.03:
        raise ValueError("The edit area is too small or outside the frame. Draw a bigger box around what to change.")
    return x0, y0, x1 - x0, y1 - y0


def validate_edit_args(args):
    """Fail in a second, before a model loads, when an edit can't work."""
    if getattr(args, "vace_video", ""):
        parse_vace_box(getattr(args, "vace_box", "") or "0,0,1,1")


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    validate_edit_args(args)
    device = hw["device"]
    precision = args.precision if mode == "ecto" or args.baseline_precision == "same" else args.baseline_precision
    dtype, dtype_reason = pick_dtype(torch_mod, hw, precision)

    t_load0 = time.perf_counter()
    fast_shards_enabled = getattr(args, "fast_shards", "auto") != "off"
    te_choice = getattr(args, "text_encoder", "auto") if mode == "ecto" else "fp16"
    if te_choice == "auto":
        # Low-VRAM / low-RAM tiers: int8 halves the 12.5 GB UMT5 so it fits beside the model (no swapping).
        ram = _available_system_ram_gb()
        disk_gb = _model_disk_gb(args.model)
        # RAM: big models (Wan2.2 5B: ~32 GB on disk) got the Kaggle VM killed while loading with the
        # full text encoder; int8 saves ~4-6 GB of RAM.
        ram_tight = 0 < ram < 16 or (disk_gb > 0 and 0 < ram < disk_gb + 4)
        te_choice = "int8" if hw["device"] == "cuda" and (hw["total_vram_gb"] < 12.5 or ram_tight) else "fp16"
        log(f"[debug] text encoder auto -> {te_choice} (vram {hw['total_vram_gb']} GB, ram_avail {ram:.1f} GB, model on disk {disk_gb:.1f} GB)")
    args._te_variant = "int8" if te_choice == "int8" else "fp"
    skip_te = _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype) if mode == "ecto" else None
    te_int8_label = None
    if not skip_te and te_choice == "int8":
        try:
            k8 = ("int8", str(args.model))
            te8 = SERVE_STATE["te_cache"].get(k8, {}).get("text_encoder") if SERVE_STATE["active"] else None
            if te8 is None:
                te8 = build_int8_text_encoder(args, torch_mod)
                if SERVE_STATE["active"]:
                    SERVE_STATE["te_cache"][k8] = {"text_encoder": te8}
            if hw["device"] != "cuda" or hw.get("cc", (8, 0))[0] < 6:
                te8 = te8.float()  # CPU / Maxwell: compute in fp32 (int8 weights stay int8)
            skip_te = {"text_encoder": te8}
            te_int8_label = "int8"
        except Exception as exc:
            log(f"int8 text encoder unavailable ({str(exc).splitlines()[0][:160]}); using the normal one.")
            args._te_variant = "fp"
    if skip_te:
        log("Prompt cache hit detected; skipping text encoder weights during load.")
    log(f"Stage 1/3: Loading pipeline ({_mem_debug_str(torch_mod)})")
    serve_event("stage", stage="loading")
    te_key = _serve_te_key(args, dtype)
    reuse_te = SERVE_STATE["te_cache"].get(te_key) if (SERVE_STATE["active"] and not skip_te) else None
    if reuse_te:
        log(f"Serve mode: reusing loaded {', '.join(reuse_te)} (skips the text-encoder load).")
    # Serve mode keeps a clean copy of the loaded pipeline in RAM: the next job with the same model starts from a
    # copy (about a second) instead of reading the weights from disk again (30+ s on Kaggle).
    pipe_key = None
    if SERVE_STATE["active"] and mode == "ecto" and not int(getattr(args, "refine_steps", 0) or 0):
        te_ids = sorted(f"{k}:{id(v)}" for k, v in ((reuse_te or skip_te) or {}).items()) if isinstance(reuse_te or skip_te, dict) else str(bool(skip_te))
        pipe_key = json.dumps([str(args.model), str(dtype), te_ids, bool(getattr(args, "local_files_only", False))])
    cached = SERVE_STATE.setdefault("pipe_cache", {}).get(pipe_key) if pipe_key else None
    if cached is None and SERVE_STATE.get("pipe_cache"):
        # A different model: drop the spare copy of the old one before loading, or both (plus a new spare copy)
        # sit in RAM at once and Kaggle kills the notebook for running out of memory.
        SERVE_STATE["pipe_cache"] = {}
        import gc
        gc.collect()
        log("Serve mode: switching models, freed the previous one from RAM.")
    if cached is not None:
        memo = {}
        for attr in TEXT_ENCODER_ATTRS:  # shared, never copied (they are big and never modified)
            m = getattr(cached, attr, None)
            if m is not None:
                memo[id(m)] = m
        pipe = copy.deepcopy(cached, memo)
        log("Serve mode: model already in memory (skipped loading from disk).")
    else:
        pipe = load_pipeline(
            diffusers_mod,
            args.model,
            dtype,
            skip_attrs=reuse_te or skip_te,
            local_files_only=getattr(args, "local_files_only", False),
            fast_shards=(mode == "ecto" and fast_shards_enabled),
        )
        free_gb = _ram_available_gb()
        if pipe_key and free_gb is not None and free_gb < 12:
            log(f"Serve mode: only {free_gb:.0f} GB of RAM free, not keeping a spare copy of the model.")
            pipe_key = None
        if pipe_key:
            try:
                memo = {}
                for attr in TEXT_ENCODER_ATTRS:
                    m = getattr(pipe, attr, None)
                    if m is not None:
                        memo[id(m)] = m
                SERVE_STATE["pipe_cache"] = {pipe_key: copy.deepcopy(pipe, memo)}  # one model kept at a time
            except Exception as exc:
                log(f"Serve mode: could not keep the model in memory ({str(exc).splitlines()[0][:100]}).")
    if SERVE_STATE["active"] and not skip_te and te_key not in SERVE_STATE["te_cache"]:
        comps = {a: getattr(pipe, a) for a in TEXT_ENCODER_ATTRS if getattr(pipe, a, None) is not None}
        if comps:
            SERVE_STATE["te_cache"] = {te_key: comps}  # one text encoder kept at a time (they are 5-11 GB each)
    log(f"Stage 2/3: Pipeline loaded in {time.perf_counter() - t_load0:.1f}s ({_mem_debug_str(torch_mod)})")
    if getattr(args, "image", "") or int(getattr(args, "extend", 0) or 0) > 0 or getattr(args, "continue_video", "") or getattr(args, "vace_video", ""):
        pipe = to_conditioning_pipeline(pipe, diffusers_mod,
                                        vace_only=bool(getattr(args, "continue_video", "") or getattr(args, "vace_video", "")))
    family, spec = detect_family(pipe)
    is_video = is_video_pipeline(pipe)
    want_video = Path(args.output).suffix.lower() in VIDEO_EXTS

    if want_video and not is_video:
        raise SystemExit(
            f"[ecto video] '{args.model}' loads as {type(pipe).__name__}, an image-only pipeline, so it cannot "
            f"produce video. Use a video model, e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers or Lightricks/LTX-Video, "
            f"or write to a .png to make a still image."
        )

    if spec and spec["vae_fp32"] and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)  # Wan VAE is unstable in half precision
    elif hw["pascal_safe"] and device == "cuda" and family is None and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)

    lora_label = None
    sched_label = None
    vae_label = None
    base_weights = None
    if mode == "ecto":
        if int(getattr(args, "refine_steps", 0) or 0) > 0:
            if getattr(args, "quantize", "off") == "w8a8":
                log("--refine-steps is not combined with --quantize w8a8 (the base weights can't be restored); refine off.")
                args.refine_steps = 0
            else:
                changes_weights = bool(lora_specs(args)) or bool(getattr(args, "transformer_weights", ""))
                base_weights = BaseWeights(pipe, weights=changes_weights)
                if changes_weights:
                    log("Draft-and-refine: kept a copy of the original weights for the refine steps.")
        lora_label, sched_label = apply_lora_and_scheduler(pipe, diffusers_mod, args)
        vae_label = (install_tiny_vae(pipe, args, family, torch_mod)
                     or install_light_vae(pipe, args, family, hw, torch_mod)
                     or install_fp16_vae(pipe, args, hw, torch_mod))

    storage_label = None
    if mode == "ecto":
        storage_label = apply_fp16_storage(pipe, args, hw, dtype, torch_mod)

    quant_label = None
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if mode == "ecto" and args.quantize != "off":
        if args.quantize == "int8-te":
            te_labels = []
            for te_attr in TEXT_ENCODER_ATTRS:
                te_mod = getattr(pipe, te_attr, None)
                if te_mod is not None:
                    q_res = maybe_quantize_module(te_mod, "int8", te_attr)
                    if q_res:
                        te_labels.append(f"{te_attr}:int8")
            quant_label = ",".join(te_labels) if te_labels else None
        elif args.quantize == "w8a8":
            quant_label = quantize_denoiser_w8a8(denoiser, torch_mod, hw)
        else:
            quant_label = maybe_quantize_module(denoiser, args.quantize, "denoiser")

    sizes = component_sizes(pipe)
    frames, height, width, shape_note = resolve_shape(args, spec)
    if getattr(args, "continue_video", "") and spec:
        # About a quarter of the chunk repeats the end of the old clip: generate that much more so the clip
        # really gets the length asked for.
        frames = snap_frames(frames + (frames - 1) // 3, spec["frame_mult"])
    up_factor = int(getattr(args, "upscale", 1) or 1) if mode == "ecto" else 1
    out_h, out_w = height, width
    if up_factor > 1:
        mult = spec["res_mult"] if spec else 16
        height, width = snap_dim(height // up_factor, mult), snap_dim(width // up_factor, mult)
        log(f"Generating at {width}x{height}, upscaling x{up_factor} to {out_w}x{out_h} ({args.upscaler}).")
    raw_parallel_mode = getattr(args, "parallel_mode", "auto") if mode == "ecto" else "single"
    parallel_mode = "cfg" if raw_parallel_mode == "data" else raw_parallel_mode
    max_mode = mode == "ecto" and (args.mode == "max" or parallel_mode in ("pipeline", "model", "async", "data", "cfg", "hybrid"))
    if parallel_mode == "single":
        devices = []
        max_mode = False
    else:
        devices = parse_parallel_devices(args, hw) if mode == "ecto" else []

    init_multi_pref = getattr(args, "init_multi_cuda", "auto")
    need_multi_cuda = (
        init_multi_pref == "on"
        or (init_multi_pref == "auto" and (parallel_mode in ("pipeline", "model", "async") or max_mode or len(devices) >= 2))
    )
    initialized_cuda = []
    if mode == "ecto" and device == "cuda" and need_multi_cuda and init_multi_pref != "off":
        target_devs = devices or ([f"cuda:{i}" for i in range(hw.get("gpu_count", 1))] if hw.get("gpu_count", 1) >= 2 else ["cuda:0"])
        initialized_cuda = initialize_cuda_devices(torch_mod, target_devs)

    sharded_resident = False
    if mode == "baseline":
        plan = choose_memory_plan("auto", hw, sizes, args.reserve_gb)
        reserve = args.reserve_gb
    else:
        reserve = min(args.reserve_gb, 2.0) if max_mode else args.reserve_gb
        plan = choose_memory_plan(args.offload, hw, sizes, reserve)
        if (
            max_mode
            and len(devices) >= 2
            and denoiser is not None
            and args.offload == "auto"
            and parallel_mode in ("auto", "model", "pipeline", "hybrid", "async")
            and plan in ("prefetch", "model", "group")
            and can_fit_sharded_resident(sizes, denoiser, devices, torch_mod, hw, reserve)
        ):
            plan = "resident"
            sharded_resident = True

    model_parallel = None
    if (
        mode == "ecto"
        and max_mode
        and len(devices) >= 2
        and denoiser is not None
        and plan in ("none", "resident")
        and (sharded_resident or parallel_mode in ("model", "pipeline", "async"))
    ):
        cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
        if cand_mp.shard_stage1():
            model_parallel = cand_mp

    log(f"[debug] memory plan choice: {plan} (sizes GB {sizes}, free {hw['free_vram_gb']} GB, reserve {reserve} GB)")
    DEBUG_STATE["stage"] = f"placing model ({plan})"
    plan = apply_memory_plan(pipe, plan, torch_mod, device, reserve_gb=reserve)
    DEBUG_STATE["plan"], DEBUG_STATE["sizes"] = plan, sizes
    debug_stage(f"model placed ({plan})")
    if mode == "ecto" and fast_shards_enabled and device == "cuda" and plan in ("resident", "prefetch"):
        # Pin compact CPU-resident text encoder tensors (<=4GB with ample RAM headroom) for clean DMA offload.
        avail_ram_gb = _available_system_ram_gb()
        for te_attr in TEXT_ENCODER_ATTRS:
            te_mod = getattr(pipe, te_attr, None)
            if te_mod is None:
                continue
            te_gb = module_gb(te_mod)
            if te_gb > 4.0 or (avail_ram_gb > 0 and avail_ram_gb < te_gb * 2.5):
                continue
            for p in te_mod.parameters():
                if p.device.type == "cpu" and not p.is_pinned():
                    try:
                        p.data = p.data.pin_memory()
                    except Exception:
                        break

    cache_label = None
    step_cal_ctrls = []
    sched_cache_ctrl = None
    cfg_wrapper = None
    asym_wrapper = None
    motion_ctrl = None
    nag_ctrl = None
    seq_split_ctrl = None
    prompt_cache_ctrl = None
    kv_cache_ctrl = None
    rope_cache_ctrl = None
    dual = None
    split_vae_handle = None
    extrap_ctrls = []
    compile_label = None
    run_steps = args.steps
    throttle = MotionThrottleController(enabled=(mode == "ecto" and args.auto_throttle))

    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            # cudnn.benchmark is OFF by default: on Kaggle 2xT4 it caused "illegal memory access"
            # crashes in max mode and huge conv workspaces (14 GB peak, 66 s VAE decode).
            # ECTO_CUDNN_BENCHMARK=1 opts back in.
            torch_mod.backends.cudnn.benchmark = os.environ.get("ECTO_CUDNN_BENCHMARK") == "1"
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
            denoiser_vae_gb = sum(sizes.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
            tight_vram = device == "cuda" and (hw["free_vram_gb"] - denoiser_vae_gb) < max(4.0, reserve + 1.0)
            long_clip = frames * width * height >= 49 * 480 * 832  # 3+ s at 480p: tiles keep decode memory flat
            if (plan in ("prefetch", "group", "sequential") or width * height >= 720 * 1280 or tight_vram or long_clip) and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
        if args.fast_steps and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.80))

        if getattr(args, "prompt_cache", "auto") != "off":
            prompt_cache_ctrl = PromptEmbeddingCache(pipe, torch_mod, args.model, dtype, device, args)
            if not prompt_cache_ctrl.install():
                prompt_cache_ctrl = None

        # Clone clean transformer replica for 2-GPU CFG BEFORE attaching step-cache/K-V hooks so each GPU gets independent cache state.
        tr_denoiser = getattr(pipe, "transformer", None)
        if model_parallel is None and max_mode and parallel_mode in ("auto", "cfg", "hybrid"):
            dual = prepare_dual_device(pipe, plan, args, hw, torch_mod)
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and parallel_mode in ("auto", "sequence", "hybrid")
        ):
            # Step caches wrap the first block's output, which is a split object here: few-step runs only.
            if os.environ.get("ECTO_SEQ_PARALLEL", "attention") != "ffn" and getattr(args, "cache", "off") == "off":
                cand_sp = WanSequenceParallel(torch_mod, denoiser, devices[1])
                if cand_sp.install():
                    seq_split_ctrl = cand_sp
                    log(f"Max mode: two-GPU attention on {devices[1]} (each GPU takes half of the video tokens).")
            if seq_split_ctrl is None:
                seq_split_ctrl = SequenceSplitFFNController(torch_mod, denoiser, devices[1])
                if not seq_split_ctrl.install():
                    seq_split_ctrl = None
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and seq_split_ctrl is None
        ):
            cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
            if cand_mp.shard_stage1():
                model_parallel = cand_mp
        if model_parallel is not None:
            if not model_parallel.install_wrappers():
                model_parallel = None

        if denoiser is not None and getattr(args, "kv_cache", "auto") != "off":
            cand_kv = StaticCrossAttnKVCache(denoiser)
            if cand_kv.install():
                kv_cache_ctrl = cand_kv
        if denoiser is not None and getattr(args, "rope_cache", "auto") != "off":
            cand_rope = StaticRoPECache(denoiser)
            if cand_rope.install():
                rope_cache_ctrl = cand_rope

        # With a step cache, compile each transformer block (before the cache hooks wrap them) instead
        # of the whole forward: whole-forward compile traced FBC's Python skip logic and stopped it
        # skipping after ~5 steps on Kaggle (382 s vs 294 s uncompiled).
        regional_compiled = 0
        regional_mode = args.compile
        if regional_mode == "auto":
            # Measured on T4: per-block compile + FBC 278 s vs 294 s uncompiled. Needs Triton (sm_70+).
            try:
                import triton  # noqa: F401

                has_triton = True
            except Exception:
                has_triton = False
            # With 2-GPU guidance the GPU-2 replica is compiled too (below), so the pair stays balanced.
            regional_mode = "default" if (device == "cuda" and hw["cc"] and hw["cc"][0] >= 7 and has_triton) else "off"
        if regional_mode != "off" and plan in ("model", "group", "sequential"):
            # Diffusers/accelerate offload hooks move weights inside the module call; compiled blocks
            # can't follow that. (Ecto's own prefetch streamer is fine: only the block math is compiled.)
            log(f"torch.compile skipped: the '{plan}' memory plan streams weights between CPU and GPU.")
            regional_mode = "off"
        if denoiser is not None and regional_mode != "off" and args.cache != "off" and not isinstance(seq_split_ctrl, WanSequenceParallel):
            regional_compiled = compile_blocks_regional(torch_mod, denoiser, regional_mode)

        schedule_aware_enabled = getattr(args, "schedule_cache", "auto") != "off"
        if args.cache in ("calibrated", "calibrate"):
            cal_key = f"{args.model}|{type(tr_denoiser).__name__}"
            want_cal = args.cache == "calibrate" or CalibratedStepCache.load_curve(CalibratedStepCache.path_for(cal_key)) is None
            if want_cal and args.cache == "calibrated":
                log("No step-skip calibration for this model yet: this run computes every step and records one "
                    "(slower once; later runs use it). Re-run with --cache calibrate on more prompts to refine it.")
            cal = CalibratedStepCache(torch_mod, tr_denoiser, cal_key, args.cache_threshold, run_steps, want_cal)
            # Needs a step counter (scheduler.step); without one every call would look like a new branch.
            ok = StepClock.install(pipe) and tr_denoiser is not None and cal.install()
            cache_label, sched_cache_ctrl = (cal.label, None) if ok else (None, None)
            if not ok:
                log("Calibrated step skipping unavailable for this model; running without step skipping.")
            if cache_label:
                step_cal_ctrls.append(cal)
        else:
            cache_label, sched_cache_ctrl = enable_step_cache(
                pipe,
                tr_denoiser,
                args.cache,
                args.cache_threshold,
                diffusers_mod,
                torch_mod,
                schedule_aware=schedule_aware_enabled,
                total_steps=run_steps,
            )
        if args.cache == "fbc" and getattr(args, "cache_extrapolate", 0.0) > 0 and tr_denoiser is not None:
            xc = ExtrapolatedFBC(torch_mod, tr_denoiser, args.cache_extrapolate)
            if xc.install():
                extrap_ctrls.append(xc)
                cache_label = f"{cache_label}+extrapolate({args.cache_extrapolate})"
                log("BETA: --cache-extrapolate is experimental; on a T4 it was not faster and drifted further from the original.")

        if mode == "ecto" and denoiser is not None and getattr(args, "nag", "off") == "on":
            if float(args.guidance_scale or 0) > 1.0:
                log("NAG skipped: it is for guidance-1 (few-step) runs; this run uses CFG.")
            else:
                nag_ctrl = NAGController(pipe, denoiser, torch_mod, args)
                if nag_ctrl.install():
                    log(f"NAG on: {len(nag_ctrl.procs)} cross-attention layers, scale {args.nag_scale}, "
                        f"tau {args.nag_tau}, alpha {args.nag_alpha}")
                else:
                    nag_ctrl = None

        # Install motion-gated FFN skipping before compiling/wrapping outer forward loops.
        if denoiser is not None and args.motion_merge != "off":
            motion_ctrl = MotionGatedFFNController(torch_mod, denoiser, args.motion_merge, throttle)
            if not motion_ctrl.install():
                motion_ctrl = None

        # Compile pure denoiser math BEFORE DualDeviceCFG / LateCfgCacheWrapper / AsymmetricCfgWrapper
        # so Python step-cache wrappers stay outside CUDA Graph / Dynamo graphs (no graph breaks).
        compile_target = args.compile
        if compile_target == "auto":
            compile_target = (
                "reduce-overhead"
                if (device == "cuda" and hw["cc"][0] >= 8 and plan in ("none", "resident") and motion_ctrl is None and seq_split_ctrl is None and model_parallel is None)
                else "off"
            )
        if regional_compiled:
            compile_label = f"{regional_mode}/per-block({regional_compiled})"
        elif denoiser is not None and compile_target != "off":
            try:
                denoiser.forward = torch_mod.compile(denoiser.forward, mode=compile_target)
                compile_label = compile_target
            except Exception as exc:
                log(f"torch.compile('{compile_target}') skipped: {exc}")

        if motion_ctrl is not None and denoiser is not None:
            MotionStepTracker(denoiser, motion_ctrl).install()

        if dual is not None:
            if getattr(args, "kv_cache", "auto") != "off":
                StaticCrossAttnKVCache(dual.replica).install()
            if getattr(args, "rope_cache", "auto") != "off":
                StaticRoPECache(dual.replica).install()
            if regional_compiled:
                # Same per-block compile on the GPU-2 replica (before its cache hooks wrap the blocks).
                rep_compiled = compile_blocks_regional(torch_mod, dual.replica, regional_mode)
                if rep_compiled:
                    compile_label = f"{compile_label}+gpu2({rep_compiled})"
            if cache_label and step_cal_ctrls:
                cal_r = CalibratedStepCache(torch_mod, dual.replica, step_cal_ctrls[0].model_key, args.cache_threshold,
                                            run_steps, step_cal_ctrls[0].calibrate)
                if cal_r.install():
                    cal_r.samples_disabled = True
                    step_cal_ctrls.append(cal_r)
            elif cache_label:
                enable_step_cache(
                    pipe,
                    dual.replica,
                    args.cache,
                    args.cache_threshold,
                    diffusers_mod,
                    torch_mod,
                    schedule_aware=schedule_aware_enabled,
                    total_steps=run_steps,
                )
                if extrap_ctrls:
                    xr = ExtrapolatedFBC(torch_mod, dual.replica, args.cache_extrapolate)
                    if xr.install():
                        extrap_ctrls.append(xr)
            else:
                dual.use_cache_context = False
            if motion_ctrl is not None:
                rep_motion = MotionGatedFFNController(torch_mod, dual.replica, args.motion_merge, throttle)
                if rep_motion.install():
                    MotionStepTracker(dual.replica, rep_motion).install()
                    motion_ctrl.replica_ctrl = rep_motion
            dual.install(tr_denoiser)
        else:
            if denoiser is not None and args.asymmetric_cfg != "off":
                asym_wrapper = AsymmetricCfgWrapper(denoiser, args.asymmetric_cfg)
                asym_wrapper.install()
            if denoiser is not None and args.cfg_cache != "off":
                cfg_wrapper = LateCfgCacheWrapper(torch_mod, denoiser, run_steps, args.cfg_cache, throttle)
                cfg_wrapper.install()

        split_vae_handle = install_split_vae_decode(pipe, args, hw, torch_mod)
        vae_mod = getattr(pipe, "vae", None)
        orig_vae_decode = getattr(vae_mod, "decode", None) if vae_mod is not None else None
        if orig_vae_decode is not None and device == "cuda":
            def guarded_vae_decode(*a, **kw):
                if motion_ctrl is not None:
                    motion_ctrl.clear()
                if cfg_wrapper is not None:
                    cfg_wrapper.cached_uncond = None
                    cfg_wrapper.cached_batch_half = None
                if split_vae_handle is not None and dual is not None and dual.device2.type == "cuda":
                    free_g1 = torch_mod.cuda.mem_get_info(dual.device2.index or 0)[0] / GB
                    if free_g1 < 5.5 and dual.replica is not None:
                        dual.replica.to("cpu")
                        dual.neg_dev2 = None
                        with torch_mod.cuda.device(dual.device2):
                            torch_mod.cuda.empty_cache()
                torch_mod.cuda.empty_cache()
                parked = False
                if plan in ("none", "resident"):
                    free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
                    if free_gb < 5.5:
                        _move_attrs(pipe, DENOISER_ATTRS, "cpu")
                        torch_mod.cuda.empty_cache()
                        parked = True
                try:
                    return orig_vae_decode(*a, **kw)
                finally:
                    if parked:
                        _move_attrs(pipe, DENOISER_ATTRS, device)

            vae_mod.decode = guarded_vae_decode
    load_s = time.perf_counter() - t_load0

    params = inspect.signature(pipe.__call__).parameters
    gen_device = "cpu" if device in ("cpu", "mps") else device
    call_kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": run_steps,
        "generator": torch_mod.Generator(device=gen_device).manual_seed(args.seed),
    }
    if is_video and frames > 0:
        call_kwargs["num_frames"] = frames
    if height > 0 and "height" in params:
        call_kwargs["height"] = height
    if width > 0 and "width" in params:
        call_kwargs["width"] = width
    if args.guidance_scale > 0 and "guidance_scale" in params:
        call_kwargs["guidance_scale"] = args.guidance_scale
    if args.negative_prompt and "negative_prompt" in params:
        call_kwargs["negative_prompt"] = args.negative_prompt
    fps = args.fps if args.fps > 0 else (spec["fps"] if spec else 8)
    if spec and spec.get("frame_rate_kwarg") and "frame_rate" in params:
        call_kwargs["frame_rate"] = fps
    input_image = None
    if getattr(args, "image", ""):
        input_image = fit_image(load_rgb_image(args.image, pil_image_mod), width, height, pil_image_mod)
        set_conditioning(pipe, call_kwargs, [input_image], frames, width, height, pil_image_mod)
        log(f"Image-to-video: conditioning on {args.image} ({type(pipe).__name__}).")
    extend_chunks = int(getattr(args, "extend", 0) or 0)
    continue_src, continue_kept, vace_paste = None, 0, None
    if getattr(args, "continue_video", ""):
        if type(pipe).__name__ != "WanVACEPipeline":
            raise SystemExit("[ecto video] --continue-video needs the VACE model (--preset vace).")
        continue_src = read_video_rgb(args.continue_video, width, height, 100000, np_mod)
        tail = [pil_image_mod.fromarray(f) for f in continue_src[-max(1, (frames - 1) // 4):]]
        continue_kept = set_conditioning(pipe, call_kwargs, tail, frames, width, height, pil_image_mod)
        log(f"Continue: {Path(args.continue_video).name} ({len(continue_src)} frames) + about {frames - continue_kept} new frames.")
    if getattr(args, "vace_video", ""):
        if type(pipe).__name__ != "WanVACEPipeline":
            raise SystemExit("[ecto video] --vace-video needs the VACE model (--preset vace).")
        src = read_video_rgb(args.vace_video, width, height, frames, np_mod)
        if src.shape[0] < frames:
            src = np_mod.concatenate([src, np_mod.repeat(src[-1:], frames - src.shape[0], axis=0)])
        bx, by, bw, bh = parse_vace_box(getattr(args, "vace_box", "") or "0,0,1,1")
        x0, y0 = int(bx * width), int(by * height)
        x1, y1 = max(x0 + 1, int((bx + bw) * width)), max(y0 + 1, int((by + bh) * height))
        masked = src.copy()
        masked[:, y0:y1, x0:x1] = 127  # VACE reads grey as "fill this in"
        m = np_mod.zeros((height, width), np_mod.uint8)
        m[y0:y1, x0:x1] = 255
        mask_img = pil_image_mod.fromarray(m, "L")
        call_kwargs["video"] = [pil_image_mod.fromarray(f) for f in masked]
        call_kwargs["mask"] = [mask_img] * frames
        # Afterwards everything outside the box is pasted back from the original, with a soft edge.
        from PIL import ImageFilter as _IF

        feather = max(2, min(width, height) // 40)
        soft = np_mod.asarray(mask_img.filter(_IF.GaussianBlur(feather)), dtype=np_mod.float32)[..., None] / 255.0
        vace_paste = (src, soft)
        log(f"Edit area: x {x0}-{x1}, y {y0}-{y1} of {width}x{height}, {frames} frames.")

    adaptive_prec = mode == "ecto" and args.adaptive_precision == "auto"
    timer = StageTimer(
        torch_mod, device, sync_steps=args.sync_steps,
        total_steps=run_steps, adaptive_precision=adaptive_prec, throttle=throttle,
    )
    state = {}
    timer.wrap(pipe, "encode_prompt", "text_encode_s")
    if getattr(pipe, "vae", None) is not None and device == "cuda" and plan in ("none", "resident"):
        # The prompt is encoded by now: the text encoder (6+ GB) leaves the GPU so decoding a long clip fits.
        _dec_before_park = pipe.vae.decode

        def _decode_parked(*a, **kw):
            park_text_encoders(pipe, torch_mod)
            return _dec_before_park(*a, **kw)

        pipe.vae.decode = _decode_parked
    if getattr(pipe, "vae", None) is not None:
        timer.wrap(pipe.vae, "decode", "vae_decode_s")
        if SERVE_STATE["active"]:
            _timed_decode = pipe.vae.decode

            def _decode_with_event(*a, **kw):
                if serve_cancel_requested():
                    raise _JobCancelled()  # stopped mid-steps: don't spend time decoding a clip nobody wants
                serve_event("stage", stage="decoding")
                return _timed_decode(*a, **kw)

            pipe.vae.decode = _decode_with_event
    lat_box, lat_restore = None, None
    if mode == "ecto" and getattr(args, "save_latents", False) and getattr(pipe, "vae", None) is not None:
        lat_box, lat_restore = [], pipe.vae.decode

        def _decode_keep(z, *a, **kw):
            lat_box.append(z.detach().to("cpu", copy=True))  # un-normalized latents, as every decoder takes them
            return lat_restore(z, *a, **kw)

        pipe.vae.decode = _decode_keep
    timer.cfg_steps = max(0, int(getattr(args, "cfg_steps", 0) or 0))
    if timer.cfg_steps and not (args.guidance_scale > 1.0 and "callback_on_step_end" in params):
        timer.cfg_steps = 0
    if "callback_on_step_end" in params:
        call_kwargs["callback_on_step_end"] = timer.step_callback(state)
    # Installed after any scheduler swap so step boundaries are tracked without GPU syncs.
    StepClock.install(pipe)

    if mode == "ecto":
        log(
            f"Plan: family={family or 'generic'} | {type(pipe).__name__} | dtype={str(dtype).replace('torch.', '')} "
            f"({dtype_reason}) | memory={plan} | components={sizes} | cache={cache_label or 'off'}"
            f"{' | prompt_cache=on' if prompt_cache_ctrl else ''}"
            f"{' | kv_cache=on' if kv_cache_ctrl else ''}"
            f"{' | rope_cache=on' if rope_cache_ctrl else ''}"
            f"{' | fast_shards=on' if fast_shards_enabled else ''}"
            f"{' | lora=' + lora_label if lora_label else ''}"
            f"{' | scheduler=' + sched_label if sched_label else ''}"
            f"{' | motion_merge=' + args.motion_merge if motion_ctrl else ''}"
            f"{' | asym_cfg=' + args.asymmetric_cfg if asym_wrapper else ''}"
            f"{' | cfg_cache=' + args.cfg_cache if cfg_wrapper else ''}"
            f"{' | auto_throttle=on' if args.auto_throttle else ''}"
            f"{' | quant=' + quant_label if quant_label else ''}"
            f"{' | compile=' + compile_label if compile_label else ''}"
        )
        if max_mode:
            log(
                f"Max mode: guidance on {'2 devices (' + str(dual.device2) + ' replica)' if dual else '1 device'}"
                f"{' | model_parallel=' + str(model_parallel.dev1) + f' ({model_parallel.end_idx - model_parallel.split_idx}/{len(model_parallel.blocks)} blocks)' if model_parallel else ''}"
                f"{' | seq_parallel=' + str(seq_split_ctrl.dev2) if seq_split_ctrl else ''}"
                f"{' | split_vae=' + split_vae_handle['stats']['device2'] if split_vae_handle else ''}, "
                f"{torch_mod.get_num_threads()} CPU threads, VRAM reserve {min(args.reserve_gb, 2.0)} GB"
            )
        log(f"Shape: {frames if is_video else 1} frames @ {width or 'default'}x{height or 'default'}, {fps} fps, {run_steps} steps")
        if shape_note:
            log(f"Adjusted to valid sizes: {shape_note}")

    # #3 sparse attention / #7 head pruning: video self-attention routed through Ecto's controllers.
    sparse_ctrl = pruner = None
    attn_hook_handles = []
    if mode == "ecto" and denoiser is not None:
        if getattr(args, "sparse_attn", "off") != "off":
            tc = int(getattr(pipe, "vae_scale_factor_temporal", 4) or 4)
            latent_frames = (frames - 1) // tc + 1 if is_video and frames > 0 else 0
            dense = getattr(args, "sparse_dense_steps", -1)
            dense = max(1, round(0.1 * run_steps)) if dense is None or dense < 0 else int(dense)
            dense = min(dense, max(0, run_steps - 1))
            sparse_ctrl = SparseAttention(torch_mod, window=int(args.sparse_window), anchor_frames=int(args.sparse_anchor),
                                          mode=args.sparse_attn, dense_steps=dense, keep_mass=float(args.sparse_keep),
                                          latent_frames=latent_frames)
            log(f"Sparse attention: {args.sparse_attn}, +-{args.sparse_window} latent frames + {args.sparse_anchor} anchor, "
                f"first {dense} step(s) dense, {latent_frames} latent frames.")
        if float(getattr(args, "prune_heads", 0) or 0) > 0:
            pruner = HeadPruner(torch_mod, denoiser, float(args.prune_heads))
            log(f"Head pruning: skipping {pruner.pruned} of {getattr(pruner, 'total', 0)} self-attention heads (lowest weight importance).")
        ctrls = [c for c in (sparse_ctrl, pruner) if c is not None]
        if ctrls:
            attn_hook_handles += install_block_layer_hooks(denoiser, ctrls)
            if dual is not None:
                attn_hook_handles += install_block_layer_hooks(dual.replica, ctrls)

    step_profiler = None
    if mode == "ecto" and getattr(args, "profile", False):
        step_profiler = StepProfiler(torch_mod, pipe, device, start_step=min(3, max(1, run_steps - 2)),
                                     active=max(1, min(3, run_steps - 2)))
        if not step_profiler.install():
            step_profiler = None
    log(f"Stage 3/3: Running inference ({_mem_debug_str(torch_mod)})")
    serve_event("stage", stage="generating")
    if device == "cuda":
        for dev_idx in range(max(1, torch_mod.cuda.device_count())):
            torch_mod.cuda.reset_peak_memory_stats(dev_idx)
    timer.sync()
    t_gen0 = time.perf_counter()
    attn_ctx = fast_attention_context(torch_mod, hw, args.attn) if mode == "ecto" else nullcontext("baseline")
    phase_info = {}
    try:
        phased = mode == "ecto" and (int(getattr(args, "coarse_steps", 0) or 0) > 0 or int(getattr(args, "refine_steps", 0) or 0) > 0)
        if phased and extend_chunks > 0:
            raise SystemExit("[ecto video] --coarse-steps / --refine-steps can't be combined with --extend yet.")
        with torch_mod.inference_mode(), attn_ctx as active_attn, ecto_attention_patch(torch_mod, sparse_ctrl, pruner):
            multi_call = extend_chunks > 0 or phased or (mode == "ecto" and int(getattr(args, "drafts", 1) or 1) > 1)
            if multi_call and getattr(pipe, "encode_prompt", None) is not None:
                # Same prompt for every chunk: encode once. (Low-VRAM paths free the text encoder after
                # the first encode, so a second encode would find it gone.)
                _orig_encode, _memo = pipe.encode_prompt, {}

                need_cfg = phased and float(getattr(args, "refine_guidance", 0) or 0) > 1.0 and int(getattr(args, "refine_steps", 0) or 0) > 0

                def _encode_once(*a, **kw):
                    if "out" not in _memo:
                        if need_cfg and "do_classifier_free_guidance" in kw:
                            kw["do_classifier_free_guidance"] = True  # refine needs the negative prompt too
                        _memo["out"] = _orig_encode(*a, **kw)
                    return _memo["out"]

                pipe.encode_prompt = _encode_once
                restore_encode = _orig_encode
            else:
                restore_encode = None
            def call_pipe(kw):
                if sparse_ctrl is not None:
                    sparse_ctrl.base = StepClock.value  # sparse/dense steps count from this generation's start
                return pipe(**kw)

            def reset_caches():
                for d in (tr_denoiser, getattr(dual, "replica", None) if dual is not None else None):
                    fn = getattr(d, "_reset_stateful_cache", None)
                    if fn is not None:
                        try:
                            fn()
                        except Exception:
                            pass
                for cal in step_cal_ctrls:
                    cal.states, cal._base, cal._step = {}, None, None

            draft_resume, draft_k = None, 0
            if mode == "ecto" and int(getattr(args, "drafts", 1) or 1) > 1 and extend_chunks == 0:
                best_seed, draft_resume, draft_k = pick_best_draft(call_pipe, pipe, call_kwargs, args, torch_mod,
                                                                   gen_device, reset_caches, phase_info)
                call_kwargs["generator"] = torch_mod.Generator(device=gen_device).manual_seed(best_seed)
            if phased and int(getattr(args, "refine_steps", 0) or 0) > 0:
                result = run_draft_and_refine(call_pipe, pipe, call_kwargs, args, torch_mod, diffusers_mod,
                                              spec["res_mult"] if spec else 16, gen_device, reset_caches, base_weights, phase_info)
            elif phased:
                result = run_coarse_to_fine(call_pipe, pipe, call_kwargs, args, torch_mod, spec["res_mult"] if spec else 16,
                                            gen_device, reset_caches, phase_info)
            elif mode == "ecto" and getattr(args, "init_video", ""):
                result = run_from_init_video(call_pipe, pipe, call_kwargs, args, torch_mod, gen_device, phase_info, np_mod)
            elif draft_resume is not None:
                undo_start = _start_schedule_at(pipe.scheduler, draft_k)
                try:
                    result = call_pipe(dict(call_kwargs, latents=draft_resume))
                finally:
                    undo_start()
            else:
                result = call_pipe(call_kwargs)
            if vace_paste is not None:
                gen = frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
                orig, alpha = vace_paste
                out = [(orig[i].astype(np_mod.float32) * (1 - alpha) + g.astype(np_mod.float32) * alpha).round().astype(np_mod.uint8)
                       for i, g in enumerate(gen[: len(orig)])]
                result = SimpleNamespace(frames=[out])
            if continue_src is not None:
                new = frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
                joined = [f for f in continue_src] + new[continue_kept:]
                log(f"Continue: joined {len(continue_src)} + {len(new) - continue_kept} frames = {len(joined)}.")
                result = SimpleNamespace(frames=[joined])
            if extend_chunks > 0:
                # Continue the clip chunk by chunk from its own last frames (long video).
                all_frames = frames_to_uint8_list(_result_frames(result), np_mod, pil_image_mod)
                for chunk in range(1, extend_chunks + 1):
                    serve_event("stage", stage=f"extending {chunk}/{extend_chunks}")
                    tail = [pil_image_mod.fromarray(f) for f in all_frames[-max(1, (frames - 1) // 4):]]
                    for k in ("image", "video", "mask"):
                        call_kwargs.pop(k, None)
                    kept = set_conditioning(pipe, call_kwargs, tail, frames, width, height, pil_image_mod)
                    call_kwargs["generator"] = torch_mod.Generator(device=gen_device).manual_seed(args.seed + chunk)
                    nxt = frames_to_uint8_list(_result_frames(call_pipe(call_kwargs)), np_mod, pil_image_mod)
                    all_frames.extend(nxt[kept:])  # the first `kept` frames repeat the conditioning frames
                    log(f"Extended chunk {chunk}/{extend_chunks}: {len(all_frames)} frames so far.")
                result = SimpleNamespace(frames=[all_frames])
    except Exception as exc:
        log(f"Stage 3/3 FAILED after {time.perf_counter() - t_gen0:.1f}s: {exc!r} ({_mem_debug_str(torch_mod)})")
        raise
    finally:
        timer.restore()
        if lat_restore is not None:
            pipe.vae.decode = lat_restore
        for h in attn_hook_handles:
            h.remove()
        if locals().get("restore_encode") is not None:
            pipe.encode_prompt = restore_encode
    timer.sync()
    gen_s = time.perf_counter() - t_gen0
    log(f"Stage 3/3 complete in {gen_s:.1f}s ({_mem_debug_str(torch_mod)})")
    for cal in step_cal_ctrls:
        cal.finish()
    profile_result = step_profiler.finish() if step_profiler is not None else None
    if step_cal_ctrls and not step_cal_ctrls[0].calibrate:
        st0 = step_cal_ctrls[0].stats()
        log(f"Calibrated skip: reused {st0['skipped_block_passes']} of "
            f"{st0['skipped_block_passes'] + st0['computed_block_passes']} model passes.")

    if "non_finite_step" in state:
        raise SystemExit(
            f"[ecto video] Latents became NaN/Inf at step {state['non_finite_step']} with "
            f"{str(dtype).replace('torch.', '')}. Retry with --precision fp32 (slower) or a bf16-native GPU."
        )

    if device == "cuda":
        peak_vram_per_gpu_mb = [
            round(torch_mod.cuda.max_memory_allocated(dev_idx) / (1024**2), 1)
            for dev_idx in range(max(1, torch_mod.cuda.device_count()))
        ]
        peak_vram_mb = max(peak_vram_per_gpu_mb)
    else:
        peak_vram_per_gpu_mb = []
        peak_vram_mb = 0.0
    raw_frames = getattr(result, "frames", None)
    if raw_frames is None:
        raw_frames = getattr(result, "images", None)
    if raw_frames is None:
        raw_frames = result[0]
    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)
    upscale_info = None
    if up_factor > 1 and frames_u8:
        t_up0 = time.perf_counter()
        gen_hw = (width, height)
        frames_u8, up_method = upscale_frames(frames_u8, out_h, out_w, args.upscaler, torch_mod, np_mod, pil_image_mod, device)
        if device == "cuda":
            torch_mod.cuda.synchronize()
        upscale_s = time.perf_counter() - t_up0
        gen_s += upscale_s  # the finished video includes the upscale
        height, width = out_h, out_w
        upscale_info = {"factor": up_factor, "method": up_method, "generated": f"{gen_hw[0]}x{gen_hw[1]}", "upscale_s": round(upscale_s, 2)}

    post_info = None
    quality_info = None
    if mode == "ecto" and frames_u8 and getattr(args, "quality_check", "on") != "off":
        try:
            quality_info = quality_report(frames_u8, np_mod)
            if getattr(args, "judge", "off") == "final":
                pick = [frames_u8[0], frames_u8[len(frames_u8) // 2], frames_u8[-1]]
                jd = Judge(torch_mod, getattr(args, "draft_judge", "") or DEFAULT_JUDGE, getattr(args, "local_files_only", False))
                quality_info["judge"] = jd.judge(pick, args.prompt, unwanted_concepts(getattr(args, "negative_prompt", "")))
                jd.close()
                j = quality_info["judge"]
                if j.get("unwanted_what") and j["unwanted"] >= 0.5:
                    quality_info["warnings"].append(f"'{j['unwanted_what']}' appears although it was not wanted ({j['unwanted']:.2f})")
            q = quality_info
            log(f"Quality check: sharpness {q['sharpness']}, burnt/crushed {q['clipped_pct']}%, saturation {q['saturation']}, "
                f"motion {q['motion']}" + (f", prompt match {q['judge']['match']:.3f}" if "judge" in q else ""))
            for w in q["warnings"]:
                log(f"Quality warning: {w}")
            q["fixes"] = quality_fixes(q)
        except Exception as exc:
            log(f"Quality check skipped ({str(exc).splitlines()[0][:120]})")
    if mode == "ecto" and frames_u8 and (int(getattr(args, "interpolate", 1) or 1) > 1 or getattr(args, "grain", 0) > 0 or getattr(args, "sharpen", 0) > 0):
        t_pp0 = time.perf_counter()
        frames_u8, interp_used = interpolate_frames(frames_u8, int(args.interpolate), args.interpolator, np_mod)
        if interp_used and not getattr(args, "_frame_traded", False):
            fps = fps * int(args.interpolate)  # (frame trade keeps the fps: the in-betweens restore the length)
        frames_u8 = finish_frames(frames_u8, float(args.grain), float(args.sharpen), np_mod, pil_image_mod, seed=args.seed)
        pp_s = time.perf_counter() - t_pp0
        gen_s += pp_s
        post_info = {"interpolate": int(args.interpolate) if interp_used else 1, "interpolator": interp_used,
                     "grain": args.grain, "sharpen": args.sharpen, "seconds": round(pp_s, 2), "fps": fps}

    base_out = Path(args.output)
    out_file = str(base_out.with_name(f"baseline_{base_out.name}")) if mode == "baseline" else str(base_out)
    t_exp0 = time.perf_counter()
    serve_event("stage", stage="saving")
    saved_path = write_video(frames_u8, out_file, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
    export_s = time.perf_counter() - t_exp0
    latents_path = None
    if lat_box:
        if len(lat_box) == 1:
            latents_path = save_clip_latents(lat_box[0], saved_path, args, family, fps, torch_mod)
            log(f"Latents saved for Sharpen: {latents_path}")
        else:
            log(f"Latents not saved: this clip was decoded in {len(lat_box)} parts (extend).")
    audio_info = None
    if mode == "ecto" and getattr(args, "audio", "off") == "mmaudio" and is_video:
        serve_event("stage", stage="audio")
        audio_info = add_audio_mmaudio(saved_path, args.audio_prompt or args.prompt, len(frames_u8) / max(1, fps))
        if audio_info.get("seconds"):
            gen_s += audio_info["seconds"]

    step_ms = []
    if timer.step_marks:
        # The first step is timed from the end of text encoding, so one-time warm-up costs show up there.
        t_first = timer.ends.get("text_encode_s")
        marks = ([t_first] if t_first is not None and t_first < timer.step_marks[0] else []) + timer.step_marks
        step_ms = [round((b - a) * 1000.0, 1) for a, b in zip(marks, marks[1:])]
        if len(step_ms) >= 2 and len(step_ms) <= 64:
            rest = sorted(step_ms[1:])[len(step_ms[1:]) // 2]
            note = (f" -> step 1 is {step_ms[0] / max(rest, 1.0):.1f}x a normal step: one-time warm-up"
                    if step_ms[0] > 2.0 * rest else "")
            log(f"Step times (s): {', '.join(f'{x / 1000:.1f}' for x in step_ms)}{note}")
    encode_s = timer.totals.get("text_encode_s", 0.0)
    decode_s = timer.totals.get("vae_decode_s", 0.0)
    denoise_s = max(0.0, gen_s - encode_s - decode_s)

    pipe_name = type(pipe).__name__
    dual_stats = dict(dual.stats) if dual is not None else None
    model_parallel_stats = model_parallel.stats() if model_parallel is not None else None
    seq_split_stats = seq_split_ctrl.stats() if seq_split_ctrl is not None else None
    prefetch_obj = getattr(pipe, "_ecto_prefetcher", None)
    prefetch_stats = prefetch_obj.stats() if prefetch_obj is not None else None
    prompt_cache_stats = prompt_cache_ctrl.stats() if prompt_cache_ctrl is not None else None
    kv_cache_stats = kv_cache_ctrl.stats() if kv_cache_ctrl is not None else None
    rope_cache_stats = rope_cache_ctrl.stats() if rope_cache_ctrl is not None else None
    sched_cache_stats = sched_cache_ctrl.stats() if sched_cache_ctrl is not None else None
    cfg_skipped = cfg_wrapper.skipped_uncond if cfg_wrapper is not None else 0
    asym_calls = asym_wrapper.shallow_uncond_calls if asym_wrapper is not None else 0
    motion_stats = motion_ctrl.stats() if motion_ctrl is not None else None
    split_vae_stats = dict(split_vae_handle["stats"]) if split_vae_handle is not None else None
    if seq_split_ctrl is not None:
        del seq_split_ctrl
    if dual is not None:
        dual.close()
        del dual
    del pipe
    if device == "cuda":
        torch_mod.cuda.empty_cache()

    return {
        "mode": mode,
        "pipeline": pipe_name,
        "family": family,
        "dtype": str(dtype).replace("torch.", ""),
        "memory_plan": plan,
        "prefetch": prefetch_stats,
        "prompt_cache": prompt_cache_stats,
        "kv_cache": kv_cache_stats,
        "nag": nag_ctrl.stats() if nag_ctrl is not None else None,
        "rope_cache": rope_cache_stats,
        "schedule_cache": sched_cache_stats,
        "fast_shards": fast_shards_enabled,
        "multi_cuda_contexts": len(initialized_cuda),
        "lora": lora_label,
        "scheduler": sched_label,
        "attn": active_attn,
        "cache": cache_label,
        "step_skip": step_cal_ctrls[0].stats() if step_cal_ctrls else None,
        "profile": profile_result,
        "phases": phase_info or None,
        "sparse_attn": sparse_ctrl.stats() if sparse_ctrl is not None else None,
        "head_pruning": pruner.stats() if pruner is not None else None,
        "cfg_cache": args.cfg_cache if cfg_wrapper else "off",
        "cfg_skipped": cfg_skipped,
        "cfg_steps": state.get("cfg_cut_at"),
        "text_encoder": te_int8_label,
        "vram_limit_gb": getattr(args, "vram_limit", 0.0) or None,
        "upscale": upscale_info,
        "post": post_info,
        "quality": quality_info,
        "audio": audio_info,
        "cache_predicted_steps": sum(x.predicted for x in extrap_ctrls) if extrap_ctrls else None,
        "asymmetric_cfg": args.asymmetric_cfg if asym_wrapper else "off",
        "asymmetric_uncond_calls": asym_calls,
        "motion_merge": motion_stats,
        "auto_throttle": throttle.summary() if args.auto_throttle else None,
        "adaptive_precision": adaptive_prec,
        "model_parallel": model_parallel_stats,
        "sequence_parallel": seq_split_stats,
        "split_vae": split_vae_stats,
        "vae": vae_label,
        "quantize": quant_label,
            "storage": storage_label,
        "compile": compile_label,
        "components_gb": sizes,
        "is_video": is_video,
        "frames": len(frames_u8),
        "width": int(frames_u8[0].shape[1]) if frames_u8 else 0,
        "height": int(frames_u8[0].shape[0]) if frames_u8 else 0,
        "fps": fps,
        "steps": run_steps,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "text_encode_s": round(encode_s, 2),
        "denoise_s": round(denoise_s, 2),
        "vae_decode_s": round(decode_s, 2),
        "export_s": round(export_s, 2),
        "step_ms": step_ms,
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_per_gpu_mb": peak_vram_per_gpu_mb,
        "active_gpus": 2 if (dual_stats is not None or model_parallel_stats is not None or seq_split_stats is not None or split_vae_stats is not None) else (1 if device == "cuda" else 0),
        "run_mode": args.mode if mode == "ecto" else "baseline",
        "dual_device": dual_stats,
        "motion_score": compute_motion_score(frames_u8, np_mod),
        "saved_path": saved_path,
        "latents_path": latents_path,
        "_frames_u8": frames_u8,
    }


def public(res):
    return {k: v for k, v in res.items() if not k.startswith("_")}


def build_parser():
    p = argparse.ArgumentParser(description="Ecto video runtime")
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--init-video", default="",
                   help="Warm start: re-noise this clip and run only the remaining steps with the new prompt (chat edits)")
    p.add_argument("--init-strength", type=float, default=0.6,
                   help="Noise level to restart from (0-1): lower keeps more of the init clip")
    p.add_argument("--frame-trade", action="store_true",
                   help="Generate about half the frames (about 1/4 of the attention cost) and fill in every other frame (--interpolator) at the same length and fps")
    p.add_argument("--drafts", type=int, default=1,
                   help="Best-of-N: render N seeds, score each against the prompt with CLIP, keep the best (N extra denoises)")
    p.add_argument("--draft-judge", default="", help=f"Judge model for --drafts (SigLIP or CLIP; default {DEFAULT_JUDGE})")
    p.add_argument("--save-latents", action="store_true",
                   help="Also save the clip's latents (<output>.latents.pt) so --decode-latents can sharpen it later")
    p.add_argument("--decode-latents", default="",
                   help="Sharpen: decode a saved .latents.pt with --vae full|light|tiny into --output; no new render")
    p.add_argument("--quality-check", choices=["on", "off"], default="on",
                   help="Model-free checks on the finished frames (sharpness, burnt pixels, saturation, jumps)")
    p.add_argument("--judge", choices=["off", "final"], default="off",
                   help="final: also score the finished clip against the prompt and unwanted concepts (SigLIP)")
    p.add_argument("--draft-steps", type=int, default=0,
                   help="Steps each draft runs before it is judged (0 = about 10%% of the steps, 1-3)")
    p.add_argument("--nag", choices=["off", "on"], default="off",
                   help="Normalized Attention Guidance: negative prompts for few-step runs (guidance 1) at ~+12%%/step")
    p.add_argument("--nag-scale", type=float, default=5.0, help="NAG extrapolation (1 = off)")
    p.add_argument("--nag-tau", type=float, default=2.5, help="NAG cap on the per-token L1 ratio")
    p.add_argument("--nag-alpha", type=float, default=0.25, help="NAG blend with the plain positive output")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=0, help="0 = family default")
    p.add_argument("--fps", type=int, default=0, help="0 = model's native fps")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--doctor", action="store_true", help="Measure this PC and write ~/.ecto/profile.json, then exit")
    p.add_argument("--size", default="", help="360p | 480p | 540p | 720p | 1080p (keeps the model's aspect; 1080p upscales x2)")
    p.add_argument("--seconds", type=float, default=0.0, help="Clip length; sets --frames from the model's fps")
    p.add_argument("--guidance-scale", type=float, default=0.0, help="0 = model default")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p.add_argument("--baseline-precision", choices=["same", "fp32", "fp16", "bf16"], default="same")
    p.add_argument("--offload", choices=["auto", "none", "resident", "prefetch", "model", "group", "sequential"], default="auto")
    p.add_argument("--reserve-gb", type=float, default=3.0, help="VRAM kept free for activations and decode")
    p.add_argument("--attn", choices=["auto", "sdpa", "sage", "fa-turing", "radial"], default="auto",
                   help="Attention backend (auto tries SageAttention INT8 on CUDA then PyTorch SDPA)")
    p.add_argument("--cache", choices=["fbc", "calibrated", "calibrate", "taylorseer", "pab", "off"], default="fbc",
                   help="Step skipping: fbc (default); calibrated = per-model calibrated skip rule (first run "
                        "calibrates); calibrate = force a calibration run (computes every step)")
    p.add_argument("--cache-threshold", type=float, default=0.15,
                   help="FBC skip threshold; 0.15 measured 99.2%% SSIM at 2.27x on T4 (0.20: 97.7%%, 2.76x)")
    p.add_argument("--text-encoder", choices=["auto", "fp16", "int8"], default="auto",
                   help="int8 = weight-only int8 UMT5 (half the memory, cached after first use); auto = int8 below 12.5 GB VRAM or 16 GB RAM")
    p.add_argument("--vram-limit", type=float, default=0.0,
                   help="Pretend the GPU has only this many GB (tests low-VRAM tiers on a big GPU)")
    p.add_argument("--image", default="", help="Input image (path or URL) for image-to-video: becomes the first frame")
    p.add_argument("--trim-video", default="", help="Cut or re-time this video (no AI step): see --trim and --speed")
    p.add_argument("--trim", default="", help="Keep from START to END seconds, e.g. 0.5,2.0 (with --trim-video)")
    p.add_argument("--speed", type=float, default=1.0, help="Play speed with --trim-video: 0.5 = slow motion, 2 = twice as fast")
    p.add_argument("--continue-video", default="",
                   help="Make a clip longer: generate what happens next after this video (VACE model) and join them")
    p.add_argument("--vace-video", default="", help="Edit this video inside --vace-box (VACE model): add or remove things")
    p.add_argument("--vace-box", default="0.25,0.25,0.5,0.5",
                   help="Area to change, as fractions of the frame: x,y,width,height (default: the middle)")
    p.add_argument("--extend", type=int, default=0,
                   help="Continue the clip N more times from its last frames (long video; needs an image-conditioned model)")
    p.add_argument("--interpolate", type=int, choices=[1, 2, 3, 4], default=1,
                   help="Frame interpolation factor (2 = 16 -> 32 fps): smoother motion")
    p.add_argument("--interpolator", choices=["flow", "blend"], default="flow",
                   help="flow = optical-flow warping (OpenCV DIS); blend = cross-fade")
    p.add_argument("--grain", type=float, default=0.0, help="Film grain 0..1 (hides the over-smooth AI look)")
    p.add_argument("--sharpen", type=float, default=0.0, help="Unsharp mask 0..1")
    p.add_argument("--audio", choices=["off", "mmaudio"], default="off",
                   help="Generate a soundtrack with MMAudio (weights CC-BY-NC 4.0: non-commercial only)")
    p.add_argument("--audio-prompt", default="", help="Sound description (default: the video prompt)")
    p.add_argument("--upscale", type=int, choices=[1, 2, 3, 4], default=1,
                   help="Generate at 1/N width and height, then upscale to the requested size (much faster, softer)")
    p.add_argument("--upscaler", choices=["esrgan", "lanczos"], default="esrgan",
                   help="esrgan = Real-ESRGAN compact (BSD-3, ~5 MB, auto-download); lanczos = plain resize")
    p.add_argument("--cache-extrapolate", type=float, default=0.0,
                   help="BETA, off by default: predict skipped steps from the last two computed ones (0 = off, 1 = full). "
                        "On a T4 it was not faster and drifted further from the original (strict SSIM 62%% vs 80%%)")
    p.add_argument("--cfg-cache", choices=["off", "auto", "aggressive"], default="off",
                   help="Reuse unconditional CFG predictions on late steps for extra speedup")
    p.add_argument("--asymmetric-cfg", choices=["off", "auto", "aggressive"], default="off",
                   help="Skip alternating middle DiT blocks on unconditional CFG pass")
    p.add_argument("--motion-merge", choices=["off", "auto", "aggressive"], default="off",
                   help="Skip FFN MLP computation on temporally static tokens")
    p.add_argument("--auto-throttle", action="store_true",
                   help="Dynamically adjust token/CFG skipping from live latent velocity")
    p.add_argument("--adaptive-precision", choices=["off", "auto"], default="off",
                   help="Use fast reduced accumulation early, strict precision on final sharpening steps")
    p.add_argument("--preset", choices=["off", "draft", "lightning", "lightning4", "fastwan", "vace", "turbo", "fast", "balanced", "quality"], default="off",
                   help="fast = CausVid 8 steps; balanced = CausVid 0.6 + CFG on 3 steps; quality = step skip 0.15 + full VAE (the defaults); fast/balanced use the light VAE")
    p.add_argument("--cfg-steps", type=int, default=0,
                   help="Use CFG only for the first N steps, then one pass per step (0 = every step)")
    p.add_argument("--serve", action="store_true",
                   help="Stay running: read one JSON object of argument overrides per stdin line, keep the text encoder loaded")
    p.add_argument("--vae-precision", choices=["auto", "fp16", "fp32"], default="auto",
                   help="Full-VAE decode precision; auto = fp16 on sm_70+ GPUs with fp32 retry on overflow")
    p.add_argument("--vae", choices=["full", "light", "tiny"], default="full",
                   help="light: LightVAE-Pro decoder (about 2x faster, near-full detail); tiny: TAEW2.1 (~50x faster, softer)")
    p.add_argument("--light-vae-path", default="", help="Local lightvae-pro-wan21-decoder.safetensors (else Hugging Face)")
    p.add_argument("--tiny-vae-path", default="", help="Local taew2_1.safetensors (else ~/.ecto/models/taehv, downloaded once)")
    p.add_argument("--split-vae", choices=["auto", "on", "off"], default="auto",
                   help="Split 3D VAE decoding spatially across 2 GPUs in max mode")
    p.add_argument("--storage-dtype", choices=["auto", "fp16", "off"], default="auto",
                   help="fp16 weight storage with fp32 compute (auto: on for GPUs that compute in fp32)")
    p.add_argument("--dual-dispatch", choices=["async", "thread"], default="thread",
                   help="2-GPU guidance: queue GPU-2 work from the main thread (async) or a worker thread")
    p.add_argument("--parallel-mode", choices=["auto", "single", "data", "cfg", "sequence", "model", "pipeline", "hybrid", "async"], default="auto",
                   help="GPU parallelism: single, data/cfg, sequence-split FFN, pipeline/model sharding, hybrid, or async stagger")
    p.add_argument("--init-multi-cuda", choices=["auto", "on", "off"], default="auto",
                   help="Pre-initialize CUDA contexts across multiple GPUs up front")
    p.add_argument("--prompt-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache normalized text embeddings globally across projects")
    p.add_argument("--kv-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache static cross-attention text K/V projections across denoising steps")
    p.add_argument("--rope-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache static 3D RoPE positional frequencies across steps")
    p.add_argument("--schedule-cache", choices=["auto", "on", "off"], default="auto",
                   help="Use cosine schedule-aware FirstBlockCache thresholds")
    p.add_argument("--fast-shards", choices=["auto", "on", "off"], default="auto",
                   help="Warm safetensors shards in parallel CPU threads and pin offloaded RAM buffers")
    p.add_argument("--local-files-only", action="store_true",
                   help="Load strictly from local snapshot cache without remote Hugging Face checks")
    p.add_argument("--lora", default="",
                   help="LoRA(s), comma-separated: library name (~/.ecto/loras), URL, .safetensors path, repo or repo::file")
    p.add_argument("--lora-scale", default="1.0", help="LoRA strength; comma-separated for several LoRAs (one value = all)")
    p.add_argument("--scheduler", choices=["auto", "unipc", "euler", "lcm", "dpm", "flow-euler"], default="auto",
                   help="Scheduler override; flow-euler = Euler on the few-step distilled sigma grid (see --flow-shift)")
    p.add_argument("--flow-shift", type=float, default=5.0, help="Sigma shift for --scheduler flow-euler")
    p.add_argument("--flow-sigmas", default="",
                   help="Explicit noise levels for --scheduler flow-euler, e.g. 1.0,0.757,0.522 (one per step)")
    p.add_argument("--transformer-weights", default="",
                   help="Replace the denoiser's weights with a distilled checkpoint: file or owner/repo::path.safetensors")
    p.add_argument("--timestep-embedding", choices=["diffusers", "wan"], default="diffusers",
                   help="wan = original-Wan float64 timestep embedding (needed by checkpoints distilled in the Wan code base)")
    p.add_argument("--quantize", choices=["off", "w8a8", "int8", "fp8", "int8-te"], default="off",
                   help="w8a8 = int8 math on tensor cores for the video model (sm_75+, halves its VRAM); "
                        "int8/fp8 = torchao weight-only; int8-te = text encoder")
    p.add_argument("--compile", choices=["off", "auto", "default", "reduce-overhead", "max-autotune"], default="auto",
                   help="torch.compile; auto = per-block compile on sm_70+ with Triton when step skipping is on")
    p.add_argument("--fast-steps", action="store_true")
    p.add_argument("--coarse-steps", type=int, default=0,
                   help="#1 low-res first: run the first N steps at --coarse-scale size, then finish at full size")
    p.add_argument("--coarse-scale", type=float, default=0.5)
    p.add_argument("--refine-steps", type=int, default=0,
                   help="#2 draft and refine: after the (few-step) draft, polish with N steps of the ORIGINAL model")
    p.add_argument("--refine-strength", type=float, default=0.35, help="noise level the refine starts from (0-1)")
    p.add_argument("--refine-guidance", type=float, default=5.0, help="guidance scale for the refine steps")
    p.add_argument("--refine-draft-scale", type=float, default=1.0, help="draft at this fraction of the size (e.g. 0.5)")
    p.add_argument("--sparse-attn", choices=["off", "local", "learned"], default="off",
                   help="#3 sparse self-attention: local = nearby latent frames + anchor; learned = pattern measured once")
    p.add_argument("--sparse-window", type=int, default=1, help="attend to +-N latent frames")
    p.add_argument("--sparse-anchor", type=int, default=1, help="always attend to the first N latent frames")
    p.add_argument("--sparse-dense-steps", type=int, default=-1, help="first steps with full attention (-1 = 10%%)")
    p.add_argument("--sparse-keep", type=float, default=0.9, help="learned: keep key frames holding this share of attention")
    p.add_argument("--prune-heads", type=float, default=0.0,
                   help="#7 skip this fraction of self-attention heads (lowest weight importance; max 0.5)")
    p.add_argument("--profile", action="store_true",
                   help="Profile 3 denoising steps after warm-up: GPU time split into attention / matmul / other / copies")
    p.add_argument("--sync-steps", action="store_true", help="Synchronize CUDA after every step for exact per-step timings")
    p.add_argument("--gpu-target", default="auto")
    p.add_argument("--output", default="ecto_output.mp4")
    p.add_argument("--mode", choices=["auto", "balanced", "max"], default="auto",
                   help="auto: uses max on 2+ CUDA GPUs, balanced on 1 GPU; max: 2-GPU parallelism + VAE split")
    p.add_argument("--parallel-devices", default="", help=argparse.SUPPRESS)
    p.add_argument("--compare", action="store_true", help="also run an uncached baseline and report speed + SSIM/PSNR")
    p.add_argument("--metrics-json", default="", help="write metrics to this file")
    return p


CAUSVID_LORA = "Kijai/WanVideo_comfy::Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
VACE_13B = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
# Measured on a Kaggle T4 (Wan2.1 1.3B, 832x480x33). Times are denoise-only for 1 GPU.
FASTWAN_13B = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers::transformer/diffusion_pytorch_model.safetensors"
STEPBRIDGE_2STEP_LORA = "VisualGenMi/StepBridge-2step-LoRA::smd-wan2.1-1.3b-2step/weights.safetensors"
STEPBRIDGE_4STEP_DMD2 = "VisualGenMi/StepBridge-4step-bridge::dmd2-wan2.1-1.3b-4step/model.safetensors"
NONCOMMERCIAL_PRESETS = {"lightning": "StepBridge (CC BY-NC-SA 4.0 per its repository)",
                         "lightning4": "StepBridge (CC BY-NC-SA 4.0 per its repository)"}

PRESETS = {
    "fast": {  # ~53 s: sharpest and fastest, but a glossy CG look on natural scenes
        "lora": CAUSVID_LORA, "lora_scale": 0.95, "steps": 8, "guidance_scale": 1.0, "cache": "off", "vae": "tiny",
        "text_encoder": "int8",
    },
    "balanced": {  # ~70 s: CausVid at 0.6 + light CFG on the first 3 steps; natural look
        "lora": CAUSVID_LORA, "lora_scale": 0.6, "steps": 8, "guidance_scale": 1.5, "cfg_steps": 3,
        "cache": "off", "vae": "tiny", "text_encoder": "int8",
    },
    # Video editing and continuing (Wan VACE 1.3B) with the CausVid LoRA for 8 steps. Used by Studio's
    # "Longer", "Remove" and "Add" edits; the model is a separate 1.3B download (shares the text encoder).
    "vace": {
        "model": VACE_13B, "lora": CAUSVID_LORA, "lora_scale": 0.7, "steps": 8, "guidance_scale": 1.0,
        "cache": "off", "vae": "full", "text_encoder": "int8",
    },
    "turbo": {  # ~10 s target on T4 (server mode / cached prompt): half-size CausVid + light VAE + upscale
        "lora": CAUSVID_LORA, "lora_scale": 0.95, "steps": 8, "guidance_scale": 1.0, "cache": "off", "vae": "tiny",
        "upscale": 2, "upscaler": "esrgan", "text_encoder": "int8",
    },
    # Few-step distilled students (StepBridge). Weights: the Hugging Face card says Apache-2.0 but the
    # project's repository says CC BY-NC-SA 4.0, so Ecto treats them as NON-COMMERCIAL.
    "lightning": {  # 2 model passes total (2 steps, no CFG): SMD student LoRA on the base model
        "lora": STEPBRIDGE_2STEP_LORA, "lora_scale": 1.0, "steps": 2, "guidance_scale": 1.0, "nag": "on",
        "scheduler": "flow-euler", "flow_shift": 5.0, "cache": "off", "vae": "full", "text_encoder": "int8",
    },
    # FastVideo's FastWan 3-step DMD student (Apache-2.0). Distilled with 80% sparse attention (VSA);
    # here it runs dense, and with Euler between its DMD noise levels (1000, 757, 522): to be checked on a T4.
    "fastwan": {
        "transformer_weights": FASTWAN_13B, "steps": 3, "guidance_scale": 1.0, "nag": "on",
        "scheduler": "flow-euler", "flow_shift": 1.0, "flow_sigmas": "1.0,0.757,0.522",
        "cache": "off", "vae": "full", "text_encoder": "int8",
    },
    # Draft = a FastWan preview: tiny decoder, latents kept so --decode-latents can sharpen the same scene.
    "draft": {
        "transformer_weights": FASTWAN_13B, "steps": 3, "guidance_scale": 1.0, "nag": "on",
        "scheduler": "flow-euler", "flow_shift": 1.0, "flow_sigmas": "1.0,0.757,0.522",
        "cache": "off", "vae": "tiny", "text_encoder": "int8", "save_latents": True,
    },
    "lightning4": {  # 4 passes: DMD2 four-step distilled weights (original-Wan timestep embedding)
        "transformer_weights": STEPBRIDGE_4STEP_DMD2, "timestep_embedding": "wan", "steps": 4, "guidance_scale": 1.0, "nag": "on",
        "scheduler": "flow-euler", "flow_shift": 5.0, "cache": "off", "vae": "full", "text_encoder": "int8",
    },
    "quality": {  # T4, 1 GPU: FBC 0.15 + compile + full fp16 VAE = 169 s at 99.2% SSIM vs plain (= the defaults)
        "cache": "fbc", "cache_threshold": 0.15, "vae": "full", "compile": "auto",
    },
}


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


def resolve_nag(args):
    """--nag on: fill the negative prompt from the prompt when the user gave none (auto-negatives)."""
    if getattr(args, "nag", "off") != "on":
        return
    if float(getattr(args, "nag_scale", 1.0) or 1.0) <= 1.0:
        args.nag = "off"
        return
    if not str(getattr(args, "negative_prompt", "") or "").strip():
        args.negative_prompt = auto_negative_prompt(args.prompt)
        args._neg_auto = True
        log(f"NAG negative (auto): {args.negative_prompt}")


def apply_preset(args, argv):
    """Fill in preset values for every option the user did not pass explicitly."""
    preset = getattr(args, "preset", "off")
    if preset == "off":
        return
    given0 = {a.split("=", 1)[0][2:].replace("-", "_") for a in argv if a.startswith("--")}
    if "model" in PRESETS[preset] and ("model" not in given0 or "vace" not in str(args.model).lower()):
        if "vace" not in str(args.model).lower():
            log(f"Preset '{preset}' uses its own model: {PRESETS[preset]['model']}.")
        args.model = PRESETS[preset]["model"] if "vace" not in str(args.model).lower() else args.model
    model = str(args.model).lower()
    if preset in NONCOMMERCIAL_PRESETS:
        log(f"NOTE: --preset {preset} uses weights from {NONCOMMERCIAL_PRESETS[preset]}: non-commercial use only.")
    needs_13b = "lora" in PRESETS[preset] or "transformer_weights" in PRESETS[preset]
    if needs_13b and not ("wan" in model and "1.3b" in model and ("t2v" in model or "vace" in model)):
        raise SystemExit(f"--preset {preset} uses a Wan2.1 T2V 1.3B LoRA; use --preset quality for {args.model}.")
    given = {a.split("=", 1)[0][2:].replace("-", "_") for a in argv if a.startswith("--")}
    applied = {k: v for k, v in PRESETS[preset].items() if k not in given}
    for k, v in applied.items():
        setattr(args, k, v)
    log(f"Preset '{preset}': {', '.join(f'{k}={v}' for k, v in applied.items())}")


def apply_vram_limit(args, hw, torch_mod):
    """--vram-limit: cap PyTorch's usable memory per GPU so the low-VRAM recipes can be tested on a big GPU."""
    limit = float(getattr(args, "vram_limit", 0) or 0)
    if limit <= 0 or hw["device"] != "cuda":
        return
    for idx in range(torch_mod.cuda.device_count()):
        total = torch_mod.cuda.get_device_properties(idx).total_memory / GB
        torch_mod.cuda.set_per_process_memory_fraction(min(1.0, limit / total), idx)
    cap_b = int(limit * GB)
    real_mem_get_info = torch_mod.cuda.mem_get_info

    def capped_mem_get_info(device=None):
        free_b, total_b = real_mem_get_info(device)
        idx = device.index if hasattr(device, "index") and device.index is not None else (device if isinstance(device, int) else torch_mod.cuda.current_device())
        return max(0, min(free_b, cap_b - torch_mod.cuda.memory_reserved(idx))), min(total_b, cap_b)

    torch_mod.cuda.mem_get_info = capped_mem_get_info  # every free-memory decision in Ecto sees the cap
    hw["total_vram_gb"] = min(hw["total_vram_gb"], limit)
    hw["free_vram_gb"] = min(hw["free_vram_gb"], limit)
    log(f"VRAM limited to {limit:g} GB per GPU (low-VRAM recipes apply).")


def main():
    if "--decode-latents" in sys.argv[1:] and "--prompt" not in sys.argv:
        sys.argv += ["--prompt", "-"] + ([] if "--model" in sys.argv else ["--model", "-"])
    if "--doctor" in sys.argv[1:]:
        sys.argv += [a for a in ("--model", "-", "--prompt", "-") if a not in sys.argv] if "--model" not in sys.argv else []
    args = build_parser().parse_args()
    if getattr(args, "doctor", False):
        import torch as _torch

        out = Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "profile.json"
        prof = run_doctor(_torch, out)
        print(json.dumps(prof, indent=2))
        for line in prof.get("advice", []):
            log(line)
        log(f"Profile saved to {out}")
        return
    apply_preset(args, sys.argv[1:])
    resolve_nag(args)
    resolve_frame_trade(args)
    ensure_runtime_deps()
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Keep torch.compile results on disk so the next run (or the next serve worker) skips recompiling.
    ecto_home = Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ecto_home / "cache" / "inductor"))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
    os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    os.environ.setdefault("TRITON_CACHE_DIR", str(ecto_home / "cache" / "triton"))
    import diffusers
    import numpy as np
    import torch
    from PIL import Image

    hw = detect_hardware(torch, args.gpu_target)
    if getattr(args, "decode_latents", ""):
        res = run_decode_only(args, hw, torch, diffusers, np, Image)
        print("ECTO_METRICS_JSON:" + json.dumps(res))
        return
    apply_vram_limit(args, hw, torch)
    if args.mode == "auto":
        args.mode = "max" if (hw["device"] == "cuda" and hw["gpu_count"] >= 2) else "balanced"
    if args.mode == "max":
        torch.set_num_threads(os.cpu_count() or torch.get_num_threads())
    cc = f"sm_{hw['cc'][0]}{hw['cc'][1]}" if hw["cc"] else hw["device"]
    log(f"Device: {hw['name']} ({cc}, {hw['gpu_count']} GPU, {hw['free_vram_gb']}/{hw['total_vram_gb']} GB free)")

    DEBUG_STATE["torch"] = torch
    if args.serve:
        serve_loop(args, hw, torch, diffusers, np, Image)
        return
    DEBUG_STATE["torch"] = torch
    try:
        run_job(args, hw, torch, diffusers, np, Image)
    except Exception as exc:
        dump_debug(exc)
        raise


class _JobCancelled(Exception):
    pass


def serve_loop(args, hw, torch, diffusers, np, Image):
    """Read one JSON object per stdin line with argument overrides, e.g.
    {"prompt": "a red fox", "seed": 7, "output": "fox.mp4"}; run each as a job in this process.
    Prints ECTO_SERVE_READY once, then ECTO_JOB_DONE / ECTO_JOB_ERROR (JSON) per job."""
    SERVE_STATE["active"] = True
    valid = set(vars(args))
    print("ECTO_SERVE_READY", flush=True)
    for n, line in enumerate(sys.stdin, start=1):
        line = line.strip()
        if not line:
            continue
        if line in ("quit", "exit"):
            break
        job_args = copy.copy(args)
        job = {"id": n, "cancel_file": None, "cancelled": False}
        try:
            req = json.loads(line)
            if not isinstance(req, dict):
                raise ValueError("each line must be a JSON object of argument overrides")
            job["id"] = req.pop("job_id", n)
            job["cancel_file"] = req.pop("cancel_file", None)
            job["preview"] = bool(req.pop("preview", False))
            SERVE_STATE["job"] = job
            watch = _start_cancel_watch(job)
            unknown = sorted(k for k in req if k.replace("-", "_") not in valid)
            if unknown:
                raise ValueError(f"unknown argument(s): {', '.join(unknown)}")
            for k, v in req.items():
                setattr(job_args, k.replace("-", "_"), v)
            for k in ("init_video", "decode_latents", "continue_video", "vace_video", "trim_video"):
                src = getattr(job_args, k, "") if k in {x.replace("-", "_") for x in req} else ""
                if src and not Path(str(src)).exists():
                    raise ValueError(
                        f"The clip this job starts from is no longer on this machine ({Path(str(src)).name}). "
                        "If this is a new Kaggle session, make the clip again first."
                    )
            if "preset" in req:
                if "model" not in req and "model" in PRESETS.get(req["preset"], {}):
                    job_args.model = PRESETS[req["preset"]]["model"]  # e.g. vace: the job brings its own model
                elif "model" not in req:
                    job_args.model = args.model
                apply_preset(job_args, [a for a in sys.argv[1:] if not a.startswith("--model")]
                             + [f"--{k.replace('_', '-')}" for k in req if k != "preset"])
            if getattr(job_args, "_neg_auto", False) and not any(k.replace("-", "_") == "negative_prompt" for k in req):
                job_args.negative_prompt = ""  # auto-negatives belong to the job's own prompt
            resolve_nag(job_args)
            if "frames" in req:
                job_args._frame_traded = False  # the job's own frame count gets traded too
            resolve_frame_trade(job_args)
            job_args.serve = False
            t0 = time.perf_counter()
            serve_event("start")
            if serve_cancel_requested():
                raise _JobCancelled()
            job["output"] = job_args.output
            if getattr(job_args, "trim_video", ""):
                serve_event("stage", stage="trimming")
                res = run_trim_only(job_args)
                print("ECTO_METRICS_JSON:" + json.dumps({"ecto": res}), flush=True)
            elif getattr(job_args, "decode_latents", ""):
                serve_event("stage", stage="decoding")
                res = run_decode_only(job_args, hw, torch, diffusers, np, Image)
                print("ECTO_METRICS_JSON:" + json.dumps({"ecto": res}), flush=True)
            else:
                oom = False
                try:
                    run_job(job_args, hw, torch, diffusers, np, Image)
                except Exception as exc:
                    if job.get("cancelled") or not _is_cuda_oom(exc, torch):
                        raise
                    oom = True  # retried below, after this block lets go of the failed run's memory
                if oom:
                    # One retry with memory saving: models wait in RAM and move to the GPU only while in use.
                    log("Ran out of GPU memory. Trying once more with memory saving on (slower).")
                    serve_event("stage", stage="retrying with less memory")
                    sys.last_traceback = sys.last_value = None
                    park_serve_components(torch)
                    gc.collect()
                    torch.cuda.empty_cache()
                    job_args.offload = "model"
                    try:
                        run_job(job_args, hw, torch, diffusers, np, Image)
                    except Exception as exc:
                        if job.get("cancelled") or not _is_cuda_oom(exc, torch):
                            raise
                        raise RuntimeError("Not enough GPU memory for this clip, even with memory saving. "
                                           "Try a shorter clip or a smaller size.") from None
            job["stopping"] = True
            if job["cancelled"]:
                raise _JobCancelled()
            print("ECTO_JOB_DONE " + json.dumps({"job": job["id"], "output": job_args.output, "wall_s": round(time.perf_counter() - t0, 2)}), flush=True)
        except _JobCancelled:
            job["stopping"] = True
            try:
                Path(job_args.output).unlink()
            except Exception:
                pass
            print("ECTO_JOB_CANCELLED " + json.dumps({"job": job["id"]}), flush=True)
        except KeyboardInterrupt:
            job["stopping"] = True
            if not job.get("cancelled"):
                raise
            try:
                Path(job_args.output).unlink()
            except Exception:
                pass
            print("ECTO_JOB_CANCELLED " + json.dumps({"job": job["id"]}), flush=True)
        except BaseException as exc:  # SystemExit from validation must not kill the server
            job["stopping"] = True
            if job.get("cancelled"):  # stopped mid-download or mid-load: whatever broke, the user asked to stop
                print("ECTO_JOB_CANCELLED " + json.dumps({"job": job["id"]}), flush=True)
                continue
            if isinstance(exc, Exception):
                dump_debug(exc)
            print("ECTO_JOB_ERROR " + json.dumps({"job": job["id"], "error": f"{type(exc).__name__}: {exc}"}), flush=True)
        finally:
            job["stopping"] = True
            _stop_cancel_watch(locals().get("watch"))
            SERVE_STATE["job"] = None
            try:
                park_serve_components(torch)
            except KeyboardInterrupt:  # a stop that arrived just as the job ended
                park_serve_components(torch)


def run_job(args, hw, torch, diffusers, np, Image):
    ecto_res = run_single_pass("ecto", args, hw, torch, diffusers, np, Image)
    per_gpu = ecto_res.get("peak_vram_per_gpu_mb") or []
    vram_label = (
        " / ".join(f"GPU{i}:{int(round(mb))}MB" for i, mb in enumerate(per_gpu))
        if len(per_gpu) > 1
        else f"{ecto_res['peak_vram_mb']} MB"
    )
    gpu2_tags = []
    if ecto_res.get("dual_device"):
        dd = ecto_res["dual_device"]
        gpu2_tags.append(f"dual_cfg={dd.get('parallel_pairs', 0) + dd.get('batch_splits', 0)} pairs")
    if ecto_res.get("model_parallel"):
        mp = ecto_res["model_parallel"]
        gpu2_tags.append(f"model_parallel={mp.get('stage1_blocks', 0)}blk/{mp.get('forward_hops', 0)}hops")
    if ecto_res.get("sequence_parallel"):
        gpu2_tags.append(f"seq_split={ecto_res['sequence_parallel'].get('split_calls', 0)}")
    if ecto_res.get("split_vae"):
        gpu2_tags.append(f"split_vae={ecto_res['split_vae'].get('split_decodes', 0)}")
    gpu2_note = f" | 2-GPU({', '.join(gpu2_tags)})" if gpu2_tags else ""
    log(
        f"Done in {ecto_res['gen_s']}s (load {ecto_res['load_s']}s) | text {ecto_res['text_encode_s']}s, "
        f"denoise {ecto_res['denoise_s']}s, decode {ecto_res['vae_decode_s']}s | {ecto_res['frames']} frames "
        f"{ecto_res['width']}x{ecto_res['height']} | peak VRAM {vram_label}{gpu2_note} | {ecto_res['saved_path']}"
    )
    summary = {"device": hw["name"], "model": args.model, "ecto": public(ecto_res)}

    if args.compare:
        base_res = run_single_pass("baseline", args, hw, torch, diffusers, np, Image)
        ssim_pct, psnr_db = compute_video_metrics(base_res["_frames_u8"], ecto_res["_frames_u8"], np)
        speedup = round(base_res["gen_s"] / max(0.01, ecto_res["gen_s"]), 2)
        summary.update(
            {
                "baseline": public(base_res),
                "speedup_x": speedup,
                "denoise_speedup_x": round(base_res["denoise_s"] / max(0.01, ecto_res["denoise_s"]), 2),
                "ssim_pct": ssim_pct,
                "psnr_db": psnr_db,
            }
        )
        print("\n=== Ecto vs Diffusers baseline (same seed) ===")
        print(f"  Baseline : {base_res['gen_s']}s total, denoise {base_res['denoise_s']}s, {base_res['dtype']}, memory={base_res['memory_plan']}")
        print(f"  Ecto     : {ecto_res['gen_s']}s total, denoise {ecto_res['denoise_s']}s, {ecto_res['dtype']}, memory={ecto_res['memory_plan']}, cache={ecto_res['cache']}")
        print(f"  Speedup  : {speedup}x end-to-end, {summary['denoise_speedup_x']}x denoise")
        print(f"  Quality  : SSIM {ssim_pct}% | PSNR {psnr_db} dB vs baseline")

    print(f"ECTO_METRICS_JSON:{json.dumps(summary)}")
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(summary, indent=2))




if __name__ == "__main__":
    main()
