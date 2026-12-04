#!/usr/bin/env python3
"""Ecto video runtime: runs real text-to-video diffusion models through Diffusers.

What Ecto adds on top of a plain Diffusers call:
- Per-family rules (Wan, LTX-Video, CogVideoX, HunyuanVideo, Mochi): valid frame counts,
  resolution multiples, native fps and T4-friendly defaults.
- A precision policy that only uses bf16 where the GPU runs it natively (sm_80+). On
  Turing/T4, torch reports bf16 as "supported" through slow emulation, so fp16 is used.
- A memory plan (all-on-GPU, model offload, block-level group offload, sequential offload)
  chosen from measured free VRAM and component sizes.
- Step caching through Diffusers' maintained hooks (First-Block Cache, TaylorSeer, PAB).
- A stage profiler (text encode, denoise per step, VAE decode, export) and a NaN guard.
- An optional quality gate (--compare) against an uncached baseline run (SSIM / PSNR).

A request for a video file from an image-only model fails loudly instead of silently
writing a still image.
"""

import argparse
import copy
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".gif")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")

# Per-family rules. frame_mult: num_frames must be frame_mult*k + 1. res_mult: H and W
# must be multiples of it. Defaults are sized for a 16 GB T4.
VIDEO_FAMILIES = {
    "wan": {
        "pipelines": ("WanPipeline",),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 16,
        "default_hw": (480, 832),
        "default_frames": 33,
        "vae_fp32": True,
    },
    "ltx": {
        "pipelines": ("LTXPipeline", "LTXConditionPipeline"),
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
            f"Run: pip install -U {' '.join(missing)} accelerate safetensors sentencepiece ftfy",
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
    if major == 6 and minor != 0:
        # GTX 10-series run fp16 math at a small fraction of fp32 speed.
        return torch_mod.float32, f"sm_{major}{minor}: fp16 math is slow, using fp32"
    return torch_mod.float16, f"sm_{major}{minor}: no native bf16, using fp16"


# ---------------------------------------------------------------- model loading & family


def load_pipeline(diffusers_mod, model_ref: str, dtype):
    p = Path(model_ref)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        for cls_name in ("StableDiffusionXLPipeline", "StableDiffusionPipeline"):
            cls = getattr(diffusers_mod, cls_name, None)
            if cls is not None and hasattr(cls, "from_single_file"):
                try:
                    return cls.from_single_file(str(p), torch_dtype=dtype)
                except Exception:
                    pass
    return diffusers_mod.DiffusionPipeline.from_pretrained(model_ref, torch_dtype=dtype)


def detect_family(pipe):
    name = type(pipe).__name__
    for family, spec in VIDEO_FAMILIES.items():
        if name in spec["pipelines"]:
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


# ---------------------------------------------------------------- memory plan


def module_gb(mod) -> float:
    if mod is None or not hasattr(mod, "parameters"):
        return 0.0
    return sum(p.numel() * p.element_size() for p in mod.parameters()) / GB


def component_sizes(pipe):
    sizes = {}
    for name in ("transformer", "transformer_2", "unet", "text_encoder", "text_encoder_2", "text_encoder_3", "vae"):
        gb = module_gb(getattr(pipe, name, None))
        if gb > 0:
            sizes[name] = round(gb, 2)
    return sizes


def choose_memory_plan(requested: str, hw, sizes, reserve_gb: float):
    if hw["device"] != "cuda":
        return "none"
    if requested != "auto":
        return requested
    free = hw["free_vram_gb"]
    total = sum(sizes.values())
    largest = max(sizes.values()) if sizes else 0.0
    if total + reserve_gb < free:
        return "none"
    if largest + reserve_gb < free:
        return "model"
    return "group"


def apply_memory_plan(pipe, plan: str, torch_mod, device: str):
    """Returns the plan actually applied (group falls back to sequential if unsupported)."""
    if plan == "none":
        pipe.to(device)
        return plan
    if plan == "model":
        pipe.enable_model_cpu_offload()
        return plan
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
    pipe.enable_sequential_cpu_offload()
    return "sequential"


# ---------------------------------------------------------------- step caching


def enable_step_cache(pipe, denoiser, method: str, threshold: float, diffusers_mod, torch_mod):
    """Attach a Diffusers cache hook to a denoiser. Returns a label or None."""
    if method == "off":
        return None
    if denoiser is None or not hasattr(denoiser, "enable_cache"):
        log("Step cache skipped: this diffusers version or model has no cache hooks.")
        return None
    try:
        if method == "fbc":
            cfg = diffusers_mod.FirstBlockCacheConfig(threshold=threshold)
            label = f"first-block-cache(threshold={threshold})"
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
        return label
    except Exception as exc:
        log(f"Step cache '{method}' not applied: {exc}")
        return None


# ---------------------------------------------------------------- max mode: two-device guidance


def _map_tensors(obj, fn):
    if hasattr(obj, "to") and hasattr(obj, "shape"):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


class DualDeviceCFG:
    """Runs classifier-free guidance's two denoiser passes on two devices at once.

    Pipelines do guidance one of two ways, and both are handled:
    - Batched (LTX, CogVideoX): one call with batch 2 -> each device takes half the batch.
    - Sequential (Wan): a call with the prompt, then the same latents with the negative prompt.
      The negative embeddings are captured on the first step; from then on, the negative pass
      starts on the second device as soon as the prompt pass starts. If a later call does not
      match exactly (same latents, timestep and negative embeddings), it is computed normally.
    The replica is a full copy of the denoiser on the second device.
    """

    def __init__(self, torch_mod, replica, device2, use_cache_context: bool):
        self.torch = torch_mod
        self.replica = replica
        self.device2 = torch_mod.device(device2)
        self.use_cache_context = use_cache_context
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.orig = None
        self.neg = None
        self.last_first = None
        self.pending = None
        self.stats = {"parallel_pairs": 0, "batch_splits": 0, "serial_calls": 0}

    def install(self, module):
        self.orig = module.forward
        module.forward = self

    def _run_replica(self, kwargs, context_name):
        torch = self.torch
        device_ctx = torch.cuda.device(self.device2) if self.device2.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_ctx:
            kw = _map_tensors(kwargs, lambda t: t.to(self.device2, non_blocking=True))
            ctx = self.replica.cache_context(context_name) if self.use_cache_context else nullcontext()
            with ctx:
                return self.replica(**kw)

    @staticmethod
    def _sample(out):
        if isinstance(out, tuple):
            return out[0], lambda s: (s,) + tuple(out[1:])
        if hasattr(out, "sample"):
            return out.sample, lambda s: out.__class__(sample=s)
        return out, lambda s: s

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

        future = self.pool.submit(self._run_replica, part(kwargs, half, batch), "cond_uncond")
        out0 = self.orig(**part(kwargs, 0, half))
        out1 = future.result()
        s0, rebuild = self._sample(out0)
        s1, _ = self._sample(out1)
        self.stats["batch_splits"] += 1
        return rebuild(self.torch.cat([s0, s1.to(s0.device)], dim=0))

    def _paired(self, kwargs):
        hs, t, ehs = kwargs["hidden_states"], kwargs.get("timestep"), kwargs.get("encoder_hidden_states")
        pend = self.pending
        if pend is not None and hs is pend["hs"] and t is pend["t"] and ehs is self.neg:
            self.pending, self.last_first = None, None
            self.stats["parallel_pairs"] += 1
            out = pend["future"].result()
            s, rebuild = self._sample(out)
            return rebuild(s.to(hs.device))
        if pend is not None:
            pend["future"].result()  # drop a prefetch that did not match
            self.pending = None
        if self.last_first is not None and hs is self.last_first[0] and t is self.last_first[1]:
            # Second pass of a step that was not prefetched: learn the negative embeddings.
            self.neg, self.last_first = ehs, None
            self.stats["serial_calls"] += 1
            out = self._run_replica(kwargs, "uncond")
            s, rebuild = self._sample(out)
            return rebuild(s.to(hs.device))
        self.last_first = (hs, t)
        if self.neg is not None:
            future = self.pool.submit(self._run_replica, dict(kwargs, encoder_hidden_states=self.neg), "uncond")
            self.pending = {"hs": hs, "t": t, "future": future}
        return self.orig(**kwargs)


def parse_parallel_devices(args, hw):
    if args.parallel_devices:
        return [d.strip() for d in args.parallel_devices.split(",") if d.strip()]
    if hw["device"] == "cuda" and hw["gpu_count"] >= 2:
        return ["cuda:0", "cuda:1"]
    return []


def prepare_dual_device(pipe, args, hw, torch_mod):
    """Create the denoiser replica for max mode, or return None with a reason."""
    devices = parse_parallel_devices(args, hw)
    denoiser = getattr(pipe, "transformer", None)
    if len(devices) < 2:
        log("Max mode: one GPU found, so guidance runs on one device.")
        return None
    if denoiser is None:
        log("Max mode: no transformer denoiser; two-device guidance skipped.")
        return None
    if getattr(pipe, "transformer_2", None) is not None:
        log("Max mode: two-expert model (transformer_2); two-device guidance skipped.")
        return None
    need_gb = module_gb(denoiser) + 1.5
    dev2 = torch_mod.device(devices[1])
    if dev2.type == "cuda":
        free_b, _ = torch_mod.cuda.mem_get_info(dev2.index or 0)
        if free_b / GB < need_gb:
            log(f"Max mode: {devices[1]} has {free_b / GB:.1f} GB free, needs ~{need_gb:.1f} GB; skipped.")
            return None
    replica = copy.deepcopy(denoiser).to(dev2)
    replica.eval()
    return DualDeviceCFG(torch_mod, replica, devices[1], use_cache_context=hasattr(replica, "cache_context"))


# ---------------------------------------------------------------- profiling


class StageTimer:
    def __init__(self, torch_mod, device):
        self.torch = torch_mod
        self.cuda = device == "cuda"
        self.totals = {}
        self.step_marks = []

    def sync(self):
        if self.cuda:
            self.torch.cuda.synchronize()

    def wrap(self, obj, attr, stage):
        fn = getattr(obj, attr, None)
        if fn is None:
            return

        def timed(*a, **kw):
            self.sync()
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            self.sync()
            self.totals[stage] = self.totals.get(stage, 0.0) + time.perf_counter() - t0
            return out

        setattr(obj, attr, timed)

    def step_callback(self, state):
        def cb(pipe, step_index, timestep, callback_kwargs):
            self.sync()
            self.step_marks.append(time.perf_counter())
            latents = callback_kwargs.get("latents")
            if latents is not None and not bool(self.torch.isfinite(latents).all()):
                state["non_finite_step"] = step_index
            return callback_kwargs

        return cb


# ---------------------------------------------------------------- frames & export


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


def has_nvenc(ffmpeg_bin: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg_bin, "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL, text=True)
        return "h264_nvenc" in out
    except Exception:
        return False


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
    ffmpeg_bin = shutil.which("ffmpeg")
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
        for frame in frames_u8:
            proc.stdin.write(frame[:h_even, :w_even, :3].tobytes())
        proc.stdin.close()
        if proc.wait() == 0 and out.exists():
            return str(out)
        if use_nvenc:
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
    """Mean global SSIM (%) and PSNR (dB) across frames."""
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


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    device = hw["device"]
    precision = args.precision if mode == "ecto" or args.baseline_precision == "same" else args.baseline_precision
    dtype, dtype_reason = pick_dtype(torch_mod, hw, precision)

    t_load0 = time.perf_counter()
    pipe = load_pipeline(diffusers_mod, args.model, dtype)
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

    sizes = component_sizes(pipe)
    frames, height, width, shape_note = resolve_shape(args, spec)
    max_mode = mode == "ecto" and args.mode == "max"
    dual = prepare_dual_device(pipe, args, hw, torch_mod) if max_mode else None
    if mode == "baseline":
        plan = choose_memory_plan("auto", hw, sizes, args.reserve_gb)
    else:
        reserve = min(args.reserve_gb, 2.0) if max_mode else args.reserve_gb
        plan = choose_memory_plan(args.offload, hw, sizes, reserve)
    plan = apply_memory_plan(pipe, plan, torch_mod, device)

    cache_label = None
    run_steps = args.steps
    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            torch_mod.backends.cudnn.benchmark = max_mode
        vae = getattr(pipe, "vae", None)
        if vae is not None and (plan in ("group", "sequential") or width * height >= 720 * 1280):
            if hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
        if args.fast_steps and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.80))
        denoiser = getattr(pipe, "transformer", None)
        cache_label = enable_step_cache(pipe, denoiser, args.cache, args.cache_threshold, diffusers_mod, torch_mod)
        if dual is not None:
            if cache_label:
                enable_step_cache(pipe, dual.replica, args.cache, args.cache_threshold, diffusers_mod, torch_mod)
            else:
                dual.use_cache_context = False
            dual.install(denoiser)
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

    timer = StageTimer(torch_mod, device)
    state = {}
    timer.wrap(pipe, "encode_prompt", "text_encode_s")
    if getattr(pipe, "vae", None) is not None:
        timer.wrap(pipe.vae, "decode", "vae_decode_s")
    if "callback_on_step_end" in params:
        call_kwargs["callback_on_step_end"] = timer.step_callback(state)

    if mode == "ecto":
        log(
            f"Plan: family={family or 'generic'} | {type(pipe).__name__} | dtype={str(dtype).replace('torch.', '')} "
            f"({dtype_reason}) | memory={plan} | components={sizes} | cache={cache_label or 'off'}"
        )
        if max_mode:
            log(
                f"Max mode: guidance on {'2 devices (' + str(dual.device2) + ' replica)' if dual else '1 device'}, "
                f"{torch_mod.get_num_threads()} CPU threads, VRAM reserve {min(args.reserve_gb, 2.0)} GB"
            )
        log(f"Shape: {frames if is_video else 1} frames @ {width or 'default'}x{height or 'default'}, {fps} fps, {run_steps} steps")
        if shape_note:
            log(f"Adjusted to valid sizes: {shape_note}")

    if device == "cuda":
        torch_mod.cuda.reset_peak_memory_stats()
    timer.sync()
    t_gen0 = time.perf_counter()
    with torch_mod.inference_mode():
        result = pipe(**call_kwargs)
    timer.sync()
    gen_s = time.perf_counter() - t_gen0

    if "non_finite_step" in state:
        raise SystemExit(
            f"[ecto video] Latents became NaN/Inf at step {state['non_finite_step']} with "
            f"{str(dtype).replace('torch.', '')}. Retry with --precision fp32 (slower) or a bf16-native GPU."
        )

    peak_vram_mb = round(torch_mod.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    raw_frames = getattr(result, "frames", None)
    if raw_frames is None:
        raw_frames = getattr(result, "images", None)
    if raw_frames is None:
        raw_frames = result[0]
    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)

    base_out = Path(args.output)
    out_file = str(base_out.with_name(f"baseline_{base_out.name}")) if mode == "baseline" else str(base_out)
    t_exp0 = time.perf_counter()
    saved_path = write_video(frames_u8, out_file, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
    export_s = time.perf_counter() - t_exp0

    step_ms = []
    if len(timer.step_marks) >= 2:
        step_ms = [round((b - a) * 1000.0, 1) for a, b in zip(timer.step_marks, timer.step_marks[1:])]
    encode_s = timer.totals.get("text_encode_s", 0.0)
    decode_s = timer.totals.get("vae_decode_s", 0.0)
    denoise_s = max(0.0, gen_s - encode_s - decode_s)

    pipe_name = type(pipe).__name__
    dual_stats = dict(dual.stats) if dual is not None else None
    if dual is not None:
        dual.pool.shutdown(wait=True)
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
        "cache": cache_label,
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
        "run_mode": args.mode if mode == "ecto" else "baseline",
        "dual_device": dual_stats,
        "motion_score": compute_motion_score(frames_u8, np_mod),
        "saved_path": saved_path,
        "_frames_u8": frames_u8,
    }


def public(res):
    return {k: v for k, v in res.items() if not k.startswith("_")}


def build_parser():
    p = argparse.ArgumentParser(description="Ecto video runtime")
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=0, help="0 = family default")
    p.add_argument("--fps", type=int, default=0, help="0 = model's native fps")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--guidance-scale", type=float, default=0.0, help="0 = model default")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p.add_argument("--baseline-precision", choices=["same", "fp32", "fp16", "bf16"], default="same")
    p.add_argument("--offload", choices=["auto", "none", "model", "group", "sequential"], default="auto")
    p.add_argument("--reserve-gb", type=float, default=3.0, help="VRAM kept free for activations and decode")
    p.add_argument("--cache", choices=["fbc", "taylorseer", "pab", "off"], default="fbc")
    p.add_argument("--cache-threshold", type=float, default=0.05)
    p.add_argument("--fast-steps", action="store_true")
    p.add_argument("--gpu-target", default="auto")
    p.add_argument("--output", default="ecto_output.mp4")
    p.add_argument("--mode", choices=["balanced", "max"], default="balanced",
                   help="max: use every GPU (guidance split across 2 GPUs), all CPU threads, more VRAM")
    p.add_argument("--parallel-devices", default="", help=argparse.SUPPRESS)
    p.add_argument("--compare", action="store_true", help="also run an uncached baseline and report speed + SSIM/PSNR")
    p.add_argument("--metrics-json", default="", help="write metrics to this file")
    return p


def main():
    args = build_parser().parse_args()
    ensure_runtime_deps()
    import diffusers
    import numpy as np
    import torch
    from PIL import Image

    if args.mode == "max":
        torch.set_num_threads(os.cpu_count() or torch.get_num_threads())
    hw = detect_hardware(torch, args.gpu_target)
    cc = f"sm_{hw['cc'][0]}{hw['cc'][1]}" if hw["cc"] else hw["device"]
    log(f"Device: {hw['name']} ({cc}, {hw['gpu_count']} GPU, {hw['free_vram_gb']}/{hw['total_vram_gb']} GB free)")

    ecto_res = run_single_pass("ecto", args, hw, torch, diffusers, np, Image)
    log(
        f"Done in {ecto_res['gen_s']}s (load {ecto_res['load_s']}s) | text {ecto_res['text_encode_s']}s, "
        f"denoise {ecto_res['denoise_s']}s, decode {ecto_res['vae_decode_s']}s | {ecto_res['frames']} frames "
        f"{ecto_res['width']}x{ecto_res['height']} | peak VRAM {ecto_res['peak_vram_mb']} MB | {ecto_res['saved_path']}"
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
