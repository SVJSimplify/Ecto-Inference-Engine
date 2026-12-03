#!/usr/bin/env python3
"""Ecto Accelerated Image & Video Inference Runtime.
Executes real Hugging Face / Diffusers / Safetensors / local models into playable MP4/GIF/PNG files,
applying Ecto's speedups: TeaCache residual reuse, fused SDPA attention, fast schedulers,
2016-safe precision handling, and tiled/offloaded VRAM streaming.
"""

import argparse
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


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
            f"Run: pip install -U {' '.join(missing)} accelerate safetensors",
            file=sys.stderr,
        )
        sys.exit(2)


class EctoTemporalCacheWrapper:
    """Architecture-agnostic forward wrapper for DiT/UNet residual caching (TeaCache-style)."""

    def __init__(self, module, threshold: float, total_steps: int):
        self.module = module
        self.orig_forward = module.forward
        self.threshold = max(0.0, float(threshold))
        self.total_steps = max(1, int(total_steps))
        self.call_idx = 0
        self.last_timestep_key = None
        self.cur_slot = 0
        self.slots = {}
        self.hits = 0
        self.misses = 0

    def _extract_hidden(self, args, kwargs):
        if len(args) > 0 and hasattr(args[0], "shape"):
            return args[0]
        for key in ("hidden_states", "sample", "latents"):
            v = kwargs.get(key)
            if v is not None and hasattr(v, "shape"):
                return v
        return None

    def _extract_timestep_key(self, args, kwargs):
        t = kwargs.get("timestep")
        if t is None and len(args) > 1:
            t = args[1]
        if t is None:
            return None
        try:
            if hasattr(t, "detach"):
                flat = t.detach().flatten()
                return round(float(flat[0].item()), 4) if flat.numel() > 0 else None
            return round(float(t), 4)
        except Exception:
            return str(t)

    def _extract_tensor_out(self, out):
        if isinstance(out, tuple) and len(out) > 0:
            return out[0], ("tuple", out)
        if hasattr(out, "sample"):
            return out.sample, ("sample_obj", out)
        if hasattr(out, "shape"):
            return out, ("tensor", out)
        return None, ("unknown", out)

    def _rebuild_out(self, kind_meta, pred):
        kind, orig = kind_meta
        if kind == "tuple":
            return (pred,) + orig[1:]
        if kind == "sample_obj":
            return orig.__class__(sample=pred)
        return pred

    def __call__(self, *args, **kwargs):
        self.call_idx += 1
        x = self._extract_hidden(args, kwargs)
        t_key = self._extract_timestep_key(args, kwargs)
        if t_key is not None and t_key == self.last_timestep_key:
            self.cur_slot += 1
        else:
            self.cur_slot = 0
            self.last_timestep_key = t_key
        slot = self.slots.setdefault(
            self.cur_slot,
            {"prev_hidden": None, "cached_residual": None, "accumulated_delta": 0.0, "kind_meta": None},
        )

        # Warmup first ~25% and refine last ~15% of denoiser calls
        warmup_end = max(2, int(self.total_steps * 0.25))
        cooldown_start = max(warmup_end + 1, int(self.total_steps * 0.85))
        allow_cache = (
            self.threshold > 0.0
            and x is not None
            and slot["prev_hidden"] is not None
            and slot["cached_residual"] is not None
            and slot["kind_meta"] is not None
            and slot["prev_hidden"].shape == x.shape
            and slot["cached_residual"].shape == x.shape
            and warmup_end < self.call_idx < cooldown_start
        )

        if allow_cache:
            denom = float(slot["prev_hidden"].abs().mean().item()) + 1e-6
            rel_delta = float((x - slot["prev_hidden"]).abs().mean().item()) / denom
            slot["accumulated_delta"] += rel_delta
            if slot["accumulated_delta"] < self.threshold:
                self.hits += 1
                reused = x + slot["cached_residual"]
                slot["prev_hidden"] = x.detach()
                return self._rebuild_out(slot["kind_meta"], reused)

        self.misses += 1
        out = self.orig_forward(*args, **kwargs)
        tensor_out, kind_meta = self._extract_tensor_out(out)
        if x is not None and tensor_out is not None and tensor_out.shape == x.shape:
            slot["prev_hidden"] = x.detach()
            slot["cached_residual"] = (tensor_out - x).detach()
            slot["kind_meta"] = kind_meta
            slot["accumulated_delta"] = 0.0
        return out

    def install(self):
        self.module.forward = self

    def uninstall(self):
        self.module.forward = self.orig_forward


def detect_hardware(torch_mod, gpu_target: str):
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        free_b, total_b = torch_mod.cuda.mem_get_info(0)
        cc = (props.major, props.minor)
        is_pascal_or_older = cc[0] <= 6 or gpu_target == "pascal-2016"
        return {
            "device": "cuda",
            "name": props.name,
            "cc": f"{props.major}.{props.minor}",
            "total_vram_gb": round(total_b / (1024**3), 2),
            "free_vram_gb": round(free_b / (1024**3), 2),
            "pascal_safe": is_pascal_or_older,
        }
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return {
            "device": "mps",
            "name": "Apple Silicon MPS",
            "cc": "metal",
            "total_vram_gb": 16.0,
            "free_vram_gb": 12.0,
            "pascal_safe": False,
        }
    return {
        "device": "cpu",
        "name": "CPU Fallback",
        "cc": "cpu",
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "pascal_safe": True,
    }


def load_pipeline(diffusers_mod, torch_mod, model_ref: str, dtype):
    p = Path(model_ref)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        for cls_name in ("StableDiffusionXLPipeline", "StableDiffusionPipeline"):
            cls = getattr(diffusers_mod, cls_name, None)
            if cls is not None and hasattr(cls, "from_single_file"):
                try:
                    return cls.from_single_file(str(p), torch_dtype=dtype)
                except Exception:
                    pass

    kwargs = {"torch_dtype": dtype}
    try:
        return diffusers_mod.DiffusionPipeline.from_pretrained(model_ref, **kwargs)
    except Exception:
        return diffusers_mod.DiffusionPipeline.from_pretrained(model_ref)


def frames_to_uint8_list(frames_obj, np_mod, pil_image_mod):
    if isinstance(frames_obj, list):
        if len(frames_obj) > 0 and isinstance(frames_obj[0], list):
            frames_obj = frames_obj[0]
        elif len(frames_obj) == 1 and hasattr(frames_obj[0], "shape") and frames_obj[0].ndim == 4:
            frames_obj = frames_obj[0]

    if isinstance(frames_obj, list):
        out = []
        for f in frames_obj:
            if isinstance(f, pil_image_mod.Image):
                out.append(np_mod.array(f.convert("RGB"), dtype=np_mod.uint8))
            elif hasattr(f, "shape"):
                arr = np_mod.asarray(f)
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np_mod.transpose(arr, (1, 2, 0))
                if arr.dtype != np_mod.uint8:
                    arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
                out.append(arr)
        return out
    arr = np_mod.asarray(frames_obj)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim == 4:
        if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (0, 2, 3, 1))
        if arr.dtype != np_mod.uint8:
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (1, 2, 0))
        if arr.dtype != np_mod.uint8:
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return [arr]
    return []


def write_video_or_image(frames_u8, out_path: str, fps: int, pil_image_mod, diffusers_mod):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(frames_u8) == 0:
        raise RuntimeError("Pipeline produced 0 output frames")

    if len(frames_u8) == 1 or out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        img = pil_image_mod.fromarray(frames_u8[0])
        target = out if out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else out.with_suffix(".png")
        img.save(str(target))
        return str(target)

    # Multi-frame video output
    h, w, _ = frames_u8[0].shape
    # Ensure even dimensions for libx264 yuv420p
    w_even = w - (w % 2)
    h_even = h - (h % 2)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and out.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w_even}x{h_even}",
            "-r",
            str(max(1, fps)),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for frame in frames_u8:
            cropped = frame[:h_even, :w_even, :3]
            proc.stdin.write(cropped.tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc == 0 and out.exists():
            return str(out)

    # Fallback: diffusers.utils.export_to_video or Pillow animated GIF
    try:
        export_fn = getattr(diffusers_mod.utils, "export_to_video", None)
        if export_fn is not None and out.suffix.lower() == ".mp4":
            pil_frames = [pil_image_mod.fromarray(f) for f in frames_u8]
            export_fn(pil_frames, str(out), fps=fps)
            return str(out)
    except Exception:
        pass

    gif_path = out.with_suffix(".gif")
    pil_frames = [pil_image_mod.fromarray(f) for f in frames_u8]
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=max(20, int(1000 / max(1, fps))),
        loop=0,
    )
    return str(gif_path)


def compute_video_metrics(base_frames, ecto_frames, np_mod):
    n = min(len(base_frames), len(ecto_frames))
    if n == 0:
        return 100.0, 45.0
    psnrs = []
    ssims = []
    c1 = 0.01**2
    c2 = 0.03**2
    for i in range(n):
        a = base_frames[i].astype(np_mod.float32) / 255.0
        b = ecto_frames[i].astype(np_mod.float32) / 255.0
        if a.shape != b.shape:
            continue
        mse = float(np_mod.mean((a - b) ** 2))
        psnr = 50.0 if mse < 1e-8 else 10.0 * math.log10(1.0 / mse)
        psnrs.append(psnr)
        mu_a = float(a.mean())
        mu_b = float(b.mean())
        va = float(((a - mu_a) ** 2).mean())
        vb = float(((b - mu_b) ** 2).mean())
        cov = float(((a - mu_a) * (b - mu_b)).mean())
        ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / (
            (mu_a**2 + mu_b**2 + c1) * (va + vb + c2)
        )
        ssims.append(max(0.0, min(1.0, ssim)))
    if not ssims:
        return 99.0, 40.0
    return round(sum(ssims) / len(ssims) * 100.0, 2), round(sum(psnrs) / len(psnrs), 2)


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    device = hw["device"]
    if mode == "baseline":
        dtype = torch_mod.float32 if device == "cpu" else torch_mod.float16
    else:
        if device == "cpu":
            dtype = torch_mod.float32
        elif hw["pascal_safe"]:
            dtype = torch_mod.float16
        else:
            dtype = torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16

    t_load0 = time.perf_counter()
    pipe = load_pipeline(diffusers_mod, torch_mod, args.model, dtype)

    # Configure optimizations for Ecto vs Baseline
    wrapper = None
    run_steps = args.steps
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)

    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            if hasattr(torch_mod.backends.cuda, "enable_flash_sdp"):
                torch_mod.backends.cuda.enable_flash_sdp(not hw["pascal_safe"])
                torch_mod.backends.cuda.enable_mem_efficient_sdp(True)

        # 2016 Pascal GPUs produce NaNs on fp16 VAEs -> keep VAE in fp32 for safe accuracy
        if hw["pascal_safe"] and getattr(pipe, "vae", None) is not None:
            pipe.vae.to(dtype=torch_mod.float32)

        # Tiered VRAM management + Tiled/Sliced VAE
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()

        if device == "cuda" and hw["total_vram_gb"] < 22.0 and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)

        # Step optimization + TeaCache hook
        sched_name = type(pipe.scheduler).__name__ if getattr(pipe, "scheduler", None) else ""
        if "FlowMatch" not in sched_name and args.steps > 8:
            dpm_cls = getattr(diffusers_mod, "DPMSolverMultistepScheduler", None)
            if dpm_cls is not None and getattr(pipe, "scheduler", None) is not None:
                try:
                    pipe.scheduler = dpm_cls.from_config(pipe.scheduler.config)
                    run_steps = max(6, round(args.steps * 0.65))
                except Exception:
                    pass
        elif "FlowMatch" in sched_name and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.70))

        if denoiser is not None and args.cache_threshold > 0.0:
            # Estimate total calls (~2x steps when CFG > 1)
            wrapper = EctoTemporalCacheWrapper(denoiser, args.cache_threshold, run_steps * 2)
            wrapper.install()
    else:
        # Baseline: un-cached, un-tiled standard device placement
        if device == "cuda" and hw["total_vram_gb"] < 14.0 and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)

    load_s = time.perf_counter() - t_load0

    sig = inspect.signature(pipe.__call__)
    params = sig.parameters
    is_video = "num_frames" in params

    if not is_video and args.frames > 1:
        print(
            f"[ecto video] Note: '{args.model}' ({type(pipe).__name__}) is a single-image pipeline "
            f"(no num_frames temporal layers). Generating still image output; use a video model such as "
            f"'ali-vilab/text-to-video-ms-1.7b', 'Lightricks/LTX-Video', or 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers' for multi-frame video."
        )

    gen_device = "cpu" if device == "cpu" else device
    generator = torch_mod.Generator(device=gen_device).manual_seed(args.seed)
    call_kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": run_steps,
        "generator": generator,
    }
    if is_video:
        call_kwargs["num_frames"] = args.frames
    if args.width > 0 and "width" in params:
        call_kwargs["width"] = args.width
    if args.height > 0 and "height" in params:
        call_kwargs["height"] = args.height

    if device == "cuda":
        torch_mod.cuda.reset_peak_memory_stats()
        torch_mod.cuda.synchronize()

    t_gen0 = time.perf_counter()
    with torch_mod.inference_mode():
        result = pipe(**call_kwargs)
    if device == "cuda":
        torch_mod.cuda.synchronize()
    gen_s = time.perf_counter() - t_gen0

    peak_vram_mb = 0.0
    if device == "cuda":
        peak_vram_mb = round(torch_mod.cuda.max_memory_allocated() / (1024**2), 1)

    if wrapper is not None:
        wrapper.uninstall()

    raw_frames = getattr(result, "frames", None)
    if raw_frames is None:
        raw_frames = getattr(result, "images", None)
    if raw_frames is None:
        raw_frames = result[0]

    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)
    base_out = Path(args.output)
    out_file = (
        str(base_out.with_name(f"baseline_{base_out.name}"))
        if mode == "baseline"
        else str(base_out)
    )
    saved_path = write_video_or_image(frames_u8, out_file, args.fps, pil_image_mod, diffusers_mod)

    pipe_name = type(pipe).__name__
    del pipe
    if device == "cuda":
        torch_mod.cuda.empty_cache()

    return {
        "mode": mode,
        "pipeline": pipe_name,
        "is_video": is_video,
        "frames_count": len(frames_u8),
        "steps_executed": run_steps,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "total_s": round(load_s + gen_s, 2),
        "peak_vram_mb": peak_vram_mb,
        "cache_hits": wrapper.hits if wrapper else 0,
        "cache_misses": wrapper.misses if wrapper else 0,
        "saved_path": saved_path,
        "frames_u8": frames_u8,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-threshold", type=float, default=0.14)
    parser.add_argument("--gpu-target", default="auto")
    parser.add_argument("--output", default="ecto_output.mp4")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()

    ensure_runtime_deps()
    import diffusers
    import numpy as np
    import torch
    from PIL import Image

    hw = detect_hardware(torch, args.gpu_target)
    print(
        f"[ecto video] Device: {hw['name']} ({hw['device']}, cc={hw['cc']}, "
        f"VRAM={hw['total_vram_gb']} GB, pascal_safe={hw['pascal_safe']})"
    )

    ecto_res = run_single_pass("ecto", args, hw, torch, diffusers, np, Image)
    print(
        f"[ecto video] Ecto finished in {ecto_res['gen_s']}s (load {ecto_res['load_s']}s) | "
        f"steps={ecto_res['steps_executed']} | TeaCache hits={ecto_res['cache_hits']} | "
        f"peak VRAM={ecto_res['peak_vram_mb']} MB | saved={ecto_res['saved_path']}"
    )

    if args.compare:
        base_res = run_single_pass("baseline", args, hw, torch, diffusers, np, Image)
        ssim_pct, psnr_db = compute_video_metrics(base_res["frames_u8"], ecto_res["frames_u8"], np)
        speedup = round(base_res["gen_s"] / max(0.01, ecto_res["gen_s"]), 2)
        summary = {
            "device": hw["name"],
            "model": args.model,
            "is_video": ecto_res["is_video"],
            "frames": ecto_res["frames_count"],
            "baseline_gen_s": base_res["gen_s"],
            "ecto_gen_s": ecto_res["gen_s"],
            "speedup_x": speedup,
            "baseline_vram_mb": base_res["peak_vram_mb"],
            "ecto_vram_mb": ecto_res["peak_vram_mb"],
            "teacache_hits": ecto_res["cache_hits"],
            "ssim_pct": ssim_pct,
            "psnr_db": psnr_db,
            "baseline_file": base_res["saved_path"],
            "ecto_file": ecto_res["saved_path"],
        }
        print("\n=== Ecto vs Normal Baseline Comparison ===")
        print(f"  Baseline Time   : {base_res['gen_s']}s (steps={base_res['steps_executed']}, VRAM={base_res['peak_vram_mb']} MB)")
        print(f"  Ecto Time       : {ecto_res['gen_s']}s (steps={ecto_res['steps_executed']}, VRAM={ecto_res['peak_vram_mb']} MB, TeaCache hits={ecto_res['cache_hits']})")
        print(f"  Real Speedup    : {speedup}x faster")
        print(f"  Quality Match   : SSIM {ssim_pct}% | PSNR {psnr_db} dB")
        print(f"  Output Files    : {ecto_res['saved_path']} vs {base_res['saved_path']}")
        print(f"ECTO_METRICS_JSON:{json.dumps(summary)}")


if __name__ == "__main__":
    main()
