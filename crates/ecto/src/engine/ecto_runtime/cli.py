"""Command line, presets, serve loop and job runner."""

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

from .catalog import apply_catalog  # noqa: F401
from .base import (  # noqa: F401
    GB,
    _quiet,
    detect_hardware,
    ecto_home,
    ensure_runtime_deps,
    log,
)
from .doctor import (  # noqa: F401
    run_doctor,
)
from .guidance import (  # noqa: F401
    auto_negative_prompt,
)
from .loading import (  # noqa: F401
    resolve_frame_trade,
)
from .output import (  # noqa: F401
    compute_video_metrics,
    run_decode_only,
    run_trim_only,
)
from .studio_ops import run_post_only, run_stitch_only
from .pipeline import (  # noqa: F401
    run_single_pass,
)
from .refine import (  # noqa: F401
    DEFAULT_JUDGE,
)
from .state import (  # noqa: F401
    DEBUG_STATE,
    SERVE_STATE,
    _JobCancelled,
    _is_cuda_oom,
    _start_cancel_watch,
    _stop_cancel_watch,
    dump_debug,
    park_serve_components,
    serve_cancel_requested,
    serve_event,
)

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
    p.add_argument("--stitch-videos", default="", help="Join these clips into one (JSON list or a|b|c; no AI step)")
    p.add_argument("--stitch-cuts", default="", help="JSON list of [start, end] seconds per clip to join (null = whole clip)")
    p.add_argument("--transition", choices=["cut", "fade"], default="cut", help="Between joined clips")
    p.add_argument("--transition-s", type=float, default=0.5, help="Cross-fade length in seconds")
    p.add_argument("--post-video", default="", help="Finish and export this clip (no AI step): --interpolate, --sharpen, "
                                                 "--grain, --export-format, --audio")
    p.add_argument("--export-format", choices=["mp4", "webm", "gif"], default="mp4", help="With --post-video")
    p.add_argument("--trim-video", default="", help="Cut or re-time this video (no AI step): see --trim and --speed")
    p.add_argument("--trim", default="", help="Keep from START to END seconds, e.g. 0.5,2.0 (with --trim-video)")
    p.add_argument("--speed", type=float, default=1.0, help="Play speed with --trim-video: 0.5 = slow motion, 2 = twice as fast")
    p.add_argument("--continue-video", default="",
                   help="Make a clip longer: generate what happens next after this video (VACE model) and join them")
    p.add_argument("--vace-video", default="", help="Edit this video inside --vace-box (VACE model): add or remove things")
    p.add_argument("--vace-box", default="0.25,0.25,0.5,0.5",
                   help="Area to change, as fractions of the frame: x,y,width,height (default: the middle)")
    p.add_argument("--region-video", default="",
                   help="Edit only marked regions of this video (VACE model): any shape, any time, several at once")
    p.add_argument("--regions", default="",
                   help="Regions for --region-video as JSON or @file (see docs/region_edit_plan.md)")
    p.add_argument("--extend", type=int, default=0,
                   help="Continue the clip N more times from its last frames (long video; needs an image-conditioned model)")
    p.add_argument("--long", type=float, default=0.0,
                   help="Total length in seconds for a long clip (e.g. 60): made in chunks, each continuing the last")
    p.add_argument("--chunk-prompts", default="",
                   help="One prompt per chunk of a long clip: 'a | b | c', one per line, or @file (missing ones repeat the last)")
    p.add_argument("--drift-guard", type=float, default=0.5,
                   help="0..1: pull each chunk's colours back toward the first chunk (stops slow colour drift)")
    p.add_argument("--chunk-previews", action="store_true", help="Also save each chunk of a long clip as its own MP4")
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
    p.add_argument("--preset", choices=["off", "flash", "draft", "lightning", "lightning4", "fastwan", "vace", "turbo", "fast", "balanced", "quality"], default="off",
                   help="fast = CausVid 8 steps; balanced = CausVid 0.6 + CFG on 3 steps; quality = step skip 0.15 + full VAE (the defaults); fast/balanced use the light VAE")
    p.add_argument("--cfg-steps", type=int, default=0,
                   help="Use CFG only for the first N steps, then one pass per step (0 = every step)")
    p.add_argument("--keep-ready", choices=["auto", "off"], default="auto",
                   help="In serve mode, keep the finished set-up on the GPUs so the next clip with the same settings starts at once")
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
    p.add_argument("--accept-licence", "--accept-license", dest="accept_licence", action="store_true",
                   help="You have read and accept the model licence (needed once for models whose licence asks for it).")
    p.add_argument("--local-files-only", action="store_true",
                   help="Load strictly from local snapshot cache without remote Hugging Face checks")
    p.add_argument("--lora", default="",
                   help="LoRA(s), comma-separated: library name (~/.ecto/loras), URL, .safetensors path, repo or repo::file")
    p.add_argument("--lora-scale", default="1.0", help="LoRA strength; comma-separated for several LoRAs (one value = all)")
    p.add_argument("--scheduler", choices=["auto", "unipc", "euler", "lcm", "dpm", "flow-euler", "flow-dmd"], default="auto",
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
    # Flash = the shortest wait: FastWan with the sampler it was trained for, its two layout steps at half size and
    # only the last step at full size. Not timed on a T4 yet (bench/t4_flash.sh).
    "flash": {
        "transformer_weights": FASTWAN_13B, "steps": 3, "coarse_steps": 2, "guidance_scale": 1.0, "nag": "off",
        "scheduler": "flow-dmd", "flow_shift": 1.0, "flow_sigmas": "1.0,0.756757,0.521739",
        "cache": "off", "vae": "tiny", "text_encoder": "int8", "save_latents": True, "quality_check": "off",
    },
    "lightning4": {  # 4 passes: DMD2 four-step distilled weights (original-Wan timestep embedding)
        "transformer_weights": STEPBRIDGE_4STEP_DMD2, "timestep_embedding": "wan", "steps": 4, "guidance_scale": 1.0, "nag": "on",
        "scheduler": "flow-euler", "flow_shift": 5.0, "cache": "off", "vae": "full", "text_encoder": "int8",
    },
    "quality": {  # T4, 1 GPU: FBC 0.15 + compile + full fp16 VAE = 169 s at 99.2% SSIM vs plain (= the defaults)
        "cache": "fbc", "cache_threshold": 0.15, "vae": "full", "compile": "auto",
    },
}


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
            for k in ("init_video", "decode_latents", "continue_video", "vace_video", "trim_video", "region_video",
                      "post_video"):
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
            if getattr(job_args, "trim_video", "") or getattr(job_args, "stitch_videos", "") \
                    or getattr(job_args, "post_video", ""):
                op = "trim" if job_args.trim_video else "stitch" if job_args.stitch_videos else "post"
                serve_event("stage", stage={"trim": "trimming", "stitch": "joining clips", "post": "finishing"}[op])
                res = {"trim": run_trim_only, "stitch": run_stitch_only, "post": run_post_only}[op](job_args)
                job["output"] = res["saved_path"]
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
            print("ECTO_JOB_DONE " + json.dumps({"job": job["id"], "output": job["output"], "wall_s": round(time.perf_counter() - t0, 2)}), flush=True)
        except _JobCancelled:
            job["stopping"] = True
            try:
                Path(job_args.output).unlink()
            except Exception as _exc:
                _quiet(_exc, "serve_loop")
            print("ECTO_JOB_CANCELLED " + json.dumps({"job": job["id"]}), flush=True)
        except KeyboardInterrupt:
            job["stopping"] = True
            if not job.get("cancelled"):
                raise
            try:
                Path(job_args.output).unlink()
            except Exception as _exc:
                _quiet(_exc, "serve_loop")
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
    apply_catalog(args, hw)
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
