"""Stage timing, conditioning images, quality checks, audio, upscaling and video writing."""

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
    IMAGE_EXTS,
    _quiet,
    ecto_home,
    log,
)
from .guidance import (  # noqa: F401
    MotionThrottleController,
)
from .local_models import (  # noqa: F401
    _resolve_local_model_dir,
)
from .state import (  # noqa: F401
    SERVE_STATE,
    emit_step_preview,
    serve_cancel_requested,
    serve_event,
)
from .vae import (  # noqa: F401
    install_light_vae,
    install_tiny_vae,
)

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
            cut = getattr(self, "cfg_cut_wrapper", None)
            if cfg_steps and step_index + 1 == cfg_steps and cut is not None:
                # Batched / dynamic guidance (LTX-Video, CogVideoX): run only the conditional half from here on.
                cut.active = True
                state["cfg_cut_at"] = cfg_steps
            elif cfg_steps and step_index + 1 == cfg_steps and getattr(pipe, "_guidance_scale", 0) > 1.0:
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
    except Exception as _exc:
        _quiet(_exc, "resolve_ffmpeg_bin")
    return None


def audio_to_pcm16(audio, np_mod):
    """A model's audio (tensor or array, [ch, n] or [n] or [1, ch, n], floats in -1..1) -> int16 [n, ch]."""
    if hasattr(audio, "detach"):
        audio = audio.detach().float().cpu().numpy()
    a = np_mod.asarray(audio, dtype=np_mod.float32)
    while a.ndim > 2:
        a = a[0]
    if a.ndim == 1:
        a = a[:, None]
    elif a.shape[0] <= 2 < a.shape[1]:
        a = a.T  # channels first -> samples first
    return (np_mod.clip(a, -1.0, 1.0) * 32767.0).astype(np_mod.int16)


def mux_audio(video_path: str, audio, sample_rate: int, np_mod) -> bool:
    """Add a model's soundtrack to the written clip. Keeps the silent clip if anything fails."""
    import wave

    ff = resolve_ffmpeg_bin()
    if not ff or not str(video_path).lower().endswith(".mp4"):
        return False
    pcm = audio_to_pcm16(audio, np_mod)
    vid = Path(video_path)
    wav, tmp = vid.with_suffix(".audio.wav"), vid.with_suffix(".muxing.mp4")
    try:
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(int(pcm.shape[1]))
            w.setsampwidth(2)
            w.setframerate(int(sample_rate))
            w.writeframes(pcm.tobytes())
        cmd = [ff, "-y", "-loglevel", "error", "-i", str(vid), "-i", str(wav), "-c:v", "copy", "-c:a", "aac", "-shortest", str(tmp)]
        if subprocess.run(cmd, capture_output=True).returncode != 0 or not tmp.exists():
            log("Could not add the soundtrack; the clip is saved without sound.")
            return False
        tmp.replace(vid)
        return True
    finally:
        wav.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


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
