#!/usr/bin/env python3
"""Benchmark Ecto's video runtime on a Kaggle T4 (or any CUDA GPU).

Runs one model with several Ecto settings, same prompt and seed, and reports time per
stage, peak VRAM and quality (SSIM / PSNR) against the uncached run.

Kaggle setup (GPU T4 x2, Internet on):
    !pip install -q -U diffusers transformers accelerate ftfy sentencepiece imageio imageio-ffmpeg
    !git clone https://github.com/SVJSimplify/Ecto-Inference-Engine && cd Ecto-Inference-Engine
    !python bench/kaggle_t4_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers

Add --include-bf16 to also time the bf16 recipe from model cards (emulated on a T4, slow).
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME_ECTO = Path.home() / ".ecto"
RUNNER_CANDIDATES = (
    HOME_ECTO / "runtime" / "patch_video_runner.py",
    ROOT / "runtime" / "patch_video_runner.py",
    ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "runtime" / "ecto_video_runner.py",
    HOME_ECTO / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "runtime" / "ecto_video_runner.py",
)
RUNNER = next((p for p in RUNNER_CANDIDATES if p.exists()), RUNNER_CANDIDATES[0])
sys.path.insert(0, str(RUNNER.parent))


def _load_runner_module():
    if RUNNER.exists():
        spec = importlib.util.spec_from_file_location("video_runner", RUNNER)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    try:
        import video_runner
        return video_runner
    except ImportError as exc:
        searched = ", ".join(str(p) for p in RUNNER_CANDIDATES[:5])
        raise SystemExit(
            f"[ecto bench] Could not find video_runner.py ({exc}). Searched: {searched}"
        )


def _load_runner_helpers():
    mod = _load_runner_module()
    return mod.compute_video_metrics, mod.resolve_ffmpeg_bin


# Few-step distilled LoRA for Wan 1.3B (Kijai's CausVid extraction; loads via diffusers load_lora_weights). Distilled runs use
# guidance 1.0 (no CFG pass), so their SSIM vs the 30-step plain reference measures how different
# the distilled video is, not how broken it is: judge those rows by eye.
CAUSVID_LORA = "Kijai/WanVideo_comfy::Wan21_CausVid_bidirect2_T2V_1_3B_lora_rank32.safetensors"
CAUSVID_ARGS = ["--lora", CAUSVID_LORA, "--lora-scale", "0.95", "--steps", "8", "--guidance-scale", "1.0", "--prompt-cache", "off"]

CONFIGS = [
    ("plain (model offload, no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--offload", "model", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"]),
    ("ecto resident (no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.05 (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.10 (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off"]),
    ("ecto resident + fbc + cfg-cache (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--cfg-cache", "auto"]),
    ("ecto + asym-cfg + motion-merge + throttle (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto"]),
    ("ecto + prefetch + prompt-cache (1 GPU)", ["--mode", "balanced", "--offload", "prefetch", "--prompt-cache", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle"]),
    ("ecto taylorseer (1 GPU)", ["--mode", "balanced", "--cache", "taylorseer"]),
    ("ecto max, no cache (2 GPUs)", ["--mode", "max", "--cache", "off", "--prompt-cache", "off"]),
    ("ecto max + fbc 0.10 (2 GPUs)", ["--mode", "max", "--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off"]),
    ("ecto max + fbc 0.10, threaded (2 GPUs)", ["--mode", "max", "--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off", "--dual-dispatch", "thread"]),
    ("ecto resident + fbc 0.10 + per-block compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.10", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto max + fbc 0.10 + tiny vae (2 GPUs)", ["--mode", "max", "--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off", "--vae", "tiny"]),
    ("causvid lora 8 steps, no cfg (1 GPU)", ["--mode", "balanced", "--cache", "off", *CAUSVID_ARGS]),
    ("causvid lora 8 steps, no cfg (2 GPUs)", ["--mode", "max", "--cache", "off", *CAUSVID_ARGS]),
    ("causvid + tiny vae (1 GPU)", ["--mode", "balanced", "--cache", "off", *CAUSVID_ARGS, "--vae", "tiny"]),
    ("preset balanced (1 GPU)", ["--mode", "balanced", "--preset", "balanced", "--prompt-cache", "off"]),
    ("preset balanced (2 GPUs)", ["--mode", "max", "--preset", "balanced", "--prompt-cache", "off"]),
    ("ecto plain + compile + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "off", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.10 + compile + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.10", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto causvid + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "off", *CAUSVID_ARGS]),
    ("ecto fbc 0.10 + compile + fp16 vae + sage1 (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.10", "--compile", "default", "--attn", "sage", "--prompt-cache", "off"]),
    ("ecto fbc 0.15 + compile + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.15", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.20 + compile + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.20", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.25 + compile + fp16 vae (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.25", "--compile", "default", "--prompt-cache", "off"]),
    # Stock Diffusers keeps its fp32 VAE; the "plain" reference above decodes in fp16 (same as Ecto's default).
    ("stock diffusers (fp32 vae, model offload, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--offload", "model", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off", "--vae-precision", "fp32"]),
    # Out-of-the-box: no tuning flags at all (defaults = FBC 0.15 + per-block compile + fp16 VAE).
    ("ecto defaults, no flags (1 GPU)", ["--mode", "balanced", "--prompt-cache", "off", "--keep-defaults"]),
    ("ecto defaults, no flags (2 GPUs)", ["--mode", "max", "--prompt-cache", "off", "--keep-defaults"]),
    # Extrapolated FBC: predict skipped steps from the last two computed ones instead of reusing the last.
    ("ecto fbc 0.15 + extrapolate 1.0 + compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.15", "--cache-extrapolate", "1.0", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.20 + extrapolate 0.5 + compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.20", "--cache-extrapolate", "0.5", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.20 + extrapolate 1.0 + compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.20", "--cache-extrapolate", "1.0", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.25 + extrapolate 1.0 + compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.25", "--cache-extrapolate", "1.0", "--compile", "default", "--prompt-cache", "off"]),
    ("ecto fbc 0.30 + extrapolate 1.0 + compile (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.30", "--cache-extrapolate", "1.0", "--compile", "default", "--prompt-cache", "off"]),
    # Small + upscale: generate at half width/height, upscale x2 (Real-ESRGAN compact) to 832x480.
    ("upscale: preset turbo (1 GPU)", ["--mode", "balanced", "--preset", "turbo", "--prompt-cache", "off"]),
    ("upscale: causvid half-size + esrgan, full vae (1 GPU)", ["--mode", "balanced", "--cache", "off", *CAUSVID_ARGS, "--upscale", "2"]),
    ("upscale: defaults half-size + esrgan (1 GPU)", ["--mode", "balanced", "--prompt-cache", "off", "--upscale", "2", "--keep-defaults"]),
    ("upscale: defaults half-size + lanczos (1 GPU)", ["--mode", "balanced", "--prompt-cache", "off", "--upscale", "2", "--upscaler", "lanczos", "--keep-defaults"]),
    ("ecto max + full stack (2 GPUs)", ["--mode", "max", "--parallel-mode", "hybrid", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--split-vae", "on", "--prompt-cache", "on"]),
]


def _pin_defaults(extra):
    """Rounds were measured with compile off and FBC 0.10 unless they say otherwise; keep them that way
    now that the runner defaults changed. '--keep-defaults' rounds measure the new defaults as-is."""
    extra = list(extra)
    if "--keep-defaults" in extra:
        return [a for a in extra if a != "--keep-defaults"]
    if "--compile" not in extra and "--preset" not in extra:
        extra += ["--compile", "off"]
    if "--cache-threshold" not in extra and "--preset" not in extra and "taylorseer" not in extra:
        extra += ["--cache-threshold", "0.10"]
    return extra


def _ensure_local_snapshot(model_ref: str, runner_mod=None) -> tuple[str, bool]:
    """Check local model artifacts & SHA-256 hash integrity first; download once only if missing or corrupt."""
    import os

    if runner_mod is None:
        runner_mod = _load_runner_module()

    last_fail_reason = None
    for cand in runner_mod._find_local_model_candidates(model_ref):
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(cand, verify_hashes=True)
        if ok:
            print(f"[ecto bench] Local model found ({reason}) -> skipping download: {cand}", flush=True)
            return str(cand), True
        last_fail_reason = f"{cand}: {reason}"

    if Path(model_ref).exists():
        print(f"[ecto bench] Warning: local model failed integrity check ({last_fail_reason}); running anyway.", flush=True)
        return str(Path(model_ref)), True
    if "/" not in model_ref or model_ref.startswith(("http://", "https://")):
        return model_ref, False
    try:
        from huggingface_hub import snapshot_download

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if last_fail_reason:
            print(f"[ecto bench] Local cache incomplete/corrupt ({last_fail_reason}); repairing via HF Hub...", flush=True)
        else:
            print(f"[ecto bench] Downloading '{model_ref}' once into local HF cache...", flush=True)
        snap = snapshot_download(repo_id=model_ref)
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(Path(snap), verify_hashes=True)
        if ok:
            print(f"[ecto bench] Download verified ({reason}): {snap}", flush=True)
        else:
            print(f"[ecto bench] Warning after download ({reason}): {snap}", flush=True)
        return str(snap), True
    except Exception as exc:
        print(f"[ecto bench] Snapshot pre-resolve skipped ({exc}); runner will resolve directly.", flush=True)
        return model_ref, False


def read_frames(path: str, resolve_ffmpeg_fn=None):
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    # Try imageio.v3 first (handles GIF, PNG, and PyAV-backed MP4s)
    try:
        import imageio.v3 as iio

        return [np.asarray(frame) for frame in iio.imiter(path)]
    except Exception:
        pass

    # Fallback 1: imageio-ffmpeg stream reader (no pyav required)
    try:
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(path)
        meta = next(reader)
        w, h = int(meta["size"][0]), int(meta["size"][1])
        frames = [np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy() for raw in reader]
        if frames:
            return frames
    except Exception:
        pass

    # Fallback 2: imageio v2 ffmpeg reader
    try:
        import imageio.v2 as iio2

        with iio2.get_reader(path, "ffmpeg") as rdr:
            return [np.asarray(f) for f in rdr]
    except Exception:
        pass

    # Fallback 3: direct ffmpeg pipe via ffprobe
    ff = resolve_ffmpeg_fn() if resolve_ffmpeg_fn else None
    if ff:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
            capture_output=True, text=True,
        )
        if probe.returncode == 0 and "x" in probe.stdout:
            w_s, h_s = probe.stdout.strip().splitlines()[0].split("x")
            w, h = int(w_s), int(h_s)
            raw = subprocess.check_output(
                [ff, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stderr=subprocess.DEVNULL,
            )
            stride = w * h * 3
            if stride > 0:
                return [
                    np.frombuffer(raw[i : i + stride], dtype=np.uint8).reshape((h, w, 3)).copy()
                    for i in range(0, len(raw) - stride + 1, stride)
                ]

    raise RuntimeError(f"Could not decode video frames from {path}; install imageio-ffmpeg or ffmpeg.")


def _bench_sig(args, extra):
    return {
        "model": args.model,
        "prompt": args.prompt,
        "steps": args.steps,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "flags": list(extra),
    }


def _host_free_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def _localize_tiny_vae(extra):
    """Bench runs are offline (--local-files-only): fetch the TAEW2.1 weights once up front."""
    extra = list(extra)
    if "--vae" not in extra or extra[extra.index("--vae") + 1] != "tiny" or "--tiny-vae-path" in extra:
        return extra
    import os
    import urllib.request

    dst = Path(os.environ.get("ECTO_HOME", Path.home() / ".ecto")) / "models" / "taehv" / "taew2_1.safetensors"
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/madebyollin/taehv/main/safetensors/taew2_1.safetensors"
        print(f"[ecto bench] Downloading tiny VAE {url}", flush=True)
        urllib.request.urlretrieve(url, dst.with_suffix(".part"))
        dst.with_suffix(".part").replace(dst)
    return extra + ["--tiny-vae-path", str(dst)]


def _localize_loras(extra):
    """Download a --lora ref once and pass its local .safetensors path (runs use --local-files-only).

    Accepts a local path, "repo_id::filename", or a repo id holding exactly one .safetensors file.
    """
    extra = list(extra)
    if "--lora" not in extra:
        return extra
    i = extra.index("--lora") + 1
    ref = extra[i]
    if Path(ref).exists():
        return extra
    if "::" in ref:
        from huggingface_hub import hf_hub_download

        repo_id, filename = ref.split("::", 1)
        extra[i] = hf_hub_download(repo_id=repo_id, filename=filename)
        print(f"[ecto bench] LoRA {ref} -> {extra[i]}", flush=True)
        return extra
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(repo_id=ref, allow_patterns=["*.safetensors"]))
    files = sorted(snap.rglob("*.safetensors"))
    if len(files) != 1:
        raise SystemExit(f"[ecto bench] LoRA repo {ref} has {len(files)} .safetensors files; expected exactly 1")
    extra[i] = str(files[0])
    print(f"[ecto bench] LoRA {ref} -> {files[0]}", flush=True)
    return extra


def run_config(label, extra, args, out_dir: Path, model_path: str, local_only: bool, idx: int = 0, total: int = 0):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower()
    out = out_dir / f"{slug}.mp4"
    metrics = out_dir / f"{slug}.json"
    meta_file = out_dir / f"{slug}.meta.json"
    sig = _bench_sig(args, extra)
    prefix = f"[{idx}/{total}] " if total > 0 else ""
    if getattr(args, "resume", False) and metrics.exists() and out.exists() and meta_file.exists():
        try:
            if json.loads(meta_file.read_text()) == sig:
                print(f"\n### {prefix}{label} [resumed from {metrics.name}]", flush=True)
                data = json.loads(metrics.read_text())["ecto"]
                data["label"] = label
                return data
        except Exception:
            pass

    cmd = [
        sys.executable, "-u", str(RUNNER), "--model", model_path, "--prompt", args.prompt,
        "--steps", str(args.steps), "--frames", str(args.frames),
        "--width", str(args.width), "--height", str(args.height),
        "--seed", str(args.seed), "--output", str(out), "--metrics-json", str(metrics), *extra,
    ]
    if local_only:
        cmd.append("--local-files-only")
    free_ram = _host_free_ram_gb()
    ram_note = f" (host RAM free: {free_ram:.2f} GB)" if free_ram > 0 else ""
    print(f"\n### {prefix}{label}{ram_note}\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0 or not metrics.exists():
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}"
        if proc.returncode == 0 and not metrics.exists():
            reason = "no metrics JSON written"
        print(f"[ecto bench] {prefix}{label} FAILED: {reason}", flush=True)
        return {"label": label, "error": reason}
    meta_file.write_text(json.dumps(sig))
    data = json.loads(metrics.read_text())["ecto"]
    data["label"] = label
    print(f"[ecto bench] {prefix}{label} OK: {data.get('gen_s')}s (load {data.get('load_s')}s)", flush=True)
    return data


def render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np_mod):
    ref = next((r for r in results if r["label"].startswith("plain") and "error" not in r), None)
    ref_frames = None
    if ref:
        try:
            ref_frames = read_frames(ref["saved_path"], resolve_ffmpeg_bin)
        except Exception as exc:
            print(f"[ecto bench] Warning: could not decode reference video '{ref.get('saved_path')}': {exc}", flush=True)

    rows = []
    for r in results:
        if "error" in r:
            rows.append(f"| {r['label']} | failed ({r['error']}) | | | | | |")
            continue
        ssim, psnr = ("ref", "ref") if r is ref else ("no-ref", "no-ref")
        if ref_frames is not None and r is not ref:
            try:
                cur_frames = read_frames(r["saved_path"], resolve_ffmpeg_bin)
                ssim, psnr = compute_video_metrics(ref_frames, cur_frames, np_mod)
            except Exception as exc:
                print(f"[ecto bench] Warning: metric calc failed for '{r['label']}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        speed = round(ref["gen_s"] / max(0.01, r["gen_s"]), 2) if ref else "-"
        per_gpu = r.get("peak_vram_per_gpu_mb") or []
        vram_cell = (
            " / ".join(f"G{i}:{mb:.0f}" for i, mb in enumerate(per_gpu))
            if len(per_gpu) >= 2 and per_gpu[1] > 0
            else f"{r['peak_vram_mb']:.0f}"
        )
        rows.append(
            f"| {r['label']} | {r['gen_s']} | {r['denoise_s']} | {r['vae_decode_s']} | {speed}x | "
            f"{vram_cell} | {ssim} / {psnr} |"
        )

    first = next((r for r in results if "error" not in r), {})
    header = (
        f"# Ecto video benchmark\n\nModel {args.model}, {first.get('frames')} frames "
        f"{first.get('width')}x{first.get('height')}, {args.steps} steps, seed {args.seed}, "
        f"dtype {first.get('dtype')}, memory plan {first.get('memory_plan')}.\n\n"
        "| config | total s | denoise s | VAE decode s | speed vs plain | peak VRAM MB | SSIM % / PSNR dB |\n"
        "|---|---|---|---|---|---|---|"
    )
    return header + "\n" + "\n".join(rows) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--prompt", default="A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="ecto_bench")
    p.add_argument("--max-only", action="store_true", help="Run only plain reference + 2-GPU max configs")
    p.add_argument("--only", default="", help="Only run plain reference + configs matching any comma-separated substring (case-insensitive)")
    p.add_argument("--quick", action="store_true", help="Fast sanity benchmark (12 steps, 17 frames, 512x320)")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed variants in --out instead of rerunning")
    p.add_argument("--include-bf16", action="store_true")
    args = p.parse_args()

    if args.quick:
        if args.steps == 30:
            args.steps = 12
        if args.frames == 33:
            args.frames = 17
        if args.width == 832:
            args.width = 512
        if args.height == 480:
            args.height = 320

    import numpy as np
    import shutil
    try:
        if shutil.which("nvidia-smi"):
            smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpu_lines = [ln for ln in smi.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if not gpu_lines:
                print(
                    "[ecto bench] WARNING: nvidia-smi sees 0 CUDA GPUs! Running fp32 on CPU will be 50x-100x slower.\n"
                    "             On Kaggle, enable Session Options -> Accelerator -> GPU T4 x2 (or P100).",
                    flush=True,
                )
    except Exception:
        pass
    runner_mod = _load_runner_module()
    compute_video_metrics, resolve_ffmpeg_bin = runner_mod.compute_video_metrics, runner_mod.resolve_ffmpeg_bin
    model_path, local_only = _ensure_local_snapshot(args.model, runner_mod=runner_mod)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = list(CONFIGS)
    if args.max_only:
        configs = [c for c in configs if c[0].startswith("plain") or "--mode" in c[1] and "max" in c[1]]
    if args.only.strip():
        needles = [n.strip().lower() for n in args.only.split(",") if n.strip()]
        configs = [c for c in configs if c[0].startswith("plain") or any(n in c[0].lower() for n in needles)]
    if args.include_bf16:
        configs.append(("model-card recipe (bf16, no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--precision", "bf16"]))

    configs = [(label, _localize_tiny_vae(_localize_loras(_pin_defaults(extra)))) for label, extra in configs]

    results = []
    total_cfg = len(configs)
    for idx, (label, extra) in enumerate(configs, start=1):
        results.append(run_config(label, extra, args, out_dir, model_path, local_only, idx=idx, total=total_cfg))
        table = render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np)
        (out_dir / "results.md").write_text(table)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    table = render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np)
    (out_dir / "results.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    main()
