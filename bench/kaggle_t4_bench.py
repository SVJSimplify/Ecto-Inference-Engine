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


def _load_compute_video_metrics():
    if RUNNER.exists():
        spec = importlib.util.spec_from_file_location("video_runner", RUNNER)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.compute_video_metrics
    from video_runner import compute_video_metrics
    return compute_video_metrics

CONFIGS = [
    ("plain (model offload, no cache)", ["--cache", "off", "--offload", "model", "--prompt-cache", "off"]),
    ("ecto resident (no cache)", ["--cache", "off", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.05", ["--cache", "fbc", "--cache-threshold", "0.05", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.10", ["--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off"]),
    ("ecto resident + fbc + cfg-cache", ["--cache", "fbc", "--cache-threshold", "0.05", "--cfg-cache", "auto"]),
    ("ecto + asym-cfg + motion-merge + throttle", ["--cache", "fbc", "--cache-threshold", "0.05", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto"]),
    ("ecto + prefetch + prompt-cache", ["--offload", "prefetch", "--prompt-cache", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle"]),
    ("ecto taylorseer", ["--cache", "taylorseer"]),
    ("ecto max, no cache (2 GPUs)", ["--mode", "max", "--cache", "off", "--prompt-cache", "off"]),
    ("ecto max + full stack (2 GPUs)", ["--mode", "max", "--parallel-mode", "hybrid", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--split-vae", "on", "--prompt-cache", "on"]),
]


def read_frames(path: str):
    import imageio.v3 as iio

    return [frame for frame in iio.imiter(path)]


def run_config(label, extra, args, out_dir: Path):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower()
    out = out_dir / f"{slug}.mp4"
    metrics = out_dir / f"{slug}.json"
    cmd = [
        sys.executable, str(RUNNER), "--model", args.model, "--prompt", args.prompt,
        "--steps", str(args.steps), "--frames", str(args.frames),
        "--width", str(args.width), "--height", str(args.height),
        "--seed", str(args.seed), "--output", str(out), "--metrics-json", str(metrics), *extra,
    ]
    print(f"\n### {label}\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0 or not metrics.exists():
        return {"label": label, "error": f"exit {proc.returncode}"}
    data = json.loads(metrics.read_text())["ecto"]
    data["label"] = label
    return data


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
    p.add_argument("--include-bf16", action="store_true")
    args = p.parse_args()

    import numpy as np
    compute_video_metrics = _load_compute_video_metrics()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = list(CONFIGS)
    if args.include_bf16:
        configs.append(("model-card recipe (bf16, no cache)", ["--cache", "off", "--precision", "bf16"]))

    results = [run_config(label, extra, args, out_dir) for label, extra in configs]
    ref = next((r for r in results if r["label"].startswith("plain") and "error" not in r), None)
    ref_frames = read_frames(ref["saved_path"]) if ref else None

    rows = []
    for r in results:
        if "error" in r:
            rows.append(f"| {r['label']} | failed ({r['error']}) | | | | | |")
            continue
        ssim, psnr = ("ref", "ref")
        if ref_frames is not None and r is not ref:
            ssim, psnr = compute_video_metrics(ref_frames, read_frames(r["saved_path"]), np)
        speed = round(ref["gen_s"] / r["gen_s"], 2) if ref else "-"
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
    table = header + "\n" + "\n".join(rows) + "\n"
    (out_dir / "results.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    main()
