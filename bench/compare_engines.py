#!/usr/bin/env python3
"""Compare Ecto head-to-head against Vanilla Diffusers and external engines.

Locks model, prompt, resolution, frame count, steps, and seed across every contender,
separates cold vs. warm runs, polls peak VRAM, and scores output frames with SSIM / PSNR
against the uncached Vanilla Diffusers reference.

Example (Kaggle T4 / RTX workstation):
    python bench/compare_engines.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers

Include external engines (ComfyUI headless, FastVideo, Wan2GP, xDiT, etc.) via --external:
    python bench/compare_engines.py \
      --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
      --external "FastVideo=fastvideo-cli --model {model} --prompt {prompt} --seed {seed} --output {output}"
"""

import argparse
import importlib.util
import json
import shlex
import shutil
import subprocess
import sys
import threading
import time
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


def read_frames(path: str):
    import imageio.v3 as iio

    return [frame for frame in iio.imiter(path)]


def _poll_nvidia_smi_peak(stop_event: threading.Event, peak_holder: dict):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
            if vals:
                peak_holder["mb"] = max(peak_holder["mb"], max(vals))
        except Exception:
            break
        stop_event.wait(0.25)


def run_ecto_variant(label: str, extra_args: list[str], args, out_dir: Path, run_idx: int):
    slug = label.lower().replace(" ", "_").replace("+", "").replace("(", "").replace(")", "")
    out_mp4 = out_dir / f"{slug}_r{run_idx}.mp4"
    metrics_json = out_dir / f"{slug}_r{run_idx}.json"
    cmd = [
        sys.executable,
        str(RUNNER),
        "--model",
        args.model,
        "--prompt",
        args.prompt,
        "--steps",
        str(args.steps),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--seed",
        str(args.seed),
        "--output",
        str(out_mp4),
        "--metrics-json",
        str(metrics_json),
        *extra_args,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    wall_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 or not metrics_json.exists():
        return {"label": label, "error": f"exit {proc.returncode}", "wall_s": wall_s}
    payload = json.loads(metrics_json.read_text())["ecto"]
    payload["label"] = label
    payload["wall_s"] = wall_s
    return payload


def run_external_variant(spec: str, args, out_dir: Path, run_idx: int):
    if "=" not in spec:
        raise ValueError(f"Invalid --external format '{spec}'; expected Name=command")
    label, template = spec.split("=", 1)
    label = label.strip()
    slug = label.lower().replace(" ", "_")
    out_mp4 = out_dir / f"ext_{slug}_r{run_idx}.mp4"
    formatted = template.format(
        model=shlex.quote(args.model),
        prompt=shlex.quote(args.prompt),
        steps=args.steps,
        frames=args.frames,
        width=args.width,
        height=args.height,
        seed=args.seed,
        output=shlex.quote(str(out_mp4)),
    )
    cmd = shlex.split(formatted)

    stop_evt = threading.Event()
    peak = {"mb": 0.0}
    poller = threading.Thread(target=_poll_nvidia_smi_peak, args=(stop_evt, peak), daemon=True)
    poller.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, shell=False)
    wall_s = round(time.perf_counter() - t0, 2)
    stop_evt.set()
    poller.join(timeout=1.0)

    if proc.returncode != 0 or not out_mp4.exists():
        return {"label": label, "error": f"exit {proc.returncode}", "wall_s": wall_s}
    return {
        "label": label,
        "wall_s": wall_s,
        "gen_s": wall_s,
        "text_encode_s": "-",
        "denoise_s": "-",
        "vae_decode_s": "-",
        "peak_vram_mb": round(peak["mb"], 1),
        "saved_path": str(out_mp4),
    }


def _format_vram(payload: dict) -> str:
    per_gpu = payload.get("peak_vram_per_gpu_mb") or []
    if len(per_gpu) >= 2 and per_gpu[1] > 0:
        return " / ".join(f"G{i}:{mb:.0f}MB" for i, mb in enumerate(per_gpu))
    return f"{payload['peak_vram_mb']:.0f} MB"


def _format_gpus(payload: dict) -> str:
    tags = []
    dd = payload.get("dual_device") or {}
    if dd:
        tags.append(f"cfg={dd.get('parallel_pairs', 0) + dd.get('batch_splits', 0)}")
    mp = payload.get("model_parallel") or {}
    if mp:
        tags.append(f"mp={mp.get('stage1_blocks', 0)}blk")
    sp = payload.get("sequence_parallel") or {}
    if sp:
        tags.append(f"seq={sp.get('split_calls', 0)}")
    sv = payload.get("split_vae") or {}
    if sv:
        tags.append(f"vae={sv.get('split_decodes', 0)}")
    if tags:
        return f"2 GPUs ({', '.join(tags)})"
    return "1 GPU" if payload.get("active_gpus", 1) == 1 else f"{payload.get('active_gpus', 1)} GPUs"


def main():
    p = argparse.ArgumentParser(description="Ecto vs External Engines Leaderboard")
    p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--prompt", default="A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=2, help="Run twice by default to separate cold (run 1) vs warm (best/last)")
    p.add_argument("--max-only", action="store_true", help="Run only Ecto Max (2-GPU) and any --external contenders")
    p.add_argument("--out", default="ecto_compare")
    p.add_argument("--external", action="append", default=[], help='External contender: "Name=cmd --model {model} ... --output {output}"')
    args = p.parse_args()

    import numpy as np
    compute_video_metrics = _load_compute_video_metrics()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    contenders = [
        ("Vanilla Diffusers (uncached model offload)", ["--cache", "off", "--offload", "model", "--attn", "sdpa", "--prompt-cache", "off"], "1 GPU (cuda:0 baseline)"),
        ("Diffusers + SDPA Resident", ["--cache", "off", "--offload", "resident", "--attn", "sdpa", "--prompt-cache", "off"], "1 GPU (cuda:0 baseline)"),
        ("Ecto Balanced (Wave 1+2+3)", ["--cache", "fbc", "--cache-threshold", "0.05", "--attn", "auto", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--prompt-cache", "on"], "1 GPU (cuda:0 balanced)"),
        ("Ecto Max (2-GPU + Split VAE + Hybrid)", ["--mode", "max", "--parallel-mode", "hybrid", "--split-vae", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--prompt-cache", "on"], "2 GPUs (cuda:0 + cuda:1)"),
    ]
    if args.max_only:
        contenders = [c for c in contenders if "--mode" in c[1]]

    summary_rows = []
    json_records = []
    ref_frames = None
    ref_warm_s = None
    total_contenders = len(contenders) + len(args.external)

    for idx, (label, flags, gpu_note) in enumerate(contenders, start=1):
        print(f"\n=== [{idx}/{total_contenders}] {label} [{gpu_note}] ===", flush=True)
        runs = [run_ecto_variant(label, flags, args, out_dir, i + 1) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            summary_rows.append(f"| {label} | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "runs": runs})
            continue
        cold = valid[0]
        warm = valid[-1]
        if ref_frames is None:
            ref_frames = read_frames(warm["saved_path"])
            ref_warm_s = warm["gen_s"]
            ssim, psnr = ("ref", "ref")
        else:
            ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"]), np)
        speedup = round(ref_warm_s / max(0.01, warm["gen_s"]), 2) if ref_warm_s else "-"
        summary_rows.append(
            f"| {label} | {cold['gen_s']}s | {warm['gen_s']}s | {warm['text_encode_s']}s / {warm['denoise_s']}s / {warm['vae_decode_s']}s | "
            f"{speedup}x | {_format_vram(warm)} | {_format_gpus(warm)} | {ssim} / {psnr} |"
        )
        json_records.append({"label": label, "cold": cold, "warm": warm, "speedup_x": speedup, "ssim": ssim, "psnr": psnr})

    for ext_i, spec in enumerate(args.external, start=len(contenders) + 1):
        ext_label = spec.split("=", 1)[0].strip() if "=" in spec else spec
        print(f"\n=== [{ext_i}/{total_contenders}] {ext_label} [external] ===", flush=True)
        runs = [run_external_variant(spec, args, out_dir, i + 1) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            label = spec.split("=", 1)[0].strip()
            summary_rows.append(f"| {label} (external) | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "external": True, "runs": runs})
            continue
        cold = valid[0]
        warm = valid[-1]
        ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"]), np) if ref_frames is not None else ("-", "-")
        speedup = round(ref_warm_s / max(0.01, warm["gen_s"]), 2) if ref_warm_s else "-"
        summary_rows.append(
            f"| {warm['label']} (external) | {cold['gen_s']}s | {warm['gen_s']}s | - | {speedup}x | {warm['peak_vram_mb']:.0f} MB | external | {ssim} / {psnr} |"
        )
        json_records.append({"label": warm["label"], "external": True, "cold": cold, "warm": warm, "speedup_x": speedup, "ssim": ssim, "psnr": psnr})

    header = (
        f"# Ecto Multi-Engine Comparison\n\n"
        f"Model {args.model} · {args.frames} frames @ {args.width}x{args.height} · {args.steps} steps · seed {args.seed}\n\n"
        "| Engine / Preset | Cold (s) | Warm (s) | Stages (Enc / Denoise / VAE) | Speed vs Vanilla | Peak VRAM | GPUs | SSIM % / PSNR dB |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    report = header + "\n" + "\n".join(summary_rows) + "\n"
    (out_dir / "compare_results.md").write_text(report)
    (out_dir / "compare_results.json").write_text(json.dumps(json_records, indent=2))
    print("\n" + report)


if __name__ == "__main__":
    main()
