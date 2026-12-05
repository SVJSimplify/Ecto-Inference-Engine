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
import re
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
            f"[ecto compare] Could not find video_runner.py ({exc}). Searched: {searched}"
        )


def _load_runner_helpers():
    mod = _load_runner_module()
    return mod.compute_video_metrics, mod.resolve_ffmpeg_bin


def read_frames(path: str, resolve_ffmpeg_fn=None):
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    try:
        import imageio.v3 as iio

        return [np.asarray(frame) for frame in iio.imiter(path)]
    except Exception:
        pass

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

    try:
        import imageio.v2 as iio2

        with iio2.get_reader(path, "ffmpeg") as rdr:
            return [np.asarray(f) for f in rdr]
    except Exception:
        pass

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


def _ensure_local_snapshot(model_ref: str, runner_mod=None) -> tuple[str, bool]:
    """Check local model artifacts & SHA-256 hash integrity first; download once only if missing or corrupt."""
    import os

    if runner_mod is None:
        runner_mod = _load_runner_module()

    last_fail_reason = None
    for cand in runner_mod._find_local_model_candidates(model_ref):
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(cand, verify_hashes=True)
        if ok:
            print(f"[ecto compare] Local model found ({reason}) -> skipping download: {cand}", flush=True)
            return str(cand), True
        last_fail_reason = f"{cand}: {reason}"

    if Path(model_ref).exists():
        print(f"[ecto compare] Warning: local model failed integrity check ({last_fail_reason}); running anyway.", flush=True)
        return str(Path(model_ref)), True
    if "/" not in model_ref or model_ref.startswith(("http://", "https://")):
        return model_ref, False
    try:
        from huggingface_hub import snapshot_download

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if last_fail_reason:
            print(f"[ecto compare] Local cache incomplete/corrupt ({last_fail_reason}); repairing via HF Hub...", flush=True)
        else:
            print(f"[ecto compare] Downloading '{model_ref}' once into local HF cache...", flush=True)
        snap = snapshot_download(repo_id=model_ref)
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(Path(snap), verify_hashes=True)
        if ok:
            print(f"[ecto compare] Download verified ({reason}): {snap}", flush=True)
        else:
            print(f"[ecto compare] Warning after download ({reason}): {snap}", flush=True)
        return str(snap), True
    except Exception as exc:
        print(f"[ecto compare] Snapshot pre-resolve skipped ({exc}); runner will resolve directly.", flush=True)
        return model_ref, False


def _compare_sig(args, extra_args, run_idx: int):
    return {
        "model": args.model,
        "prompt": args.prompt,
        "steps": args.steps,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "run_idx": run_idx,
        "flags": list(extra_args),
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


def run_ecto_variant(label: str, extra_args: list[str], args, out_dir: Path, run_idx: int, model_path: str, local_only: bool):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower() or "ecto"
    out_mp4 = out_dir / f"{slug}_r{run_idx}.mp4"
    metrics_json = out_dir / f"{slug}_r{run_idx}.json"
    meta_file = out_dir / f"{slug}_r{run_idx}.meta.json"
    sig = _compare_sig(args, extra_args, run_idx)
    if getattr(args, "resume", False) and metrics_json.exists() and out_mp4.exists() and meta_file.exists():
        try:
            if json.loads(meta_file.read_text()) == sig:
                print(f"  [resumed run {run_idx} from {metrics_json.name}]", flush=True)
                payload = json.loads(metrics_json.read_text())["ecto"]
                payload["label"] = label
                payload.setdefault("wall_s", payload.get("gen_s", 0.0))
                return payload
        except Exception:
            pass

    cmd = [
        sys.executable,
        "-u",
        str(RUNNER),
        "--model",
        model_path,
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
    if local_only:
        cmd.append("--local-files-only")
    print(f"  $ {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    wall_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 or not metrics_json.exists():
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}" if proc.returncode != 0 else "no metrics JSON"
        print(f"  FAILED ({reason}) in {wall_s}s", flush=True)
        return {"label": label, "error": reason, "wall_s": wall_s}
    meta_file.write_text(json.dumps(sig))
    payload = json.loads(metrics_json.read_text())["ecto"]
    payload["label"] = label
    payload["wall_s"] = wall_s
    print(f"  DONE in {wall_s}s (gen {payload.get('gen_s')}s, load {payload.get('load_s')}s)", flush=True)
    return payload


def run_external_variant(spec: str, args, out_dir: Path, run_idx: int):
    if "=" not in spec:
        raise ValueError(f"Invalid --external format '{spec}'; expected Name=command")
    label, template = spec.split("=", 1)
    label = label.strip()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower() or "ext"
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
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}" if proc.returncode != 0 else "no output video"
        print(f"  FAILED ({reason}) in {wall_s}s", flush=True)
        return {"label": label, "error": reason, "wall_s": wall_s}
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


def _flush_report(out_dir: Path, args, summary_rows: list[str], json_records: list[dict]) -> str:
    header = (
        f"# Ecto Multi-Engine Comparison\n\n"
        f"Model {args.model} · {args.frames} frames @ {args.width}x{args.height} · {args.steps} steps · seed {args.seed}\n\n"
        "| Engine / Preset | Cold (s) | Warm (s) | Stages (Enc / Denoise / VAE) | Speed vs Vanilla | Peak VRAM | GPUs | SSIM % / PSNR dB |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    report = header + "\n" + "\n".join(summary_rows) + "\n"
    (out_dir / "compare_results.md").write_text(report)
    (out_dir / "compare_results.json").write_text(json.dumps(json_records, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description="Ecto vs External Engines Leaderboard")
    p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--prompt", default="A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=None, help="Number of runs per contender (default: 2, or 1 with --quick)")
    p.add_argument("--max-only", action="store_true", help="Run only Ecto Max (2-GPU) and any --external contenders")
    p.add_argument("--only", default="", help="Only run first reference + contenders matching this substring (case-insensitive)")
    p.add_argument("--quick", action="store_true", help="Fast sanity benchmark (12 steps, 17 frames, 512x320, 1 run unless --runs specified)")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed contender runs in --out")
    p.add_argument("--out", default="ecto_compare")
    p.add_argument("--external", action="append", default=[], help='External contender: "Name=cmd --model {model} ... --output {output}"')
    args = p.parse_args()

    if args.runs is None:
        args.runs = 1 if args.quick else 2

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
    try:
        if shutil.which("nvidia-smi"):
            smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpu_lines = [ln for ln in smi.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if not gpu_lines:
                print(
                    "[ecto compare] WARNING: nvidia-smi sees 0 CUDA GPUs! Running fp32 on CPU will be 50x-100x slower.\n"
                    "               On Kaggle, enable Session Options -> Accelerator -> GPU T4 x2 (or P100).",
                    flush=True,
                )
    except Exception:
        pass
    runner_mod = _load_runner_module()
    compute_video_metrics, resolve_ffmpeg_bin = runner_mod.compute_video_metrics, runner_mod.resolve_ffmpeg_bin
    model_path, local_only = _ensure_local_snapshot(args.model, runner_mod=runner_mod)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    contenders = [
        ("Vanilla Diffusers (uncached model offload)", ["--mode", "balanced", "--cache", "off", "--offload", "model", "--attn", "sdpa", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"], "1 GPU (cuda:0 baseline)"),
        ("Diffusers + SDPA Resident", ["--mode", "balanced", "--cache", "off", "--offload", "resident", "--attn", "sdpa", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"], "1 GPU (cuda:0 baseline)"),
        ("Ecto Balanced (Wave 1+2+3)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--attn", "auto", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--prompt-cache", "on"], "1 GPU (cuda:0 balanced)"),
        ("Ecto Max (2-GPU + Split VAE + Hybrid)", ["--mode", "max", "--parallel-mode", "hybrid", "--split-vae", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--prompt-cache", "on"], "2 GPUs (cuda:0 + cuda:1)"),
    ]
    if args.max_only:
        contenders = [c for c in contenders if "max" in c[1]]
    if args.only.strip():
        needle = args.only.strip().lower()
        contenders = [c for c in contenders if c is contenders[0] or needle in c[0].lower()]

    summary_rows = []
    json_records = []
    ref_frames = None
    ref_warm_s = None
    ref_attempted = False
    total_contenders = len(contenders) + len(args.external)

    for idx, (label, flags, gpu_note) in enumerate(contenders, start=1):
        free_ram = _host_free_ram_gb()
        ram_note = f" | host RAM free: {free_ram:.2f} GB" if free_ram > 0 else ""
        print(f"\n=== [{idx}/{total_contenders}] {label} [{gpu_note}{ram_note}] ===", flush=True)
        runs = [run_ecto_variant(label, flags, args, out_dir, i + 1, model_path, local_only) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            if not ref_attempted:
                ref_attempted = True
            summary_rows.append(f"| {label} | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "runs": runs})
            _flush_report(out_dir, args, summary_rows, json_records)
            continue
        cold = valid[0]
        warm = valid[-1]
        if not ref_attempted:
            ref_attempted = True
            try:
                ref_frames = read_frames(warm["saved_path"], resolve_ffmpeg_bin)
                ref_warm_s = warm["gen_s"]
                ssim, psnr = ("ref", "ref")
            except Exception as exc:
                print(f"[ecto compare] Warning: could not decode reference video '{warm.get('saved_path')}': {exc}", flush=True)
                ref_warm_s = warm["gen_s"]
                ssim, psnr = ("err", "err")
        elif ref_frames is not None:
            try:
                ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"], resolve_ffmpeg_bin), np)
            except Exception as exc:
                print(f"[ecto compare] Warning: metric calc failed for '{label}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        else:
            ssim, psnr = ("no-ref", "no-ref")
        speedup = f"{round(ref_warm_s / max(0.01, warm['gen_s']), 2)}x" if ref_warm_s else "-"
        summary_rows.append(
            f"| {label} | {cold['gen_s']}s | {warm['gen_s']}s | {warm['text_encode_s']}s / {warm['denoise_s']}s / {warm['vae_decode_s']}s | "
            f"{speedup} | {_format_vram(warm)} | {_format_gpus(warm)} | {ssim} / {psnr} |"
        )
        json_records.append({"label": label, "cold": cold, "warm": warm, "speedup": speedup, "ssim": ssim, "psnr": psnr})
        _flush_report(out_dir, args, summary_rows, json_records)

    for ext_i, spec in enumerate(args.external, start=len(contenders) + 1):
        ext_label = spec.split("=", 1)[0].strip() if "=" in spec else spec
        print(f"\n=== [{ext_i}/{total_contenders}] {ext_label} [external] ===", flush=True)
        runs = [run_external_variant(spec, args, out_dir, i + 1) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            label = spec.split("=", 1)[0].strip()
            summary_rows.append(f"| {label} (external) | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "external": True, "runs": runs})
            _flush_report(out_dir, args, summary_rows, json_records)
            continue
        cold = valid[0]
        warm = valid[-1]
        if ref_frames is not None:
            try:
                ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"], resolve_ffmpeg_bin), np)
            except Exception as exc:
                print(f"[ecto compare] Warning: metric calc failed for '{ext_label}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        else:
            ssim, psnr = ("-", "-")
        speedup = f"{round(ref_warm_s / max(0.01, warm['gen_s']), 2)}x" if ref_warm_s else "-"
        summary_rows.append(
            f"| {warm['label']} (external) | {cold['gen_s']}s | {warm['gen_s']}s | - | {speedup} | {warm['peak_vram_mb']:.0f} MB | external | {ssim} / {psnr} |"
        )
        json_records.append({"label": warm["label"], "external": True, "cold": cold, "warm": warm, "speedup": speedup, "ssim": ssim, "psnr": psnr})
        _flush_report(out_dir, args, summary_rows, json_records)

    report = _flush_report(out_dir, args, summary_rows, json_records)
    print("\n" + report)


if __name__ == "__main__":
    main()
