#!/usr/bin/env python3
"""Time Ecto against stock Diffusers on this GPU and save the result as bench/results/*.json.

    python bench/record.py --model wan-1.3b --size 480p --seconds 2
    python bench/record.py --model wan-1.3b --no-compare        # Ecto only (half the time)

Same prompt, seed, size and steps for both runs (ecto run --compare). The JSON is what the README's
results table is built from (bench/readme_results.py), so every number there points at a real run.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROMPT = "A sailboat crossing calm fjord waters at dawn, mist over the mountains, cinematic"
KEEP = ("gen_s", "load_s", "denoise_s", "vae_decode_s", "text_encode_s", "peak_vram_mb", "frames", "width", "height",
        "steps", "dtype", "cache", "memory_plan", "attn", "compile")


def git_rev(path: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="wan-1.3b")
    ap.add_argument("--size", default="480p")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--no-compare", action="store_true", help="time Ecto only")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "results"))
    ap.add_argument("--clip-dir", default="", help="keep the clips here (for demo videos)")
    args = ap.parse_args()

    ecto = shutil.which("ecto")
    if not ecto:
        print("ecto is not installed (run install.sh first).", file=sys.stderr)
        return 2
    work = Path(args.clip_dir or tempfile.mkdtemp(prefix="ecto-bench-"))
    work.mkdir(parents=True, exist_ok=True)
    metrics = work / f"{slug(args.model)}.metrics.json"
    clip = work / f"{slug(args.model)}.mp4"
    cmd = [ecto, "run", args.model, "--prompt", args.prompt, "--size", args.size, "--seconds", str(args.seconds),
           "--steps", str(args.steps), "--seed", str(args.seed), "--output", str(clip)]
    if not args.no_compare:
        cmd.append("--compare")
    cmd += ["--", "--metrics-json", str(metrics)]
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    code = subprocess.call(cmd)
    wall = round(time.time() - t0, 1)
    if code != 0 or not metrics.exists():
        print(f"The run failed (exit {code}); nothing recorded.", file=sys.stderr)
        return code or 1
    summary = json.loads(metrics.read_text())
    result = {
        "date": time.strftime("%Y-%m-%d"),
        "commit": git_rev(Path.home() / ".ecto" / "repo"),
        "gpu": summary.get("device", "unknown"),
        "model": args.model,
        "repo": summary.get("model", args.model),
        "settings": {"size": args.size, "seconds": args.seconds, "steps": args.steps, "seed": args.seed, "prompt": args.prompt},
        "wall_s": wall,
        "ecto": {k: summary["ecto"].get(k) for k in KEEP if k in summary["ecto"]},
    }
    if "baseline" in summary:
        result["diffusers"] = {k: summary["baseline"].get(k) for k in KEEP if k in summary["baseline"]}
        for k in ("speedup_x", "denoise_speedup_x", "ssim_pct", "psnr_db"):
            result[k] = summary.get(k)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{result['date']}-{slug(result['gpu'])}-{slug(args.model)}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Saved {out}")
    if "speedup_x" in result:
        print(f"Ecto {result['ecto']['gen_s']}s vs Diffusers {result['diffusers']['gen_s']}s: {result['speedup_x']}x, "
              f"SSIM {result['ssim_pct']}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
