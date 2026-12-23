#!/usr/bin/env python3
"""How long does a person wait for a clip with the `flash` preset on Kaggle's two T4s? Target: under 5 seconds.

Each variant runs in serve mode, like Studio: the first clip loads everything, the next ones bring a new prompt to
the ready set-up. `total` runs from the request to the finished MP4. The 3-step `fastwan` preset renders the same
prompts for comparing the picture by eye. Needs both T4s and internet; about 20-30 minutes, mostly loading.

  python ~/.ecto/repo/bench/flash_t4.py                    # results and clips in /kaggle/working/flash
  python ~/.ecto/repo/bench/flash_t4.py --skip-kernel      # without building the Turing attention kernel
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "crates" / "ecto" / "src" / "engine" / "video_runner.py"
MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
TARGET_S = 5.0
PROMPTS = [
    "A sailboat crossing calm fjord waters at dawn, mist over the mountains, cinematic",
    "A red fox running through fresh snow in a pine forest, tracking shot, golden hour light",
    "A woman in a yellow raincoat walking down a neon street at night, reflections on wet asphalt",
]
# (name, runner options, environment, needs the Turing kernel)
VARIANTS = [
    ("flash", ["--preset", "flash", "--attn", "sdpa"], {}, False),
    ("flash_half_steps_on_one_gpu", ["--preset", "flash", "--attn", "sdpa"], {"ECTO_SEQ_MIN_TOKENS": "5000"}, False),
    ("flash_turing_kernel", ["--preset", "flash", "--attn", "fa-turing"], {}, True),
    ("flash_euler_sampler", ["--preset", "flash", "--attn", "sdpa", "--scheduler", "flow-euler"], {}, False),
    ("flash_all_steps_full_size", ["--preset", "flash", "--attn", "sdpa", "--coarse-steps", "0"], {}, False),
    ("fastwan", ["--preset", "fastwan", "--attn", "sdpa"], {}, False),
]


def run_variant(name, options, env, out, timeout):
    jobs = [{"prompt": p, "seed": 42, "output": str(out / f"{name}_{i}.mp4")} for i, p in enumerate(PROMPTS)]
    cmd = [sys.executable, "-u", str(RUNNER), "--model", MODEL, "--prompt", "x", "--output", "unused.mp4", "--size", "480p",
           "--seconds", "2", "--mode", "max", "--prompt-cache", "off", "--serve", *options]
    log = out / f"{name}.log"
    with open(log, "w") as fh:
        try:
            subprocess.run(cmd, input="\n".join(map(json.dumps, jobs)) + "\nquit\n", stdout=fh, stderr=subprocess.STDOUT,
                           text=True, env=dict(os.environ, **env), timeout=timeout)
        except subprocess.TimeoutExpired:
            print(f"{name}: stopped after {timeout} s")
    text = log.read_text(errors="replace")
    clips = [json.loads(line.split(":", 1)[1])["ecto"] for line in text.splitlines() if line.startswith("ECTO_METRICS_JSON:")]
    # Only clips on the ready set-up count: the first one includes loading and one-time warm-up.
    ready = [c for c in clips if c.get("reused_setup")]
    row = {"name": name, "clips": len(clips), "ready_clips": len(ready)}
    if ready:
        best = min(ready, key=lambda c: c["total_s"])
        row.update({k: best[k] for k in ("total_s", "text_encode_s", "denoise_s", "vae_decode_s", "export_s", "step_ms",
                                         "attn", "peak_vram_per_gpu_mb", "active_gpus")})
        row["worst_total_s"] = max(c["total_s"] for c in ready)
    else:
        row["problem"] = "no clip reused the set-up" if clips else "failed"
        print("\n".join(text.splitlines()[-15:]))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="/kaggle/working/flash")
    ap.add_argument("--only", default="", help="comma-separated variant names")
    ap.add_argument("--skip-kernel", action="store_true")
    ap.add_argument("--timeout", type=int, default=1500, help="seconds per variant")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {n for n in a.only.split(",") if n}
    picked = [v for v in VARIANTS if (not only or v[0] in only) and not (v[3] and a.skip_kernel)]
    if any(v[3] for v in picked):
        print("Building the Turing attention kernel (several minutes) ...", flush=True)
        if subprocess.run(["bash", str(REPO / "bench" / "install_fa_turing.sh")]).returncode:
            print("Kernel build failed; skipping its variant.")
            picked = [v for v in picked if not v[3]]
    rows = []
    for name, options, env, _ in picked:
        print(f"===== {name} ({time.strftime('%H:%M:%S')})", flush=True)
        rows.append(run_variant(name, options, env, out, a.timeout))
        (out / "results.json").write_text(json.dumps({"target_s": TARGET_S, "runs": rows}, indent=2))
        print(json.dumps(rows[-1]), flush=True)
    print(f"\n{'variant':<30}{'total':>8}{'worst':>8}{'prompt':>8}{'steps':>8}{'decode':>8}{'file':>7}")
    for r in rows:
        if "total_s" not in r:
            print(f"{r['name']:<30} {r['problem']}")
            continue
        print(f"{r['name']:<30}{r['total_s']:>8.2f}{r['worst_total_s']:>8.2f}{r['text_encode_s']:>8.2f}{r['denoise_s']:>8.2f}"
              f"{r['vae_decode_s']:>8.2f}{r['export_s']:>7.2f}{'  under 5 s' if r['worst_total_s'] < TARGET_S else ''}")


if __name__ == "__main__":
    main()
