#!/usr/bin/env python3
"""End-to-end check: `ecto run --native` must reproduce Diffusers' Wan pipeline pixel for pixel.

Builds a tiny random Wan pipeline, runs the Rust binary (no Python inside) and Diffusers with
the same starting noise and a flow-matching Euler scheduler, and compares raw RGB frames.
Usage: cargo build --release && python tests/native_e2e.py
"""

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from runner_smoke import build_wan  # noqa: E402

MASK = (1 << 64) - 1


def seeded_normal(n, seed):
    """Same SplitMix64 + Box-Muller generator as native/pipeline.rs."""
    state = (seed ^ 0x9E3779B97F4A7C15) & MASK
    out = []

    def nxt():
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & MASK
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return ((z ^ (z >> 31)) >> 11) / float(1 << 53)

    while len(out) < n:
        u1, u2 = max(nxt(), 1e-12), nxt()
        r, a = math.sqrt(-2 * math.log(u1)), 2 * math.pi * u2
        out += [r * math.cos(a), r * math.sin(a)]
    return out[:n]


def main():
    from diffusers import FlowMatchEulerDiscreteScheduler, WanPipeline

    with tempfile.TemporaryDirectory() as tmp:
        model, raw = Path(tmp) / "tiny-wan", Path(tmp) / "native.rgb"
        build_wan(model)
        prompt, seed = "a boat on the sea at dawn", 42
        subprocess.run(
            [str(ROOT / "target/release/ecto"), "run", str(model), "--native", "--prompt", prompt,
             "--frames", "9", "--width", "32", "--height", "32", "--steps", "4", "--seed", str(seed),
             "--output", str(raw)],
            check=True,
        )
        native = np.fromfile(raw, dtype=np.uint8).reshape(9, 32, 32, 3).astype(np.float64)

        pipe = WanPipeline.from_pretrained(model)
        pipe.scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
        shape = (1, 16, 3, 4, 4)
        latents = torch.tensor(seeded_normal(int(np.prod(shape)), seed), dtype=torch.float32).reshape(shape)
        frames = pipe(prompt=prompt, negative_prompt="", num_frames=9, height=32, width=32,
                      num_inference_steps=4, guidance_scale=5.0, latents=latents, output_type="np").frames[0]
        diff = np.abs((frames * 255).round() - native).max()
        print(f"max pixel difference vs Diffusers: {diff:.0f}/255")
        if diff > 1:
            raise SystemExit("native pipeline does not match Diffusers")
        print("Native pipeline matches Diffusers.")


if __name__ == "__main__":
    main()
