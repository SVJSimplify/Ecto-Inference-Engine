#!/usr/bin/env python3
"""PyTorch reference for `ecto native-bench`: times one Wan transformer forward pass.

Same shapes and random inputs as the Rust command, so the two numbers compare directly.
    python bench/torch_transformer_bench.py --transformer /path/to/Wan2.1-T2V-1.3B-Diffusers/transformer
"""

import argparse
import json
import time

import torch
from diffusers import WanTransformer3DModel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transformer", required=True)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--text-tokens", type=int, default=512)
    p.add_argument("--iters", type=int, default=3)
    p.add_argument("--dtype", choices=["f16", "f32", "bf16"], default="f16")
    args = p.parse_args()

    dtype = {"f16": torch.float16, "f32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    t0 = time.perf_counter()
    model = WanTransformer3DModel.from_pretrained(args.transformer, torch_dtype=dtype).to("cuda").eval()
    print(f"[torch] loaded in {time.perf_counter() - t0:.1f}s")
    cfg = model.config
    lf, lh, lw = (args.frames - 1) // 4 + 1, args.height // 8, args.width // 8
    latents = torch.randn(1, cfg.in_channels, lf, lh, lw, device="cuda", dtype=dtype)
    text = torch.randn(1, args.text_tokens, cfg.text_dim, device="cuda", dtype=dtype)
    timestep = torch.tensor([500.0], device="cuda")

    times = []
    with torch.inference_mode():
        for i in range(args.iters + 1):
            torch.cuda.synchronize()
            t = time.perf_counter()
            model(hidden_states=latents, timestep=timestep, encoder_hidden_states=text, return_dict=False)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            print(f"[torch] {'warmup' if i == 0 else f'forward {i}'}: {ms:.0f} ms")
            if i:
                times.append(ms)
    median = sorted(times)[len(times) // 2]
    print(f"TORCH_BENCH:{json.dumps({'median_forward_ms': round(median, 1), 'dtype': args.dtype})}")
    print(f"[torch] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    main()
