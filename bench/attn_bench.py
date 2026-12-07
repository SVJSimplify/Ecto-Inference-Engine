#!/usr/bin/env python3
"""Attention kernel benchmark on Wan's real shapes: which attention is fastest on THIS GPU?

Times every attention implementation available here on one Wan2.1-1.3B self-attention call
(12 heads x 128 dims, fp16) and reports speed and error against PyTorch's memory-efficient kernel
(what Ecto uses on a T4 today). Also times a *sparse* (local-window) FlexAttention as a preview of
what sparse attention could save; its output differs by design, so no error is shown for it.

  python bench/attn_bench.py                     # 832x480: 33 and 81 frames
  python bench/attn_bench.py --tokens 14040      # one size
  python bench/attn_bench.py --json out.json

Optional backends are used when installed: sageattention (int8), xformers.
"""

import argparse
import json
import math
import sys
import time

import torch
import torch.nn.functional as F

sys.stdout.reconfigure(line_buffering=True)  # print line by line even when piped (| grep ...)

HEADS, HEAD_DIM = 12, 128
FRAME_TOKENS = 30 * 52  # 832x480 latent: (480/8/2) x (832/8/2) patches per latent frame


# (label, kernel_options) for FlexAttention. "default" = Triton's own choice (fails on Turing at d=128).
TILE_CONFIGS = [
    ("default", None),
    ("64x64,s1", {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1, "num_warps": 4}),
    ("64x32,s1", {"BLOCK_M": 64, "BLOCK_N": 32, "num_stages": 1, "num_warps": 4}),
    ("32x32,s1", {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1, "num_warps": 4}),
]


def tokens_for(frames: int) -> int:
    return ((frames - 1) // 4 + 1) * FRAME_TOKENS


def timed(fn, device, warmup=3, iters=10):
    for _ in range(warmup):
        out = fn()
    if device == "cuda":
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            out = fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / iters, out
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    return (time.perf_counter() - t0) * 1000 / iters, out


def candidates(q, k, v, device, n_tokens, window_frames):
    """Yield (name, callable, comparable-to-reference)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa(backend):
        def run():
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, k, v)
        return run

    yield "sdpa_auto", lambda: F.scaled_dot_product_attention(q, k, v), True
    yield "sdpa_mem_efficient", sdpa(SDPBackend.EFFICIENT_ATTENTION), True
    yield "sdpa_flash", sdpa(SDPBackend.FLASH_ATTENTION), True
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        yield "sdpa_cudnn", sdpa(SDPBackend.CUDNN_ATTENTION), True
    try:
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        flex = torch.compile(flex_attention, dynamic=False)

        # Sparse preview: each token attends only to tokens within +-window latent frames.
        def local(b, h, qi, ki):
            return (qi // FRAME_TOKENS - ki // FRAME_TOKENS).abs() <= window_frames

        # A compiled create_block_mask builds the mask tile by tile (no N x N materialisation: 8 GB at 81
        # frames). Newer PyTorch dropped the old `_compile=True` flag, so compile the function instead.
        try:
            mask = torch.compile(create_block_mask)(local, None, None, n_tokens, n_tokens, device=device)
        except Exception as exc:
            print(f"  (compiled block mask failed: {str(exc).splitlines()[0][:90]}; building it directly)")
            mask = create_block_mask(local, None, None, n_tokens, n_tokens, device=device)
        frames = math.ceil(n_tokens / FRAME_TOKENS)
        kept = min(frames, 2 * window_frames + 1) / frames
        # Triton's default tiles need more shared memory than Turing has (64 KB/SM): try smaller ones.
        for tag, opts in TILE_CONFIGS:
            yield f"flex_dense[{tag}]", (lambda o=opts: flex(q, k, v, kernel_options=o)), True
            yield (f"flex_sparse_local(+-{window_frames}f, ~{kept:.0%} pairs)[{tag}]",
                   (lambda o=opts: flex(q, k, v, block_mask=mask, kernel_options=o)), False)
    except Exception as exc:
        print(f"  (flex_attention unavailable: {str(exc).splitlines()[0][:100]})")
    try:
        from sageattention import sageattn

        yield "sageattn_int8", lambda: sageattn(q, k, v, tensor_layout="HND", is_causal=False), True
    except Exception as exc:
        print(f"  (sageattention not installed/usable: {str(exc).splitlines()[0][:100]})")
    try:
        import xformers.ops as xops

        def xf():  # xformers wants (B, N, H, D)
            return xops.memory_efficient_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)

        yield "xformers", xf, True
    except Exception:
        pass


def bench_size(n_tokens, device, dtype, window_frames):
    torch.manual_seed(0)
    shape = (1, HEADS, n_tokens, HEAD_DIM)
    q, k, v = (torch.randn(shape, device=device, dtype=dtype) for _ in range(3))
    flops = 4 * n_tokens * n_tokens * HEAD_DIM * HEADS
    ref = None
    rows = []
    for name, fn, comparable in candidates(q, k, v, device, n_tokens, window_frames):
        t0 = time.time()
        print(f"  timing {name} ...", end="", flush=True)  # Flex variants compile first (~1 min each)
        try:
            ms, out = timed(fn, device)
        except Exception as exc:
            print(f" unavailable ({time.time() - t0:.0f}s)", flush=True)
            rows.append({"kernel": name, "error": str(exc).splitlines()[0][:110]})
            continue
        print(f" {ms:.1f} ms ({time.time() - t0:.0f}s incl. compile)", flush=True)
        if name == "sdpa_mem_efficient":
            ref = out.float()
        rows.append({"kernel": name, "ms": round(ms, 2), "tflops": round(flops / ms / 1e9, 1), "_out": out if comparable else None})
    base = next((r["ms"] for r in rows if r["kernel"] == "sdpa_mem_efficient" and "ms" in r), None)
    for r in rows:
        out = r.pop("_out", None)
        if "ms" in r and base:
            r["speed_vs_mem_efficient"] = round(base / r["ms"], 2)
        if out is not None and ref is not None:
            r["rel_error_pct"] = round(100 * float((out.float() - ref).norm() / ref.norm()), 3)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="*", help="sequence lengths (default: 33 and 81 frames at 832x480)")
    ap.add_argument("--window", type=int, default=1, help="sparse preview: attend to +-N latent frames")
    ap.add_argument("--json", help="write results here")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    sizes = args.tokens or [tokens_for(33), tokens_for(81)]
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    cc = ".".join(map(str, torch.cuda.get_device_capability(0))) if device == "cuda" else "-"
    print(f"GPU: {gpu} (sm {cc}), torch {torch.__version__}, {HEADS} heads x {HEAD_DIM} dims, {dtype}")
    results = {"gpu": gpu, "cc": cc, "torch": torch.__version__, "sizes": {}}
    import warnings

    warnings.filterwarnings("ignore", message=".*kernel not used because.*")
    warnings.filterwarnings("ignore", message=".*runtime disabled.*")
    warnings.filterwarnings("ignore", message=".*only supports gpu architectures.*")
    for n in sizes:
        if device == "cuda":
            torch.cuda.empty_cache()
        print(f"\n== {n} tokens ({n // FRAME_TOKENS} latent frames) ==")
        rows = bench_size(n, device, dtype, args.window)
        results["sizes"][n] = rows
        print(f"{'kernel':<52}{'ms':>9}{'TFLOPS':>8}{'x vs mem-eff':>14}{'error %':>9}")
        for r in rows:
            if "error" in r:
                print(f"{r['kernel']:<52}  unavailable: {r['error']}")
            else:
                print(f"{r['kernel']:<52}{r['ms']:>9}{r['tflops']:>8}{r.get('speed_vs_mem_efficient', '-'):>14}{r.get('rel_error_pct', '-'):>9}")
        base = next((r["ms"] for r in rows if r["kernel"] == "sdpa_mem_efficient" and "ms" in r), None)
        if base:
            # Wan2.1-1.3B: 30 blocks, 2 passes per step (CFG), 30 steps.
            print(f"-> self-attention alone with the current kernel: ~{base * 30 * 2 * 30 / 1000:.0f} s per 30-step video")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
