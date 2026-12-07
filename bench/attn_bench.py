#!/usr/bin/env python3
"""Attention kernel benchmark on Wan's real shapes: which attention is fastest on THIS GPU?

Times every attention implementation available here on one Wan2.1-1.3B self-attention call
(12 heads x 128 dims, fp16) and reports speed and error against PyTorch's memory-efficient kernel
(what Ecto uses on a T4 today). Sparse rows attend to fewer pairs by design (their error is
reported but is expected to be non-zero).

Every kernel runs in its OWN process with a time limit: a kernel whose compile hangs is killed,
its stack is printed (so we can see where it hung), and the benchmark moves on.

  python bench/attn_bench.py                     # 832x480: 33 and 81 frames
  python bench/attn_bench.py --tokens 14040      # one size
  python bench/attn_bench.py --only sdpa_mem_efficient,int8_triton
  python bench/attn_bench.py --timeout 600 --json out.json

Optional backends are used when installed: sageattention (int8), xformers.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HEADS, HEAD_DIM = 12, 128
FRAME_TOKENS = 30 * 52  # 832x480 latent: (480/8/2) x (832/8/2) patches per latent frame
HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "crates" / "ecto" / "src" / "engine"

# (label, FlexAttention kernel_options). "default" = Triton's own choice (fails on Turing at d=128).
TILE_CONFIGS = [
    ("default", None),
    ("64x64s1", {"BLOCK_M": 64, "BLOCK_N": 64, "num_stages": 1, "num_warps": 4}),
    ("64x32s1", {"BLOCK_M": 64, "BLOCK_N": 32, "num_stages": 1, "num_warps": 4}),
    ("32x32s1", {"BLOCK_M": 32, "BLOCK_N": 32, "num_stages": 1, "num_warps": 4}),
]


def tokens_for(frames: int) -> int:
    return ((frames - 1) // 4 + 1) * FRAME_TOKENS


def kernel_names(window: int):
    names = ["sdpa_auto", "sdpa_mem_efficient", "sdpa_flash", "sdpa_cudnn"]
    for tag, _ in TILE_CONFIGS:
        names += [f"flex_dense[{tag}]", f"flex_local+-{window}[{tag}]"]
    # (A Triton int8 kernel was dropped: on a T4, Triton attention ran at 0.2-2.9 TFLOPS vs 13 for PyTorch's.)
    names += ["ecto_sparse_local", "ecto_sparse_local_81", "sageattn_int8", "xformers"]
    return names


# ------------------------------------------------------------------ child: one kernel


def build_kernel(name, q, k, v, n_tokens, window):
    """Return a zero-arg callable for kernel `name` (raises if unavailable)."""
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def sdpa(backend):
        def run():
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, k, v)
        return run

    if name == "sdpa_auto":
        return lambda: F.scaled_dot_product_attention(q, k, v)
    if name == "sdpa_mem_efficient":
        return sdpa(SDPBackend.EFFICIENT_ATTENTION)
    if name == "sdpa_flash":
        return sdpa(SDPBackend.FLASH_ATTENTION)
    if name == "sdpa_cudnn":
        return sdpa(SDPBackend.CUDNN_ATTENTION)
    if name.startswith("flex_"):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        tag = name[name.index("[") + 1:-1]
        opts = dict(TILE_CONFIGS)[tag]
        flex = torch.compile(flex_attention, dynamic=False)
        if name.startswith("flex_dense"):
            return lambda: flex(q, k, v, kernel_options=opts)

        def local(b, h, qi, ki):
            return (qi // FRAME_TOKENS - ki // FRAME_TOKENS).abs() <= window

        try:
            mask = torch.compile(create_block_mask)(local, None, None, n_tokens, n_tokens, device=q.device.type)
        except Exception:
            mask = create_block_mask(local, None, None, n_tokens, n_tokens, device=q.device.type)
        return lambda: flex(q, k, v, block_mask=mask, kernel_options=opts)
    if name.startswith("ecto_sparse_local"):  # the exact code path Ecto's --sparse-attn local uses
        sys.path.insert(0, str(ENGINE))
        import video_runner as vr

        sa = vr.SparseAttention(torch, frame_tokens=FRAME_TOKENS, window=window, anchor_frames=1)
        sa.step, sa.dense_steps = 1, 0
        return lambda: sa.attend(q, k, v)
    if name == "sageattn_int8":
        from sageattention import sageattn

        return lambda: sageattn(q, k, v, tensor_layout="HND", is_causal=False)
    if name == "xformers":
        import xformers.ops as xops

        return lambda: xops.memory_efficient_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    raise ValueError(name)


def run_one(name, n_tokens, window, out_path, timeout):
    import faulthandler

    # If this kernel hangs (e.g. a Triton compile), print every thread's stack just before the parent kills us.
    faulthandler.dump_traceback_later(max(5, timeout - 10), exit=True)
    import warnings

    import torch
    import torch.nn.functional as F

    warnings.filterwarnings("ignore")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    torch.manual_seed(0)
    shape = (1, HEADS, n_tokens, HEAD_DIM)
    q, k, v = (torch.randn(shape, device=device, dtype=dtype) for _ in range(3))
    res = {"kernel": name}
    t0 = time.time()
    try:
        fn = build_kernel(name, q, k, v, n_tokens, window)
        out = fn()  # first call compiles
        if device == "cuda":
            torch.cuda.synchronize()
        res["first_call_s"] = round(time.time() - t0, 1)
        iters = 10
        if device == "cuda":
            for _ in range(2):
                fn()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                out = fn()
            end.record()
            torch.cuda.synchronize()
            ms = start.elapsed_time(end) / iters
        else:
            t1 = time.perf_counter()
            for _ in range(3):
                out = fn()
            ms = (time.perf_counter() - t1) * 1000 / 3
        flops = 4 * n_tokens * n_tokens * HEAD_DIM * HEADS
        res.update(ms=round(ms, 2), tflops=round(flops / ms / 1e9, 2))
        try:  # error vs exact attention
            from torch.nn.attention import SDPBackend, sdpa_kernel

            backend = SDPBackend.EFFICIENT_ATTENTION if device == "cuda" else SDPBackend.MATH
            with sdpa_kernel(backend):
                ref = F.scaled_dot_product_attention(q, k, v).float()
            res["rel_error_pct"] = round(100 * float((out.float() - ref).norm() / ref.norm()), 3)
        except Exception:
            pass
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {str(exc).splitlines()[0][:140] if str(exc) else ''}"
    Path(out_path).write_text(json.dumps(res))
    faulthandler.cancel_dump_traceback_later()


# ------------------------------------------------------------------ parent: orchestrate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="*", help="sequence lengths (default: 33 and 81 frames at 832x480)")
    ap.add_argument("--window", type=int, default=1, help="sparse rows: attend to +-N latent frames")
    ap.add_argument("--only", default="", help="comma-separated kernel names to run")
    ap.add_argument("--timeout", type=int, default=420, help="seconds per kernel (compile included)")
    ap.add_argument("--json", help="write results here")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        run_one(args.one, args.tokens[0], args.window, args.out, args.timeout)
        return 0

    import torch

    sys.stdout.reconfigure(line_buffering=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    cc = ".".join(map(str, torch.cuda.get_device_capability(0))) if device == "cuda" else "-"
    print(f"GPU: {gpu} (sm {cc}), torch {torch.__version__}, {HEADS} heads x {HEAD_DIM} dims; "
          f"each kernel in its own process, {args.timeout}s limit")
    sizes = args.tokens or [tokens_for(33), tokens_for(81)]
    names = [n for n in kernel_names(args.window) if not args.only or n in args.only.split(",")]
    names = [n for n in names if n != "ecto_sparse_local_81"]  # (alias kept for --only compatibility)
    results = {"gpu": gpu, "cc": cc, "sizes": {}}
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"attn_bench_{os.getpid()}.json"
    for n in sizes:
        print(f"\n== {n} tokens ({n // FRAME_TOKENS} latent frames) ==")
        rows = []
        for name in names:
            t0 = time.time()
            print(f"  {name:<34}", end="", flush=True)
            tmp.unlink(missing_ok=True)
            cmd = [sys.executable, "-u", __file__, "--one", name, "--tokens", str(n), "--window", str(args.window),
                   "--out", str(tmp), "--timeout", str(args.timeout)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout + 30)
                if tmp.is_file():
                    r = json.loads(tmp.read_text())
                elif "Timeout" in (p.stderr or ""):
                    r = {"kernel": name, "error": "HUNG"}
                    print(f"HUNG after {time.time() - t0:.0f}s; where it was stuck:\n" + "\n".join(
                        "      " + line for line in p.stderr.strip().splitlines()[:25]))  # innermost frames first
                else:
                    last = ((p.stderr or p.stdout).strip().splitlines() or [""])[-1][:120]
                    r = {"kernel": name, "error": f"crashed (exit {p.returncode}): {last}"}
            except subprocess.TimeoutExpired:
                r = {"kernel": name, "error": f"HUNG > {args.timeout + 30}s (killed)"}
            rows.append(r)
            if "error" in r:
                if r["error"] != "HUNG":
                    print(f"unavailable: {r['error']}")
            else:
                print(f"{r['ms']:>9} ms {r['tflops']:>6} TFLOPS  err {r.get('rel_error_pct', '-'):>7}%  "
                      f"(first call {r['first_call_s']}s)")
        base = next((r["ms"] for r in rows if r["kernel"] == "sdpa_mem_efficient" and "ms" in r), None)
        if base:
            print("  -> speed vs mem-efficient: " + ", ".join(
                f"{r['kernel']} {base / r['ms']:.2f}x" for r in rows if "ms" in r and r["kernel"] != "sdpa_mem_efficient"))
            print(f"  -> self-attention with the current kernel: ~{base * 30 * 2 * 30 / 1000:.0f} s per 30-step video "
                  f"(30 blocks x 2 passes x 30 steps)")
        results["sizes"][n] = rows
    tmp.unlink(missing_ok=True)
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
