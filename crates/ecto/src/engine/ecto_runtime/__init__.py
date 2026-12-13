"""Ecto video runtime: runs real text-to-video diffusion models through Diffusers.

What Ecto adds on top of a plain Diffusers call:
- Per-family rules (Wan, LTX-Video, CogVideoX, HunyuanVideo, Mochi): valid frame counts,
  resolution multiples, native fps and T4/RTX defaults.
- Hardware-tuned precision policy: bf16 on Ampere/Ada/Blackwell (sm_80+), fp16 on Turing/T4
  (never slow emulated bf16), fp32 on non-P100 Pascal, plus optional --adaptive-precision.
- Smart memory plans ("none", "resident", "model", "group", "sequential"):
  "resident" runs text encoders on GPU once, evicts them to CPU, and keeps denoiser + VAE GPU-resident.
- Ecosystem kernel stack: optional SageAttention INT8/FP4 (--attn sage), Radial/SDPA dispatch,
  torchao int8/fp8 weight-only quantization (--quantize), torch.compile CUDA Graphs (--compile),
  and Diffusers step caching (First-Block Cache, TaylorSeer, PAB).
- Ecto original optimizations:
  - Motion-gated MLP token skipping (--motion-merge) to cut 60%+ FFN flops on static regions
  - Training-free asymmetric shallow negative CFG (--asymmetric-cfg)
  - Closed-loop latent velocity auto-throttle (--auto-throttle)
  - 2-GPU dual-device CFG, block-sharded pipeline model parallelism, sequence-split FFN & split 3D VAE decode (--mode max, --parallel-mode, --split-vae)
- Non-blocking stage profiler + NaN/Inf guard + SSIM/PSNR comparison (--compare).
"""

# Every module of the package. Imports between them form no cycle (checked by tests/runtime_units.py).
MODULES = ("base", "profile", "catalog", "vae", "local_models", "state", "loading", "quant", "doctor", "attention", "refine", "memory", "step_cache", "guidance", "parallel", "text_encoders", "lora", "output", "long_video", "region_edit", "studio_ops", "pipeline", "cli")
