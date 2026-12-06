# Ecto — fast open-source video generation on cheap GPUs

**Ecto** is an inference engine for open text-to-video models (Wan2.1, LTX-Video, CogVideoX). It runs
them through Diffusers and stacks speedups on top: step skipping, few-step distillation, a light VAE,
two-GPU guidance, and a server mode that keeps models loaded. The CLI is Rust (`clap`); the generation
runtime is an embedded Python/PyTorch runner.

**Status:** experimental. Measured on Kaggle 2× Tesla T4 with Wan2.1 T2V 1.3B. Other GPUs and models
are supported by the code but not yet benchmarked.

## Results (Kaggle T4, Wan2.1 T2V 1.3B, 832×480, 33 frames, seed 42)

Times exclude model loading (~85 s, paid once per process; `--serve` pays it once per session).
Similarity is SSIM against plain Diffusers at 30 steps.

| Setting | GPUs | Time | Speedup | Similarity |
|---|---|---|---|---|
| Diffusers, plain 30 steps | 1 | 468 s | 1.0× | reference |
| Ecto step skip (FBC 0.10) | 1 | 294 s | 1.6× | 99.6% |
| Ecto step skip + per-block compile | 1 | 278 s | 1.7× | 99.6% |
| Ecto step skip, two-GPU guidance | 2 | 195 s | 2.4× | 99.6% |
| Ecto step skip + light VAE, two GPUs | 2 | **139 s** | **3.4×** | 99.4% |
| Ecto CausVid LoRA, 8 steps | 1 | 140 s | 3.3× | different video by design |
| **Ecto `--preset fast`** (CausVid + light VAE) | 1 | **78 s** | **6.0×** | different video by design |
| **Ecto `--preset balanced`** | 1 | **~70 s** + text | **~6.5×** | different video by design |

`balanced` timing used a cached prompt (text encoding 0 s); a new prompt adds ~25 s on a T4.
CausVid output is sharper and more saturated than plain Wan; `balanced` keeps a more natural look
(checked by eye on dog, skateboard and piano prompts).

### Compared with WanGP (same T4, 1 GPU, same prompt/size/seed)

| Mode | WanGP | Ecto | Notes |
|---|---|---|---|
| Plain 30 steps | **352 s** | 464 s | WanGP's VAE decode (fp16) and per-step speed were faster |
| Step skipping | 183 s (TeaCache ×2, 86% SSIM to its own plain; MagCache ×2 changed the scene, 47%) | 278 s (99.6% SSIM) | Not equal quality; higher-threshold Ecto runs are being measured |
| CausVid 8 steps (cached prompt) | 71 s | **~54 s** (light VAE) | Ecto faster |
| Two GPUs | not supported | 139 s | |

Fixes for the gaps are in `main` and awaiting re-benchmark: fp16 full-VAE decode on sm_70+ (WanGP's
approach; 64 s → ~11 s expected), automatic per-block `torch.compile`, and a SageAttention 1 test on T4.

## Install

**Linux / macOS / WSL2:**
```bash
curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | bash
```

**Kaggle / Colab cell:**
```python
!curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | bash
```

The installer sets up the Python runtime, builds the `ecto` CLI if Rust is available (and continues
without it if not), and installs a PyTorch that still supports your GPU on Maxwell/Pascal/Volta cards.
Windows (native) is not supported yet.

## Usage

```bash
# Generate with the CLI
ecto pull Wan-AI/Wan2.1-T2V-1.3B-Diffusers
ecto run wan-1.3b --prompt "A sailboat crossing calm fjord waters at dawn" --output out.mp4

# Or call the runtime directly (presets, newest options)
python ~/.ecto/repo/crates/ecto/src/engine/video_runner.py \
  --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --prompt "A sailboat crossing calm fjord waters at dawn" \
  --preset balanced --output out.mp4
```

### Presets (Wan2.1 T2V 1.3B)

| Preset | What it sets | Look |
|---|---|---|
| `fast` | CausVid LoRA 0.95, 8 steps, no CFG, light VAE | sharpest, glossy/CG on natural scenes |
| `balanced` | CausVid LoRA 0.6, 8 steps, CFG 1.5 on the first 3 steps only, light VAE | natural, recommended |
| `quality` | Step skip (FBC 0.10), light VAE, auto compile | closest to plain Wan |

Flags you pass yourself override the preset. `fast` and `balanced` need Wan2.1 T2V 1.3B; `quality`
works with any supported model.

### Server mode

Keeps the process and text encoder alive between jobs. Send one JSON object of overrides per line:

```bash
python video_runner.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt x --output unused.mp4 --serve
{"prompt": "a red fox in snow", "seed": 7, "output": "fox.mp4"}
{"prompt": "a boat at dawn", "output": "boat.mp4", "preset": "fast"}
quit
```

Each job prints `ECTO_JOB_DONE {...}` or `ECTO_JOB_ERROR {...}`; a failed job does not stop the server.

### Main options

| Option | Effect |
|---|---|
| `--preset fast\|balanced\|quality` | Measured settings bundles (above) |
| `--cache fbc --cache-threshold 0.10` | First-Block Cache step skipping |
| `--lora owner/repo::file.safetensors --lora-scale` | Fuse a LoRA (e.g. CausVid) |
| `--cfg-steps N` | Classifier-free guidance only for the first N steps, one pass per step after |
| `--vae tiny` | Light VAE decoder (TAEW2.1): ~0.8 s decode, softer fine detail |
| `--vae-precision auto\|fp16\|fp32` | Full-VAE decode precision; auto = fp16 on sm_70+, fp32 retry on overflow |
| `--compile auto\|default` | Per-block `torch.compile` (compatible with step skipping) |
| `--mode max` | Use both GPUs: parallel guidance passes, or sequence split when CFG is off |
| `--prompt-cache auto\|on\|off` | Reuse text embeddings from disk for repeated prompts |
| `--storage-dtype auto\|fp16\|off` | fp16 weights with fp32 compute for GPUs with slow fp16 (Maxwell/Pascal) |
| `--compare` | Also run plain Diffusers and report SSIM/PSNR |

Every run prints stage timings, peak VRAM per GPU and the options used as `ECTO_METRICS_JSON`.

## What did not work (kept off by default)

| Feature | Result on T4 |
|---|---|
| Asymmetric CFG + motion-gated FFN skipping | 57.6% SSIM, visibly different video |
| Block prefetch streaming | VAE decode 64 s → 105 s |
| TaylorSeer cache | no effect (identical output, no speedup) |
| CFG cache | slower than plain FBC with lower similarity |
| Whole-model `torch.compile` with step skipping | disabled skipping (382 s); replaced by per-block compile |
| `cudnn.benchmark` with two GPUs | illegal memory access; now off unless `ECTO_CUDNN_BENCHMARK=1` |

## Benchmarking

```bash
python bench/kaggle_t4_bench.py --out ./ecto_bench            # all rounds, writes a markdown table
python bench/kaggle_t4_bench.py --out ./ecto_bench --resume   # skip rounds already done
python bench/kaggle_t4_bench.py --out ./ecto_bench --only "fp16 vae"
```

## Tests

```bash
cargo test                     # Rust CLI
python tests/runner_smoke.py   # CPU: tiny random Wan + LTX pipelines -> real MP4s, no downloads
```

## Roadmap

- Re-benchmark the fp16 VAE, compile and SageAttention fixes against WanGP
- Compressed (int8) text encoder so text encoding fits beside the model on 16 GB cards
- `--preset` and `--serve` in the Rust CLI; Python API / HTTP server
- Low-end GPUs (e.g. GeForce 920MX, 2 GB) and a native Windows installer
- Small-size generation + upscale + frame interpolation

## Web Workbench

An experimental TypeScript/WebGPU UI lives in the repo (`npm install && npm run dev`). It is not
part of the video speed path.
