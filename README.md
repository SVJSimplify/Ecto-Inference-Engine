# Ecto — AI Image & Video Inference Engine

**Ecto** is a standalone, speed-first AI inference engine written in **Rust (`wgpu` + `axum` + `clap`)** with a **WebGPU & TypeScript Workbench** for benchmarking kernel fusion, step distillation, temporal frame caching, and tiered VRAM/RAM/NVMe streaming across GPUs from **2016 (GTX 10-series, Tesla P100, AMD Polaris)** to modern **Kaggle/Colab T4, L4, RTX 4090, and Apple Silicon**.

## Single-Command Install

**Terminal (Linux / macOS / WSL2):**
```bash
curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | bash
```

**Kaggle / Google Colab Notebook Cell (must include `!` at the start):**
```python
!curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | bash
```

Or if Rust is already installed:

```bash
cargo install --git https://github.com/SVJSimplify/Ecto-Inference-Engine
```

## Pull, Scan & Import Any Model Format

Ecto natively inspects **Safetensors**, **GGUF** (including Ollama blobs), **ONNX**, **PyTorch (`.pt`/`.pth`/`.bin`/`.ckpt`)**, and **Diffusers** directories:

```bash
# 1. Pull directly from Hugging Face Hub or any weight URL
ecto pull Wan-AI/Wan2.1-T2V-1.3B-Diffusers
ecto pull Lightricks/LTX-Video

# 2. Auto-discover models already downloaded in Hugging Face, Ollama, or Kaggle
ecto scan
ecto scan --path /kaggle/input

# 3. Zero-copy import any existing local file or folder
ecto import ~/.ollama/models/blobs/sha256-... --name my-ollama-model
ecto import ./weights/model.safetensors

# 4. Generate real MP4 videos & compare Baseline vs Ecto speed/quality
ecto list
ecto update           # Rebuild the binary (and its embedded video runtime) from GitHub
ecto run wan-1.3b --prompt "A sailboat crossing calm fjord waters at dawn, gentle waves, golden light" --compare --output out.mp4
ecto bench --compare --gpu auto
ecto serve --port 7432 --headless
```

## Real video generation (Kaggle T4 and other GPUs)

`ecto run` drives real text-to-video models through Diffusers. Image-only models are refused
when you ask for a video file instead of silently writing a still image.

| Alias | Model | Valid frames | Native fps | T4 default |
|---|---|---|---|---|
| `wan-1.3b` | Wan-AI/Wan2.1-T2V-1.3B-Diffusers | 4k+1 | 16 | 33 frames, 832x480 |
| `ltx` | Lightricks/LTX-Video | 8k+1 | 24 | 49 frames, 704x480 |
| `wan2.2-5b` | Wan-AI/Wan2.2-TI2V-5B-Diffusers | 4k+1 | 16 | group offload on 16 GB |
| `cogvideox-2b` | THUDM/CogVideoX-2b | 4k+1 | 8 | 49 frames, 720x480 |

What the runtime decides for you:

- **Precision:** bf16 only on GPUs that run it natively (sm_80+). On a T4, PyTorch reports bf16 as
  supported through emulation, so Ecto uses fp16. Wan's VAE stays in fp32. NaN/Inf latents stop
  the run with a hint instead of writing a black video.
- **Memory:** all on GPU, model offload, block-level group offload or sequential offload, chosen
  from free VRAM and component sizes (`--offload` to override).
- **Step cache:** Diffusers' First-Block Cache by default (`--cache fbc|taylorseer|pab|off`,
  `--cache-threshold`). Higher thresholds are faster and drift further from the uncached video.
- **Profiling:** text encode, denoise (per step), VAE decode and export times, peak VRAM, printed
  as `ECTO_METRICS_JSON`. `--compare` adds an uncached baseline with SSIM/PSNR.

### Kaggle (GPU T4 x2)

```bash
pip install -q -U diffusers transformers accelerate ftfy sentencepiece imageio-ffmpeg
git clone https://github.com/SVJSimplify/Ecto-Inference-Engine && cd Ecto-Inference-Engine
# Without building Rust, call the runtime directly:
python crates/ecto/src/engine/video_runner.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
  --prompt "A sailboat crossing calm fjord waters at dawn" --output out.mp4 --compare
# Full benchmark table (plain vs First-Block Cache vs TaylorSeer):
python bench/kaggle_t4_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers
```

Add `--mode max` to use every resource: on 2 GPUs (Kaggle T4 x2) the two guidance passes run
at the same time, one per GPU, with output identical to the single-GPU run. It also keeps more
of the model in VRAM and uses all CPU threads. Models with two experts (Wan 2.2 A14B) and
models without guidance stay on one GPU.

### Tests

```bash
cargo test                     # Rust: aliases, runner arguments, embedded runtime
python tests/runner_smoke.py   # CPU: tiny random Wan + LTX pipelines -> real MP4s, no downloads
```

## Native engine (Rust on Candle, no Python)

`ecto run --native` runs the whole Wan 2.1 text-to-video pipeline in Ecto's own Rust code:
tokenizer, UMT5 text encoder, transformer, flow sampler, VAE decoder and MP4 export.
Components load one at a time and are freed after use, so peak VRAM is the largest one
(the UMT5 encoder, ~11 GB in fp16), not their sum.

| Component | Check against Diffusers / transformers |
|---|---|
| UMT5 text encoder | max abs diff 9.5e-7 (f32) |
| Wan 2.1 transformer (T2V) | 8.3e-7 (f32), 2.4e-3 (f16) |
| Flow-matching Euler sampler | sigmas and trajectory match |
| Wan VAE decoder (cached, frame by frame) | 3.2e-6 (f32) |
| Whole pipeline, same noise | identical pixels (`tests/native_e2e.py`) |

Not native yet: the UniPC sampler Diffusers uses by default for Wan (the native Euler
sampler needs more steps for similar quality, e.g. `--steps 50`), image-to-video, Wan 2.2,
step caching and two-GPU guidance.

Kaggle T4:

```bash
export CUDA_COMPUTE_CAP=75            # T4
cargo build --release --features cuda
huggingface-cli download Wan-AI/Wan2.1-T2V-1.3B-Diffusers
./target/release/ecto run wan-1.3b --native --steps 50 --prompt "A sailboat at dawn" --output native.mp4
# Transformer speed only, Rust vs PyTorch on the same inputs:
./target/release/ecto native-bench --transformer <snapshot>/transformer
python bench/torch_transformer_bench.py --transformer <snapshot>/transformer
```

Tests: `cargo test` checks every component against committed fixtures
(`python tests/make_native_fixtures.py` regenerates them); `python tests/native_e2e.py`
compares the full pipeline with Diffusers.

## Web Workbench

```bash
npm install
npm run dev
```
