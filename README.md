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
# (`ecto run` automatically hot-syncs runtime updates from the Ecto Update Server — zero recompile needed!)
ecto list
ecto update           # Instant (<1s) runtime hot-update without reinstalling
ecto update --full    # Recompile Rust CLI binary too when needed
ecto run Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "A sailboat crossing calm fjord waters at dawn, gentle waves, golden light" --frames 17 --compare --output out.mp4
ecto bench --compare --gpu auto
ecto serve --port 7432 --headless
```

## Web Workbench

```bash
npm install
npm run dev
```
