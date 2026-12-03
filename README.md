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
ecto pull black-forest-labs/FLUX.1-schnell
ecto pull Wan-AI/Wan2.1-T2V-1.3B

# 2. Auto-discover models already downloaded in Hugging Face, Ollama, or Kaggle
ecto scan
ecto scan --path /kaggle/input

# 3. Zero-copy import any existing local file or folder
ecto import ~/.ollama/models/blobs/sha256-... --name my-ollama-model
ecto import ./weights/model.safetensors

# 4. Run or benchmark any discovered/pulled model
ecto list
ecto run flux-1-schnell --steps 4
ecto bench --compare --gpu auto
ecto serve --port 7432 --headless
```

## Web Workbench

```bash
npm install
npm run dev
```
