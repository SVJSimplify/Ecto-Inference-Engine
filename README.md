# Ecto — AI Image & Video Inference Engine

**Ecto** is a standalone, speed-first AI inference engine written in **Rust (`wgpu` + `axum` + `clap`)** with a **WebGPU & TypeScript Workbench** for benchmarking kernel fusion, step distillation, temporal frame caching, and tiered VRAM/RAM/NVMe streaming across GPUs from **2016 (GTX 10-series, Tesla P100, AMD Polaris)** to modern **Kaggle/Colab T4, L4, RTX 4090, and Apple Silicon**.

## Install Native Rust CLI (`ecto`)

```bash
cargo install --git https://github.com/<your-username>/<your-repo>
```

Or build from a cloned copy:

```bash
./install.sh
```

## CLI Usage

```bash
ecto bench --compare --gpu auto
ecto serve --port 7432 --headless
ecto run ecto-video-7b-24fps --steps 8 --frames 24
ecto list
ecto ps
```

## Web Workbench

```bash
npm install
npm run dev
```
