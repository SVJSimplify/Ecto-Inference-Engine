# Ecto video benchmark

Model Wan-AI/Wan2.1-T2V-1.3B-Diffusers, 17 frames 512x320, 12 steps, seed 42, dtype float16, memory plan model.

| config | total s | denoise s | VAE decode s | speed vs plain | peak VRAM MB | SSIM % / PSNR dB |
|---|---|---|---|---|---|---|
| plain (model offload, no cache, 1 GPU) | 66.32 | 32.9 | 13.57 | 1.0x | 12892 | ref / ref |
