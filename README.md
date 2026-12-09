# Ecto: open-source AI video generation and inference engine for cheap GPUs

[![Website](https://img.shields.io/badge/website-ecto--mu.vercel.app-ff8a3d)](https://ecto-mu.vercel.app)
[![Download Ecto Studio](https://img.shields.io/github/v/release/SVJSimplify/Ecto-Inference-Engine?filter=studio-v*&label=Ecto%20Studio&color=ff8a3d)](https://ecto-mu.vercel.app/download)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Docs](https://img.shields.io/badge/docs-install%20%26%20guides-informational)](https://ecto-mu.vercel.app/docs)

**Ecto** is a self-hosted, open-source inference engine for text-to-video models (Wan 2.1, Wan 2.2 TI2V-5B,
VACE, LTX-Video, CogVideoX) built on Diffusers. It makes Wan 2.1 **2.6x faster on a Tesla T4** (176 s against
452 s for stock Diffusers, same settings) with step skipping, few-step models, an int8 text encoder, memory
plans down to **4 GB of video memory**, two-GPU attention and a job server that keeps models loaded. It comes
with a command line (Rust), a generation runtime (Python/PyTorch), a local HTTP job API and **Ecto Studio**, a
desktop app.

**[Ecto Studio](https://ecto-mu.vercel.app)** (Windows, macOS, Linux; version 0.1, early release) makes
clips on **Kaggle's free GPUs** from any computer, or on your own NVIDIA card on Linux. Then it edits the same
clip: colours, light, camera, remove or add something in a marked area, make it longer, trim and speed, each as
a version you can go back to. **[Download Ecto Studio](https://ecto-mu.vercel.app/download)**

![Ecto Studio making an AI video clip](site/share.jpg)

**Status: experimental.** Everything below marked *measured* was measured on Kaggle 2x Tesla T4 with
Wan2.1 T2V 1.3B; the scripts are in [`bench/`](bench/). Everything marked *untested on a T4* is built and passes
the CPU tests but has not been timed on a GPU yet. The engine runs on Linux and WSL2 with an NVIDIA GPU (native
Windows is not supported yet; Studio on Windows and macOS uses Kaggle). Licensed under [Apache-2.0](LICENSE).

**Contents:** [Quick start](#quick-start) · [Results](#results-measured-kaggle-t4-wan21-t2v-13b-832x480-33-frames-30-steps-seed-42) ·
[Ecto Studio](#ecto-studio) · [Job API](#job-api) · [Options](#options) · [Roadmap](#roadmap) ·
[Website](https://ecto-mu.vercel.app) · [Docs](https://ecto-mu.vercel.app/docs)

## Quick start

```bash
curl -fsSL https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/install.sh | bash
ecto doctor                                        # once: measures this PC, writes ~/.ecto/profile.json
ecto run "A sailboat crossing calm fjord waters at dawn" --preset balanced --size 480p --seconds 2 -o boat.mp4
```

On Kaggle or Colab, prefix the install line with `!`. The installer sets up the Python runtime, builds the
`ecto` command if Rust is available (it continues without it if not), and installs a PyTorch that still
supports your GPU (PyTorch 2.15 drops Maxwell, Pascal and Volta, so those get 2.14 or older).

## Results (measured, Kaggle T4, Wan2.1 T2V 1.3B, 832x480, 33 frames, 30 steps, seed 42)

Times exclude model loading (paid once per process; `ecto serve` pays it once per session).

| Setting | GPUs | Time | Notes |
|---|---|---|---|
| Stock Diffusers (fp32 VAE) | 1 | 452 s | what most people run |
| Plain Ecto (no speedups) | 1 | 383 s | |
| **Ecto defaults** (step skipping + per-block compile) | 1 | **176 s** | 79.9% SSIM to the plain run (windowed SSIM) |
| Ecto defaults | 2 | **126 s** | the two guidance passes run on separate GPUs |
| Preset `turbo` / `fast` / `balanced` | 1 | 39 / 75 / 93 s | few-step presets, see below |
| Defaults, 81 frames | 1 | 687 s | attention grows with the square of the length |
| `ecto serve`, `balanced`, per job | 1 | ~86 s | model stays loaded |
| Defaults with 12 / 8 / 6 / 4 GB of video memory | 1 | 158 / 158 / 171 / 239 s | `--vram-limit`; layers are streamed when the model doesn't fit |
| Wan2.2 TI2V-5B: plain vs Ecto defaults | 1 | 216 s vs 151 s | |
| int8 text encoder: prompt encoding | 1 | 3.7 s instead of 23 s | |

> Similarity figures from before 2026-12-06 used a lenient single-window SSIM and were higher (e.g. 99.2% for
> the same defaults run that scores 79.9% with standard windowed SSIM). Only windowed SSIM is quoted now.

### Compared with WanGP (same T4, 1 GPU, same prompt, size, seed and steps)

| Mode | WanGP | Ecto | Result |
|---|---|---|---|
| Plain 30 steps | 352 s | 356 s | tie |
| Step skipping | 183 s (TeaCache), 86% SSIM to its own plain run | 176 s, 80% SSIM | Ecto 4% faster; WanGP stays closer to the plain result |
| Two GPUs on one clip | not supported | 126 s | Ecto |
| Fastest few-step modes | | | not compared yet |

## Using it

### Command line

```bash
ecto run "A red fox in snow"                       # PROMPT; model defaults to wan-1.3b
ecto run ltx "A red fox in snow"                   # MODEL PROMPT
ecto run "A red fox in snow" --preset draft --size 720p --seconds 3 --seed 7 -o fox.mp4
ecto run "A red fox in snow" --explain             # show the plan, don't generate
ecto run "A red fox in snow" -- --drafts 4 --nag-scale 4   # any runtime option after --
ecto edit fox.mp4 "the same fox at night"          # warm-start edit (--strength 0.6)
ecto doctor                                        # GPU family, speed tests, advice
ecto serve --workers auto                          # job API + studio on 127.0.0.1:7432
ecto pull | scan | import | list                   # models
```

Only the options you set are passed on, so presets fill in the rest. The old form `ecto run wan-1.3b --prompt
"..."` still works. The runtime can also be called directly:
`python ~/.ecto/repo/crates/ecto/src/engine/video_runner.py --model ... --prompt ... [options]`.

### Presets (Wan2.1 T2V 1.3B)

Plain names for people: `best` = `quality`; `draft`, `fast` and `balanced` keep their names. Times are measured on
one Kaggle T4 (480p, 2 s clip, model loaded); `--mode max` on two T4s is shown where measured.

| Preset | What it does | Measured |
|---|---|---|
| `draft` | FastWan 3 steps with the tiny decoder, latents saved for Sharpen. Apache-2.0 weights | 19.7 s on one T4, 14.8 s on two |
| `fastwan` | FastWan 3 steps with the full decoder. FastVideo distilled it with sparse attention; Ecto runs it dense | 29.8 s on one T4 |
| `lightning` | 2 steps with the StepBridge LoRA, NAG on, full decoder. **Non-commercial weights** | 31.7 s (14.1 s with `--vae tiny`) |
| `lightning4` | 4 steps with StepBridge's DMD2 weights. **Non-commercial weights** | untested |
| `turbo` | `fast` at half size, then a x2 upscale | 39 s |
| `fast` | CausVid LoRA 0.95, 8 steps, no guidance, tiny VAE | 75 s; sharp, glossy look |
| `balanced` | CausVid LoRA 0.6, 8 steps, guidance on the first 3 steps only, tiny VAE | 93 s; natural look |
| `quality` (`best`) | Step skipping (0.15), full fp16 VAE, auto compile = the defaults | 176 s (126 s on two T4s) |

**Sharpen:** a `draft` clip keeps its latents next to the MP4. Re-decode them with a better decoder, same scene, no
new render: `ecto sharpen clip.mp4` (LightVAE; `--vae full` for the sharpest).

### Ecto Studio

The desktop app for Windows, macOS and Linux (Tauri; version 0.1, early release). [Download it](https://ecto-mu.vercel.app/download).

- **Make clips:** describe the clip, pick a style (Draft, Fast, Good, Best), a shape (wide, tall, square), a size
  from 360p to 1080p and a length from 1 to 10 seconds. Live preview, Stop at any moment.
- **Edit the same clip:** colours, light, camera, remove or add in a marked box (VACE), longer, trim and speed.
  Each edit is a version; Sharpen re-renders a draft at full quality.
- **Where clips are made:** on Kaggle's free GPUs from any computer (one notebook cell; jobs and clips pass
  through the Ecto relay, end-to-end encrypted with AES-256-GCM, deleted after 24 hours), or on this computer
  with an NVIDIA card and the engine installed (Linux or WSL2).
- **Updates itself** with signed updates.

`ecto serve` also serves a simple studio page at `http://127.0.0.1:7432/`. Source: [`studio/`](studio/).

### Job API

`ecto serve` keeps models loaded; `--workers auto` runs one worker per GPU, so two T4s finish two clips at a time.

```bash
curl -s localhost:7432/v1/video/jobs -H 'Content-Type: application/json' \
     -d '{"prompt": "a red fox in snow", "preset": "balanced", "seconds": 2, "seed": 7}'
curl -N localhost:7432/v1/video/events             # live progress (server-sent events)
```

| Endpoint | |
|---|---|
| `POST /v1/video/jobs` | queue a job (`prompt` required; any runtime option, e.g. `preset`, `size`, `seconds`, `init_video`, `drafts`) |
| `GET /v1/video/jobs`, `GET /v1/video/jobs/{id}` | status, stage, step/total, metrics, error, log tail |
| `POST /v1/video/jobs/{id}/cancel` | queued: removed; running: stops at the next step |
| `GET /v1/video/events[?job=id]` | server-sent events for every job change |
| `GET /v1/video/outputs/{file}` | the finished MP4 |
| `GET /v1/ecto/profile` | this PC's `ecto doctor` profile |
| `GET /` | Ecto Studio |

The runtime also has a line-based server for scripts: `video_runner.py ... --serve`, then one JSON object of
options per line on stdin; each job prints `ECTO_JOB_DONE {...}` or `ECTO_JOB_ERROR {...}`.

## Options

Every run prints stage times, per-step times, peak VRAM per GPU, quality checks and the options used as
`ECTO_METRICS_JSON`.

**Size and length**

| Option | Effect |
|---|---|
| `--size 360p\|480p\|540p\|720p\|1080p` | Keeps the model's aspect; 1080p renders at half size and upscales x2 |
| `--seconds S` | Sets the frame count from the model's frame rate |
| `--width`, `--height`, `--frames`, `--fps` | Exact values (override the two above) |
| `--upscale 2 --upscaler esrgan\|lanczos` | Generate at half size and upscale (Real-ESRGAN compact, BSD-3) |
| `--interpolate 2 --interpolator flow\|blend` | Frame interpolation with optical-flow warping |
| `--frame-trade` | Generate about half the frames (about a quarter of the attention cost) and interpolate back to the same length. *Untested on a T4* |

**Speed**

| Option | Effect |
|---|---|
| `--cache fbc --cache-threshold 0.15` | First-block-cache step skipping (default) |
| `--cache calibrated` | Skip rule tuned per model from a calibration run. *Untested on a T4* |
| `--compile auto\|default` | Per-block `torch.compile`, compatible with step skipping. Compiled kernels are cached on disk |
| `--mode auto\|balanced\|max` | `max`: use both GPUs for one clip (parallel guidance, or a sequence split without guidance) |
| `--attn auto\|sdpa\|sage\|fa-turing` | Attention kernel. `auto` uses the fastest one `ecto doctor` measured. `fa-turing`: [flash-attention-turing](https://github.com/ssiu/flash-attention-turing), up to 2.19x faster than SDPA on a T4 per its README; build it with `bash bench/install_fa_turing.sh`. *Untested in Ecto* |
| `--quantize w8a8` | int8 x int8 matrix multiplies on tensor cores (sm_75+); halves the model's VRAM. *Untested on a T4* |
| `--text-encoder auto\|fp16\|int8` | int8 UMT5 text encoder, quantized once and cached |
| `--prompt-cache auto\|on\|off` | Reuse text embeddings for repeated prompts |
| `--transformer-weights`, `--lora a,b --lora-scale`, `--scheduler flow-euler --flow-shift --flow-sigmas`, `--timestep-embedding wan` | Few-step models: replace the denoiser, fuse LoRAs, set the noise levels |
| `--init-video clip.mp4 --init-strength 0.6` | Warm-start edit: re-noise a previous clip and run only the remaining steps (30 steps at 0.6: 10 run). *Untested on a T4* |

**Quality and judges**

| Option | Effect |
|---|---|
| `--nag on` (`--nag-scale 5 --nag-tau 2.5 --nag-alpha 0.25`) | [Normalized Attention Guidance](https://arxiv.org/abs/2505.21179): negative prompts for few-step runs at about +12% per step (paper, Wan) instead of +100% for guidance. With no `--negative-prompt`, Ecto writes one from the prompt (no people asked for: keeps people out; people asked for: guards hands and limbs). On in the few-step presets. *Untested on a T4* |
| `--drafts N` (`--draft-steps k`, `--draft-judge`) | Best of N with early rejection: each seed runs only its first 1-3 steps, a preview is judged by SigLIP (`google/siglip-so400m-patch14-384`, Apache-2.0) as prompt match minus the strongest unwanted concept, and the winner continues from where it stopped. *Untested on a T4* |
| `--quality-check on\|off` | Model-free checks on every finished clip: sharpness, burnt or crushed pixels, saturation, motion and sudden jumps, with plain warnings (on by default) |
| `--judge final` | Also score the finished clip with SigLIP and warn if an unwanted concept appears |
| `--vae full\|light\|tiny` | `light`: LightVAE-Pro decoder (Apache-2.0 weights; about 2x the full VAE's speed at PSNR within 0.1 dB per its paper; *untested on a T4*). `tiny`: TAEW2.1, about 0.8 s, softer |
| `--refine-steps K` | Draft, then K steps of the original model. Measured: changed little (36 dB PSNR from the draft) |
| `--coarse-steps N`, `--sparse-attn local\|learned`, `--prune-heads 0.1` | Experimental speed-for-quality trades. *Untested on a T4* |
| `--grain`, `--sharpen` | Film grain, unsharp mask |
| `--compare` | Also run plain Diffusers and report SSIM/PSNR |

**Inputs, long video, audio**

| Option | Effect |
|---|---|
| `--image path\|url` | Image-to-video (Wan2.2 TI2V-5B, Wan2.1 VACE 1.3B, LTX-Video) |
| `--extend N` | Continue the clip N more times from its own last frames (same models as `--image`) |
| `--audio mmaudio [--audio-prompt ...]` | Soundtrack via MMAudio. **Weights are CC BY-NC 4.0: non-commercial only** |

**Memory and diagnostics**

| Option | Effect |
|---|---|
| `--vram-limit GB` | Cap usable VRAM (tests the low-memory plans on a big GPU) |
| `--storage-dtype auto\|fp16\|off` | fp16 weights with fp32 maths for GPUs with slow fp16 (Maxwell, Pascal) |
| `--vae-precision auto\|fp16\|fp32` | Full-VAE decode precision; fp32 retry on overflow |
| `--profile` | GPU time split into attention, matmul, other and copies, with the top kernels |
| `--doctor` | Same as `ecto doctor` |

## What did not work (kept off by default)

| Feature | Result on a T4 |
|---|---|
| Asymmetric guidance + motion-gated FFN skipping | 57.6% SSIM, visibly different video |
| Block prefetch streaming | VAE decode 64 s -> 105 s |
| TaylorSeer cache | no effect |
| CFG cache | slower than plain step skipping, lower similarity |
| Extrapolated step skipping (`--cache-extrapolate`) | not faster, 62% vs 80% SSIM |
| Whole-model `torch.compile` with step skipping | disabled skipping; replaced by per-block compile |
| `cudnn.benchmark` with two GPUs | illegal memory access; off unless `ECTO_CUDNN_BENCHMARK=1` |
| FlexAttention on Turing | 14x slower than PyTorch's memory-efficient kernel |

## Benchmarking and diagnostics

```bash
ecto doctor                                                     # this PC's profile and advice
python bench/overnight.py --out /kaggle/working/overnight       # every feature, resumable (~4-5 h on 2x T4)
python bench/kaggle_t4_bench.py --out ./ecto_bench              # main settings, writes a markdown table
python bench/attn_bench.py                                      # every attention kernel on Wan shapes
python bench/doctor.py --real --bench /kaggle/working/overnight # is it Ecto or the benchmark?
```

[`bench/ecto_t4_reproduce.ipynb`](bench/ecto_t4_reproduce.ipynb) reproduces the main table and the WanGP
comparison on a free Kaggle T4 (~1.5 h). `bench/install_sage_sm75.sh` and `bench/install_fa_turing.sh` build
optional attention kernels for Turing GPUs.

## Tests

```bash
cargo test                          # Rust CLI
python tests/runner_smoke.py        # CPU: tiny random Wan and LTX pipelines -> real MP4s, no downloads
python tests/serve_api_smoke.py     # job API + studio page (after cargo build)
```

## Licensing notes

- **Ecto's code is licensed under [Apache-2.0](LICENSE)** (see also [NOTICE](NOTICE)): free to use, change and ship, including in commercial products. Model weights keep their own licences, listed below.
- `lightning` / `lightning4` download StepBridge weights. Their Hugging Face card says Apache-2.0 but the project
  repository says CC BY-NC-SA 4.0, so Ecto treats them as non-commercial and logs a notice.
- MMAudio weights (`--audio`) are CC BY-NC 4.0.
- `--vae light` installs ModelTC's `lightvae` package from a pinned commit; the weights are Apache-2.0, but the
  code repository has no licence file yet.
- flash-attention-turing has no licence file, so Ecto doesn't ship it; you build it yourself.
- `fastwan` (FastVideo) and the SigLIP judge are Apache-2.0.

## Roadmap

1. T4 tests of everything marked *untested* above, then promote the winners to defaults
2. Studio 0.1: desktop app (Tauri), Kaggle link, editing with versions (first release). Next: first-run setup of the local engine with `uv` and the right PyTorch for the detected GPU, so local clips work without the install command
3. Studio 0.2: extend, prompt enhancer (optional Gemma)
4. Test fleet: the same benchmark on T4, P100, an RTX 3060, a 4090 and an AMD card
5. Studio 0.3-0.4: timeline editor, audio, script-to-shots, consistent characters
6. Research: noise-level placement sweep, head-only mini steps
7. Native Windows; low-end GPUs (e.g. GeForce 920MX, 2 GB)

The `site/` folder is the website; the TypeScript/WebGPU workbench at the repo root (`npm run dev`) is an
experiment and not part of the video path.
