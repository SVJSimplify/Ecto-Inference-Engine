# Ecto — fast open-source video generation on cheap GPUs

**Ecto** is an inference engine for open text-to-video models (Wan2.1, LTX-Video, CogVideoX). It runs
them through Diffusers and stacks speedups on top: step skipping, few-step distillation, a light VAE,
two-GPU guidance, and a server mode that keeps models loaded. The CLI is Rust (`clap`); the generation
runtime is an embedded Python/PyTorch runner.

**Status:** experimental. Measured on Kaggle 2× Tesla T4 with Wan2.1 T2V 1.3B. Other GPUs and models
are supported by the code but not yet benchmarked.

> **Correction (2026-12-06):** similarity numbers in the tables below marked "(global)" were measured with a
> lenient single-window SSIM. Standard windowed SSIM (what other tools and the WanGP comparison use) is much
> lower for the same videos — e.g. Ecto defaults: 99.2% global vs 79.9% windowed. Those rows are being
> re-measured with windowed SSIM; until then, do not compare them with other tools' SSIM.

## Results (Kaggle T4, Wan2.1 T2V 1.3B, 832×480, 33 frames, 30 steps, seed 42)

Times exclude model loading (~75–95 s, paid once per process; `--serve` pays it once per session)
and include text encoding (~21 s on a T4 for a new prompt, ~0 s with the prompt cache).
Two baselines: **stock Diffusers** (its default fp32 VAE, what most users run) and **Diffusers with an
fp16 VAE** (same decode as Ecto, the fairer like-for-like). Similarity is SSIM against the fp16-VAE
Diffusers video. All Ecto rows use the full VAE in fp16.

| Setting (1 GPU) | Time | vs stock Diffusers | vs fp16-VAE Diffusers | Similarity (global) |
|---|---|---|---|---|
| Stock Diffusers (fp32 VAE) | 468 s | 1.0× | – | – |
| Diffusers, fp16 VAE | 383 s | 1.22× | 1.0× | reference |
| Ecto plain + compile | 356 s | 1.31× | 1.07× | 99.96% |
| Ecto step skip 0.10 + compile | 208 s | 2.25× | 1.84× | 99.6% |
| **Ecto defaults** (step skip 0.15 + compile) | **169 s** | **2.77×** | **2.27×** | **99.2%** |
| Ecto step skip 0.20 + compile | 139 s | 3.37× | 2.76× | 97.7% |
| Ecto step skip 0.25 + compile | 130 s | 3.60× | 2.94× | 97.6% |
| Ecto CausVid LoRA, 8 steps | 80 s | 5.85× | 4.76× | different video by design |

The stock-Diffusers row was measured in an earlier session on the same Kaggle T4 setup; the benchmark
script now runs both baselines in one session (`stock diffusers` and `plain` rounds).

With the light VAE (`--vae tiny`, ~0.8 s decode instead of ~11 s, softer fine detail):

| Setting | GPUs | Time |
|---|---|---|
| `--preset fast` (CausVid + light VAE) | 1 | 78 s |
| `--nag on` (`--nag-scale 5 --nag-tau 2.5 --nag-alpha 0.25`) | Normalized Attention Guidance ([paper](https://arxiv.org/abs/2505.21179), MIT reference code): negative prompts for guidance-1 (few-step) runs; paper reports about +12% per step on Wan vs +100% for CFG. On in `lightning`/`lightning4`. With no `--negative-prompt`, Ecto writes one from the prompt (no people asked for: keeps people out; people asked for: guards hands/limbs). Not yet tuned for 1.3B on a T4 |
| `--vae light` | LightVAE-Pro decoder for Wan 2.1 latents (`lightx2v/LightVAE`, `lightvae-pro-wan21-decoder.safetensors`, weights Apache-2.0). Paper (H100): about 2x the full VAE's decode speed at PSNR within 0.1 dB. Installs ModelTC's `lightvae` package (pinned commit; that GitHub repo has no licence file yet) on first use. fp16 with an fp32 fallback. Not yet measured on a T4 |
| `--drafts N` (`--draft-steps k`, `--draft-judge`) | Best-of-N with early rejection: each seed runs only its first k steps (default about 10% of the steps, 1-3), the model's clean-video estimate is previewed with the tiny VAE and judged by SigLIP (`google/siglip-so400m-patch14-384`, Apache-2.0): prompt match minus the strongest unwanted concept from the negative prompt (e.g. "people" when none were asked for). The winner resumes from step k, so a rejected seed costs k steps, not a clip. Untested on a T4 |
| `--quality-check on` (default), `--judge final` | Every run logs model-free checks on the finished frames: sharpness, burnt or crushed pixels, saturation, motion and sudden jumps, with plain warnings. `--judge final` also scores the finished clip with SigLIP and warns when an unwanted concept appears |
| `--frame-trade` | Generates about half the frames (4k+1), which cuts attention cost to about a quarter, then fills in every other frame with the existing `--interpolator` (optical flow by default) so length and fps stay the same. Experimental: in-betweens can smear on fast motion. Untested on a T4 |
| `--init-video clip.mp4 --init-strength 0.6` | Warm start for edits (SDEdit): encodes a previous clip with the VAE, re-noises it to the schedule step nearest the strength and runs only the remaining steps with the new prompt (30 steps, shift 3, strength 0.6: 10 steps run). In `ecto serve`, pass a previous job's output as `init_video`. Untested on a T4 |
| `--attn fa-turing` | Routes fp16 attention (head dim 64/96/128, no mask) through [ssiu/flash-attention-turing](https://github.com/ssiu/flash-attention-turing), a FlashAttention-2 port for Turing; its README reports up to 2.19x faster forward attention than SDPA on a T4. That repo has no licence file, so Ecto doesn't ship it: build it with `bash bench/install_fa_turing.sh` (prints error and speed vs SDPA). Falls back to SDPA on any error. Not yet measured in Ecto |
| `--transformer-weights` | Replace the denoiser with a distilled checkpoint (file or `owner/repo::path.safetensors`); refuses partial matches |
| `--scheduler flow-euler` + `--flow-shift` | Euler on the few-step distilled sigma grid (knots 1→0, shift-warped, first capped at 0.999) |
| `--timestep-embedding wan` | Original-Wan float64 timestep embedding, for checkpoints distilled in the Wan code base |
| `--preset balanced` | 1 | ~70 s + text |
| Step skip 0.10 + light VAE, two-GPU guidance | 2 | 139 s |

CausVid output is sharper and more saturated than plain Wan; `balanced` keeps a more natural look
(checked by eye on dog, skateboard and piano prompts).

### Compared with WanGP (same T4, 1 GPU, same prompt/size/seed/steps, full VAE)

WanGP ran with SDPA attention and memory profile 3 (model fully on GPU). WanGP reused its prompt
encoding between runs (text 0 s); Ecto's times below include ~21 s of text encoding unless noted.

| Mode | WanGP | Ecto | Result |
|---|---|---|---|
| Plain 30 steps | 352 s | 356 s (336 s without text) | tie |
| Step skipping | 183 s, TeaCache ×2, 86% SSIM to its own plain (MagCache ×2: 183 s, 47%, different scene) | **139 s at 97.7%** (step skip 0.20) | **needs re-measurement:** Ecto's 97.7% is global SSIM, WanGP's 86% is windowed |
| CausVid 8 steps | 71 s | 80 s (**59 s** without text) | Ecto faster with a cached prompt |
| Two GPUs | not supported | supported | Ecto |

Per denoising step Ecto (compile) takes ~10.2 s vs WanGP ~11.4 s; VAE decode is equal (~11 s, both fp16).
Ecto's remaining gap is first-run text encoding: the 12.5 GB text encoder and the model do not fit on a
16 GB T4 together, so Ecto swaps them; WanGP uses a smaller int8 text encoder.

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
ecto doctor                                   # once: measures this PC, writes ~/.ecto/profile.json
ecto run "A sailboat crossing calm fjord waters at dawn" --preset fast --size 720p --seconds 3 --output out.mp4
ecto run ltx "A red fox in snow"              # another model: MODEL PROMPT
ecto edit out.mp4 "the same fjord at night"   # warm-start edit (--strength 0.6)
ecto run "A red fox in snow" -- --drafts 4 --nag-scale 4   # any runner option after --
ecto run "A red fox in snow" --explain        # show the plan, don't generate
```

Presets for people: `draft` (= `lightning`), `fast`, `balanced`, `best` (= `quality`); the runner's own names work too. Only options you set are passed to the runner, so presets fill in the rest. The old form `ecto run wan-1.3b --prompt "..."` still works, and the runner can be called directly (`python ~/.ecto/repo/crates/ecto/src/engine/video_runner.py --model ... --prompt ...`).

### Presets (Wan2.1 T2V 1.3B)

| Preset | What it sets | Look |
|---|---|---|
| `lightning` | **Experimental, not yet measured on a T4. Non-commercial weights.** 2 model passes in total (2 steps, no CFG) with the StepBridge SMD two-step student LoRA on the base model, Euler on the distilled sigma grid, full VAE (T4 test: the full VAE, not a refine pass, gave the quality jump; `--vae tiny` for previews) | fastest; quality to be blind-tested |
| `fastwan` | **Experimental, not yet measured on a T4. Apache-2.0 weights (commercial use OK).** FastVideo's FastWan2.1 T2V 1.3B 3-step DMD student, at its own noise levels (1000, 757, 522), NAG on, full VAE. It was distilled with 80% sparse attention; Ecto runs it dense, with Euler between those levels | fast and licence-clean; quality to be checked |
| `lightning4` | **Experimental, not yet measured on a T4. Non-commercial weights.** 4 passes with the StepBridge DMD2 four-step distilled weights (original-Wan timestep embedding), full VAE | fast, likely better prompt-following than `lightning` |
| `turbo` | `fast` at half width/height, then Real-ESRGAN x2 upscale. T4: 39 s on a new prompt with the full text encoder; ~14 s with a cached prompt | previews/drafts; softer, upscaler look |
| `fast` | CausVid LoRA 0.95, 8 steps, no CFG, light VAE | sharpest, glossy/CG on natural scenes |
| `balanced` | CausVid LoRA 0.6, 8 steps, CFG 1.5 on the first 3 steps only, light VAE | natural, recommended |
| `quality` | Step skip (FBC 0.15), full fp16 VAE, auto compile (= the defaults) | closest to plain Wan (99.2% SSIM) |

`turbo`, `fast` and `balanced` also use the int8 text encoder (T4: text encoding 23 s -> 4 s; same visual quality, a slightly different take on the prompt). With no flags at all you get the `quality` settings. Flags you pass yourself override the preset. `fast` and `balanced` need Wan2.1 T2V 1.3B; `quality`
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

### Ecto service (job API)

`ecto serve` runs a local service (default `127.0.0.1:7432`) with one persistent worker that keeps
models loaded between jobs. Jobs run in order; each job is a JSON object of the same options as the CLI.

```bash
ecto serve                                    # --model wan-1.3b --port 7432 --host 127.0.0.1
curl -s localhost:7432/v1/video/jobs -d '{"prompt": "a red fox in snow", "preset": "balanced", "seed": 7}' \
     -H 'Content-Type: application/json'      # -> {"id": "job-...", "status": "queued", ...}
curl -N localhost:7432/v1/video/events        # live progress (server-sent events)
```

| Endpoint | |
|---|---|
| `POST /v1/video/jobs` | queue a job (`prompt` required; any runner option, e.g. `preset`, `model`, `seed`, `width`) |
| `GET /v1/video/jobs`, `GET /v1/video/jobs/{id}` | status, stage, step/total, metrics, error, log tail |
| `POST /v1/video/jobs/{id}/cancel` | queued: removed; running: stops at the next step |
| `GET /v1/video/events[?job=id]` | server-sent events for every job change |
| `GET /v1/video/outputs/{file}` | the finished MP4 |

### Main options

| Option | Effect |
|---|---|
| `--preset fast\|balanced\|quality` | Measured settings bundles (above) |
| `--cache fbc --cache-threshold 0.15` | First-Block Cache step skipping (default) |
| `--cache-extrapolate 0..1` | **Beta, off by default.** Predict skipped steps from the last two computed ones instead of reusing the last. On a T4 it was not faster and drifted further from the original (strict SSIM 62% vs 80% at default skipping) |
| `--cache calibrated` | **Experimental, not yet measured on a T4.** Skip rule tuned per model: a calibration run (computes every step) records how much the output really changes for a given first-block change at each point of the schedule; later runs skip until the *estimated* accumulated drift reaches `--cache-threshold`. The first run on a new model calibrates itself; `--cache calibrate` adds more prompts to the calibration |
| `--quantize w8a8` | **Experimental, not yet measured on a T4.** The video model's matrix multiplies run int8 x int8 on tensor cores (sm_75+), weights per output row, activations per token; halves the model's VRAM. Only speeds up the linear layers; on Wan most of the time is attention, so expect a modest end-to-end gain. Fastest with `--compile` (the quantize steps get fused) |
| `--profile` | Profiles 3 denoising steps after warm-up and splits GPU time into attention / matmul / other (norms, elementwise) / copies, with the top kernels |
| `--coarse-steps N` (`--coarse-scale 0.5`) | **Experimental.** Low resolution first: the first N steps (where only the layout forms) run at half size; their clean-video estimate is enlarged, re-noised and the rest runs at full size |
| `--refine-steps K` (`--refine-strength`, `--refine-guidance`, `--refine-draft-scale`) | **Experimental.** Draft and refine: a few-step draft (optionally at half size), then K steps of the ORIGINAL model (weights restored) from noise level `strength`, with full guidance |
| `--sparse-attn local\|learned` (`--sparse-window`, `--sparse-anchor`, `--sparse-dense-steps`, `--sparse-keep`) | **Experimental.** Sparse self-attention built from the normal fast kernel on frame chunks (FlexAttention/Triton ran 14x slower than PyTorch's kernel on a T4). `local`: nearby latent frames + the first frame; `learned`: per-layer frame pattern measured on the last dense step |
| `--prune-heads 0.1` | **Experimental.** Skip the least important 10% of self-attention heads (by weight norms) |
| `--lora owner/repo::file.safetensors --lora-scale` | Fuse a LoRA (e.g. CausVid) |
| `--cfg-steps N` | Classifier-free guidance only for the first N steps, one pass per step after |
| `--upscale 2 --upscaler esrgan\|lanczos` | Generate at half width/height and upscale to the requested size (~4x fewer tokens, much faster, softer detail). `esrgan` = Real-ESRGAN compact (BSD-3, ~5 MB, auto-download) |
| `--image path\|url` | Image-to-video: the image becomes the first frame (Wan2.2 TI2V-5B, Wan2.1 VACE 1.3B, LTX-Video; Wan2.1 T2V refuses with a hint) |
| `--extend N` | Long video: continue the clip N more times from its own last frames (same models as `--image`) |
| `--lora a,b --lora-scale 0.8,0.5` | Several LoRAs, each with its own strength; names from `~/.ecto/loras`, URLs (downloaded once), files or `repo::file` |
| `--interpolate 2 --interpolator flow\|blend` | Frame interpolation (16 -> 32 fps) with optical-flow warping |
| `--grain 0..1`, `--sharpen 0..1` | Film grain / unsharp mask |
| `--audio mmaudio [--audio-prompt ...]` | Soundtrack via MMAudio, installed on first use. **Weights are CC-BY-NC 4.0: non-commercial only.** |
| `--text-encoder auto\|fp16\|int8` | int8 UMT5 (half of 12.5 GB; quantized once, cached in `~/.ecto/cache`). auto = int8 below 12.5 GB VRAM, below 16 GB RAM, or when free RAM is less than the model's size on disk + 4 GB |
| `--vram-limit GB` | Cap usable VRAM (tests the low-VRAM recipes on a big GPU) |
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

**Overnight run (every feature, ~4–5 h on Kaggle 2x T4, resumable):**

```bash
python bench/overnight.py --out /kaggle/working/overnight          # stages A (Wan2.1 1.3B), B (Wan2.2 TI2V-5B), C (VACE 1.3B)
python bench/overnight.py --out /kaggle/working/overnight --skip-audio
```

Re-running skips finished rounds. Results go to `SUMMARY.md` plus one `.json`/`.mp4`/`.log` per round.

**Reproduce everything on a free Kaggle T4:** open [`bench/ecto_t4_reproduce.ipynb`](bench/ecto_t4_reproduce.ipynb)
in Kaggle (GPU T4 ×2, Internet on) and run all cells (~1.5 h). It installs Ecto, runs both Diffusers
baselines and the Ecto settings, installs WanGP in a separate environment, runs it with the same
prompt/size/seed/steps, and prints one combined table. Please post your table in an issue.


```bash
python bench/kaggle_t4_bench.py --out ./ecto_bench            # all rounds, writes a markdown table
python bench/kaggle_t4_bench.py --out ./ecto_bench --resume   # skip rounds already done
python bench/kaggle_t4_bench.py --out ./ecto_bench --only "fp16 vae,stock,defaults"
```

## Tests

```bash
cargo test                     # Rust CLI
python tests/runner_smoke.py   # CPU: tiny random Wan + LTX pipelines -> real MP4s, no downloads
```

## Roadmap

- SageAttention 1 on T4 (benchmark round ready)
- Compressed (int8) text encoder so text encoding fits beside the model on 16 GB cards
- `--preset` and `--serve` in the Rust CLI; Python API / HTTP server
- Benchmark extrapolated step skipping and other models (Wan2.2 TI2V-5B: 720p-native, sizes in multiples of 32;
  LTX-Video) with the same notebook
- Low-end GPUs (e.g. GeForce 920MX, 2 GB) and a native Windows installer
- Benchmark `--upscale` / `turbo`; latent "hires fix" refine pass; frame interpolation

## Web Workbench

An experimental TypeScript/WebGPU UI lives in the repo (`npm install && npm run dev`). It is not
part of the video speed path.


### Attention kernel benchmark

`python bench/attn_bench.py` times every attention implementation available on your GPU (PyTorch SDPA
backends, FlexAttention, SageAttention / xformers if installed) on Wan2.1-1.3B shapes (33 and 81 frames at
832x480) and reports speed and error vs the memory-efficient kernel Ecto uses on a T4. It also times a
local-window *sparse* FlexAttention as a preview of what sparse attention could save.

> **Licensing note:** the `lightning` / `lightning4` weights come from StepBridge. Their Hugging Face card says
> Apache-2.0 but the project repository says CC BY-NC-SA 4.0, so Ecto treats them as non-commercial and logs a
> notice when they are used. Ecto does not include StepBridge code; it only downloads the weights on request.


### Is it Ecto or the benchmark? `bench/doctor.py`

`python bench/doctor.py --real --bench /kaggle/working/overnight` checks, bottom-up: GPU memory and leftover
processes, PyTorch/CUDA/Triton (fp16 matmul TFLOPS, int8 matmul, attention), RAM/disk/temp, a full Ecto run on a
tiny random model on the GPU, 2 steps of the real model, and the failed overnight rounds, then names the first
layer that fails. `bench/attn_bench.py` runs every attention kernel in its own process with a time limit and prints
the stack of any kernel that hangs.

### Serving on several GPUs

`ecto serve --workers auto` starts one video worker per GPU (each pinned with `CUDA_VISIBLE_DEVICES`); queued jobs go
to whichever worker is free, so two T4s finish two videos at a time. `--workers 1` (default) keeps one worker that can
use both GPUs for one video.

### int8 attention on Turing

`bash bench/install_sage_sm75.sh` builds a community SM75 port of SageAttention (unverified; its notes say it may not
beat the stock kernel). Measure with `python bench/attn_bench.py --only sdpa_mem_efficient,sageattn_int8`, use with
`--attn sage`.
