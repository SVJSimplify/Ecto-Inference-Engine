# Plan: clips of 1 minute and longer (draft, no GPU time spent yet)

Today a clip is one denoising pass over the whole clip, so attention cost grows with the square of its length and
VRAM grows with it. On a T4 that stops at about 5 s (81 frames) for Wan 2.1 1.3B and Wan 2.2 5B, and the A14B
benchmark runs out of memory at 81 frames on GPU 0. One minute is 960 frames at 16 fps, 12x that. No model does
that in one pass on a T4, so the plan is to generate in pieces with memory that stays flat as the clip grows.

## Approach, in order of risk

1. **Chunked extension (lowest risk, builds on Studio's "make it longer").** Generate 5 s chunks. Each new chunk
   is conditioned on the last frames of the previous one: Wan 2.2 5B TI2V takes the last frame as its start
   image; Wan 2.1 1.3B uses VACE "extend" with the last 1 to 2 latent frames as context. A short overlap is
   cross-faded in latent space. Drift guards: keep the first frame as a fixed reference, match colour histograms
   to chunk 1, and allow one prompt per chunk (a storyboard) so the story moves instead of looping.
2. **Streaming memory.** Decode each chunk as soon as it is done with the causal VAE (it already decodes in time
   pieces with a cache), append frames to the MP4, and free the latents. Peak VRAM stays at one chunk, so a
   1 minute clip needs the same memory as a 5 s clip. Disk: a 1 minute 480p MP4 is roughly 20 to 50 MB.
3. **Two-GPU pipeline (already proven for A14B: 1.43x).** GPU 0 denoises chunk k+1 while GPU 1 decodes and
   writes chunk k.
4. **Autoregressive long-video models (research step).** Models built for long clips generate frame blocks one
   after another with a KV cache, so cost grows linearly, not quadratically: Self-Forcing and LongLive (both
   built on Wan 2.1 1.3B) and SkyReels-V2 Diffusion Forcing (1.3B and 14B). Check licence, weights size and T4
   speed for each before adding one as a preset.

## What should fit on Kaggle 2x T4 (estimates, to be measured)

| Setup | Per 5 s chunk (est.) | 1 minute (12 chunks) | VRAM |
|---|---|---|---|
| Wan 2.1 1.3B, CausVid 8 steps, 480p | 2 to 3 min | 25 to 35 min | same as a 5 s clip |
| Wan 2.2 5B TI2V, 480p | 4 to 6 min | 50 to 70 min | same as a 5 s clip |
| Wan 2.2 A14B 4-step + half-res, 480p (needs the 81-frame memory fix first) | 4 to 5 min | 50 to 60 min | about 14 GB per GPU |
| Autoregressive 1.3B model | unknown on T4 | to measure | flat |

All fit in Kaggle's 12-hour session and 20 GB output folder. The two-GPU pipeline should take 25 to 40% off
each row.

## Steps and GPU budget (asks before spending any)

1. `--chunks N --chunk-prompts` in the runtime: chunked extension with streaming decode and incremental MP4
   writing; CPU tests only. No GPU.
2. One Kaggle run (about 1.5 h): 30 s and 60 s clips with Wan 2.1 1.3B and Wan 2.2 5B; report time, peak VRAM,
   CLIP text score per chunk and drift (CLIP likeness of each chunk to chunk 1).
3. One Kaggle run (about 1 h): try one autoregressive model at 1.3B against step 2.
4. Studio: length up to 2 minutes, a storyboard field (one line per chunk), live preview per chunk.

Success means a 60 s clip on free 2x T4 in under an hour with no visible seams and chunk-12 likeness to chunk 1
within 10% of what a 5 s clip scores against itself.
