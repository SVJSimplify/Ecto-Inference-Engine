#!/usr/bin/env python3
"""Wan 2.2 A14B (27B total, 14B active) on 2x Tesla T4 (Kaggle free tier), with proof.

Layout (no CPU offload, no expert swapping):
  cuda:0  high-noise expert, GGUF (default Q4_K_M, ~9.6 GB)
  cuda:1  low-noise expert,  GGUF (same quant)
  CPU     UMT5-XXL text encoder (bf16), used once per prompt; embeddings cached on disk
Speed: lightx2v 4-step distill LoRAs (Apache-2.0), no CFG -> 4 model passes instead of 40 steps x 2 (CFG) = 80.
Proof: the same seed through the base model (CFG, many steps) as the reference, then timing, CLIP text
alignment, temporal consistency, likeness to the reference, and side-by-side clips.

  python bench/a14b_t4.py --out /kaggle/working/a14b            # full run (reference + fast + long clip)
  python bench/a14b_t4.py --out ... --skip-reference --skip-long # quick check
"""
import argparse, gc, hashlib, json, re, subprocess, sys, time
from pathlib import Path
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

DIFFUSERS_REPO = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
GGUF_REPO = "QuantStack/Wan2.2-T2V-A14B-GGUF"
LORA_REPO = "lightx2v/Wan2.2-Distill-Loras"
LORA_FILES = {"high": "wan2.2_t2v_A14b_high_noise_lora_rank64_lightx2v_4step_1217.safetensors",
              "low": "wan2.2_t2v_A14b_low_noise_lora_rank64_lightx2v_4step_1217.safetensors"}
CLIP_REPO = "openai/clip-vit-base-patch32"
NEG = ("Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
       "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
       "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
       "background, three legs, many people in the background, walking backwards")
PROMPTS = ["A sailboat crossing calm fjord waters at dawn, mist over the mountains, cinematic",
           "A red fox running through fresh snow in a pine forest, tracking shot, golden hour light"]
BOUNDARY = 875.0  # Wan2.2 T2V boundary_ratio 0.875 x 1000 train timesteps

T0 = time.time()
TIMES = {}


def log(msg):
    print(f"[a14b {time.time() - T0:7.1f}s] {msg}", flush=True)


def mark(name, t):
    TIMES[name] = round(time.time() - t, 2)
    log(f"{name}: {TIMES[name]} s")


def pick_gguf(stage, quant):
    from huggingface_hub import list_repo_files
    want = stage.lower() + "noise"
    files = [f for f in list_repo_files(GGUF_REPO) if f.endswith(".gguf")]
    hits = [f for f in files if want in f.lower().replace("_", "").replace("-", "") and quant.lower() in f.lower()]
    if not hits:
        raise SystemExit(f"No {stage}-noise {quant} GGUF in {GGUF_REPO}; have: {files[:12]}")
    return sorted(hits, key=len)[0]


def fetch(repo, filename):
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo, filename)


# ---------------------------------------------------------------- text encoder (CPU, cached)
def encode_prompts(prompts, cache_dir, torch):
    cache_dir.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for p in prompts:
        f = cache_dir / (hashlib.sha256(p.encode()).hexdigest()[:16] + ".pt")
        if f.exists():
            out[p] = torch.load(f)
        else:
            todo.append((p, f))
    if todo:
        from transformers import AutoTokenizer, UMT5EncoderModel
        t = time.time()
        tok = AutoTokenizer.from_pretrained(DIFFUSERS_REPO, subfolder="tokenizer")
        te = UMT5EncoderModel.from_pretrained(DIFFUSERS_REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        te.eval()
        mark("load_text_encoder_cpu", t)
        t = time.time()
        with torch.inference_mode():
            for p, f in todo:
                ids = tok([p], padding="max_length", max_length=512, truncation=True, return_tensors="pt")
                n = int(ids.attention_mask.sum())  # encode real tokens only: padding is masked anyway, ~10x less CPU work
                h = te(ids.input_ids[:, :n], ids.attention_mask[:, :n]).last_hidden_state[0].float()
                emb = torch.zeros(1, 512, h.shape[-1])
                emb[0, :n] = h
                torch.save(emb, f)
                out[p] = emb
        mark("encode_prompts_cpu", t)
        del te
        gc.collect()
    return out


# ---------------------------------------------------------------- LoRA as forward hooks (works on GGUF linears)
class LoraHooks:
    def __init__(self):
        self.scale = 1.0
        self.handles = []

    def attach(self, model, path, torch):
        from safetensors.torch import load_file
        from diffusers.loaders.lora_conversion_utils import _convert_non_diffusers_wan_lora_to_diffusers
        sd = load_file(path)
        if any(k.startswith("diffusion_model.") for k in sd):
            sd = _convert_non_diffusers_wan_lora_to_diffusers(sd)
        sd = {k.removeprefix("transformer."): v for k, v in sd.items()}
        dev = next(model.parameters()).device
        groups = {}
        for k, v in sd.items():
            m = re.match(r"(.+)\.(lora_A\.weight|lora_B\.weight|lora_B\.bias)$", k)
            if m:
                groups.setdefault(m.group(1), {})[m.group(2)] = v.to(dev, torch.float16)
        mods = dict(model.named_modules())
        hit = 0
        for name, g in groups.items():
            mod = mods.get(name)
            if not isinstance(mod, torch.nn.Linear) or "lora_A.weight" not in g or "lora_B.weight" not in g:
                continue
            A, B, b = g["lora_A.weight"], g["lora_B.weight"], g.get("lora_B.bias")

            def hook(_m, inp, out, A=A, B=B, b=b):
                if self.scale == 0.0:
                    return out
                x = inp[0].to(A.dtype)
                d = torch.nn.functional.linear(torch.nn.functional.linear(x, A), B, b)
                return out + (self.scale * d).to(out.dtype)
            self.handles.append(mod.register_forward_hook(hook))
            hit += 1
        if hit == 0:
            raise SystemExit(f"LoRA {Path(path).name}: no module matched (keys like {list(sd)[:3]})")
        log(f"LoRA {Path(path).name}: {hit}/{len(groups)} layers hooked on {dev}")
        return hit


# ---------------------------------------------------------------- sampling
def shifted(sig, shift):
    return [shift * s / (1 + (shift - 1) * s) for s in sig]


def schedule(kind, steps):
    if kind == "distill":  # lightx2v denoising_step_list [1000, 750, 500, 250] with sample_shift 5
        return shifted([1.0, 0.75, 0.5, 0.25], 5.0) + [0.0]
    lin = [1.0 - i / steps for i in range(steps)]
    return shifted(lin, 12.0) + [0.0]  # Wan2.2 T2V default sample_shift 12


def denoise(experts, emb, neg, sigmas, guide, latents, torch, timings, only=None):
    """Euler flow matching. experts = {'high': model on cuda:0, 'low': model on cuda:1}.
    only='high'/'low' runs just that expert's steps (used by the two-GPU expert pipeline)."""
    for i in range(len(sigmas) - 1):
        s, s_next = sigmas[i], sigmas[i + 1]
        t = s * 1000.0
        stage = "high" if t >= BOUNDARY else "low"
        if only and stage != only:
            continue
        m = experts[stage]
        dev = next(m.parameters()).device
        x = latents.to(dev, torch.float16)
        ts = torch.tensor([t], device=dev)
        torch.cuda.synchronize(dev)
        t0 = time.time()
        with torch.inference_mode():
            v = m(hidden_states=x, timestep=ts, encoder_hidden_states=emb[dev], return_dict=False)[0].float()
            g = guide[stage]
            if g != 1.0:
                vu = m(hidden_states=x, timestep=ts, encoder_hidden_states=neg[dev], return_dict=False)[0].float()
                v = vu + g * (v - vu)
        torch.cuda.synchronize(dev)
        timings.append(round(time.time() - t0, 2))
        if not torch.isfinite(v).all():
            raise RuntimeError(f"non-finite output at step {i} ({stage} expert, fp16 overflow?)")
        latents = latents + (s_next - s) * v.to(latents.device)
    return latents


def denoise_bneck(experts, emb, neg, sigmas, guide, latents, torch, timings, seed):
    lat = bneck_high(experts, emb, neg, sigmas, guide, latents, torch, timings, seed)
    return denoise(experts, emb, neg, sigmas, guide, lat, torch, timings, "low")


def bneck_high(experts, emb, neg, sigmas, guide, latents, torch, timings, seed):
    """Bottleneck sampling (training-free). The high-noise expert only sets layout and motion, so its
    steps run at half spatial resolution (4x fewer tokens). Its x0 estimate is then upsampled and
    re-noised at full resolution with fresh noise, and the low-noise expert adds detail at full res."""
    import torch.nn.functional as F
    hi = [i for i in range(len(sigmas) - 1) if sigmas[i] * 1000.0 >= BOUNDARY]
    x = F.avg_pool3d(latents, (1, 2, 2)) * 2.0  # 4 iid N(0,1) averaged -> std 1/2, rescale to 1
    m = experts["high"]
    dev = next(m.parameters()).device
    x0 = x
    for i in hi:
        s_, s_next = sigmas[i], sigmas[i + 1]
        xin = x.to(dev, torch.float16)
        ts = torch.tensor([s_ * 1000.0], device=dev)
        torch.cuda.synchronize(dev)
        t0 = time.time()
        with torch.inference_mode():
            v = m(hidden_states=xin, timestep=ts, encoder_hidden_states=emb[dev], return_dict=False)[0].float()
            if guide["high"] != 1.0:
                vu = m(hidden_states=xin, timestep=ts, encoder_hidden_states=neg[dev], return_dict=False)[0].float()
                v = vu + guide["high"] * (v - vu)
        torch.cuda.synchronize(dev)
        timings.append(round(time.time() - t0, 2))
        if not torch.isfinite(v).all():
            raise RuntimeError(f"non-finite output at bottleneck step {i}")
        v = v.to(x.device)
        if i == hi[-1]:
            x0 = x - s_ * v  # flow matching: x = (1-s) x0 + s eps, v = eps - x0
        else:
            x = x + (s_next - s_) * v
    s_next = sigmas[hi[-1] + 1]
    up = F.interpolate(x0, size=latents.shape[2:], mode="trilinear", align_corners=False)
    g = torch.Generator("cpu").manual_seed(seed + 1)
    eps = torch.randn(latents.shape, generator=g, dtype=torch.float32).to(latents.device)
    return (1.0 - s_next) * up + s_next * eps


DECODE_PATH = []


def decode(vae, latents, torch):
    """fp16 decode, untiled first (v4 run: fp32 tiled decode took 104 s of a 259 s clip; Ecto's fp16 path
    took 16 s for the same shape). Falls back to fp16 tiled on OOM, then fp32 tiled if fp16 overflows."""
    dev = next(vae.parameters()).device
    mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1).to(dev)
    std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1).to(dev)
    z32 = latents.to(dev, torch.float32) * std + mean
    for name, dtype, tiled in (("fp16", torch.float16, False), ("fp16_tiled", torch.float16, True),
                               ("fp32_tiled", torch.float32, True)):
        vae.to(dtype)
        vae.enable_tiling() if tiled else vae.disable_tiling()
        try:
            with torch.inference_mode():
                video = vae.decode(z32.to(dtype), return_dict=False)[0]  # (1, 3, F, H, W) in [-1, 1]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        if torch.isfinite(video).all():
            DECODE_PATH.append(name)
            v = ((video[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()
            return list(v)  # list of HxWx3 uint8
        del video
    raise RuntimeError("VAE decode failed in fp16 and fp32")


def save_mp4(frames, path, fps=16):
    from diffusers.utils import export_to_video
    import numpy as np
    export_to_video([np.asarray(f) / 255.0 for f in frames], str(path), fps=fps)


# ---------------------------------------------------------------- metrics
def _feat(e, torch):
    """transformers v5 returns BaseModelOutputWithPooling (projected feats in pooler_output)."""
    return e if torch.is_tensor(e) else e.pooler_output


class Clip:
    def __init__(self, torch):
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.m = CLIPModel.from_pretrained(CLIP_REPO).eval()
        self.p = CLIPProcessor.from_pretrained(CLIP_REPO)

    def img(self, frames):
        from PIL import Image
        with self.torch.inference_mode():
            x = self.p(images=[Image.fromarray(f) for f in frames], return_tensors="pt")
            e = _feat(self.m.get_image_features(**x), self.torch)
        return e / e.norm(dim=-1, keepdim=True)

    def txt(self, text):
        with self.torch.inference_mode():
            x = self.p(text=[text], return_tensors="pt", padding=True, truncation=True)
            e = _feat(self.m.get_text_features(**x), self.torch)
        return e / e.norm(dim=-1, keepdim=True)

    def report(self, frames, prompt, ref=None):
        idx = list(range(0, len(frames), max(1, len(frames) // 8)))[:8]
        fi = self.img([frames[i] for i in idx])
        allf = self.img(frames)
        r = {"clip_text_score": round(float((fi @ self.txt(prompt).T).mean() * 100), 2),
             "temporal_consistency": round(float((allf[1:] * allf[:-1]).sum(-1).mean()), 4)}
        if ref is not None:
            n = min(len(ref), len(frames))
            ri = self.img([ref[i] for i in idx if i < n])
            r["clip_likeness_to_reference"] = round(float((fi[: len(ri)] * ri).sum(-1).mean()), 4)
        return r


def side_by_side(clips, path):
    import numpy as np
    from PIL import Image, ImageDraw
    n = min(len(f) for _, f in clips)
    h = min(f[0].shape[0] for _, f in clips)
    out = []
    for i in range(n):
        tiles = []
        for label, frames in clips:
            im = Image.fromarray(frames[i])
            im = im.resize((int(im.width * h / im.height), h))
            ImageDraw.Draw(im).text((8, 8), label, fill=(255, 255, 0))
            tiles.append(np.asarray(im))
        out.append(np.concatenate(tiles, axis=1))
    save_mp4(out, path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working/a14b")
    ap.add_argument("--quant", default="Q4_K_M")
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--frames", type=int, default=33, help="4k+1; 33 = 2 s at 16 fps")
    ap.add_argument("--long-frames", type=int, default=81, help="5 s clip for the headline run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reference-steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, nargs=2, default=[4.0, 3.0], help="reference CFG high/low")
    ap.add_argument("--skip-reference", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--skip-ecto-baseline", action="store_true")
    ap.add_argument("--skip-bottleneck", action="store_true", help="skip the half-res high-noise experiment")
    ap.add_argument("--final", action="store_true",
                    help="final check: half-res + pipeline combined, 5 s clip with half-res, Ecto wan2.2-5b runs")
    ap.add_argument("--pipeline", type=int, default=4, help="clips through the two-GPU expert pipeline (0 = skip)")
    a = ap.parse_args()
    if a.final:  # reference and plain long clip already measured (Version 5)
        a.skip_reference = a.skip_long = True

    import torch
    from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, WanTransformer3DModel
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.device_count() >= 2, "needs 2 GPUs (Kaggle T4 x2)"
    d0, d1 = torch.device("cuda:0"), torch.device("cuda:1")
    res = {"model": "Wan2.2-T2V-A14B", "quant": a.quant, "size": f"{a.width}x{a.height}", "frames": a.frames,
           "gpus": [torch.cuda.get_device_name(i) for i in range(2)], "torch": torch.__version__}
    import diffusers
    res["diffusers"] = diffusers.__version__

    # downloads (in parallel with nothing else; hf_transfer if installed)
    t = time.time()
    files = {s: fetch(GGUF_REPO, pick_gguf(s, a.quant)) for s in ("high", "low")}
    loras = {s: fetch(LORA_REPO, f) for s, f in LORA_FILES.items()}
    mark("download_weights", t)

    emb_cpu = encode_prompts(PROMPTS + [NEG], out / "prompt_cache", torch)

    experts, hooks = {}, {}
    for stage, dev, sub in (("high", d0, "transformer"), ("low", d1, "transformer_2")):
        t = time.time()
        m = WanTransformer3DModel.from_single_file(
            files[stage], quantization_config=GGUFQuantizationConfig(compute_dtype=torch.float16),
            torch_dtype=torch.float16, config=DIFFUSERS_REPO, subfolder=sub)
        m = m.to(dev).eval()
        gc.collect()
        mark(f"load_{stage}_expert", t)
        hooks[stage] = LoraHooks()
        hooks[stage].attach(m, loras[stage], torch)
        experts[stage] = m
        res[f"vram_{stage}_gb"] = round(torch.cuda.memory_allocated(dev) / 2**30, 2)
    t = time.time()
    vae = AutoencoderKLWan.from_pretrained(DIFFUSERS_REPO, subfolder="vae", torch_dtype=torch.float32).to(d1).eval()
    mark("load_vae", t)
    res["load_s"] = dict(TIMES)

    emb = {p: {d0: e.to(d0, torch.float16), d1: e.to(d1, torch.float16)} for p, e in emb_cpu.items()}

    def latents_for(frames, seed=None):
        g = torch.Generator("cpu").manual_seed(a.seed if seed is None else seed)
        shape = (1, 16, (frames - 1) // 4 + 1, a.height // 8, a.width // 8)
        return torch.randn(shape, generator=g, dtype=torch.float32).to(d0)

    def run(label, prompt, frames, kind, steps, guide, lora_on, bneck=False):
        for h in hooks.values():
            h.scale = 1.0 if lora_on else 0.0
        steps_t = []
        torch.cuda.reset_peak_memory_stats(d0)
        torch.cuda.reset_peak_memory_stats(d1)
        t = time.time()
        if bneck:
            lat = denoise_bneck(experts, emb[prompt], emb[NEG], schedule(kind, steps), guide, latents_for(frames),
                                torch, steps_t, a.seed)
        else:
            lat = denoise(experts, emb[prompt], emb[NEG], schedule(kind, steps), guide, latents_for(frames), torch, steps_t)
        t_den = time.time() - t
        t = time.time()
        frames_out = decode(vae, lat, torch)
        t_dec = time.time() - t
        save_mp4(frames_out, out / f"{label}.mp4")
        r = {"prompt": prompt, "frames": frames, "model_passes": len(steps_t) * (1 if max(guide.values()) == 1 else 2),
             "denoise_s": round(t_den, 2), "decode_s": round(t_dec, 2), "total_s": round(t_den + t_dec, 2),
             "per_step_s": steps_t, "peak_vram_gb": [round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in (d0, d1)]}
        log(f"{label}: {r['total_s']} s total ({r['model_passes']} passes, decode {r['decode_s']} s)")
        return r, frames_out

    def pipelined(label, prompt, frames, seeds, bneck=False):
        """Expert pipeline: GPU0 runs the high-noise steps of clip k+1 while GPU1 runs the low-noise
        steps + VAE decode of clip k. Same math as run(), so outputs must match bit-for-bit."""
        import queue
        import threading
        for h in hooks.values():
            h.scale = 1.0
        sig = schedule("distill", 4)
        q, outs, errs, stage_s = queue.Queue(maxsize=1), {}, [], {"high": [], "low_decode": []}

        def gpu0():
            try:
                for sd in seeds:
                    t0 = time.time()
                    if bneck:
                        lat = bneck_high(experts, emb[prompt], emb[NEG], sig, fast_guide, latents_for(frames, sd),
                                         torch, [], sd)
                    else:
                        lat = denoise(experts, emb[prompt], emb[NEG], sig, fast_guide, latents_for(frames, sd), torch,
                                      [], "high")
                    stage_s["high"].append(round(time.time() - t0, 2))
                    q.put((sd, lat.to(d1)))
            except Exception as exc:
                errs.append(exc)
            q.put(None)

        def gpu1():
            while (item := q.get()) is not None:
                sd, lat = item
                try:
                    t0 = time.time()
                    lat = denoise(experts, emb[prompt], emb[NEG], sig, fast_guide, lat, torch, [], "low")
                    outs[sd] = decode(vae, lat, torch)
                    stage_s["low_decode"].append(round(time.time() - t0, 2))
                except Exception as exc:  # keep draining so GPU0 never blocks on a full queue
                    errs.append(exc)

        t = time.time()
        th = [threading.Thread(target=f) for f in (gpu0, gpu1)]
        [x.start() for x in th]
        [x.join() for x in th]
        wall = time.time() - t
        if errs:
            raise errs[0]
        for sd, fr in outs.items():
            save_mp4(fr, out / f"{label}_seed{sd}.mp4")
        r = {"clips": len(seeds), "wall_s": round(wall, 2), "s_per_clip": round(wall / len(seeds), 2),
             "stage_s": stage_s}
        log(f"{label}: {len(seeds)} clips in {r['wall_s']} s ({r['s_per_clip']} s/clip)")
        return r, outs

    fast_guide = {"high": 1.0, "low": 1.0}
    ref_guide = {"high": a.guidance[0], "low": a.guidance[1]}
    runs, clips = {}, {}
    try:
        runs["fast_p1"], clips["fast_p1"] = run("fast_p1", PROMPTS[0], a.frames, "distill", 4, fast_guide, True)
        if not a.final:
            runs["fast_p2_warm"], clips["fast_p2"] = run("fast_p2_warm", PROMPTS[1], a.frames, "distill", 4, fast_guide, True)
        if not a.skip_bottleneck:
            runs["bneck_p1"], clips["bneck_p1"] = run("bneck_p1", PROMPTS[0], a.frames, "distill", 4, fast_guide,
                                                      True, bneck=True)
            runs["bneck_p1"]["speedup_vs_fast"] = round(runs["fast_p1"]["denoise_s"] / runs["bneck_p1"]["denoise_s"], 2)
        if a.final:
            seeds = [a.seed + k for k in range(a.pipeline)]
            runs["pipe_bneck_p1"], pouts = pipelined("pipe_bneck_p1", PROMPTS[0], a.frames, seeds, bneck=True)
            r = runs["pipe_bneck_p1"]
            r["speedup_vs_fast"] = round(runs["fast_p1"]["total_s"] / r["s_per_clip"], 2)
            import numpy as np
            r["max_abs_diff_vs_bneck_seq"] = int(np.abs(
                np.stack(pouts[a.seed]).astype(int) - np.stack(clips["bneck_p1"]).astype(int)).max())
            clips["pipe_bneck_p1"] = pouts[a.seed]
            runs["bneck_long_p1"], _ = run("bneck_long_p1", PROMPTS[0], a.long_frames, "distill", 4, fast_guide,
                                           True, bneck=True)
        elif a.pipeline > 1:
            seeds = [a.seed + k for k in range(a.pipeline)]
            runs["pipe_p1"], pouts = pipelined("pipe_p1", PROMPTS[0], a.frames, seeds)
            seq = runs["fast_p1"]["total_s"]  # warm-ish single clip, same prompt/size
            runs["pipe_p1"]["speedup_vs_sequential"] = round(seq * len(seeds) / runs["pipe_p1"]["wall_s"], 2)
            import numpy as np
            runs["pipe_p1"]["max_abs_diff_vs_sequential"] = int(np.abs(
                np.stack(pouts[a.seed]).astype(int) - np.stack(clips["fast_p1"]).astype(int)).max())
        if not a.skip_reference:
            runs["reference_p1"], clips["ref_p1"] = run("reference_p1", PROMPTS[0], a.frames, "base",
                                                         a.reference_steps, ref_guide, False)
        if not a.skip_long:
            runs["fast_long_p1"], _ = run("fast_long_p1", PROMPTS[0], a.long_frames, "distill", 4, fast_guide, True)
    except Exception as exc:  # keep partial results
        res["error"] = f"{type(exc).__name__}: {str(exc)[:400]}"
        log(f"ERROR {res['error']}")
    res["runs"] = runs
    res["decode_paths"] = DECODE_PATH
    (out / "a14b_results.json").write_text(json.dumps(res, indent=2))

    # free GPUs for the Ecto baseline and metrics
    experts.clear(); hooks.clear(); emb.clear()
    vae = None  # noqa: F841
    gc.collect()
    torch.cuda.empty_cache()

    if a.final:
        for tag, extra in (("default", []), ("cfg_cut10", ["--", "--cfg-steps", "10"])):
            mp4 = out / f"ecto_wan2.2-5b_{tag}.mp4"
            cmd = ["ecto", "run", "wan2.2-5b", "--prompt", PROMPTS[0], "--size", "480p", "--seconds", "2",
                   "--seed", str(a.seed), "--output", str(mp4)] + extra
            t = time.time()
            rc = subprocess.run(cmd).returncode
            res[f"ecto_wan2.2-5b_{tag}"] = {"cmd": " ".join(cmd), "rc": rc, "wall_s": round(time.time() - t, 2)}
            log(f"ecto wan2.2-5b {tag}: rc {rc}, {res[f'ecto_wan2.2-5b_{tag}']['wall_s']} s")
    elif not a.skip_ecto_baseline and "fast_p1" in clips:
        t = time.time()
        base = out / "ecto_wan1.3b_p1.mp4"
        cmd = ["ecto", "run", "wan-1.3b", "--prompt", PROMPTS[0], "--size", "480p",
               "--seconds", str(round(a.frames / 16, 2)), "--seed", str(a.seed), "--output", str(base)]
        rc = subprocess.run(cmd).returncode
        res["ecto_wan1.3b_p1"] = {"cmd": " ".join(cmd), "rc": rc, "wall_s": round(time.time() - t, 2)}
        if rc == 0 and base.exists():
            try:
                import imageio.v3 as iio
                clips["wan1.3b_p1"] = [f for f in iio.imread(base)]
            except Exception as exc:
                log(f"could not read baseline clip: {exc}")

    try:
        clip = Clip(torch)
        q = {}
        ref = clips.get("ref_p1") or clips.get("fast_p1")  # final mode has no reference: compare to fast
        for k, f in clips.items():
            p = PROMPTS[1] if k.endswith("p2") else PROMPTS[0]
            q[k] = clip.report(f, p, ref if f is not ref and p == PROMPTS[0] else None)
        res["quality"] = q
        sbs = [(k, clips[k]) for k in ("ref_p1", "fast_p1", "bneck_p1", "pipe_bneck_p1", "wan1.3b_p1") if k in clips]
        if len(sbs) > 1:
            side_by_side(sbs, out / "side_by_side_p1.mp4")
    except Exception as exc:
        res["metrics_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        log(f"metrics failed: {res['metrics_error']}")

    if "fast_p1" in runs and "reference_p1" in runs:
        res["speedup_vs_reference"] = round(runs["reference_p1"]["denoise_s"] / runs["fast_p1"]["denoise_s"], 2)
    (out / "a14b_results.json").write_text(json.dumps(res, indent=2))
    print("A14B_RESULTS " + json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
