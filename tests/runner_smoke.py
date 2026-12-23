#!/usr/bin/env python3
"""CPU smoke test for video_runner.py using tiny random-weight Wan and LTX pipelines.

No downloads: every component is built from a small config. It checks that the runner
loads a real video pipeline class, snaps shapes, attaches the step cache, profiles stages,
writes an MP4 with several frames, and that --compare produces quality metrics.

Usage: python tests/runner_smoke.py
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py"


def tiny_tokenizer(save_dir: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for i, w in enumerate("a cat dog boat runs on the sea at dawn video".split()):
        vocab[w] = i + 3
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    fast.save_pretrained(save_dir)
    return fast


def build_wan(path: Path, expand_timesteps: bool = False):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(0)
    transformer = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
    )
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True])
    text_encoder = UMT5EncoderModel(UMT5Config(vocab_size=32, d_model=32, d_kv=8, d_ff=32, num_layers=2, num_heads=4))
    tokenizer = tiny_tokenizer(path / "_tok")
    pipe = WanPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, vae=vae, transformer=transformer,
        scheduler=UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0),
        expand_timesteps=expand_timesteps,  # Wan2.2 TI2V-5B style: image-to-video by replacing the first latent frame
    )
    pipe.save_pretrained(path)


def build_wan_vace(path: Path):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(0)
    transformer = WanVACETransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True, qk_norm="rms_norm_across_heads",
        rope_max_seq_len=32, vace_layers=[0, 2], vace_in_channels=96,
    )
    vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1, temperal_downsample=[False, True, True])
    text_encoder = UMT5EncoderModel(UMT5Config(vocab_size=32, d_model=32, d_kv=8, d_ff=32, num_layers=2, num_heads=4))
    WanVACEPipeline(
        tokenizer=tiny_tokenizer(path / "_tok"), text_encoder=text_encoder, vae=vae, transformer=transformer,
        scheduler=UniPCMultistepScheduler(prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=3.0),
    ).save_pretrained(path)


def build_ltx(path: Path):
    import torch
    from diffusers import AutoencoderKLLTXVideo, FlowMatchEulerDiscreteScheduler, LTXPipeline, LTXVideoTransformer3DModel
    from transformers import T5Config, T5EncoderModel

    torch.manual_seed(0)
    transformer = LTXVideoTransformer3DModel(
        in_channels=8, out_channels=8, patch_size=1, patch_size_t=1, num_attention_heads=4, attention_head_dim=8,
        cross_attention_dim=32, num_layers=2, caption_channels=32,
    )
    vae = AutoencoderKLLTXVideo(
        in_channels=3, out_channels=3, latent_channels=8, block_out_channels=(8, 8, 8, 8),
        decoder_block_out_channels=(8, 8, 8, 8), layers_per_block=(1, 1, 1, 1, 1),
        decoder_layers_per_block=(1, 1, 1, 1, 1), spatio_temporal_scaling=(True, True, False, False),
        decoder_spatio_temporal_scaling=(True, True, False, False), decoder_inject_noise=(False, False, False, False, False),
        upsample_residual=(False, False, False, False), upsample_factor=(1, 1, 1, 1), timestep_conditioning=False,
        patch_size=1, patch_size_t=1, encoder_causal=True, decoder_causal=False,
    )
    text_encoder = T5EncoderModel(T5Config(vocab_size=32, d_model=32, d_kv=8, d_ff=32, num_layers=2, num_heads=4))
    pipe = LTXPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(), vae=vae, text_encoder=text_encoder,
        tokenizer=tiny_tokenizer(path / "_tok"), transformer=transformer,
    )
    pipe.save_pretrained(path)


def run(model: Path, out: Path, *extra):
    cmd = [
        sys.executable, str(RUNNER), "--model", str(model), "--prompt", "a boat on the sea at dawn",
        "--steps", "8", "--width", "32", "--height", "32", "--output", str(out), *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout[-2500:])
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr[-4000:])
        raise SystemExit(f"runner failed for {model.name}")
    line = next(l for l in proc.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:"))
    return json.loads(line.split(":", 1)[1])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        failures = []

        wan = tmp / "tiny-wan"
        build_wan(wan)
        m = run(wan, tmp / "wan.mp4", "--frames", "10", "--cache", "fbc", "--cache-threshold", "0.5", "--compare")
        e = m["ecto"]
        checks = {
            "wan family": e["family"] == "wan",
            "wan frames snapped to 4k+1 (10->9)": e["frames"] == 9,
            "wan video written": Path(e["saved_path"]).suffix == ".mp4" and Path(e["saved_path"]).stat().st_size > 0,
            "wan cache attached": bool(e["cache"]),
            "wan per-step timings (first step included)": len(e["step_ms"]) == 8,
            "cpu uses fp32": e["dtype"] == "float32",
            "compare metrics": m.get("ssim_pct") is not None and m.get("psnr_db") is not None,
        }
        if shutil.which("ffprobe"):
            probe = subprocess.run(
                ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                 "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", e["saved_path"]],
                capture_output=True, text=True,
            )
            checks["mp4 really has 9 frames (ffprobe)"] = probe.stdout.strip() == "9"

        mx = run(wan, tmp / "wan_max.mp4", "--frames", "9", "--cache", "off", "--mode", "max",
                 "--parallel-devices", "cpu,cpu", "--compare")
        checks["max mode: guidance passes ran in parallel"] = mx["ecto"]["dual_device"]["parallel_pairs"] == 7
        checks["max mode: output identical to single device"] = mx["psnr_db"] == 50.0
        mc = run(wan, tmp / "wan_max_c.mp4", "--frames", "9", "--cache", "fbc", "--mode", "max", "--compile", "default",
                 "--parallel-devices", "cpu,cpu")
        checks["max mode + compile: GPU-2 replica compiled too"] = "+gpu2(" in (mc["ecto"].get("compile") or "") and mc["ecto"]["dual_device"]["parallel_pairs"] > 0
        sp = run(wan, tmp / "wan_stream_c.mp4", "--frames", "9", "--steps", "6", "--offload", "prefetch", "--cache", "fbc", "--compile", "default")
        checks["prefetch streaming + compile: blocks compiled, still streamed"] = (
            (sp["ecto"].get("compile") or "").startswith("default/per-block") and sp["ecto"]["prefetch"]["streamed_blocks"] > 0)
        pr = run(wan, tmp / "wan_prof.mp4", "--frames", "9", "--steps", "8", "--profile")
        import torch as _torch
        import imageio.v3 as _iio
        from safetensors.torch import save_file as _save
        from diffusers import WanTransformer3DModel as _WT0
        _tr = _WT0.from_pretrained(wan, subfolder="transformer")
        _save({k: v.contiguous() for k, v in _tr.state_dict().items()}, str(tmp / "full_tr.safetensors"))
        _l = {}
        for _i, _b in enumerate(_tr.blocks):
            _w = _b.attn1.to_q.weight
            _l[f"blocks.{_i}.attn1.to_q.lora_A.weight"] = _torch.randn(4, _w.shape[1]) * 0.5
            _l[f"blocks.{_i}.attn1.to_q.lora_B.weight"] = _torch.randn(_w.shape[0], 4) * 0.5
        (tmp / "plain_lora").mkdir(exist_ok=True)
        _save(_l, str(tmp / "plain_lora" / "weights.safetensors"))
        (tmp / "plain_lora" / "adapter_config.json").write_text(json.dumps({"r": 4, "lora_alpha": 4.0}))
        few = ["--frames", "9", "--steps", "2", "--guidance-scale", "1", "--cache", "off", "--seed", "1", "--scheduler", "flow-euler"]
        fa = run(wan, tmp / "few_a.mp4", *few)
        run(wan, tmp / "few_b.mp4", *few, "--transformer-weights", str(tmp / "full_tr.safetensors"), "--timestep-embedding", "wan")
        fc = run(wan, tmp / "few_c.mp4", *few, "--lora", str(tmp / "plain_lora" / "weights.safetensors"))
        checks["flow-euler few-step scheduler active"] = (fa["ecto"].get("scheduler") or "").startswith("flow-euler")
        checks["--transformer-weights (same weights) + wan embedding: same video"] = bool(
            (_iio.imread(tmp / "few_a.mp4") == _iio.imread(tmp / "few_b.mp4")).all())
        checks["plain A/B LoRA fused directly and changes the video"] = bool(fc["ecto"].get("lora")) and not bool(
            (_iio.imread(tmp / "few_a.mp4") == _iio.imread(tmp / "few_c.mp4")).all())
        nb = ["--frames", "17", "--width", "128", "--height", "128", "--steps", "8", "--cache", "off", "--seed", "3"]
        n0 = run(wan, tmp / "nm_a.mp4", *nb)
        n1 = run(wan, tmp / "nm_b.mp4", *nb, "--coarse-steps", "3")
        checks["#1 low-res first: coarse phase at half size, full-size output"] = (
            (n1["ecto"].get("phases") or {}).get("coarse", {}).get("size") == "64x64" and n1["ecto"]["width"] == 128)
        n2 = run(wan, tmp / "nm_c.mp4", *nb, "--sparse-attn", "local")
        sa2 = n2["ecto"].get("sparse_attn") or {}
        checks["#3 sparse local: sparse calls after dense warm-up, <100% pairs"] = (
            sa2.get("sparse_calls", 0) > 0 and sa2.get("dense_calls", 0) > 0 and (sa2.get("kept_pair_pct") or 100) < 100)
        n3 = run(wan, tmp / "nm_d.mp4", *nb, "--sparse-attn", "local", "--sparse-window", "10")
        checks["#3 sparse with a window covering all frames == dense (pixel-identical)"] = bool(
            (_iio.imread(tmp / "nm_a.mp4") == _iio.imread(tmp / "nm_d.mp4")).all())
        n4 = run(wan, tmp / "nm_e.mp4", *nb, "--sparse-attn", "learned", "--sparse-keep", "0.6")
        checks["#3 sparse learned: pattern learned per layer"] = (n4["ecto"].get("sparse_attn") or {}).get("learned_layers", 0) > 0
        n5 = run(wan, tmp / "nm_f.mp4", *nb[:-4], "--cache", "fbc", "--compile", "default", "--sparse-attn", "local")
        checks["#3 sparse + per-block compile + step cache run together"] = (
            (n5["ecto"].get("sparse_attn") or {}).get("sparse_calls", 0) > 0 and (n5["ecto"].get("compile") or "").startswith("default"))
        n6 = run(wan, tmp / "nm_g.mp4", *nb, "--prune-heads", "0.25")
        checks["#7 head pruning: heads skipped, video changes"] = (
            (n6["ecto"].get("head_pruning") or {}).get("pruned_heads", 0) > 0
            and not bool((_iio.imread(tmp / "nm_a.mp4") == _iio.imread(tmp / "nm_g.mp4")).all()))
        n7 = run(wan, tmp / "nm_h.mp4", *nb, "--steps", "2", "--guidance-scale", "1", "--scheduler", "flow-euler",
                 "--lora", str(tmp / "plain_lora" / "weights.safetensors"), "--refine-steps", "2", "--refine-draft-scale", "0.5")
        ph7 = n7["ecto"].get("phases") or {}
        checks["#2 draft (half size, LoRA) + refine (original weights, CFG): full-size output"] = (
            ph7.get("draft", {}).get("size") == "64x64" and ph7.get("refine", {}).get("base_model") is True
            and n7["ecto"]["width"] == 128)
        checks["--profile: time split adds up to ~100%"] = abs(sum(pr["ecto"]["profile"][k] for k in ("attention_pct", "matmul_pct", "other_pct", "copy_pct")) - 100) < 1
        taew = os.environ.get("ECTO_TAEW21", "")
        if taew and Path(taew).is_file():
            tv = run(wan, tmp / "wan_tinyvae.mp4", "--frames", "9", "--steps", "4", "--cache", "off",
                     "--vae", "tiny", "--tiny-vae-path", taew)
            checks["tiny VAE (TAEW2.1) decode active"] = tv["ecto"].get("vae") == "taew2_1"
        st = run(wan, tmp / "wan_storage.mp4", "--frames", "9", "--steps", "6", "--cache", "off",
                 "--precision", "fp32", "--storage-dtype", "fp16", "--compare")
        checks["old-GPU fp16 storage + fp32 compute active"] = st["ecto"].get("storage") == "fp16-storage/fp32-compute"
        checks["old-GPU fp16 storage matches fp32 output (SSIM >= 99%)"] = (st.get("ssim_pct") or 0) >= 99.0
        mxt = run(wan, tmp / "wan_max_thread.mp4", "--frames", "9", "--cache", "off", "--mode", "max",
                  "--parallel-devices", "cpu,cpu", "--dual-dispatch", "thread", "--compare")
        checks["max mode (threaded dispatch): guidance passes ran in parallel"] = mxt["ecto"]["dual_device"]["parallel_pairs"] == 7
        checks["max mode (threaded dispatch): output identical to single device"] = mxt["psnr_db"] == 50.0
        jobs = "\n".join([json.dumps({"prompt": "a boat", "seed": 1, "output": str(tmp / "srv_a.mp4")}),
                          json.dumps({"bogus_flag": 1}),
                          json.dumps({"prompt": "a fox", "seed": 2, "output": str(tmp / "srv_b.mp4")}), "quit"]) + "\n"
        srv = subprocess.run(
            [sys.executable, str(RUNNER), "--model", str(wan), "--prompt", "x", "--frames", "9", "--steps", "4",
             "--width", "32", "--height", "32", "--cache", "off", "--prompt-cache", "off", "--serve", "--keep-ready", "off",
             "--output", str(tmp / "srv_unused.mp4")],
            input=jobs, capture_output=True, text=True,
        )
        srv_log = srv.stdout + srv.stderr
        checks["serve mode: 2 jobs done, bad job reported, server survived"] = (
            srv.returncode == 0 and srv_log.count("ECTO_JOB_DONE") == 2 and srv_log.count("ECTO_JOB_ERROR") == 1
        )
        checks["serve mode: text encoder reused on 2nd job"] = "reusing loaded text_encoder" in srv_log
        # Ready set-up: jobs with the same settings reuse the whole pipeline; the result must equal a fresh run's.
        few = ["--frames", "9", "--steps", "3", "--guidance-scale", "1", "--cache", "off", "--scheduler", "flow-dmd",
               "--flow-shift", "1", "--flow-sigmas", "1.0,0.756757,0.521739", "--coarse-steps", "2", "--width", "128", "--height", "128"]
        ready_jobs = [{"prompt": "a boat", "seed": 1, "output": str(tmp / "rdy_a.mp4")},
                      {"prompt": "a dog runs", "seed": 2, "output": str(tmp / "rdy_b.mp4")},
                      {"prompt": "a dog runs", "seed": 2, "output": str(tmp / "rdy_c.mp4"), "width": 64},
                      {"prompt": "a dog runs", "seed": 2, "output": str(tmp / "rdy_d.mp4"), "width": 64}]
        rdy = subprocess.run([sys.executable, str(RUNNER), "--model", str(wan), "--prompt", "x", *few, "--serve", "--output", "x.mp4"],
                             input="\n".join(map(json.dumps, ready_jobs)) + "\nquit\n", capture_output=True, text=True)
        rows = [json.loads(l.split(":", 1)[1])["ecto"] for l in rdy.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:")]
        checks["ready set-up: reused for the same settings, rebuilt for others"] = [r["reused_setup"] for r in rows] == [False, True, False, True]
        run(wan, tmp / "rdy_fresh.mp4", *few, "--prompt", "a dog runs", "--seed", "2", "--prompt-cache", "off")
        run(wan, tmp / "rdy_seed3.mp4", *few, "--prompt", "a dog runs", "--seed", "3", "--prompt-cache", "off")
        import imageio.v3 as _iio0
        px = {n: _iio0.imread(tmp / f"rdy_{n}.mp4") for n in ("b", "fresh", "seed3")}
        checks["ready set-up: second clip identical to a fresh run"] = bool((px["b"] == px["fresh"]).all())
        checks["trained few-step sampler: the seed changes the clip"] = bool((px["fresh"] != px["seed3"]).any())
        cs = run(wan, tmp / "wan_cfgsteps.mp4", "--frames", "9", "--steps", "6", "--cache", "off",
                 "--guidance-scale", "3", "--cfg-steps", "2")
        checks["cfg-steps: CFG cut after step 2"] = cs["ecto"].get("cfg_steps") == 2
        fv = run(wan, tmp / "wan_vae16.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--vae-precision", "fp16")
        checks["fp16 full-VAE decode active"] = fv["ecto"].get("vae") == "full-fp16"
        wan5 = tmp / "tiny-wan-ti2v"
        build_wan(wan5, expand_timesteps=True)
        from PIL import Image as _Image
        _Image.new("RGB", (40, 30), (200, 40, 40)).save(tmp / "in.png")
        iv = run(wan5, tmp / "wan_i2v.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--image", str(tmp / "in.png"), "--extend", "2")
        checks["image-to-video + extend x2 (TI2V-style): 25 frames"] = iv["ecto"]["pipeline"] == "WanImageToVideoPipeline" and iv["ecto"]["frames"] == 25
        wanv = tmp / "tiny-wan-vace"
        build_wan_vace(wanv)
        vv = run(wanv, tmp / "wan_vace.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--image", str(tmp / "in.png"), "--extend", "1")
        checks["VACE first-frame + extend: overlap-trimmed frames"] = vv["ecto"]["pipeline"] == "WanVACEPipeline" and vv["ecto"]["frames"] == 16
        t2v_img = subprocess.run([sys.executable, str(RUNNER), "--model", str(wan), "--prompt", "x", "--image", str(tmp / "in.png"),
                                  "--steps", "2", "--width", "32", "--height", "32", "--output", str(tmp / "no.mp4")], capture_output=True, text=True)
        checks["T2V-only model refuses --image with guidance"] = t2v_img.returncode != 0 and "TI2V-5B" in (t2v_img.stdout + t2v_img.stderr)
        import torch as _torch
        from diffusers import WanPipeline as _WP, WanTransformer3DModel as _WT
        from peft import LoraConfig as _LC
        from peft.utils import get_peft_model_state_dict as _gsd

        def _make_lora(out, seed):
            _torch.manual_seed(seed)
            tr = _WT.from_pretrained(wan, subfolder="transformer")
            tr.add_adapter(_LC(r=4, lora_alpha=4, target_modules=["to_q", "to_k", "to_v"], init_lora_weights=False))
            _WP.save_lora_weights(out, transformer_lora_layers={k: v * 20 for k, v in _gsd(tr).items()}, weight_name="l.safetensors")
            return out / "l.safetensors"

        la, lb = _make_lora(tmp / "lora_a", 1), _make_lora(tmp / "lora_b", 2)
        lm = run(wan, tmp / "wan_lora2.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--lora", f"{la},{lb}", "--lora-scale", "1.0,0.5")
        checks["two LoRAs with separate strengths fused"] = (lm["ecto"].get("lora") or "").count("@") == 2
        rf = run(wan, tmp / "wan_lora_refine.mp4", "--frames", "9", "--steps", "2", "--cache", "off", "--guidance-scale", "1",
                 "--lora", str(la), "--refine-steps", "2")
        checks["#2 refine restores ALL original weights after a peft (diffusers) LoRA"] = (
            (rf["ecto"].get("phases") or {}).get("refine", {}).get("base_model") is True)
        pp = run(wan, tmp / "wan_pp.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--interpolate", "2", "--grain", "0.3", "--sharpen", "0.5")
        checks["flow interpolation x2: 17 frames at 32 fps"] = (pp["ecto"].get("post") or {}).get("interpolator") == "flow" and pp["ecto"]["fps"] == 32
        t8 = run(wan, tmp / "wan_te8.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--prompt-cache", "off", "--text-encoder", "int8")
        checks["int8 text encoder built from cache"] = t8["ecto"].get("text_encoder") == "int8"
        import importlib.util, torch
        spec = importlib.util.spec_from_file_location("vr", RUNNER if "RUNNER" in globals() else Path(__file__).resolve().parents[1] / "crates/ecto/src/engine/video_runner.py")
        vr = importlib.util.module_from_spec(spec); spec.loader.exec_module(vr)
        q = vr._int8_linear_cls(torch)(1024, 1024)
        from transformers import UMT5Config, UMT5EncoderModel
        from types import SimpleNamespace as _NS
        te = UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=16, d_kv=4, d_ff=32, num_layers=3, num_heads=2)).eval()
        ids = torch.randint(0, 64, (1, 7))
        with torch.no_grad():
            ref = te(ids).last_hidden_state
            hs = vr._stream_text_encoders(_NS(text_encoder=te), torch, "cpu")
            got = te(ids).last_hidden_state
            for h in hs:
                h.remove()
        checks["text encoder streamed layer-by-layer: identical output"] = len(hs) == 6 and torch.equal(ref, got)
        class _FakePipe:
            @property
            def _execution_device(self):
                return torch.device("cpu")  # diffusers: the first component, here a CPU-parked text encoder
        fp = _FakePipe()
        vr._pin_execution_device(fp, torch, "cuda")
        vr._pin_execution_device(fp, torch, "cuda")  # idempotent
        checks["resident plan pins execution device to the GPU"] = (
            fp._execution_device == torch.device("cuda") and isinstance(fp, _FakePipe) and type(fp).__mro__.count(_FakePipe) == 1
        )
        class _NegCache(vr.PromptEmbeddingCache):
            def __init__(self, path):
                self.torch, self.neg_hit, self.neg_cache_path = torch, False, path
        _nc = _NegCache(Path(tempfile.mkdtemp()) / "neg.pt")
        _pos = torch.ones(1, 4)
        _miss = _nc._with_negative((_pos, None), {"do_classifier_free_guidance": True})
        torch.save({"negative_prompt_embeds": torch.zeros(1, 4)}, _nc.neg_cache_path)
        _fill = _nc._with_negative((_pos, None), {"do_classifier_free_guidance": True})
        checks["prompt cache: a guidance call never gets a draft entry without negative embeds"] = (
            _miss is None and _fill is not None and _fill[1] is not None
        )
        try:
            import types as _types
            from diffusers import WanTransformer3DModel as _WT
            torch.manual_seed(0)
            _m = _WT(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4,
                     text_dim=32, freq_dim=32, ffn_dim=64, num_layers=2, rope_max_seq_len=32).eval()
            _x, _t = torch.randn(1, 4, 3, 8, 8), torch.tensor([500])
            _pos, _neg = torch.randn(1, 7, 32), torch.randn(1, 7, 32)
            with torch.no_grad():
                _base = _m(hidden_states=_x, timestep=_t, encoder_hidden_states=_pos, return_dict=False)[0]
            _pipe = _types.SimpleNamespace(_guidance_scale=1.0,
                                           encode_prompt=lambda **kw: (_pos, _neg if kw.get("do_classifier_free_guidance") else None))
            _nc = vr.NAGController(_pipe, _m, torch, _types.SimpleNamespace(nag_scale=5.0, nag_tau=2.5, nag_alpha=0.25, negative_prompt="x"))
            _ok = _nc.install() and _pipe.encode_prompt(prompt="p", do_classifier_free_guidance=False)[1] is None
            with torch.no_grad():
                _nag = _m(hidden_states=_x, timestep=_t, encoder_hidden_states=_pos, return_dict=False)[0]
            _nc.neg = _pos.clone()
            with torch.no_grad():
                _same = _m(hidden_states=_x, timestep=_t, encoder_hidden_states=_pos, return_dict=False)[0]
            checks["NAG changes cross-attention, and is exact when negative == positive"] = (
                _ok and (_nag - _base).abs().mean().item() > 1e-4 and torch.allclose(_same, _base, atol=1e-5))
        except ImportError:
            pass
        checks["auto-negatives: no people asked -> keep people out"] = (
            "people" in vr.auto_negative_prompt("A sunset at the beach")
            and "deformed hands" in vr.auto_negative_prompt("Two people at the beach"))
        _ft = vr.build_parser().parse_args(["--model", "m", "--prompt", "x", "--output", "o.mp4", "--seconds", "2", "--size", "480p", "--frame-trade"])
        vr.resolve_frame_trade(_ft)
        _fr = vr.resolve_shape(_ft, vr.VIDEO_FAMILIES["wan"])[0]
        checks["frame trade works with --seconds (33 -> 17 frames, interpolate x2)"] = _fr == 17 and _ft.interpolate == 2
        import copy as _copy
        from diffusers import WanTransformer3DModel as _WT
        torch.manual_seed(0)
        _tr = _WT(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=16, out_channels=16,
                  text_dim=32, freq_dim=32, ffn_dim=64, num_layers=3, cross_attn_norm=True, rope_max_seq_len=32).eval()
        _ref = _copy.deepcopy(_tr)
        for _m in (_tr, _ref):
            for _b in _m.blocks:
                _b.attn2.set_processor(vr.NAGWanAttnProcessor(_b.attn2.processor, 5.0, 2.5, 0.25, torch))
        _x, _t, _e = torch.randn(1, 16, 3, 8, 8), torch.tensor([500]), torch.randn(2, 7, 32)
        with torch.no_grad():
            _a = _ref(_x, _t, _e, return_dict=False)[0]
            _sp = vr.WanSequenceParallel(torch, _tr, "cpu", min_tokens=2)
            _ok = _sp.install()
            _b2 = _tr(_x, _t, _e, return_dict=False)[0]
        checks["two-GPU attention split matches one device (with NAG)"] = _ok and (_a - _b2).abs().max().item() < 1e-5
        checks["memory plan counts int8 buffers (1 MiB layer)"] = abs(vr.module_gb(q) * vr.GB - (1024 * 1024 + 1024 * 2)) < 1
        up = run(wan, tmp / "wan_up.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--width", "64", "--height", "64",
                 "--upscale", "2", "--upscaler", "lanczos")
        checks["upscale: generated half size, output full size"] = (
            (up["ecto"].get("upscale") or {}).get("generated") == "32x32" and up["ecto"]["width"] == 64 and up["ecto"]["height"] == 64
        )
        xa = run(wan, tmp / "wan_fbc.mp4", "--frames", "9", "--steps", "16", "--guidance-scale", "3",
                 "--cache", "fbc", "--cache-threshold", "0.1")
        xb = run(wan, tmp / "wan_xfbc.mp4", "--frames", "9", "--steps", "16", "--guidance-scale", "3",
                 "--cache", "fbc", "--cache-threshold", "0.1", "--cache-extrapolate", "1.0")
        checks["extrapolated FBC predicted skipped steps"] = (xb["ecto"].get("cache_predicted_steps") or 0) > 0
        import imageio.v3 as _iio
        os.environ["ECTO_HOME"] = str(tmp / "ecto_home")  # calibration files go here, not ~/.ecto
        c0 = run(wan, tmp / "wan_c0.mp4", "--frames", "9", "--steps", "8", "--cache", "off")
        c1 = run(wan, tmp / "wan_c1.mp4", "--frames", "9", "--steps", "8", "--cache", "calibrate")
        c2 = run(wan, tmp / "wan_c2.mp4", "--frames", "9", "--steps", "8", "--cache", "calibrated", "--cache-threshold", "0")
        c3 = run(wan, tmp / "wan_c3.mp4", "--frames", "9", "--steps", "8", "--cache", "calibrated", "--cache-threshold", "0.3")
        checks["calibrate run computes every step and saves a curve"] = (
            c1["ecto"]["step_skip"]["skipped_block_passes"] == 0 and any((tmp / "ecto_home" / "cache" / "step_calibration").glob("*.json")))
        checks["calibrated skip, threshold 0: identical to no cache"] = bool((_iio.imread(tmp / "wan_c2.mp4") == _iio.imread(tmp / "wan_c0.mp4")).all())
        checks["calibrated skip, threshold 0.3: skips model passes"] = c3["ecto"]["step_skip"]["skipped_block_passes"] > 0
        q8 = run(wan, tmp / "wan_w8.mp4", "--frames", "9", "--steps", "4", "--cache", "off", "--quantize", "w8a8", "--compare")
        checks["w8a8 int8 math: swapped layers, >=97% similar"] = (q8["ecto"].get("quantize") or "").startswith("w8a8") and (q8.get("ssim_pct") or 0) >= 97
        for i in range(2):  # 1st run calibrates (VACE), 2nd skips; extend must survive both
            vc = run(wanv, tmp / f"wan_vace_cal{i}.mp4", "--frames", "9", "--steps", "8", "--cache", "calibrated",
                     "--cache-threshold", "0.3", "--image", str(tmp / "in.png"), "--extend", "1")
        checks["VACE + extend + calibrated skip: 16 frames, skipped passes"] = (
            vc["ecto"]["frames"] == 16 and vc["ecto"]["step_skip"]["skipped_block_passes"] > 0)
        os.environ.pop("ECTO_HOME", None)
        checks["extrapolated FBC changes output vs plain FBC"] = not (_iio.imread(tmp / "wan_xfbc.mp4") == _iio.imread(tmp / "wan_fbc.mp4")).all()
        sys.path.insert(0, str(RUNNER.parent))
        from video_runner import apply_preset, build_parser

        pa = build_parser().parse_args(["--model", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers", "--prompt", "x", "--output", "o.mp4",
                                        "--preset", "balanced", "--steps", "10"])
        apply_preset(pa, ["--preset", "balanced", "--steps", "10"])
        checks["preset balanced fills defaults, keeps explicit --steps"] = (
            pa.lora_scale == 0.6 and pa.cfg_steps == 3 and pa.vae == "tiny" and pa.steps == 10
        )
        pb = build_parser().parse_args(["--model", str(wan), "--prompt", "x", "--output", "o.mp4", "--preset", "fast"])
        try:
            apply_preset(pb, ["--preset", "fast"])
            checks["preset fast refuses non-Wan-1.3B models"] = False
        except SystemExit:
            checks["preset fast refuses non-Wan-1.3B models"] = True

        sys.path.insert(0, str(RUNNER.parent))
        import torch
        from video_runner import choose_memory_plan, fast_attention_context, resolve_ffmpeg_bin, supports_sage_auto

        t4_hw = {"device": "cuda", "cc": (7, 5), "free_vram_gb": 14.7, "pascal_safe": False}
        ampere_hw = {"device": "cuda", "cc": (8, 6), "free_vram_gb": 24.0, "pascal_safe": False}
        wan_sizes = {"transformer": 2.8, "text_encoder": 10.6, "vae": 0.5}
        checks["t4 picks resident plan instead of model offload"] = choose_memory_plan("auto", t4_hw, wan_sizes, 3.0) == "resident"
        checks["sageattention auto-skipped on T4 sm_75"] = supports_sage_auto(t4_hw) is False
        checks["sageattention auto-enabled on Ampere sm_86"] = supports_sage_auto(ampere_hw) is True
        checks["ffmpeg binary resolved"] = resolve_ffmpeg_bin() is not None

        prop_ok = False
        try:
            with fast_attention_context(torch, {"device": "cpu", "cc": None, "pascal_safe": True}, "auto"):
                raise RuntimeError("probe")
        except RuntimeError as exc:
            prop_ok = str(exc) == "probe"
        checks["fast_attention_context propagates exceptions cleanly"] = prop_ok

        mx_fbc = subprocess.run(
            [
                sys.executable, str(RUNNER), "--model", str(wan), "--prompt", "a boat on the sea at dawn",
                "--steps", "6", "--frames", "5", "--width", "32", "--height", "32",
                "--cache", "fbc", "--motion-merge", "auto", "--mode", "max", "--parallel-devices", "cpu,cpu",
                "--output", str(tmp / "wan_max_fbc.mp4"),
            ],
            capture_output=True, text=True,
        )
        checks["max mode + fbc has zero duplicate-hook warnings"] = (
            mx_fbc.returncode == 0 and "not applied" not in (mx_fbc.stdout + mx_fbc.stderr)
        )

        cfg_res = run(wan, tmp / "wan_cfg.mp4", "--frames", "9", "--cache", "off", "--cfg-cache", "auto")
        checks["cfg-cache skipped late uncond passes"] = cfg_res["ecto"]["cfg_skipped"] > 0

        innov_res = run(
            wan, tmp / "wan_innov.mp4", "--frames", "9", "--width", "64", "--height", "64",
            "--cache", "fbc", "--cache-threshold", "0.05",
            "--asymmetric-cfg", "auto", "--motion-merge", "auto",
            "--auto-throttle", "--adaptive-precision", "auto",
        )
        ei = innov_res["ecto"]
        checks["asymmetric-cfg ran shallow uncond passes"] = ei["asymmetric_uncond_calls"] > 0
        checks["motion-merge skipped FFN tokens"] = (ei.get("motion_merge") or {}).get("tokens_skipped", 0) > 0
        checks["auto-throttle recorded velocity"] = (ei.get("auto_throttle") or {}).get("final_throttle") is not None
        checks["adaptive precision recorded"] = ei.get("adaptive_precision") is True

        split_res = run(
            wan, tmp / "wan_split_vae.mp4", "--frames", "5", "--width", "128", "--height", "128",
            "--steps", "4", "--cache", "off", "--mode", "max", "--split-vae", "on", "--parallel-devices", "cpu,cpu",
        )
        es = split_res["ecto"]
        checks["split-vae decoded across 2 devices"] = (es.get("split_vae") or {}).get("split_decodes", 0) == 1
        checks["split-vae preserved causal frame count"] = es["frames"] == 5

        prefetch_res = run(
            wan, tmp / "wan_prefetch.mp4", "--frames", "5", "--steps", "4",
            "--cache", "off", "--offload", "prefetch", "--compare",
        )
        ep = prefetch_res["ecto"]
        checks["prefetch offload activated"] = ep.get("memory_plan") == "prefetch"
        checks["prefetch streamed blocks"] = (ep.get("prefetch") or {}).get("streamed_blocks", 0) > 0
        checks["prefetch streaming lossless (PSNR 50.0)"] = prefetch_res.get("psnr_db") == 50.0

        lat_res = run(wan, tmp / "wan_lat.mp4", "--frames", "9", "--width", "64", "--height", "64", "--save-latents")
        lat_file = lat_res["ecto"].get("latents_path")
        sharp = subprocess.run([sys.executable, str(RUNNER), "--decode-latents", str(lat_file), "--model", str(wan),
                                "--output", str(tmp / "wan_sharp.mp4")], capture_output=True, text=True)
        checks["--save-latents writes <clip>.latents.pt"] = bool(lat_file) and Path(lat_file).is_file()
        checks["--decode-latents (Sharpen) re-decodes without a render"] = sharp.returncode == 0 and (tmp / "wan_sharp.mp4").is_file()
        os.environ["ECTO_SEQ_MIN_TOKENS"] = "2"  # the tiny test video has 48 tokens
        seq_res = run(
            wan, tmp / "wan_seq.mp4", "--frames", "9", "--width", "64", "--height", "64",
            "--cache", "off", "--mode", "max", "--parallel-mode", "sequence", "--parallel-devices", "cpu,cpu", "--compare",
        )
        os.environ.pop("ECTO_SEQ_MIN_TOKENS", None)
        _sp = seq_res["ecto"].get("sequence_parallel") or {}
        checks["sequence-parallel: two-GPU attention end to end"] = _sp.get("kind") == "attention+ffn" and _sp.get("split_calls", 0) > 0
        checks["sequence-parallel output matches plain (PSNR >= 40)"] = (seq_res.get("psnr_db") or 0) >= 40
        checks["sequence-parallel identical to single device"] = seq_res.get("psnr_db") == 50.0

        # Test StaticCrossAttnKVCache + StaticRoPECache + ScheduleAwareCacheWrapper (lossless step optimizations)
        lossless_res = run(
            wan, tmp / "wan_lossless.mp4", "--frames", "9", "--steps", "6",
            "--cache", "off", "--kv-cache", "on", "--rope-cache", "on", "--fast-shards", "on",
            "--local-files-only", "--compare",
        )
        el = lossless_res["ecto"]
        checks["kv-cache eliminated repeated cross-attn projections"] = (el.get("kv_cache") or {}).get("hits", 0) > 0
        checks["rope-cache eliminated repeated 3D RoPE tables"] = (el.get("rope_cache") or {}).get("hits", 0) > 0
        checks["kv-cache + rope-cache lossless (PSNR 50.0)"] = lossless_res.get("psnr_db") == 50.0
        checks["fast-shards enabled in metrics"] = el.get("fast_shards") is True

        sched_res = run(
            wan, tmp / "wan_sched.mp4", "--frames", "9", "--steps", "6",
            "--cache", "fbc", "--cache-threshold", "0.08", "--schedule-cache", "on",
        )
        checks["schedule-cache modulated FBC threshold"] = (sched_res["ecto"].get("schedule_cache") or {}).get("updates", 0) > 0

        mp_res = run(
            wan, tmp / "wan_mp.mp4", "--frames", "9", "--width", "32", "--height", "32",
            "--cache", "off", "--mode", "max", "--parallel-mode", "pipeline",
            "--init-multi-cuda", "on", "--parallel-devices", "cpu,cpu", "--compare",
        )
        mp_stats = mp_res["ecto"].get("model_parallel") or {}
        checks["pipeline model-parallel sharded transformer blocks"] = mp_stats.get("stage1_blocks", 0) > 0 and mp_stats.get("forward_hops", 0) > 0
        checks["pipeline model-parallel identical to single device"] = mp_res.get("psnr_db") == 50.0

        single_res = run(
            wan, tmp / "wan_single.mp4", "--frames", "5", "--steps", "4",
            "--cache", "off", "--parallel-mode", "single", "--parallel-devices", "cpu,cpu",
        )
        checks["parallel-mode single forces 1-device path"] = (
            single_res["ecto"].get("dual_device") is None
            and single_res["ecto"].get("model_parallel") is None
            and single_res["ecto"].get("sequence_parallel") is None
        )

        cache_dir = tmp / "prompt_cache_store"
        os.environ["ECTO_PROMPT_CACHE_DIR"] = str(cache_dir)
        pc1 = run(wan, tmp / "wan_pc1.mp4", "--frames", "5", "--steps", "4", "--cache", "off", "--prompt-cache", "on")
        pc2_proc = subprocess.run(
            [
                sys.executable, str(RUNNER), "--model", str(wan),
                "--prompt", "  a  boat\n  on the sea   at dawn  ",
                "--steps", "4", "--frames", "5", "--width", "32", "--height", "32", "--cache", "off",
                "--prompt-cache", "on", "--output", str(tmp / "wan_pc2.mp4"),
            ],
            capture_output=True, text=True,
        )
        pc2 = json.loads(next(l for l in pc2_proc.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:")).split(":", 1)[1])
        pc3_cmd = [
            sys.executable, str(RUNNER), "--model", str(wan), "--prompt", "a dog runs on the sea at dawn",
            "--steps", "4", "--frames", "5", "--width", "32", "--height", "32", "--cache", "off",
            "--prompt-cache", "on", "--output", str(tmp / "wan_pc3.mp4"),
        ]
        pc3_proc = subprocess.run(pc3_cmd, capture_output=True, text=True)
        pc3 = json.loads(next(l for l in pc3_proc.stdout.splitlines() if l.startswith("ECTO_METRICS_JSON:")).split(":", 1)[1])
        index_file = cache_dir / "prompt_index.json"
        index_ok = index_file.is_file() and len(json.loads(index_file.read_text())) >= 1
        checks["prompt-cache saved on 1st run"] = (pc1["ecto"].get("prompt_cache") or {}).get("saved") is True
        checks["prompt-cache normalized whitespace hit on 2nd run"] = (
            pc2_proc.returncode == 0 and (pc2["ecto"].get("prompt_cache") or {}).get("hit") is True
        )
        checks["prompt-cache wrote prompt_index.json"] = index_ok
        checks["prompt-cache cross-prompt neg_hit on new prompt"] = (
            pc3_proc.returncode == 0
            and (pc3["ecto"].get("prompt_cache") or {}).get("hit") is False
            and (pc3["ecto"].get("prompt_cache") or {}).get("neg_hit") is True
        )

        sys.path.insert(0, str(ROOT / "bench"))
        from types import SimpleNamespace
        from video_runner import verify_local_model_artifacts
        from kaggle_t4_bench import _bench_sig, _ensure_local_snapshot as bench_ensure_snap, read_frames as bench_read_frames
        from compare_engines import _compare_sig, read_frames as cmp_read_frames

        dec_bench = bench_read_frames(e["saved_path"], resolve_ffmpeg_bin)
        dec_cmp = cmp_read_frames(e["saved_path"], resolve_ffmpeg_bin)
        checks["bench read_frames decodes wan mp4"] = len(dec_bench) == e["frames"] and dec_bench[0].shape == (32, 32, 3)
        checks["compare read_frames decodes wan mp4"] = len(dec_cmp) == e["frames"] and dec_cmp[0].shape == (32, 32, 3)

        os.environ["ECTO_HOME"] = str(tmp / "ecto_home_verify")
        ok1, _msg1, st1 = verify_local_model_artifacts(wan, verify_hashes=True)
        ok2, msg2, st2 = verify_local_model_artifacts(wan, verify_hashes=True)
        snap_path, snap_local = bench_ensure_snap(str(wan))
        checks["local model hash integrity hashed on 1st pass"] = ok1 and st1["hashed_now"] > 0
        checks["local model hash integrity hits receipt cache on 2nd pass"] = (
            ok2 and st2["hashed_now"] == 0 and st2["reused_receipt"] == st2["artifacts"] and "receipt-cached" in msg2
        )
        checks["bench _ensure_local_snapshot resolves verified local snapshot"] = snap_local and snap_path == str(wan)

        bad_wan = tmp / "bad-wan"
        shutil.copytree(wan, bad_wan)
        first_shard = next((bad_wan / "transformer").glob("*.safetensors"))
        first_shard.write_bytes(first_shard.read_bytes()[:-16])
        ok_bad, msg_bad, _ = verify_local_model_artifacts(bad_wan, verify_hashes=True)
        checks["local integrity check catches truncated safetensors shard"] = (not ok_bad) and ("truncated" in msg_bad or "corrupt" in msg_bad)

        dummy_args = SimpleNamespace(model=str(wan), prompt="p", steps=8, frames=9, width=32, height=32, seed=42)
        checks["bench signature captures flags deterministically"] = (
            _bench_sig(dummy_args, ["--kv-cache", "on"]) != _bench_sig(dummy_args, ["--kv-cache", "off"])
            and _compare_sig(dummy_args, ["--mode", "max"], 0) == _compare_sig(dummy_args, ["--mode", "max"], 0)
        )

        ltx = tmp / "tiny-ltx"
        build_ltx(ltx)
        m2 = run(ltx, tmp / "ltx.mp4", "--frames", "16", "--cache", "fbc")
        e2 = m2["ecto"]
        checks.update(
            {
                "ltx family": e2["family"] == "ltx",
                "ltx frames snapped to 8k+1 (16->17)": e2["frames"] == 17,
                "ltx video written": Path(e2["saved_path"]).stat().st_size > 0,
            }
        )

        for name, ok in checks.items():
            print(f"{'PASS' if ok else 'FAIL'}  {name}")
            if not ok:
                failures.append(name)
        if failures:
            raise SystemExit(f"{len(failures)} check(s) failed")
        print("All runner smoke checks passed.")


if __name__ == "__main__":
    main()
