#!/usr/bin/env python3
"""CPU smoke test for video_runner.py using tiny random-weight Wan and LTX pipelines.

No downloads: every component is built from a small config. It checks that the runner
loads a real video pipeline class, snaps shapes, attaches the step cache, profiles stages,
writes an MP4 with several frames, and that --compare produces quality metrics.

Usage: python tests/runner_smoke.py
"""

import json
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


def build_wan(path: Path):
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
    )
    pipe.save_pretrained(path)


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
            "wan per-step timings": len(e["step_ms"]) == 7,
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
