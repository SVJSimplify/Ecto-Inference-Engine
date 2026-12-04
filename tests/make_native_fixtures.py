#!/usr/bin/env python3
"""Generate parity fixtures for Ecto's native (Rust/Candle) engine.

Builds tiny random-weight Diffusers modules with fixed seeds, runs them, and saves the
weights, inputs and expected outputs as safetensors under crates/ecto/tests/fixtures/.
The Rust tests load these files and must reproduce the outputs, so `cargo test` needs no
Python. Re-run this script only when the reference implementation changes.

Usage: python tests/make_native_fixtures.py
"""

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "crates" / "ecto" / "tests" / "fixtures"


def wan_transformer():
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16, out_channels=16,
        text_dim=32, freq_dim=256, ffn_dim=40, num_layers=3, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", rope_max_seq_len=32,
    ).eval()
    out_dir = FIXTURES / "wan_tiny"
    model.save_pretrained(out_dir, safe_serialization=True)

    torch.manual_seed(1)
    latents = torch.randn(1, 16, 3, 8, 12)
    text = torch.randn(1, 7, 32)
    timestep = torch.tensor([637.5])
    with torch.no_grad():
        out = model(hidden_states=latents, timestep=timestep, encoder_hidden_states=text, return_dict=False)[0]
    save_file(
        {"latents": latents, "text": text, "timestep": timestep, "expected": out.contiguous()},
        out_dir / "io.safetensors",
    )
    return out.shape


def flow_scheduler():
    from diffusers import FlowMatchEulerDiscreteScheduler

    sched = FlowMatchEulerDiscreteScheduler(shift=3.0)
    sched.set_timesteps(10)
    torch.manual_seed(2)
    sample = torch.randn(1, 4, 2, 3, 3)
    trace = {"timesteps": sched.timesteps.tolist(), "sigmas": sched.sigmas.tolist()}
    x = sample.clone()
    for t in sched.timesteps:
        model_out = torch.tanh(x) * 0.5  # any deterministic function of x
        x = sched.step(model_out, t, x, return_dict=False)[0]
    out_dir = FIXTURES / "flow_euler"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({"sample": sample, "expected": x.contiguous()}, out_dir / "io.safetensors")
    (out_dir / "trace.json").write_text(json.dumps(trace))


def umt5_encoder():
    from transformers import UMT5Config, UMT5EncoderModel

    torch.manual_seed(3)
    cfg = UMT5Config(
        vocab_size=64, d_model=32, d_kv=8, d_ff=48, num_layers=2, num_heads=4,
        relative_attention_num_buckets=32, relative_attention_max_distance=128,
        feed_forward_proj="gated-gelu", dense_act_fn="gelu_new",
    )
    model = UMT5EncoderModel(cfg).eval()
    out_dir = FIXTURES / "umt5_tiny"
    model.save_pretrained(out_dir, safe_serialization=True)
    ids = torch.randint(2, 64, (1, 24))
    mask = torch.ones(1, 24, dtype=torch.long)
    mask[:, 17:] = 0  # padded tail, as Wan pads prompts to a fixed length
    ids[:, 17:] = 0
    with torch.no_grad():
        out = model(input_ids=ids, attention_mask=mask).last_hidden_state
    save_file({"ids": ids, "mask": mask, "expected": out.contiguous()}, out_dir / "io.safetensors")


def wan_vae():
    from diffusers import AutoencoderKLWan

    torch.manual_seed(4)
    vae = AutoencoderKLWan(
        base_dim=8, z_dim=4, dim_mult=[1, 2, 2, 2], num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * 4, latents_std=[1.0] * 4,
    ).eval()
    out_dir = FIXTURES / "wan_vae_tiny"
    vae.save_pretrained(out_dir, safe_serialization=True)
    torch.manual_seed(5)
    z = torch.randn(1, 4, 3, 4, 6)
    with torch.no_grad():
        video = vae.decode(z, return_dict=False)[0]
    save_file({"latents": z, "expected": video.contiguous()}, out_dir / "io.safetensors")
    return video.shape


if __name__ == "__main__":
    print("wan transformer output", tuple(wan_transformer()))
    flow_scheduler()
    umt5_encoder()
    print("wan vae output", tuple(wan_vae()))
    print("fixtures written to", FIXTURES)
