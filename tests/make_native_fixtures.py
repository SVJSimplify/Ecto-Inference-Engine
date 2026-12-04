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


if __name__ == "__main__":
    print("wan transformer output", tuple(wan_transformer()))
    flow_scheduler()
    print("fixtures written to", FIXTURES)
