//! Native engine parity against Diffusers fixtures (see tests/make_native_fixtures.py).

use candle_core::{safetensors, DType, Device, Tensor};
use ecto::native::scheduler::FlowMatchEuler;
use ecto::native::umt5::{Umt5Config, Umt5Encoder};
use ecto::native::vae::{WanVaeConfig, WanVaeDecoder};
use ecto::native::wan::{WanConfig, WanTransformer};
use ecto::native::weights::{load_var_builder, read_config};
use std::path::PathBuf;

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("crates/ecto/tests/fixtures")
        .join(name)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    (a - b)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

#[test]
fn wan_transformer_matches_diffusers() {
    let dir = fixture("wan_tiny");
    let device = Device::Cpu;
    let cfg: WanConfig = read_config(&dir).unwrap();
    let vb = load_var_builder(&dir, DType::F32, &device).unwrap();
    let model = WanTransformer::new(cfg, vb).unwrap();

    let io = safetensors::load(dir.join("io.safetensors"), &device).unwrap();
    let out = model.forward(&io["latents"], &io["timestep"], &io["text"]).unwrap();
    assert_eq!(out.dims(), io["expected"].dims());
    let diff = max_abs_diff(&out, &io["expected"]);
    eprintln!("wan f32 max abs diff: {diff:e}");
    assert!(diff < 1e-4, "max abs diff {diff}");
}

#[test]
fn wan_transformer_f16_stays_close() {
    let dir = fixture("wan_tiny");
    let device = Device::Cpu;
    let cfg: WanConfig = read_config(&dir).unwrap();
    let vb = load_var_builder(&dir, DType::F16, &device).unwrap();
    let model = WanTransformer::new(cfg, vb).unwrap();
    let io = safetensors::load(dir.join("io.safetensors"), &device).unwrap();
    let out = model.forward(&io["latents"], &io["timestep"], &io["text"]).unwrap();
    let diff = max_abs_diff(&out, &io["expected"]);
    eprintln!("wan f16 max abs diff: {diff:e}");
    assert!(diff < 5e-2, "max abs diff {diff}");
}

#[test]
fn umt5_encoder_matches_transformers() {
    let dir = fixture("umt5_tiny");
    let device = Device::Cpu;
    let cfg: Umt5Config = read_config(&dir).unwrap();
    let vb = load_var_builder(&dir, DType::F32, &device).unwrap();
    let model = Umt5Encoder::new(cfg, vb).unwrap();
    let io = safetensors::load(dir.join("io.safetensors"), &device).unwrap();
    let ids = io["ids"].to_dtype(DType::U32).unwrap();
    let out = model.forward(&ids, &io["mask"]).unwrap();
    let diff = max_abs_diff(&out, &io["expected"]);
    eprintln!("umt5 f32 max abs diff: {diff:e}");
    assert!(diff < 1e-4, "max abs diff {diff}");
}

#[test]
fn wan_vae_decoder_matches_diffusers() {
    let dir = fixture("wan_vae_tiny");
    let device = Device::Cpu;
    let cfg: WanVaeConfig = read_config(&dir).unwrap();
    let vb = load_var_builder(&dir, DType::F32, &device).unwrap();
    let vae = WanVaeDecoder::new(cfg, vb).unwrap();
    let io = safetensors::load(dir.join("io.safetensors"), &device).unwrap();
    let out = vae.decode(&io["latents"]).unwrap();
    assert_eq!(out.dims(), io["expected"].dims());
    let diff = max_abs_diff(&out, &io["expected"]);
    eprintln!("wan vae f32 max abs diff: {diff:e}");
    assert!(diff < 1e-4, "max abs diff {diff}");
}

#[test]
fn flow_euler_matches_diffusers() {
    let dir = fixture("flow_euler");
    let trace: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("trace.json")).unwrap()).unwrap();
    let sched = FlowMatchEuler::new(10, 3.0);
    for (i, s) in trace["sigmas"].as_array().unwrap().iter().enumerate() {
        let want = s.as_f64().unwrap() as f32;
        assert!((sched.sigmas[i] - want).abs() < 1e-6, "sigma {i}: {} vs {want}", sched.sigmas[i]);
    }
    for (i, t) in trace["timesteps"].as_array().unwrap().iter().enumerate() {
        let want = t.as_f64().unwrap() as f32;
        assert!((sched.timesteps[i] - want).abs() < 1e-3, "timestep {i}");
    }

    let io = safetensors::load(dir.join("io.safetensors"), &Device::Cpu).unwrap();
    let mut x = io["sample"].clone();
    for i in 0..sched.timesteps.len() {
        let velocity = (x.tanh().unwrap() * 0.5).unwrap();
        x = sched.step(i, &velocity, &x).unwrap();
    }
    let diff = max_abs_diff(&x, &io["expected"]);
    assert!(diff < 1e-5, "max abs diff {diff}");
}
