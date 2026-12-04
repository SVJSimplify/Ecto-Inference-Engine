//! Times one native Wan transformer forward pass on real weights.

use super::wan::{WanConfig, WanTransformer};
use super::weights::{load_var_builder, read_config};
use candle_core::{DType, Device, Tensor};
use std::path::Path;
use std::time::Instant;

pub struct BenchShape {
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub text_tokens: usize,
}

/// Loads `transformer_dir`, runs `warmup + iters` forwards on random inputs, prints timings.
pub fn bench_wan_transformer(
    transformer_dir: &Path,
    shape: &BenchShape,
    dtype: DType,
    device: &Device,
    iters: usize,
) -> Result<(), String> {
    let err = |e: candle_core::Error| e.to_string();
    let t0 = Instant::now();
    let cfg: WanConfig = read_config(transformer_dir)?;
    let vb = load_var_builder(transformer_dir, dtype, device)?;
    let model = WanTransformer::new(cfg.clone(), vb).map_err(err)?;
    device.synchronize().map_err(err)?;
    println!("[ecto native] loaded Wan transformer in {:.1}s on {:?} ({:?})", t0.elapsed().as_secs_f64(), device, dtype);

    // Wan VAE: 4x temporal, 8x spatial compression.
    let lf = (shape.frames.saturating_sub(1)) / 4 + 1;
    let (lh, lw) = (shape.height / 8, shape.width / 8);
    let [pt, ph, pw] = cfg.patch_size;
    let tokens = (lf / pt) * (lh / ph) * (lw / pw);
    let latents = Tensor::randn(0f32, 1.0, (1, cfg.in_channels, lf, lh, lw), device).map_err(err)?;
    let text = Tensor::randn(0f32, 1.0, (1, shape.text_tokens, cfg.text_dim), device)
        .map_err(err)?
        .to_dtype(dtype)
        .map_err(err)?;
    let timestep = Tensor::new(&[500f32], device).map_err(err)?;
    println!(
        "[ecto native] video {}x{} x {} frames -> latents {}x{}x{} -> {} tokens, {} layers",
        shape.width, shape.height, shape.frames, lf, lh, lw, tokens, cfg.num_layers
    );

    let mut times = Vec::new();
    for i in 0..iters + 1 {
        device.synchronize().map_err(err)?;
        let t = Instant::now();
        let out = model.forward(&latents, &timestep, &text).map_err(err)?;
        device.synchronize().map_err(err)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let finite = out
            .flatten_all()
            .and_then(|o| o.abs())
            .and_then(|o| o.max(0))
            .and_then(|o| o.to_scalar::<f32>())
            .map(f32::is_finite)
            .unwrap_or(false);
        if i == 0 {
            println!("[ecto native] warmup forward: {ms:.0} ms (finite output: {finite})");
        } else {
            println!("[ecto native] forward {i}: {ms:.0} ms");
            times.push(ms);
        }
    }
    if !times.is_empty() {
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = times[times.len() / 2];
        println!(
            "ECTO_NATIVE_BENCH:{{\"tokens\":{tokens},\"median_forward_ms\":{median:.1},\"dtype\":\"{dtype:?}\"}}"
        );
        println!(
            "[ecto native] median {median:.0} ms per forward; a 30-step run with guidance is ~{:.1} min of denoising",
            median * 60.0 / 60000.0
        );
    }
    Ok(())
}
