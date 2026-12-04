//! Python-free Wan 2.1 text-to-video: tokenizer -> UMT5 -> transformer + flow sampler -> VAE -> MP4.
//!
//! Components are loaded one at a time and dropped after use, so peak VRAM is the largest
//! single component (the 5.7B UMT5 encoder at ~11 GB in fp16), not their sum.

use super::scheduler::FlowMatchEuler;
use super::umt5::{Umt5Config, Umt5Encoder};
use super::vae::{WanVaeConfig, WanVaeDecoder};
use super::wan::{WanConfig, WanTransformer};
use super::weights::{load_var_builder, read_config};
use candle_core::{DType, Device, Tensor};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

pub struct NativeRunOptions {
    pub model_dir: PathBuf,
    pub prompt: String,
    pub negative_prompt: String,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub steps: usize,
    pub guidance: f64,
    pub shift: f64,
    pub seed: u64,
    pub fps: usize,
    pub dtype: DType,
    pub output: PathBuf,
}

const MAX_TEXT_TOKENS: usize = 512;

/// Finds a Diffusers folder for `model`: a local path, or a Hugging Face cache snapshot.
pub fn resolve_model_dir(model: &str) -> Result<PathBuf, String> {
    let direct = PathBuf::from(model);
    if direct.join("model_index.json").exists() {
        return Ok(direct);
    }
    let hub = std::env::var("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|_| std::env::var("HF_HOME").map(|h| PathBuf::from(h).join("hub")))
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".cache/huggingface/hub")
        });
    let snapshots = hub.join(format!("models--{}", model.replace('/', "--"))).join("snapshots");
    if let Ok(entries) = std::fs::read_dir(&snapshots) {
        let mut dirs: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        dirs.sort_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok());
        if let Some(dir) = dirs.into_iter().rev().find(|d| d.join("model_index.json").exists()) {
            return Ok(dir);
        }
    }
    Err(format!(
        "'{model}' is not a Diffusers folder or a downloaded Hugging Face model. Download it first:\n  \
         huggingface-cli download {model}"
    ))
}

/// Deterministic standard-normal noise (SplitMix64 + Box-Muller), identical on every device.
fn seeded_normal(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut out = Vec::with_capacity(n + 1);
    while out.len() < n {
        let u1 = next().max(1e-12);
        let u2 = next();
        let r = (-2.0 * u1.ln()).sqrt();
        let a = 2.0 * std::f64::consts::PI * u2;
        out.push((r * a.cos()) as f32);
        out.push((r * a.sin()) as f32);
    }
    out.truncate(n);
    out
}

fn clean_prompt(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn tokenize(dir: &Path, texts: &[&str], device: &Device) -> Result<(Tensor, Tensor, Vec<usize>), String> {
    let path = dir.join("tokenizer").join("tokenizer.json");
    let tok = tokenizers::Tokenizer::from_file(&path)
        .map_err(|e| format!("loading {}: {e}", path.display()))?;
    let pad_id = tok.token_to_id("<pad>").unwrap_or(0);
    let (mut ids, mut mask, mut lens) = (Vec::new(), Vec::new(), Vec::new());
    for text in texts {
        let enc = tok.encode(clean_prompt(text), true).map_err(|e| e.to_string())?;
        let mut t: Vec<u32> = enc.get_ids().to_vec();
        t.truncate(MAX_TEXT_TOKENS);
        lens.push(t.len());
        mask.extend((0..MAX_TEXT_TOKENS).map(|i| if i < t.len() { 1f32 } else { 0f32 }));
        t.resize(MAX_TEXT_TOKENS, pad_id);
        ids.extend(t);
    }
    let n = texts.len();
    let ids = Tensor::from_vec(ids, (n, MAX_TEXT_TOKENS), device).map_err(|e| e.to_string())?;
    let mask = Tensor::from_vec(mask, (n, MAX_TEXT_TOKENS), device).map_err(|e| e.to_string())?;
    Ok((ids, mask, lens))
}

fn sync(device: &Device) -> Result<(), String> {
    device.synchronize().map_err(|e| e.to_string())
}

pub fn run_native_wan(opts: &NativeRunOptions, device: &Device) -> Result<(), String> {
    let e = |err: candle_core::Error| err.to_string();
    let dir = &opts.model_dir;
    let t_all = Instant::now();
    let use_cfg = opts.guidance > 1.0;
    println!("[ecto native] model {} on {:?} ({:?})", dir.display(), device, opts.dtype);

    // 1. Text encoding.
    let t0 = Instant::now();
    let texts: Vec<&str> = if use_cfg {
        vec![opts.prompt.as_str(), opts.negative_prompt.as_str()]
    } else {
        vec![opts.prompt.as_str()]
    };
    let (ids, mask, lens) = tokenize(dir, &texts, device)?;
    let embeds = {
        let te_dir = dir.join("text_encoder");
        let cfg: Umt5Config = read_config(&te_dir)?;
        let encoder = Umt5Encoder::new(cfg, load_var_builder(&te_dir, opts.dtype, device)?).map_err(e)?;
        let out = encoder.forward(&ids, &mask).map_err(e)?;
        // Wan zeroes everything after each prompt's real tokens.
        out.broadcast_mul(&mask.to_dtype(out.dtype()).map_err(e)?.unsqueeze(2).map_err(e)?).map_err(e)?
    };
    sync(device)?;
    let text_s = t0.elapsed().as_secs_f64();
    println!("[ecto native] text encoded in {text_s:.1}s (tokens {lens:?})");

    // 2. Denoising.
    let t1 = Instant::now();
    let te_cfg: WanConfig = read_config(&dir.join("transformer"))?;
    let lf = (opts.frames.saturating_sub(1)) / 4 + 1;
    let (lh, lw) = (opts.height / 8, opts.width / 8);
    let shape = (1, te_cfg.in_channels, lf, lh, lw);
    let noise = seeded_normal(te_cfg.in_channels * lf * lh * lw, opts.seed);
    let mut latents = Tensor::from_vec(noise, shape, device).map_err(e)?;
    let cond = embeds.narrow(0, 0, 1).map_err(e)?;
    let uncond = if use_cfg { Some(embeds.narrow(0, 1, 1).map_err(e)?) } else { None };
    let sched = FlowMatchEuler::new(opts.steps, opts.shift);
    let mut step_ms = Vec::new();
    {
        let model = WanTransformer::new(te_cfg, load_var_builder(&dir.join("transformer"), opts.dtype, device)?)
            .map_err(e)?;
        for (i, &t) in sched.timesteps.iter().enumerate() {
            let ts = Instant::now();
            let timestep = Tensor::new(&[t], device).map_err(e)?;
            let v_cond = model.forward(&latents, &timestep, &cond).map_err(e)?;
            let velocity = match &uncond {
                Some(u) => {
                    let v_un = model.forward(&latents, &timestep, u).map_err(e)?;
                    (&v_un + ((v_cond - &v_un).map_err(e)? * opts.guidance).map_err(e)?).map_err(e)?
                }
                None => v_cond,
            };
            latents = sched.step(i, &velocity, &latents).map_err(e)?;
            sync(device)?;
            let ms = ts.elapsed().as_secs_f64() * 1000.0;
            step_ms.push(ms);
            println!("[ecto native] step {}/{} {:.0} ms", i + 1, opts.steps, ms);
        }
    }
    let denoise_s = t1.elapsed().as_secs_f64();

    // 3. Decode (VAE in f32, as Wan's VAE is unstable in half precision).
    let t2 = Instant::now();
    let video = {
        let vae_dir = dir.join("vae");
        let cfg: WanVaeConfig = read_config(&vae_dir)?;
        let vae = WanVaeDecoder::new(cfg, load_var_builder(&vae_dir, DType::F32, device)?).map_err(e)?;
        let z = vae.denormalize(&latents.to_dtype(DType::F32).map_err(e)?).map_err(e)?;
        vae.decode(&z).map_err(e)?
    };
    sync(device)?;
    let decode_s = t2.elapsed().as_secs_f64();

    // 4. Export.
    let (_, _, f, h, w) = video.dims5().map_err(e)?;
    let rgb = ((video + 1.0).map_err(e)? * 127.5)
        .and_then(|x| x.clamp(0f32, 255f32))
        .and_then(|x| x.round())
        .and_then(|x| x.to_dtype(DType::U8))
        .and_then(|x| x.squeeze(0))
        .and_then(|x| x.permute((1, 2, 3, 0))) // [f, h, w, 3]
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<u8>())
        .map_err(e)?;
    if rgb.iter().all(|&b| b == rgb[0]) {
        return Err("decoded video is a single flat color; latents likely overflowed (try --dtype f32)".into());
    }
    write_mp4(&rgb, f, h, w, opts.fps, &opts.output)?;
    let total = t_all.elapsed().as_secs_f64();
    let median = {
        let mut s = step_ms.clone();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s.get(s.len() / 2).copied().unwrap_or(0.0)
    };
    println!(
        "[ecto native] done in {total:.1}s | text {text_s:.1}s, denoise {denoise_s:.1}s ({median:.0} ms/step), \
         decode {decode_s:.1}s | {f} frames {w}x{h} | {}",
        opts.output.display()
    );
    println!(
        "ECTO_NATIVE_METRICS:{{\"total_s\":{total:.2},\"text_encode_s\":{text_s:.2},\"denoise_s\":{denoise_s:.2},\
         \"median_step_ms\":{median:.1},\"vae_decode_s\":{decode_s:.2},\"frames\":{f},\"width\":{w},\"height\":{h}}}"
    );
    Ok(())
}

fn write_mp4(rgb: &[u8], frames: usize, h: usize, w: usize, fps: usize, out: &Path) -> Result<(), String> {
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    // `.rgb`: raw frames (frames x h x w x 3 bytes), lossless, for testing.
    if out.extension().is_some_and(|x| x == "rgb") {
        return std::fs::write(out, rgb).map_err(|e| e.to_string());
    }
    let mut child = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24"])
        .args(["-s", &format!("{w}x{h}"), "-r", &fps.max(1).to_string(), "-i", "-"])
        .args(["-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p"])
        .args(["-movflags", "+faststart"])
        .arg(out)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg is required to write MP4: {e}"))?;
    child
        .stdin
        .take()
        .ok_or("ffmpeg stdin unavailable")?
        .write_all(rgb)
        .map_err(|e| e.to_string())?;
    let status = child.wait().map_err(|e| e.to_string())?;
    if !status.success() || frames == 0 {
        return Err(format!("ffmpeg failed writing {}", out.display()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_noise_is_deterministic_and_normal() {
        let a = seeded_normal(20000, 7);
        assert_eq!(a, seeded_normal(20000, 7));
        assert_ne!(a, seeded_normal(20000, 8));
        let mean = a.iter().sum::<f32>() / a.len() as f32;
        let var = a.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / a.len() as f32;
        assert!(mean.abs() < 0.03 && (var - 1.0).abs() < 0.05, "mean {mean} var {var}");
    }
}
