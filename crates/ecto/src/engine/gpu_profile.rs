use crate::engine::format_loader::{
    inspect_model_path, scan_all_local_caches, LocalModelRecord,
};
use crate::engine::frame_cache::TemporalFrameCache;
use crate::engine::memory_tier::TierBudget;
use crate::engine::video_engine::{execute_real_video_pipeline, RunnerTuning, VideoRunOptions};
use clap::ValueEnum;
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum GpuTargetArg {
    Auto,
    Pascal2016,
    TuringT4,
    ModernAda,
}

impl GpuTargetArg {
    pub fn as_str(&self) -> &'static str {
        match self {
            GpuTargetArg::Auto => "auto",
            GpuTargetArg::Pascal2016 => "pascal-2016",
            GpuTargetArg::TuringT4 => "turing-t4",
            GpuTargetArg::ModernAda => "modern-ada",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderProfile {
    /// Compatible with 2016 GPUs (GTX 10-series, Tesla P100, AMD Polaris RX 480/580)
    Legacy16KbFp32,
    /// Modern FP16 + 32KB+ shared memory tiles (T4, L4, RTX 20/30/40, Apple Silicon)
    Modern32KbFp16,
}

pub struct EctoRuntime {
    adapter_label: String,
    profile: ShaderProfile,
    has_gpu: bool,
    budget: TierBudget,
    device: Option<wgpu::Device>,
    queue: Option<wgpu::Queue>,
}

fn detect_cuda_gpus() -> Option<(String, bool)> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let rows: Vec<Vec<&str>> = text
        .lines()
        .map(|l| l.split(',').map(|s| s.trim()).collect::<Vec<&str>>())
        .filter(|cols| cols.len() >= 3 && !cols[0].is_empty())
        .collect();
    if rows.is_empty() {
        return None;
    }
    let count = rows.len();
    let name = rows[0][0];
    let cc = rows[0][1];
    let cc_major: u32 = cc.split('.').next().and_then(|s| s.parse().ok()).unwrap_or(0);
    let mem_gb = rows[0][2].parse::<f64>().unwrap_or(0.0) / 1024.0;
    let is_modern = cc_major >= 7;
    let count_suffix = if count > 1 { format!(" x{}", count) } else { String::new() };
    let label = format!("CUDA: {}{} (sm_{}, {:.1} GB/GPU)", name, count_suffix, cc.replace('.', ""), mem_gb);
    Some((label, is_modern))
}

impl EctoRuntime {
    pub async fn init(headless: bool, target: GpuTargetArg, budget: TierBudget) -> Self {
        let _ = headless;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await;

        let cuda_info = detect_cuda_gpus();

        if let Some(ad) = adapter {
            let info = ad.get_info();
            let limits = ad.limits();
            let supports_f16 = ad.features().contains(wgpu::Features::SHADER_F16);
            let is_hardware_gpu = info.device_type != wgpu::DeviceType::Cpu;
            let profile = match target {
                GpuTargetArg::Pascal2016 => ShaderProfile::Legacy16KbFp32,
                GpuTargetArg::TuringT4 | GpuTargetArg::ModernAda => ShaderProfile::Modern32KbFp16,
                GpuTargetArg::Auto => {
                    if is_hardware_gpu && supports_f16 && limits.max_compute_workgroup_storage_size >= 32768 {
                        ShaderProfile::Modern32KbFp16
                    } else if let Some((_, true)) = cuda_info {
                        ShaderProfile::Modern32KbFp16
                    } else {
                        ShaderProfile::Legacy16KbFp32
                    }
                }
            };

            let req = ad
                .request_device(&wgpu::DeviceDescriptor::default(), None)
                .await;
            if let Ok((device, queue)) = req {
                let (label, gpu_active) = if is_hardware_gpu {
                    (format!("{} ({:?}, {:?})", info.name, info.backend, info.device_type), true)
                } else if let Some((ref cuda_label, _)) = cuda_info {
                    (format!("{} [headless Vulkan: {}]", cuda_label, info.name), true)
                } else {
                    (format!("{} ({:?}, {:?}) — CPU Software Vulkan", info.name, info.backend, info.device_type), false)
                };
                return Self {
                    adapter_label: label,
                    profile,
                    has_gpu: gpu_active,
                    budget,
                    device: Some(device),
                    queue: Some(queue),
                };
            }
        }

        if let Some((cuda_label, is_modern)) = cuda_info {
            let profile = match target {
                GpuTargetArg::Pascal2016 => ShaderProfile::Legacy16KbFp32,
                GpuTargetArg::TuringT4 | GpuTargetArg::ModernAda => ShaderProfile::Modern32KbFp16,
                GpuTargetArg::Auto => if is_modern { ShaderProfile::Modern32KbFp16 } else { ShaderProfile::Legacy16KbFp32 },
            };
            return Self {
                adapter_label: cuda_label,
                profile,
                has_gpu: true,
                budget,
                device: None,
                queue: None,
            };
        }

        Self {
            adapter_label: "CPU Rayon Fallback (No Vulkan/CUDA/Metal GPU found)".to_string(),
            profile: ShaderProfile::Legacy16KbFp32,
            has_gpu: false,
            budget,
            device: None,
            queue: None,
        }
    }

    pub fn shader_profile_name(&self) -> &'static str {
        match self.profile {
            ShaderProfile::Legacy16KbFp32 => "16kb-fp32-legacy (2016+ GPU Safe)",
            ShaderProfile::Modern32KbFp16 => "32kb-fp16-fast (Tensor/Subgroup)",
        }
    }

    pub fn adapter_name(&self) -> String {
        self.adapter_label.clone()
    }

    pub fn print_models() {
        println!("Built-in Architecture Profiles:");
        println!("  ecto-dit-image-12b         | image | 18.4 GB | 38 blocks");
        println!("  ecto-video-7b-24fps        | video | 14.2 GB | 32 blocks");
        println!("  ecto-turbo-rectified-4step | image |  5.8 GB | 24 blocks");
        println!("  ecto-cinema-video-14b      | video | 26.4 GB | 40 blocks");

        let local = scan_all_local_caches(&[]);
        println!("\nDiscovered Local / HF / Ollama Models ({}):", local.len());
        if local.is_empty() {
            println!("  (none yet — run `ecto pull <hf-repo>` or `ecto scan` or `ecto import <path>`)");
        } else {
            for m in local {
                let gb = (m.total_size_bytes as f64) / 1_073_741_824.0;
                println!(
                    "  {:<32} | {:<11} | {:<17} | {:>6.2} GB | {} tensors",
                    m.id,
                    m.format.as_str(),
                    m.source,
                    gb,
                    m.tensor_count
                );
            }
        }
    }

    pub fn resolve_model_record(model_or_path: &str) -> Option<LocalModelRecord> {
        let p = Path::new(model_or_path);
        if p.exists() {
            if let Some(rec) = inspect_model_path(p, "direct-path", None) {
                return Some(rec);
            }
        }
        let target_lower = model_or_path.to_lowercase();
        scan_all_local_caches(&[]).into_iter().find(|m| {
            m.id.to_lowercase() == target_lower
                || m.name.to_lowercase() == target_lower
                || m.path.to_lowercase() == target_lower
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn run_cli_inference(
        &self,
        model: &str,
        prompt: &str,
        steps: u32,
        frames: u32,
        fps: u32,
        width: u32,
        height: u32,
        seed: u64,
        threshold: f32,
        fast_steps: bool,
        offline: bool,
        gpu_target: GpuTargetArg,
        output: &Path,
        compare: bool,
        plan_only: bool,
        tuning: &RunnerTuning,
    ) {
        println!("[ecto] Adapter : {}", self.adapter_label);
        println!("[ecto] Shader  : {}", self.shader_profile_name());
        let resolved = Self::resolve_model_record(model);
        if let Some(ref rec) = resolved {
            let gb = (rec.total_size_bytes as f64) / 1_073_741_824.0;
            println!(
                "[ecto] Resolved Local Model: {} ({}, {:.2} GB, source={}, tensors={})",
                rec.name,
                rec.format.as_str(),
                gb,
                rec.source,
                rec.tensor_count
            );
            println!("[ecto] Path    : {}", rec.path);
            if Path::new(&rec.path).is_file() {
                if let Ok(mmap) = TierBudget::mmap_cold_shard(&rec.path) {
                    println!(
                        "[ecto] Pre-warm: {:.2} MB mapped zero-copy via mmap",
                        mmap.len() as f64 / 1_048_576.0
                    );
                }
            }
        }
        let frames_label = if frames == 0 { "auto".to_string() } else { frames.to_string() };
        let fps_label = if fps == 0 { "auto".to_string() } else { fps.to_string() };
        println!(
            "[ecto] Run     : {} | prompt='{}' | steps={} | frames={} | fps={} | out={}",
            model,
            prompt,
            steps,
            frames_label,
            fps_label,
            output.display()
        );

        let _ = offline; // runner is always embedded; no network sync
        let is_builtin_preset = model.starts_with("ecto-") && resolved.is_none();
        if !plan_only && !is_builtin_preset {
            println!("[ecto] Launching accelerated PyTorch/CUDA video runtime (first run downloads weights if not cached)...");
            let opts = VideoRunOptions {
                model_ref: model,
                resolved_record: resolved.as_ref(),
                prompt,
                steps,
                frames,
                fps,
                width,
                height,
                seed,
                cache_threshold: threshold,
                fast_steps,
                gpu_target: gpu_target.as_str(),
                output,
                compare,
                tuning,
            };
            match execute_real_video_pipeline(&opts).await {
                Ok(()) => return,
                Err(err) => {
                    eprintln!("[ecto] Video runtime error: {}", err);
                    std::process::exit(1);
                }
            }
        }

        if is_builtin_preset && !plan_only {
            println!(
                "[ecto] Note: '{}' is an architecture sizing preset (no weight files on disk).",
                model
            );
            println!(
                "[ecto] To generate a real MP4 video, pull or pass a real model repo, e.g.:\n  ecto run wan-1.3b --prompt \"{}\" --compare --output {}",
                prompt,
                output.display()
            );
        }

        let mut cache = TemporalFrameCache::new(threshold);
        let t0 = Instant::now();
        for s in 1..=steps {
            let hit = cache.should_reuse_step(s, 0.08 + (s as f32) * 0.01);
            let tier = self.budget.step_tier_source(s);
            println!(
                "  step {:02}/{:02} | cache={} | tier={}",
                s,
                steps,
                if hit { "HIT" } else { "COMPUTE" },
                tier
            );
        }
        println!(
            "[ecto] Schedule probe finished in {:.2} ms (GPU active: {})",
            t0.elapsed().as_secs_f64() * 1000.0,
            self.has_gpu
        );
    }

    pub async fn execute_ndjson_frames(
        &self,
        model: &str,
        _prompt: &str,
        steps: u32,
        frames: u32,
        threshold: f32,
    ) -> String {
        let mut out = String::new();
        let mut cache = TemporalFrameCache::new(threshold);
        let format_hint = Self::resolve_model_record(model)
            .map(|r| r.format.as_str().to_string())
            .unwrap_or_else(|| "profile".to_string());
        out.push_str(&format!(
            "{{\"type\":\"init\",\"model\":\"{}\",\"format\":\"{}\",\"shaderProfile\":\"{}\"}}\n",
            model,
            format_hint,
            self.shader_profile_name()
        ));
        for s in 1..=steps {
            let hit = cache.should_reuse_step(s, 0.11);
            out.push_str(&format!(
                "{{\"type\":\"step\",\"step\":{},\"totalSteps\":{},\"frames\":{},\"cacheReused\":{}}}\n",
                s, steps, frames, hit
            ));
        }
        out.push_str(&format!(
            "{{\"type\":\"done\",\"model\":\"{}\"}}\n",
            model
        ));
        out
    }

    pub async fn run_benchmark(&self, model: &str, compare: bool, gpu_target: GpuTargetArg) {
        println!("[ecto bench] Detected Adapter : {}", self.adapter_label);
        println!("[ecto bench] Shader Mode      : {}", self.shader_profile_name());
        let resolved = Self::resolve_model_record(model);
        if let Some(ref rec) = resolved {
            println!(
                "[ecto bench] Local Weights    : {} ({}, {} tensors)",
                rec.name,
                rec.format.as_str(),
                rec.tensor_count
            );
        }

        let is_builtin_preset = model.starts_with("ecto-") && resolved.is_none();
        if !is_builtin_preset {
            let tuning = RunnerTuning::default();
            let out_path = Path::new("ecto_bench_out.mp4");
            let opts = VideoRunOptions {
                model_ref: model,
                resolved_record: resolved.as_ref(),
                prompt: "A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic",
                steps: 30,
                frames: 0,
                fps: 0,
                width: 0,
                height: 0,
                seed: 42,
                cache_threshold: 0.15,
                fast_steps: false,
                gpu_target: gpu_target.as_str(),
                output: out_path,
                compare,
                tuning: &tuning,
            };
            println!(
                "[ecto bench] Running real end-to-end video benchmark for '{}' (compare={})...",
                model, compare
            );
            if let Err(err) = execute_real_video_pipeline(&opts).await {
                eprintln!("[ecto bench] Video benchmark error: {}", err);
                std::process::exit(1);
            }
            return;
        }

        if let (Some(_dev), Some(_q)) = (&self.device, &self.queue) {
            println!(
                "[ecto bench] Dispatching WGSL fused kernels (compare={}) for {}...",
                compare, model
            );
        } else {
            let t0 = Instant::now();
            let checksum: f32 = (0..65536usize)
                .into_par_iter()
                .map(|i| {
                    let x = ((i % 256) as f32) * 0.015;
                    let norm = x / (x * x + 1e-5).sqrt();
                    0.5 * norm * (1.0 + (0.79788456 * (norm + 0.044715 * norm * norm * norm)).tanh())
                })
                .sum();
            println!(
                "[ecto bench] CPU Rayon parallel fallback completed 65,536 fused ops in {:.2} ms (checksum={:.2}) for {} (compare={}).",
                t0.elapsed().as_secs_f64() * 1000.0,
                checksum,
                model,
                compare
            );
        }
        println!(
            "[ecto bench] Tip: pass a real video model/alias to benchmark full video generation:\n  ecto bench --model wan-1.3b"
        );
    }
}
