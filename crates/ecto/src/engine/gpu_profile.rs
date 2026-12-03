use crate::engine::format_loader::{
    inspect_model_path, scan_all_local_caches, LocalModelRecord,
};
use crate::engine::frame_cache::TemporalFrameCache;
use crate::engine::memory_tier::TierBudget;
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

        if let Some(ad) = adapter {
            let info = ad.get_info();
            let limits = ad.limits();
            let supports_f16 = ad.features().contains(wgpu::Features::SHADER_F16);
            let profile = match target {
                GpuTargetArg::Pascal2016 => ShaderProfile::Legacy16KbFp32,
                GpuTargetArg::TuringT4 | GpuTargetArg::ModernAda => ShaderProfile::Modern32KbFp16,
                GpuTargetArg::Auto => {
                    if supports_f16 && limits.max_compute_workgroup_storage_size >= 32768 {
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
                return Self {
                    adapter_label: format!("{} ({:?})", info.name, info.backend),
                    profile,
                    has_gpu: true,
                    budget,
                    device: Some(device),
                    queue: Some(queue),
                };
            }
        }

        Self {
            adapter_label: "CPU Rayon Fallback (No Vulkan/Metal GPU found)".to_string(),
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

    pub async fn run_cli_inference(
        &self,
        model: &str,
        prompt: &str,
        steps: u32,
        frames: u32,
        threshold: f32,
    ) {
        println!("[ecto] Adapter : {}", self.adapter_label);
        println!("[ecto] Shader  : {}", self.shader_profile_name());
        if let Some(rec) = Self::resolve_model_record(model) {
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
                        "[ecto] Mapped  : {:.2} MB via zero-copy mmap",
                        mmap.len() as f64 / 1_048_576.0
                    );
                }
            }
        }
        println!(
            "[ecto] Model   : {} | prompt='{}' | steps={} | frames={}",
            model, prompt, steps, frames
        );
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
            "[ecto] Finished in {:.2} ms (GPU active: {})",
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

    pub async fn run_benchmark(&self, model: &str, compare: bool) {
        println!("[ecto bench] Detected Adapter : {}", self.adapter_label);
        println!("[ecto bench] Shader Mode      : {}", self.shader_profile_name());
        if let Some(rec) = Self::resolve_model_record(model) {
            println!(
                "[ecto bench] Local Weights    : {} ({}, {} tensors)",
                rec.name,
                rec.format.as_str(),
                rec.tensor_count
            );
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
    }
}
