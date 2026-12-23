use clap::{Parser, Subcommand};
use ecto::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use ecto::engine::gpu_profile::{EctoRuntime, GpuTargetArg};
use ecto::engine::memory_tier::TierBudget;
use ecto::engine::model_puller::pull_model;
use ecto::engine::video_engine::{manage_prompt_cache, run_fast_patch_update, run_full_rust_self_update, RunnerTuning};
use ecto::server;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Parser)]
#[command(name = "ecto", version, about = "Ecto AI Image & Video Inference Engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)] // parsed once at startup; boxing the variants would only add noise
enum Commands {
    /// Start the Ecto HTTP streaming daemon (supports headless Kaggle/Colab Linux nodes)
    Serve {
        #[arg(long, default_value_t = 7432)]
        port: u16,
        /// Address to bind. 127.0.0.1 keeps the job API private to this machine.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Model the video worker starts with (jobs may pass their own "model")
        #[arg(long, default_value = "wan-1.3b")]
        model: String,
        /// Video workers: 1, "auto" (one per GPU, each pinned to its GPU) or a number
        #[arg(long, default_value = "1")]
        workers: String,
        #[arg(long, default_value_t = true)]
        headless: bool,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
    },
    /// Download a model: one of Ecto's list (run with no name to see it), a Hugging Face repo or link, or a direct file URL
    Pull {
        /// Ecto model (e.g. wan2.2-ti2v-5b), Hugging Face repo or link (owner/repo, https://huggingface.co/owner/repo), or direct .safetensors/.gguf/.onnx URL
        source: Option<String>,
        /// Download onto a machine running `ecto serve` (your server or Kaggle) instead of this one, e.g. http://my-gpu:7432 (or set ECTO_SERVER)
        #[arg(long)]
        server: Option<String>,
        #[arg(long)]
        token: Option<String>,
        #[arg(long, default_value_t = false)]
        all: bool,
        /// You have read and accept the model's licence (asked once for models whose licence needs it)
        #[arg(long = "accept-licence", alias = "accept-license", default_value_t = false)]
        accept_licence: bool,
    },
    /// Scan Hugging Face (~/.cache/huggingface), Ollama (~/.ollama/models), Kaggle, and custom folders
    Scan {
        #[arg(long)]
        path: Vec<PathBuf>,
    },
    /// Import an existing local model file or directory (.safetensors, .gguf, .onnx, .pt, Ollama blob) without copying
    Import {
        path: PathBuf,
        #[arg(long)]
        name: Option<String>,
    },
    /// Generate video (.mp4/.gif) with a real video model (aliases: wan-1.3b, wan2.2-5b, ltx, cogvideox-2b)
    Run {
        /// PROMPT, or MODEL PROMPT (model defaults to wan-1.3b). `ecto run wan-1.3b --prompt "..."` still works.
        #[arg(num_args = 1..=2, required = true)]
        inputs: Vec<String>,
        #[arg(long)]
        prompt: Option<String>,
        /// flash | draft | fast | balanced | best (or a runner preset: lightning, lightning4, fastwan, turbo, quality)
        #[arg(long, default_value = "")]
        preset: String,
        /// 360p | 480p | 540p | 720p | 1080p (keeps the model's aspect; 1080p renders at half size and upscales)
        #[arg(long, default_value = "")]
        size: String,
        /// Clip length in seconds (sets the frame count from the model's fps)
        #[arg(long, default_value_t = 0.0)]
        seconds: f32,
        /// Show the plan (memory, presets, shape) without generating
        #[arg(long, default_value_t = false)]
        explain: bool,
        /// Any runner option, after `--`: ecto run "a fox" -- --nag-scale 4 --drafts 3
        #[arg(last = true)]
        extra: Vec<String>,
        #[arg(long, default_value = "")]
        negative_prompt: String,
        #[arg(long, default_value_t = 30)]
        steps: u32,
        /// Frame count; 0 uses the model's T4-friendly default. Snapped to the model's valid counts.
        #[arg(long, default_value_t = 0)]
        frames: u32,
        /// Output fps; 0 uses the model's native fps
        #[arg(long, default_value_t = 0)]
        fps: u32,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Guidance scale; 0 keeps the model default
        #[arg(long, default_value_t = 0.0)]
        guidance_scale: f32,
        /// auto | fp32 | fp16 | bf16 (auto never picks emulated bf16, e.g. on a T4)
        #[arg(long, default_value = "auto")]
        precision: String,
        /// auto | none | resident | prefetch | model | group | sequential
        #[arg(long, default_value = "auto")]
        offload: String,
        /// Attention kernel: auto | sdpa | sage | radial
        #[arg(long, default_value = "auto")]
        attn: String,
        /// Step cache: fbc | taylorseer | pab | off
        #[arg(long, default_value = "fbc")]
        cache: String,
        #[arg(long, default_value_t = 0.15)]
        cache_threshold: f32,
        /// Late-step unconditional CFG reuse: off | auto | aggressive (off: slower + lower SSIM than FBC alone on T4)
        #[arg(long, default_value = "off")]
        cfg_cache: String,
        /// Shallow middle-block skip for unconditional CFG pass: off | auto | aggressive
        #[arg(long, default_value = "off")]
        asymmetric_cfg: String,
        /// Motion-gated FFN token skip: off | auto | aggressive
        #[arg(long, default_value = "off")]
        motion_merge: String,
        /// Dynamically adjust skipping from live latent velocity (opt-in; not benchmarked on its own)
        #[arg(long, default_value_t = false)]
        auto_throttle: bool,
        /// Disable dynamic latent-velocity auto-throttling
        #[arg(long, default_value_t = false)]
        no_auto_throttle: bool,
        /// Step-adaptive reduced accumulation early, strict late: off | auto (opt-in; not benchmarked)
        #[arg(long, default_value = "off")]
        adaptive_precision: String,
        /// Split 3D VAE decoding spatially across 2 GPUs in max mode: auto | on | off
        #[arg(long, default_value = "auto")]
        split_vae: String,
        /// GPU parallelism: auto | single | data | cfg | sequence | model | pipeline | hybrid | async
        #[arg(long, default_value = "auto")]
        parallel_mode: String,
        /// Pre-initialize CUDA contexts across multiple GPUs: auto | on | off
        #[arg(long, default_value = "auto")]
        init_multi_cuda: String,
        /// Disk prompt-embedding cache: auto | on | off
        #[arg(long, default_value = "auto")]
        prompt_cache: String,
        /// Static cross-attention K/V cache across denoising steps: auto | on | off
        #[arg(long, default_value = "auto")]
        kv_cache: String,
        /// Static 3D RoPE positional embedding cache: auto | on | off
        #[arg(long, default_value = "auto")]
        rope_cache: String,
        /// Cosine schedule-aware FirstBlockCache thresholds: auto | on | off
        #[arg(long, default_value = "auto")]
        schedule_cache: String,
        /// Parallel CPU safetensors page-cache warming & pinned buffers: auto | on | off
        #[arg(long, default_value = "auto")]
        fast_shards: String,
        /// Load strictly from local cached snapshots without Hugging Face Hub HTTP calls
        #[arg(long, default_value_t = false)]
        local_files_only: bool,
        /// You have read and accept the model's licence (asked once for models whose licence needs it)
        #[arg(long = "accept-licence", alias = "accept-license", default_value_t = false)]
        accept_licence: bool,
        /// Optional few-step distilled LoRA repo or .safetensors path
        #[arg(long, default_value = "")]
        lora: String,
        /// Scale applied when fusing --lora
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        /// Optional fast scheduler override: auto | unipc | euler | lcm | dpm
        #[arg(long, default_value = "auto")]
        scheduler: String,
        /// Weight-only quantization (via torchao): off | int8 | fp8 | int8-te
        #[arg(long, default_value = "off")]
        quantize: String,
        /// torch.compile denoiser mode: off | auto | default | reduce-overhead | max-autotune
        #[arg(long, default_value = "auto")]
        compile: String,
        /// auto | balanced | max (auto: max on 2+ GPUs, balanced on 1)
        #[arg(long, default_value = "auto")]
        mode: String,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(short = 'o', long, default_value = "ecto_output.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        compare: bool,
        #[arg(long, default_value_t = false)]
        fast_steps: bool,
        #[arg(long, default_value_t = false)]
        sync_steps: bool,
        /// Kept for compatibility; the runner is always the one built into the binary
        #[arg(long, default_value_t = false, hide = true)]
        offline: bool,
        #[arg(long, default_value_t = false)]
        plan_only: bool,
    },
    /// Edit a clip with a new prompt: re-noises it and runs only the last steps (warm start)
    Edit {
        /// The clip to edit (.mp4)
        clip: PathBuf,
        /// What should change, e.g. "the same beach at night"
        prompt: String,
        /// 0-1: lower keeps more of the original clip
        #[arg(long, default_value_t = 0.6)]
        strength: f32,
        /// draft | fast | balanced | best (default: the runner's)
        #[arg(long, default_value = "")]
        preset: String,
        #[arg(long, default_value = "wan-1.3b")]
        model: String,
        #[arg(short = 'o', long, default_value = "ecto_edit.mp4")]
        output: PathBuf,
        /// Any runner option, after `--`
        #[arg(last = true)]
        extra: Vec<String>,
    },
    /// Sharpen a draft: re-decode its saved latents with a better decoder (same scene, no new render)
    Sharpen {
        /// The draft clip (.mp4); its <name>.latents.pt must sit next to it
        clip: PathBuf,
        /// light (about 2x faster than full, near-identical) | full (sharpest)
        #[arg(long, default_value = "light")]
        vae: String,
        /// Default: <name>_sharp.mp4 next to the clip
        #[arg(short = 'o', long)]
        output: Option<PathBuf>,
    },
    /// Measure this PC (GPU family, number formats, attention kernels) and save ~/.ecto/profile.json
    Doctor,
    /// Fast-patch Python video runner & benchmarks in ~1s without rebuilding Rust
    Patch {
        /// Optional local video_runner.py path or URL; defaults to syncing from GitHub
        #[arg(long)]
        from: Option<String>,
    },
    /// Smart self-update from GitHub (hot-patches Python in ~1s, or incrementally rebuilds Rust when .rs/Cargo files change)
    Update {
        /// Force a full Cargo rebuild even if only Python files changed
        #[arg(long, default_value_t = false)]
        full: bool,
        /// Only hot-patch Python runner and benchmarks without rebuilding Rust
        #[arg(long, default_value_t = false)]
        patch: bool,
    },
    /// List built-in profiles and all pulled / discovered local models
    List,
    /// Inspect VRAM, System RAM, and NVMe tier residency
    Ps,
    /// Load and pin a model across VRAM / RAM / NVMe
    Load {
        model: String,
        #[arg(long, default_value_t = 16.0)]
        vram_gb: f32,
        #[arg(long, default_value_t = 32.0)]
        ram_gb: f32,
    },
    /// Compare Baseline vs Ecto Time and Quality on your GPU (pass a model alias like wan-1.3b for full video benchmark)
    Bench {
        #[arg(long, default_value = "ecto-video-7b-24fps")]
        model: String,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(long, default_value_t = true)]
        compare: bool,
    },
    /// Inspect or prune the global cross-project prompt embedding cache (~/.ecto/prompt_cache)
    Cache {
        /// stats | prune
        #[arg(default_value = "stats")]
        action: String,
        /// Maximum cache size in GB when running `ecto cache prune`
        #[arg(long, default_value_t = 5.0)]
        max_gb: f64,
    },
}

/// `ecto pull` with no name: Ecto's video models and how each does on a 16 GB T4.
fn print_model_list() {
    use ecto::engine::model_puller::hf_repo_downloaded;
    println!("Ecto's models (download one with: ecto pull <name>):");
    for m in ecto::engine::video_engine::model_catalog().iter().filter(|m| m.runnable) {
        let name = m.aliases.first().cloned().unwrap_or_else(|| m.repo.clone());
        let mark = if hf_repo_downloaded(&m.repo) { "downloaded" } else { "" };
        let lic = if m.licence.accept { "  licence: add --accept-licence" } else { "" };
        println!("  {:<22} {:<44} {:>4} GB  T4: {:<9} {}{}", name, m.repo, m.min_vram_gb, m.t4.replace('_', " "), mark, lic);
    }
    println!("Any Hugging Face model works too: ecto pull owner/repo  (add --server <url> to download onto your server or Kaggle)");
}

/// Starts a download on a machine running `ecto serve` and prints its progress until it ends. Returns the exit code.
async fn pull_on_server(url: &str, source: &str, accept_licence: bool, all: bool) -> i32 {
    let base = url.trim().trim_end_matches('/');
    let client = reqwest::Client::new();
    let body = serde_json::json!({ "source": source, "accept_licence": accept_licence, "include_all": all });
    let resp = match client.post(format!("{base}/v1/ecto/models/pull")).json(&body).send().await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[ecto pull] Could not reach {base}: {e}");
            return 1;
        }
    };
    let ok = resp.status().is_success();
    let v: serde_json::Value = resp.json().await.unwrap_or_default();
    let Some(id) = v.get("id").and_then(|i| i.as_str()).filter(|_| ok).map(str::to_string) else {
        eprintln!("[ecto pull] {}", v.get("error").and_then(|e| e.as_str()).unwrap_or("The server refused the download (is it running a current Ecto?)"));
        return 2;
    };
    println!("[ecto pull] Downloading {source} on {base}");
    let mut last = String::new();
    loop {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let Ok(r) = client.get(format!("{base}/v1/ecto/models/pulls")).send().await else { continue };
        let list: serde_json::Value = r.json().await.unwrap_or_default();
        let Some(p) = list["pulls"].as_array().and_then(|a| a.iter().find(|p| p["id"] == id.as_str())) else { continue };
        let gb = |k: &str| p[k].as_f64().unwrap_or(0.0) / 1e9;
        let line = format!("  {:.1} / {:.1} GB  {}", gb("done_bytes"), gb("total_bytes"), p["file"].as_str().unwrap_or(""));
        if line != last {
            println!("{line}");
            last = line;
        }
        match p["state"].as_str() {
            Some("done") => {
                println!("[ecto pull] Ready on {base}: {}", p["repo"].as_str().unwrap_or(source));
                return 0;
            }
            Some("error") => {
                eprintln!("[ecto pull] Error: {}", p["error"].as_str().unwrap_or("unknown"));
                return 1;
            }
            _ => {}
        }
    }
}

#[tokio::main]
async fn main() {
    // RUST_LOG wins; by default hide wgpu/naga's Vulkan surface warnings, which are noise on headless GPU boxes.
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,wgpu_hal=error,wgpu_core=error,naga=error"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve {
            port,
            host,
            model,
            workers,
            headless,
            gpu,
        } => {
            let runtime = Arc::new(
                EctoRuntime::init(headless, gpu, TierBudget::new(16.0, 32.0, 5.5)).await,
            );
            server::serve_http_on(runtime, &host, port, &model, &workers).await;
        }
        Commands::Pull {
            source,
            server,
            token,
            all,
            accept_licence,
        } => {
            let Some(source) = source else {
                print_model_list();
                return;
            };
            if let Some(url) = server.or_else(|| std::env::var("ECTO_SERVER").ok()).filter(|u| !u.trim().is_empty()) {
                std::process::exit(pull_on_server(&url, &source, accept_licence, all).await);
            }
            let source = match ecto::engine::video_engine::gate_catalog_pull(&source, accept_licence) {
                Ok(repo) => repo,
                Err(msg) => {
                    eprintln!("[ecto pull] {msg}");
                    std::process::exit(2);
                }
            };
            let resolved_token = token.or_else(|| std::env::var("HF_TOKEN").ok());
            match pull_model(&source, resolved_token.as_deref(), all).await {
                Ok(rec) => {
                    let gb = (rec.total_size_bytes as f64) / 1_073_741_824.0;
                    println!(
                        "[ecto pull] Ready: id='{}' | format={} | size={:.2} GB | tensors={}",
                        rec.id,
                        rec.format.as_str(),
                        gb,
                        rec.tensor_count
                    );
                }
                Err(err) => {
                    eprintln!("[ecto pull] Error: {}", err);
                    std::process::exit(1);
                }
            }
        }
        Commands::Scan { path } => {
            let found = scan_all_local_caches(&path);
            println!(
                "Scanned Ecto, Hugging Face, Ollama, and Kaggle caches -> {} model(s) found:",
                found.len()
            );
            for m in found {
                let gb = (m.total_size_bytes as f64) / 1_073_741_824.0;
                println!(
                    "  {:<32} | {:<11} | {:<17} | {:>6.2} GB | {}",
                    m.id,
                    m.format.as_str(),
                    m.source,
                    gb,
                    m.path
                );
            }
        }
        Commands::Import { path, name } => {
            match inspect_model_path(&path, "imported-local", name.as_deref()) {
                Some(rec) => {
                    if let Err(e) = register_model_record(rec.clone()) {
                        eprintln!("[ecto import] Failed to save registry: {}", e);
                        std::process::exit(1);
                    }
                    println!(
                        "[ecto import] Registered '{}' (format={}, tensors={}, path={})",
                        rec.id,
                        rec.format.as_str(),
                        rec.tensor_count,
                        rec.path
                    );
                }
                None => {
                    eprintln!(
                        "[ecto import] Could not recognize model format at '{}'",
                        path.display()
                    );
                    std::process::exit(1);
                }
            }
        }
        Commands::Run {
            inputs,
            prompt,
            preset,
            size,
            seconds,
            explain,
            extra,
            negative_prompt,
            steps,
            frames,
            fps,
            width,
            height,
            seed,
            guidance_scale,
            precision,
            offload,
            attn,
            cache,
            cache_threshold,
            cfg_cache,
            asymmetric_cfg,
            motion_merge,
            auto_throttle,
            no_auto_throttle,
            adaptive_precision,
            split_vae,
            parallel_mode,
            init_multi_cuda,
            prompt_cache,
            kv_cache,
            rope_cache,
            schedule_cache,
            fast_shards,
            local_files_only,
            accept_licence,
            lora,
            lora_scale,
            scheduler,
            quantize,
            compile,
            mode,
            gpu,
            output,
            compare,
            fast_steps,
            sync_steps,
            offline,
            plan_only,
        } => {
            let (model, prompt) = resolve_run_inputs(&inputs, prompt);
            let mut extra = extra;
            let preset = map_preset(&preset);
            if !preset.is_empty() {
                extra.splice(0..0, ["--preset".to_string(), preset]);
            }
            if !size.is_empty() {
                extra.splice(0..0, ["--size".to_string(), size]);
            }
            if seconds > 0.0 {
                extra.splice(0..0, ["--seconds".to_string(), seconds.to_string()]);
            }
            if accept_licence {
                extra.push("--accept-licence".to_string());
            }
            let plan_only = plan_only || explain;
            let tuning = RunnerTuning {
                extra,
                negative_prompt,
                guidance_scale,
                precision,
                offload,
                attn,
                cache,
                cfg_cache,
                asymmetric_cfg,
                motion_merge,
                auto_throttle: auto_throttle && !no_auto_throttle,
                adaptive_precision,
                split_vae,
                parallel_mode,
                init_multi_cuda,
                prompt_cache,
                kv_cache,
                rope_cache,
                schedule_cache,
                fast_shards,
                local_files_only,
                lora,
                lora_scale,
                scheduler,
                quantize,
                compile,
                sync_steps,
                mode,
            };
            let runtime = EctoRuntime::init(true, gpu, TierBudget::default()).await;
            runtime
                .run_cli_inference(
                    &model,
                    &prompt,
                    steps,
                    frames,
                    fps,
                    width,
                    height,
                    seed,
                    cache_threshold,
                    fast_steps,
                    offline,
                    gpu,
                    &output,
                    compare,
                    plan_only,
                    &tuning,
                )
                .await;
        }
        Commands::Edit { clip, prompt, strength, preset, model, output, extra } => {
            let mut runner_extra = vec![
                "--init-video".to_string(),
                clip.to_string_lossy().to_string(),
                "--init-strength".to_string(),
                strength.to_string(),
            ];
            let preset = map_preset(&preset);
            if !preset.is_empty() {
                runner_extra.extend(["--preset".to_string(), preset]);
            }
            runner_extra.extend(extra);
            let tuning = RunnerTuning { extra: runner_extra, ..RunnerTuning::default() };
            let runtime = EctoRuntime::init(true, GpuTargetArg::Auto, TierBudget::default()).await;
            runtime
                .run_cli_inference(&model, &prompt, 30, 0, 0, 0, 0, 42, 0.15, false, false, GpuTargetArg::Auto,
                                   &output, false, false, &tuning)
                .await;
        }
        Commands::Sharpen { clip, vae, output } => {
            let latents = sharpen_latents_path(&clip);
            if !latents.is_file() {
                eprintln!("[ecto sharpen] {} not found: make the clip with --preset draft (or --save-latents).", latents.display());
                std::process::exit(1);
            }
            let output = output.unwrap_or_else(|| sharpen_output_path(&clip));
            let tuning = RunnerTuning {
                extra: vec!["--decode-latents".into(), latents.to_string_lossy().to_string(), "--vae".into(), vae],
                ..RunnerTuning::default()
            };
            let runtime = EctoRuntime::init(true, GpuTargetArg::Auto, TierBudget::default()).await;
            runtime
                .run_cli_inference("wan-1.3b", "-", 30, 0, 0, 0, 0, 42, 0.15, false, false, GpuTargetArg::Auto,
                                   &output, false, false, &tuning)
                .await;
        }
        Commands::Doctor => {
            if let Err(err) = ecto::engine::video_engine::run_doctor() {
                eprintln!("[ecto doctor] {}", err);
                std::process::exit(1);
            }
        }
        Commands::Patch { from } => {
            if let Err(err) = run_fast_patch_update(from.as_deref()) {
                eprintln!("[ecto patch] Patch error: {}", err);
                std::process::exit(1);
            }
        }
        Commands::Update { full, patch } => {
            if let Err(err) = run_full_rust_self_update(full, patch) {
                eprintln!("[ecto update] Update error: {}", err);
                std::process::exit(1);
            }
        }
        Commands::List => {
            EctoRuntime::print_models();
        }
        Commands::Ps => {
            let budget = TierBudget::new(16.0, 32.0, 5.5);
            budget.print_status("ecto-video-7b-24fps");
        }
        Commands::Load {
            model,
            vram_gb,
            ram_gb,
        } => {
            let budget = TierBudget::new(vram_gb, ram_gb, 5.5);
            budget.print_status(&model);
        }
        Commands::Bench {
            model,
            gpu,
            compare,
        } => {
            let runtime = EctoRuntime::init(true, gpu, TierBudget::default()).await;
            runtime.run_benchmark(&model, compare, gpu).await;
        }
        Commands::Cache { action, max_gb } => {
            if let Err(err) = manage_prompt_cache(&action, max_gb) {
                eprintln!("[ecto cache] Error: {}", err);
                std::process::exit(1);
            }
        }
    }
}


/// `ecto run PROMPT`, `ecto run MODEL PROMPT` and the old `ecto run MODEL --prompt "..."` all work.
fn resolve_run_inputs(inputs: &[String], prompt_flag: Option<String>) -> (String, String) {
    const DEFAULT_MODEL: &str = "wan-1.3b";
    const DEFAULT_PROMPT: &str = "A wooden sailboat crossing calm fjord waters at dawn, cinematic";
    match (inputs, prompt_flag) {
        ([m, p], _) => (m.clone(), p.clone()),
        ([one], Some(p)) => (one.clone(), p),
        ([one], None) if looks_like_model(one) => (one.clone(), DEFAULT_PROMPT.to_string()),
        ([one], None) => (DEFAULT_MODEL.to_string(), one.clone()),
        _ => (DEFAULT_MODEL.to_string(), DEFAULT_PROMPT.to_string()),
    }
}

fn looks_like_model(s: &str) -> bool {
    let t = s.trim();
    if t.contains(char::is_whitespace) {
        return false;
    }
    ecto::engine::video_engine::resolve_model_alias(t) != t
        || t.contains('/')
        || t.ends_with(".safetensors")
        || t.ends_with(".gguf")
}

/// Plain preset names for people; runner names pass through unchanged.
fn sharpen_latents_path(clip: &std::path::Path) -> PathBuf {
    let stem = clip.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    clip.with_file_name(format!("{stem}.latents.pt"))
}

fn sharpen_output_path(clip: &std::path::Path) -> PathBuf {
    let stem = clip.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    clip.with_file_name(format!("{stem}_sharp.mp4"))
}

fn map_preset(p: &str) -> String {
    match p.trim().to_ascii_lowercase().as_str() {
        "" => String::new(),
        "best" => "quality".into(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn run_inputs_forms() {
        let v = |a: &[&str]| a.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        assert_eq!(resolve_run_inputs(&v(&["a fox in snow"]), None), ("wan-1.3b".into(), "a fox in snow".into()));
        assert_eq!(resolve_run_inputs(&v(&["ltx", "a fox"]), None), ("ltx".into(), "a fox".into()));
        assert_eq!(resolve_run_inputs(&v(&["wan-1.3b"]), Some("x".into())), ("wan-1.3b".into(), "x".into()));
        assert_eq!(resolve_run_inputs(&v(&["Wan-AI/Wan2.1-T2V-1.3B-Diffusers"]), None).0, "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
        assert_eq!(map_preset("Draft"), "draft");
        assert_eq!(sharpen_latents_path(std::path::Path::new("out/boat.mp4")), PathBuf::from("out/boat.latents.pt"));
        assert_eq!(sharpen_output_path(std::path::Path::new("boat.mp4")), PathBuf::from("boat_sharp.mp4"));
        assert_eq!(map_preset("fast"), "fast");
    }
}
