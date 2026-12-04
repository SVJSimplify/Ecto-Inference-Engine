use clap::{Parser, Subcommand};
use ecto::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use ecto::engine::gpu_profile::{EctoRuntime, GpuTargetArg};
use ecto::engine::memory_tier::TierBudget;
use ecto::engine::model_puller::pull_model;
use ecto::engine::video_engine::{run_full_rust_self_update, RunnerTuning};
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
enum Commands {
    /// Start the Ecto HTTP streaming daemon (supports headless Kaggle/Colab Linux nodes)
    Serve {
        #[arg(long, default_value_t = 7432)]
        port: u16,
        #[arg(long, default_value_t = true)]
        headless: bool,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
    },
    /// Download a model from Hugging Face Hub (owner/repo) or direct URL into ~/.ecto/models
    Pull {
        /// Hugging Face repo (e.g. black-forest-labs/FLUX.1-schnell) or direct .safetensors/.gguf/.onnx URL
        source: String,
        #[arg(long)]
        token: Option<String>,
        #[arg(long, default_value_t = false)]
        all: bool,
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
        model: String,
        #[arg(long, default_value = "A wooden sailboat crossing calm fjord waters at dawn, cinematic")]
        prompt: String,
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
        /// auto | none | model | group | sequential
        #[arg(long, default_value = "auto")]
        offload: String,
        /// Step cache: fbc | taylorseer | pab | off
        #[arg(long, default_value = "fbc")]
        cache: String,
        #[arg(long, default_value_t = 0.05)]
        cache_threshold: f32,
        /// Run fully in Rust (Candle) with no Python: Wan 2.1 T2V only for now
        #[arg(long, default_value_t = false)]
        native: bool,
        /// Flow shift for --native (3.0 for 480p, 5.0 for 720p)
        #[arg(long, default_value_t = 3.0)]
        shift: f64,
        /// balanced | max (max: guidance split across 2 GPUs, all CPU threads, more VRAM)
        #[arg(long, default_value = "balanced")]
        mode: String,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(long, default_value = "ecto_output.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        compare: bool,
        #[arg(long, default_value_t = false)]
        fast_steps: bool,
        /// Kept for compatibility; the runner is always the one built into the binary
        #[arg(long, default_value_t = false, hide = true)]
        offline: bool,
        #[arg(long, default_value_t = false)]
        plan_only: bool,
    },
    /// Rebuild the Ecto binary (and its embedded video runtime) from the GitHub repo
    Update {
        /// Kept for compatibility; update always rebuilds
        #[arg(long, default_value_t = false, hide = true)]
        full: bool,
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
    /// Time the native Rust (Candle) Wan transformer on real weights; build with --features cuda for GPU
    NativeBench {
        /// Path to a Diffusers Wan `transformer` folder (config.json + safetensors)
        #[arg(long)]
        transformer: PathBuf,
        #[arg(long, default_value_t = 33)]
        frames: usize,
        #[arg(long, default_value_t = 480)]
        height: usize,
        #[arg(long, default_value_t = 832)]
        width: usize,
        #[arg(long, default_value_t = 512)]
        text_tokens: usize,
        #[arg(long, default_value_t = 3)]
        iters: usize,
        /// f16 | f32 | bf16
        #[arg(long, default_value = "f16")]
        dtype: String,
        #[arg(long, default_value_t = 0)]
        gpu_index: usize,
    },
    /// Compare Baseline vs Ecto Time and Quality on your GPU (supports 2016+ GPUs)
    Bench {
        #[arg(long, default_value = "ecto-video-7b-24fps")]
        model: String,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(long, default_value_t = true)]
        compare: bool,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve {
            port,
            headless,
            gpu,
        } => {
            let runtime = Arc::new(
                EctoRuntime::init(headless, gpu, TierBudget::new(16.0, 32.0, 5.5)).await,
            );
            server::serve_http(runtime, port).await;
        }
        Commands::Pull { source, token, all } => {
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
            model,
            prompt,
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
            cache,
            cache_threshold,
            mode,
            native,
            shift,
            gpu,
            output,
            compare,
            fast_steps,
            offline,
            plan_only,
        } => {
            if native {
                run_native(NativeArgs {
                    model: &model,
                    prompt: &prompt,
                    negative_prompt: &negative_prompt,
                    steps,
                    frames,
                    fps,
                    width,
                    height,
                    seed,
                    guidance_scale,
                    shift,
                    precision: &precision,
                    output: &output,
                });
                return;
            }
            let tuning = RunnerTuning {
                negative_prompt,
                guidance_scale,
                precision,
                offload,
                cache,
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
        Commands::Update { full: _ } => {
            if let Err(err) = run_full_rust_self_update() {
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
        Commands::NativeBench {
            transformer,
            frames,
            height,
            width,
            text_tokens,
            iters,
            dtype,
            gpu_index,
        } => {
            let dtype = match dtype.as_str() {
                "f32" => candle_core::DType::F32,
                "bf16" => candle_core::DType::BF16,
                _ => candle_core::DType::F16,
            };
            let device = ecto::native::best_device(gpu_index);
            let shape = ecto::native::bench::BenchShape {
                frames,
                height,
                width,
                text_tokens,
            };
            if let Err(err) =
                ecto::native::bench::bench_wan_transformer(&transformer, &shape, dtype, &device, iters)
            {
                eprintln!("[ecto native] error: {err}");
                std::process::exit(1);
            }
        }
        Commands::Bench {
            model,
            gpu,
            compare,
        } => {
            let runtime = EctoRuntime::init(true, gpu, TierBudget::default()).await;
            runtime.run_benchmark(&model, compare).await;
        }
    }
}

struct NativeArgs<'a> {
    model: &'a str,
    prompt: &'a str,
    negative_prompt: &'a str,
    steps: u32,
    frames: u32,
    fps: u32,
    width: u32,
    height: u32,
    seed: u64,
    guidance_scale: f32,
    shift: f64,
    precision: &'a str,
    output: &'a std::path::Path,
}

/// `ecto run --native`: the whole Wan pipeline in Rust, no Python.
fn run_native(a: NativeArgs<'_>) {
    use ecto::native::pipeline::{resolve_model_dir, run_native_wan, NativeRunOptions};
    let repo = ecto::engine::video_engine::resolve_model_alias(a.model);
    let model_dir = match resolve_model_dir(repo) {
        Ok(dir) => dir,
        Err(err) => {
            eprintln!("[ecto native] {err}");
            std::process::exit(1);
        }
    };
    let device = ecto::native::best_device(0);
    let dtype = match a.precision {
        "fp32" => candle_core::DType::F32,
        "bf16" => candle_core::DType::BF16,
        "fp16" => candle_core::DType::F16,
        _ if device.is_cpu() => candle_core::DType::F32,
        _ => candle_core::DType::F16,
    };
    let snap = |v: u32, default: usize| -> usize {
        if v == 0 { default } else { ((v as usize) / 16).max(1) * 16 }
    };
    let frames = if a.frames == 0 { 33 } else { ((a.frames as usize).saturating_sub(1) / 4) * 4 + 1 };
    let opts = NativeRunOptions {
        model_dir,
        prompt: a.prompt.to_string(),
        negative_prompt: a.negative_prompt.to_string(),
        frames: frames.max(1),
        height: snap(a.height, 480),
        width: snap(a.width, 832),
        steps: a.steps as usize,
        guidance: if a.guidance_scale > 0.0 { a.guidance_scale as f64 } else { 5.0 },
        shift: a.shift,
        seed: a.seed,
        fps: if a.fps == 0 { 16 } else { a.fps as usize },
        dtype,
        output: a.output.to_path_buf(),
    };
    if let Err(err) = run_native_wan(&opts, &device) {
        eprintln!("[ecto native] error: {err}");
        std::process::exit(1);
    }
}
