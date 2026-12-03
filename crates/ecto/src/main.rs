use clap::{Parser, Subcommand};
use ecto::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use ecto::engine::gpu_profile::{EctoRuntime, GpuTargetArg};
use ecto::engine::memory_tier::TierBudget;
use ecto::engine::model_puller::pull_model;
use ecto::engine::video_engine::{run_full_rust_self_update, sync_runner_from_update_server};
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
    /// Generate video (.mp4/.gif) or image (.png) on any pulled, HF, Ollama, or local model
    Run {
        model: String,
        #[arg(long, default_value = "A wooden sailboat crossing calm fjord waters at dawn, cinematic")]
        prompt: String,
        #[arg(long, default_value_t = 20)]
        steps: u32,
        #[arg(long, default_value_t = 16)]
        frames: u32,
        #[arg(long, default_value_t = 8)]
        fps: u32,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.07)]
        cache_threshold: f32,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(long, default_value = "ecto_output.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        compare: bool,
        #[arg(long, default_value_t = false)]
        fast_steps: bool,
        #[arg(long, default_value_t = false)]
        offline: bool,
        #[arg(long, default_value_t = false)]
        plan_only: bool,
    },
    /// Hot-update the video inference runtime instantly (or pass --full to recompile Rust binary)
    Update {
        #[arg(long, default_value_t = false)]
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
            steps,
            frames,
            fps,
            width,
            height,
            seed,
            cache_threshold,
            gpu,
            output,
            compare,
            fast_steps,
            offline,
            plan_only,
        } => {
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
                )
                .await;
        }
        Commands::Update { full } => {
            if let Err(err) = sync_runner_from_update_server(true).await {
                eprintln!("[ecto update] Runtime sync note: {}", err);
            }
            if full {
                if let Err(err) = run_full_rust_self_update() {
                    eprintln!("[ecto update] Full update error: {}", err);
                    std::process::exit(1);
                }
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
            runtime.run_benchmark(&model, compare).await;
        }
    }
}
