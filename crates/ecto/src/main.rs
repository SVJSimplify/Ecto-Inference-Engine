use clap::{Parser, Subcommand};
use ecto::engine::gpu_profile::{EctoRuntime, GpuTargetArg};
use ecto::engine::memory_tier::TierBudget;
use ecto::server;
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
    /// Run image or video inference directly from the terminal
    Run {
        model: String,
        #[arg(long, default_value = "Architectural glass pavilion at dusk")]
        prompt: String,
        #[arg(long, default_value_t = 8)]
        steps: u32,
        #[arg(long, default_value_t = 24)]
        frames: u32,
        #[arg(long, default_value_t = 0.14)]
        cache_threshold: f32,
    },
    /// List registered image and video models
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
        Commands::Serve { port, headless, gpu } => {
            let runtime = Arc::new(
                EctoRuntime::init(headless, gpu, TierBudget::new(16.0, 32.0, 5.5)).await,
            );
            server::serve_http(runtime, port).await;
        }
        Commands::Run {
            model,
            prompt,
            steps,
            frames,
            cache_threshold,
        } => {
            let runtime =
                EctoRuntime::init(true, GpuTargetArg::Auto, TierBudget::default()).await;
            runtime
                .run_cli_inference(&model, &prompt, steps, frames, cache_threshold)
                .await;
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
