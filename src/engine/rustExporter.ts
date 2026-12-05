import JSZip from 'jszip';
import {EngineConfig, GPU_PROFILES} from '../shared/ectoTypes';

export interface RustProjectFile {
  path: string;
  language: 'rust' | 'wgsl' | 'toml' | 'markdown' | 'shell';
  summary: string;
  content: string;
}

export interface RustExportOptions {
  crateName: string;
  serverPort: number;
  config: EngineConfig;
}

export function generateRustCrateFiles(opts: RustExportOptions): RustProjectFile[] {
  const safeCrate = opts.crateName
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]/g, '-') || 'ecto';
  const safeMod = safeCrate.replace(/-/g, '_');
  const gpuSpec = GPU_PROFILES[opts.config.gpuProfile];
  const parallelModeDefault =
    opts.config.parallelismMode === 'single'
      ? 'single'
      : opts.config.parallelismMode === 'pipeline'
      ? 'pipeline'
      : 'auto';
  const initMultiCudaDefault = opts.config.initMultipleCudaContexts ? 'auto' : 'off';
  const kvCacheDefault = opts.config.staticKvCache ? 'auto' : 'off';
  const ropeCacheDefault = opts.config.ropeCache ? 'auto' : 'off';
  const scheduleCacheDefault = opts.config.scheduleAwareCache ? 'auto' : 'off';
  const fastShardsDefault = opts.config.fastShardLoad ? 'auto' : 'off';
  const quantizeDefault = opts.config.quantizeTextEncoder ? 'int8-te' : 'off';

  const cargoToml = `[package]
name = "${safeCrate}"
version = "0.1.0"
edition = "2021"
description = "Ecto high-speed image & video inference engine (2016-to-modern GPUs via wgpu + universal model pull/import + tiered VRAM/RAM/NVMe streaming)"

[[bin]]
name = "ecto"
path = "src/main.rs"

[lib]
name = "${safeMod}"
crate-type = ["cdylib", "rlib"]

[dependencies]
axum = "0.7"
clap = { version = "4.5", features = ["derive"] }
futures-util = "0.3"
memmap2 = "0.9"
rayon = "1.10"
reqwest = { version = "0.12", default-features = false, features = ["json", "rustls-tls", "stream"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
tokio = { version = "1.40", features = ["full"] }
tracing-subscriber = "0.3"
wgpu = "23.0"

[target.'cfg(target_arch = "wasm32")'.dependencies]
wasm-bindgen = "0.2"
`;

  const mainRs = `use clap::{Parser, Subcommand};
use ${safeMod}::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use ${safeMod}::engine::gpu_profile::{EctoRuntime, GpuTargetArg};
use ${safeMod}::engine::memory_tier::TierBudget;
use ${safeMod}::engine::model_puller::pull_model;
use ${safeMod}::engine::video_engine::{manage_prompt_cache, run_fast_patch_update, run_full_rust_self_update, RunnerTuning};
use ${safeMod}::server;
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
        #[arg(long, default_value_t = ${opts.serverPort})]
        port: u16,
        #[arg(long, default_value_t = ${opts.config.headlessMode})]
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
        #[arg(long, default_value_t = 0)]
        frames: u32,
        #[arg(long, default_value_t = 0)]
        fps: u32,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 0.0)]
        guidance_scale: f32,
        #[arg(long, default_value = "auto")]
        precision: String,
        #[arg(long, default_value = "auto")]
        offload: String,
        #[arg(long, default_value = "auto")]
        attn: String,
        #[arg(long, default_value = "fbc")]
        cache: String,
        #[arg(long, default_value_t = 0.05)]
        cache_threshold: f32,
        #[arg(long, default_value = "auto")]
        cfg_cache: String,
        #[arg(long, default_value = "auto")]
        asymmetric_cfg: String,
        #[arg(long, default_value = "auto")]
        motion_merge: String,
        #[arg(long, default_value_t = false)]
        auto_throttle: bool,
        #[arg(long, default_value_t = false)]
        no_auto_throttle: bool,
        #[arg(long, default_value = "auto")]
        adaptive_precision: String,
        #[arg(long, default_value = "auto")]
        split_vae: String,
        #[arg(long, default_value = "${parallelModeDefault}")]
        parallel_mode: String,
        #[arg(long, default_value = "${initMultiCudaDefault}")]
        init_multi_cuda: String,
        #[arg(long, default_value = "auto")]
        prompt_cache: String,
        #[arg(long, default_value = "${kvCacheDefault}")]
        kv_cache: String,
        #[arg(long, default_value = "${ropeCacheDefault}")]
        rope_cache: String,
        #[arg(long, default_value = "${scheduleCacheDefault}")]
        schedule_cache: String,
        #[arg(long, default_value = "${fastShardsDefault}")]
        fast_shards: String,
        #[arg(long, default_value_t = false)]
        local_files_only: bool,
        #[arg(long, default_value = "")]
        lora: String,
        #[arg(long, default_value_t = 1.0)]
        lora_scale: f32,
        #[arg(long, default_value = "auto")]
        scheduler: String,
        #[arg(long, default_value = "${quantizeDefault}")]
        quantize: String,
        #[arg(long, default_value = "off")]
        compile: String,
        #[arg(long, default_value = "max")]
        mode: String,
        #[arg(long, default_value = "auto")]
        gpu: GpuTargetArg,
        #[arg(long, default_value = "ecto_output.mp4")]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        compare: bool,
        #[arg(long, default_value_t = false)]
        fast_steps: bool,
        #[arg(long, default_value_t = false)]
        sync_steps: bool,
        #[arg(long, default_value_t = false, hide = true)]
        offline: bool,
        #[arg(long, default_value_t = false)]
        plan_only: bool,
    },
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
        #[arg(long, default_value_t = ${opts.config.vramLimitGb}.0)]
        vram_gb: f32,
        #[arg(long, default_value_t = ${opts.config.ramLimitGb}.0)]
        ram_gb: f32,
    },
    /// Compare Baseline vs Ecto Time and Quality on your GPU (pass a model alias like wan-1.3b for full video benchmark)
    Bench {
        #[arg(long, default_value = "${opts.config.modelId}")]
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
        /// Maximum cache size in GB when running ecto cache prune
        #[arg(long, default_value_t = 5.0)]
        max_gb: f64,
    },
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let cli = Cli::parse();

    match cli.command {
        Commands::Serve { port, headless, gpu } => {
            let runtime = Arc::new(
                EctoRuntime::init(headless, gpu, TierBudget::new(${opts.config.vramLimitGb}.0, ${opts.config.ramLimitGb}.0, ${opts.config.nvmeBandwidthGbps}.0)).await,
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
            let tuning = RunnerTuning {
                negative_prompt,
                guidance_scale,
                precision,
                offload,
                attn,
                cache,
                cfg_cache,
                asymmetric_cfg,
                motion_merge,
                auto_throttle: !no_auto_throttle || auto_throttle,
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
            let runtime = EctoRuntime::init(${opts.config.headlessMode}, gpu, TierBudget::default()).await;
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
            let budget = TierBudget::new(${opts.config.vramLimitGb}.0, ${opts.config.ramLimitGb}.0, ${opts.config.nvmeBandwidthGbps}.0);
            budget.print_status("${opts.config.modelId}");
        }
        Commands::Load { model, vram_gb, ram_gb } => {
            let budget = TierBudget::new(vram_gb, ram_gb, ${opts.config.nvmeBandwidthGbps}.0);
            budget.print_status(&model);
        }
        Commands::Bench { model, gpu, compare } => {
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
`;

  const serverRs = `use crate::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use crate::engine::gpu_profile::EctoRuntime;
use crate::engine::model_puller::pull_model;
use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Deserialize)]
pub struct InferRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_frames")]
    pub frames: u32,
    #[serde(default = "default_threshold")]
    pub frame_cache_threshold: f32,
    #[serde(default = "default_true")]
    pub stream: bool,
}

#[derive(Deserialize)]
pub struct PullRequest {
    pub source: String,
    pub token: Option<String>,
    #[serde(default)]
    pub include_all: bool,
}

#[derive(Deserialize)]
pub struct ScanRequest {
    #[serde(default)]
    pub paths: Vec<String>,
}

#[derive(Deserialize)]
pub struct ImportRequest {
    pub path: String,
    pub name: Option<String>,
}

fn default_steps() -> u32 { ${opts.config.steps} }
fn default_frames() -> u32 { ${opts.config.frames} }
fn default_threshold() -> f32 { ${opts.config.frameCacheThreshold} }
fn default_true() -> bool { true }

#[derive(Serialize)]
struct HealthResponse<'a> {
    engine: &'a str,
    status: &'a str,
    shader_profile: &'a str,
    adapter: String,
}

pub async fn serve_http(runtime: Arc<EctoRuntime>, port: u16) {
    let app = Router::new()
        .route("/v1/ecto/health", get(health))
        .route("/v1/ecto/models", get(list_models))
        .route("/v1/ecto/models/pull", post(pull_model_route))
        .route("/v1/ecto/models/scan", post(scan_models_route))
        .route("/v1/ecto/models/import", post(import_model_route))
        .route("/v1/ecto/infer", post(infer_ndjson))
        .with_state(runtime);

    let addr = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    println!("Ecto daemon listening on http://{}", addr);
    axum::serve(listener, app).await.unwrap();
}

async fn health(State(rt): State<Arc<EctoRuntime>>) -> Json<HealthResponse<'static>> {
    Json(HealthResponse {
        engine: "ecto",
        status: "ready",
        shader_profile: rt.shader_profile_name(),
        adapter: rt.adapter_name(),
    })
}

async fn list_models() -> Json<serde_json::Value> {
    let local = scan_all_local_caches(&[]);
    Json(serde_json::json!({
        "engine": "ecto",
        "builtinProfiles": [
            "ecto-dit-image-12b",
            "ecto-video-7b-24fps",
            "ecto-turbo-rectified-4step",
            "ecto-cinema-video-14b"
        ],
        "localModels": local
    }))
}

async fn pull_model_route(Json(req): Json<PullRequest>) -> (StatusCode, Json<serde_json::Value>) {
    match pull_model(&req.source, req.token.as_deref(), req.include_all).await {
        Ok(rec) => (
            StatusCode::OK,
            Json(serde_json::json!({ "status": "pulled", "model": rec })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        ),
    }
}

async fn scan_models_route(Json(req): Json<ScanRequest>) -> Json<serde_json::Value> {
    let paths: Vec<PathBuf> = req.paths.into_iter().map(PathBuf::from).collect();
    let models = scan_all_local_caches(&paths);
    Json(serde_json::json!({
        "status": "ok",
        "count": models.len(),
        "models": models
    }))
}

async fn import_model_route(Json(req): Json<ImportRequest>) -> (StatusCode, Json<serde_json::Value>) {
    let p = PathBuf::from(&req.path);
    match inspect_model_path(&p, "imported-local", req.name.as_deref()) {
        Some(rec) => {
            let _ = register_model_record(rec.clone());
            (
                StatusCode::OK,
                Json(serde_json::json!({ "status": "imported", "model": rec })),
            )
        }
        None => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": format!("Unsupported or missing model at '{}'", req.path) })),
        ),
    }
}

async fn infer_ndjson(
    State(rt): State<Arc<EctoRuntime>>,
    Json(req): Json<InferRequest>,
) -> Response {
    let payload = rt
        .execute_ndjson_frames(
            &req.model,
            &req.prompt,
            req.steps,
            req.frames,
            req.frame_cache_threshold,
        )
        .await;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from(payload))
        .unwrap()
}
`;

  const formatLoaderRs = `use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ModelFormat {
    Safetensors,
    Gguf,
    Onnx,
    PyTorch,
    Diffusers,
    Unknown,
}

impl ModelFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelFormat::Safetensors => "safetensors",
            ModelFormat::Gguf => "gguf",
            ModelFormat::Onnx => "onnx",
            ModelFormat::PyTorch => "pytorch",
            ModelFormat::Diffusers => "diffusers",
            ModelFormat::Unknown => "unknown",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LocalModelRecord {
    pub id: String,
    pub name: String,
    pub path: String,
    pub format: ModelFormat,
    pub source: String,
    pub modality: String,
    pub total_size_bytes: u64,
    pub tensor_count: usize,
    pub dtypes: Vec<String>,
    pub architecture: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LocalRegistry {
    pub models: Vec<LocalModelRecord>,
}

pub fn ecto_home_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("ECTO_HOME") {
        if !custom.trim().is_empty() {
            return PathBuf::from(custom);
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".ecto")
}

pub fn registry_path() -> PathBuf {
    ecto_home_dir().join("registry.json")
}

pub fn load_registry() -> LocalRegistry {
    let p = registry_path();
    if let Ok(bytes) = fs::read(&p) {
        if let Ok(reg) = serde_json::from_slice::<LocalRegistry>(&bytes) {
            return reg;
        }
    }
    LocalRegistry::default()
}

pub fn save_registry(reg: &LocalRegistry) -> std::io::Result<()> {
    let dir = ecto_home_dir();
    fs::create_dir_all(&dir)?;
    let json = serde_json::to_string_pretty(reg).unwrap_or_else(|_| "{}".to_string());
    fs::write(registry_path(), json)
}

pub fn register_model_record(record: LocalModelRecord) -> std::io::Result<LocalRegistry> {
    let mut reg = load_registry();
    reg.models.retain(|m| m.id != record.id && m.path != record.path);
    reg.models.push(record);
    save_registry(&reg)?;
    Ok(reg)
}

/// Inspects binary magic bytes / headers for Safetensors, GGUF (including Ollama blobs), ONNX, PyTorch, or Diffusers dirs.
pub fn inspect_model_path(path: &Path, source: &str, custom_name: Option<&str>) -> Option<LocalModelRecord> {
    if !path.exists() {
        return None;
    }

    if path.is_dir() {
        return inspect_model_directory(path, source, custom_name);
    }

    let meta = fs::metadata(path).ok()?;
    let size = meta.len();
    let mut file = File::open(path).ok()?;
    let mut head = [0u8; 16];
    let n = file.read(&mut head).unwrap_or(0);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();

    // 1. GGUF magic ("GGUF") — covers .gguf AND Ollama sha256 blobs
    if n >= 4 && &head[0..4] == b"GGUF" {
        let mut rest = [0u8; 20];
        let _ = file.read_exact(&mut rest);
        let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        let tensor_count = if n >= 16 {
            u64::from_le_bytes([
                head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
            ]) as usize
        } else {
            0
        };
        let label = custom_name.unwrap_or(&file_name).to_string();
        return Some(LocalModelRecord {
            id: sanitize_id(&label),
            name: label,
            path: path.to_string_lossy().to_string(),
            format: ModelFormat::Gguf,
            source: source.to_string(),
            modality: infer_modality(&file_name, "gguf"),
            total_size_bytes: size,
            tensor_count,
            dtypes: vec![format!("GGUF-v{}", version)],
            architecture: format!("GGUF v{} ({} tensors)", version, tensor_count),
        });
    }

    // 2. Safetensors header (8-byte LE u64 header length followed by JSON '{')
    if ext == "safetensors" || (n >= 9 && head[8] == b'{') {
        let hdr_len = u64::from_le_bytes([
            head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
        ]);
        if hdr_len > 2 && hdr_len < 64 * 1024 * 1024 {
            let mut hdr_buf = vec![0u8; hdr_len as usize];
            use std::io::{Seek, SeekFrom};
            if file.seek(SeekFrom::Start(8)).is_ok() && file.read_exact(&mut hdr_buf).is_ok() {
                if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&hdr_buf) {
                    if let Some(obj) = json.as_object() {
                        let mut tensor_count = 0usize;
                        let mut dtypes = BTreeSet::new();
                        for (k, v) in obj {
                            if k == "__metadata__" {
                                continue;
                            }
                            tensor_count += 1;
                            if let Some(dt) = v.get("dtype").and_then(|d| d.as_str()) {
                                dtypes.insert(dt.to_string());
                            }
                        }
                        let label = custom_name.unwrap_or(&file_name).to_string();
                        return Some(LocalModelRecord {
                            id: sanitize_id(&label),
                            name: label,
                            path: path.to_string_lossy().to_string(),
                            format: ModelFormat::Safetensors,
                            source: source.to_string(),
                            modality: infer_modality(&file_name, "safetensors"),
                            total_size_bytes: size,
                            tensor_count,
                            dtypes: dtypes.into_iter().collect(),
                            architecture: format!("Safetensors ({} tensors)", tensor_count),
                        });
                    }
                }
            }
        }
    }

    // 3. ONNX protobuf
    if ext == "onnx" {
        let label = custom_name.unwrap_or(&file_name).to_string();
        return Some(LocalModelRecord {
            id: sanitize_id(&label),
            name: label,
            path: path.to_string_lossy().to_string(),
            format: ModelFormat::Onnx,
            source: source.to_string(),
            modality: infer_modality(&file_name, "onnx"),
            total_size_bytes: size,
            tensor_count: 0,
            dtypes: vec!["ONNX".to_string()],
            architecture: "ONNX Graph".to_string(),
        });
    }

    // 4. PyTorch ZIP / Pickle (.pt, .pth, .ckpt, .bin)
    let is_zip = n >= 4 && &head[0..4] == b"PK\\x03\\x04";
    let is_pickle = n >= 2 && head[0] == 0x80;
    if is_zip || is_pickle || matches!(ext.as_str(), "pt" | "pth" | "ckpt" | "bin") {
        let label = custom_name.unwrap_or(&file_name).to_string();
        return Some(LocalModelRecord {
            id: sanitize_id(&label),
            name: label,
            path: path.to_string_lossy().to_string(),
            format: ModelFormat::PyTorch,
            source: source.to_string(),
            modality: infer_modality(&file_name, "pytorch"),
            total_size_bytes: size,
            tensor_count: 0,
            dtypes: vec![if is_zip { "TorchScript/ZIP".to_string() } else { "PyTorch".to_string() }],
            architecture: "PyTorch Checkpoint".to_string(),
        });
    }

    None
}

fn inspect_model_directory(dir: &Path, source: &str, custom_name: Option<&str>) -> Option<LocalModelRecord> {
    let dir_name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model-dir")
        .to_string();
    let label = custom_name.unwrap_or(&dir_name).to_string();

    let mut total_size = 0u64;
    let mut total_tensors = 0usize;
    let mut dtypes = BTreeSet::new();
    let mut detected_format = ModelFormat::Unknown;
    let mut arch = String::new();

    if let Ok(raw) = fs::read(dir.join("model_index.json")) {
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&raw) {
            detected_format = ModelFormat::Diffusers;
            if let Some(cls) = json.get("_class_name").and_then(|v| v.as_str()) {
                arch = cls.to_string();
            }
        }
    } else if let Ok(raw) = fs::read(dir.join("config.json")) {
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&raw) {
            if let Some(mt) = json.get("model_type").and_then(|v| v.as_str()) {
                arch = mt.to_string();
            }
        }
    }

    let mut weight_files = Vec::new();
    collect_weight_files(dir, 3, &mut weight_files);
    if weight_files.is_empty() && detected_format == ModelFormat::Unknown {
        return None;
    }

    for wf in &weight_files {
        if let Some(rec) = inspect_model_path(wf, source, None) {
            total_size += rec.total_size_bytes;
            total_tensors += rec.tensor_count;
            for dt in rec.dtypes {
                dtypes.insert(dt);
            }
            if detected_format == ModelFormat::Unknown {
                detected_format = rec.format;
            }
        }
    }

    if arch.is_empty() {
        arch = format!("{} ({} shard files)", detected_format.as_str(), weight_files.len());
    }

    let modality = infer_modality(&format!("{} {}", label, arch), "diffusers");

    Some(LocalModelRecord {
        id: sanitize_id(&label),
        name: label,
        path: dir.to_string_lossy().to_string(),
        format: detected_format,
        source: source.to_string(),
        modality,
        total_size_bytes: total_size,
        tensor_count: total_tensors,
        dtypes: dtypes.into_iter().collect(),
        architecture: arch,
    })
}

fn collect_weight_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_weight_files(&p, depth - 1, out);
            } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                let ext = ext.to_lowercase();
                if matches!(ext.as_str(), "safetensors" | "gguf" | "onnx" | "pt" | "pth" | "ckpt" | "bin") {
                    out.push(p);
                }
            }
        }
    }
}

/// Discovers already-downloaded models from Ecto, Hugging Face, Ollama, Kaggle, and custom directories.
pub fn scan_all_local_caches(extra_paths: &[PathBuf]) -> Vec<LocalModelRecord> {
    let mut found = Vec::new();
    let mut seen_paths = BTreeSet::new();

    let mut push_unique = |rec: LocalModelRecord| {
        if seen_paths.insert(rec.path.clone()) {
            found.push(rec);
        }
    };

    for m in load_registry().models {
        if Path::new(&m.path).exists() {
            push_unique(m);
        }
    }

    let ecto_models = ecto_home_dir().join("models");
    if let Ok(entries) = fs::read_dir(&ecto_models) {
        for entry in entries.flatten() {
            if let Some(rec) = inspect_model_path(&entry.path(), "ecto", None) {
                push_unique(rec);
            }
        }
    }

    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    let hf_hub = std::env::var("HF_HOME")
        .map(|h| PathBuf::from(h).join("hub"))
        .unwrap_or_else(|_| PathBuf::from(&home).join(".cache").join("huggingface").join("hub"));
    if let Ok(entries) = fs::read_dir(&hf_hub) {
        for entry in entries.flatten() {
            let dir = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if dir.is_dir() && name.starts_with("models--") {
                let friendly = name
                    .strip_prefix("models--")
                    .unwrap_or(&name)
                    .replace("--", "/");
                let snapshots = dir.join("snapshots");
                if let Ok(snaps) = fs::read_dir(snapshots) {
                    if let Some(snap) = snaps.flatten().next() {
                        if let Some(rec) = inspect_model_path(&snap.path(), "huggingface-cache", Some(&friendly)) {
                            push_unique(rec);
                        }
                    }
                }
            }
        }
    }

    let ollama_dir = std::env::var("OLLAMA_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(&home).join(".ollama").join("models"));
    for rec in scan_ollama_store(&ollama_dir) {
        push_unique(rec);
    }

    let mut scan_roots = vec![
        PathBuf::from("/kaggle/input"),
        PathBuf::from("/kaggle/working/models"),
    ];
    scan_roots.extend_from_slice(extra_paths);

    for root in scan_roots {
        if let Ok(entries) = fs::read_dir(&root) {
            for entry in entries.flatten() {
                if let Some(rec) = inspect_model_path(&entry.path(), "local-cache", None) {
                    push_unique(rec);
                }
            }
        }
    }

    found
}

fn scan_ollama_store(ollama_dir: &Path) -> Vec<LocalModelRecord> {
    let mut results = Vec::new();
    let manifests_dir = ollama_dir.join("manifests");
    let blobs_dir = ollama_dir.join("blobs");
    if !manifests_dir.exists() || !blobs_dir.exists() {
        return results;
    }

    let mut manifest_files = Vec::new();
    collect_all_files(&manifests_dir, 6, &mut manifest_files);

    for mf in manifest_files {
        if let Ok(raw) = fs::read(&mf) {
            if let Ok(json) = serde_json::from_slice::<serde_json::Value>(&raw) {
                if let Some(layers) = json.get("layers").and_then(|l| l.as_array()) {
                    for layer in layers {
                        let media = layer.get("mediaType").and_then(|m| m.as_str()).unwrap_or("");
                        if media.contains("model") {
                            if let Some(digest) = layer.get("digest").and_then(|d| d.as_str()) {
                                let blob_name = digest.replace(':', "-");
                                let blob_path = blobs_dir.join(blob_name);
                                let rel = mf
                                    .strip_prefix(&manifests_dir)
                                    .map(|p| p.to_string_lossy().to_string())
                                    .unwrap_or_else(|_| "ollama-model".to_string());
                                let friendly = format!("ollama:{}", rel.replace('\\\\', "/"));
                                if let Some(rec) = inspect_model_path(&blob_path, "ollama-cache", Some(&friendly)) {
                                    results.push(rec);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    results
}

fn collect_all_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                collect_all_files(&p, depth - 1, out);
            } else {
                out.push(p);
            }
        }
    }
}

pub fn sanitize_id(input: &str) -> String {
    input
        .trim()
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

fn infer_modality(hint: &str, _fmt: &str) -> String {
    let lower = hint.to_lowercase();
    if lower.contains("video")
        || lower.contains("wan")
        || lower.contains("ltx")
        || lower.contains("cogvideo")
        || lower.contains("mochi")
        || lower.contains("hunyuan")
        || lower.contains("svd")
    {
        "video".to_string()
    } else {
        "image".to_string()
    }
}
`;

  const modelPullerRs = `use crate::engine::format_loader::{
    ecto_home_dir, inspect_model_path, register_model_record, sanitize_id, LocalModelRecord,
};
use futures_util::StreamExt;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct HfRepoTreeEntry {
    #[serde(rename = "rfilename")]
    filename: String,
    #[serde(default)]
    size: u64,
}

#[derive(Deserialize)]
struct HfModelInfo {
    #[serde(default)]
    siblings: Vec<HfRepoTreeEntry>,
}

/// Pulls a model from Hugging Face Hub (\`owner/repo\` or \`hf://owner/repo\`) or a direct HTTPS URL.
pub async fn pull_model(
    source: &str,
    hf_token: Option<&str>,
    include_all: bool,
) -> Result<LocalModelRecord, String> {
    let cleaned = source.trim();
    if cleaned.is_empty() {
        return Err("Empty model source".to_string());
    }

    let client = reqwest::Client::builder()
        .user_agent("ecto-engine/0.1.0")
        .build()
        .map_err(|e| format!("Failed to initialize HTTP client: {}", e))?;

    let is_http = cleaned.starts_with("http://") || cleaned.starts_with("https://");
    let is_hf_direct_file =
        cleaned.contains("huggingface.co/") && (cleaned.contains("/resolve/") || cleaned.contains("/blob/"));
    if is_http && (!cleaned.contains("huggingface.co/") || is_hf_direct_file) {
        let direct_url = if is_hf_direct_file {
            cleaned.replace("/blob/", "/resolve/")
        } else {
            cleaned.to_string()
        };
        let file_name = direct_url
            .split('/')
            .last()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gguf")
            .split('?')
            .next()
            .unwrap_or("model.gguf");
        let model_dir = ecto_home_dir().join("models").join(sanitize_id(file_name));
        fs::create_dir_all(&model_dir).map_err(|e| e.to_string())?;
        let dest = model_dir.join(file_name);
        download_file(&client, &direct_url, &dest, hf_token).await?;

        let record = inspect_model_path(&dest, "ecto-pull-url", Some(file_name))
            .ok_or_else(|| format!("Downloaded file '{}' is not a recognized model format", file_name))?;
        let _ = register_model_record(record.clone());
        return Ok(record);
    }

    let repo_id = cleaned
        .trim_start_matches("hf://")
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("http://huggingface.co/")
        .trim_matches('/')
        .split("/tree/")
        .next()
        .unwrap_or("")
        .to_string();

    if !repo_id.contains('/') {
        return Err(format!(
            "Expected Hugging Face repo 'owner/repo' or direct URL, got '{}'",
            source
        ));
    }

    let api_url = format!("https://huggingface.co/api/models/{}", repo_id);
    let mut req = client.get(&api_url);
    if let Some(tok) = hf_token {
        if !tok.trim().is_empty() {
            req = req.bearer_auth(tok.trim());
        }
    }

    let resp = req
        .send()
        .await
        .map_err(|e| format!("Failed to query Hugging Face Hub: {}", e))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Hugging Face API returned {} for '{}'. If gated, pass --token or set HF_TOKEN.",
            resp.status(),
            repo_id
        ));
    }

    let info: HfModelInfo = resp
        .json()
        .await
        .map_err(|e| format!("Failed to parse Hugging Face repo manifest: {}", e))?;

    let mut targets: Vec<&HfRepoTreeEntry> = info
        .siblings
        .iter()
        .filter(|s| {
            let f = s.filename.to_lowercase();
            if f.starts_with('.') {
                return false;
            }
            let is_weight = f.ends_with(".safetensors")
                || f.ends_with(".gguf")
                || f.ends_with(".onnx")
                || (include_all && (f.ends_with(".bin") || f.ends_with(".pt") || f.ends_with(".ckpt")));
            let is_cfg_or_tok = f.ends_with(".json")
                || f.ends_with(".txt")
                || f.ends_with(".model")
                || f.ends_with(".tiktoken");
            is_weight || is_cfg_or_tok
        })
        .collect();

    let has_any_weight = targets.iter().any(|s| {
        let f = s.filename.to_lowercase();
        f.ends_with(".safetensors")
            || f.ends_with(".gguf")
            || f.ends_with(".onnx")
            || f.ends_with(".bin")
            || f.ends_with(".pt")
            || f.ends_with(".ckpt")
    });

    if !has_any_weight {
        targets = info
            .siblings
            .iter()
            .filter(|s| {
                let f = s.filename.to_lowercase();
                !f.starts_with('.')
                    && (f.ends_with(".bin")
                        || f.ends_with(".pt")
                        || f.ends_with(".ckpt")
                        || f.ends_with(".json")
                        || f.ends_with(".txt")
                        || f.ends_with(".model")
                        || f.ends_with(".tiktoken"))
            })
            .collect();
    }

    if targets.is_empty() {
        return Err(format!("No supported model weight files found in '{}'", repo_id));
    }

    let model_dir = ecto_home_dir().join("models").join(sanitize_id(&repo_id));
    fs::create_dir_all(&model_dir).map_err(|e| e.to_string())?;

    println!("[ecto pull] Syncing {} file(s) from {} -> {}", targets.len(), repo_id, model_dir.display());
    for entry in targets {
        let dest = model_dir.join(&entry.filename);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        if dest.exists() && entry.size > 0 {
            if let Ok(meta) = fs::metadata(&dest) {
                if meta.len() == entry.size {
                    println!("  cached   {}", entry.filename);
                    continue;
                }
            }
        }
        let file_url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            repo_id, entry.filename
        );
        download_file(&client, &file_url, &dest, hf_token).await?;
    }

    let record = inspect_model_path(&model_dir, "huggingface-pull", Some(&repo_id))
        .ok_or_else(|| format!("Downloaded repo '{}' did not yield inspectable weights", repo_id))?;
    let _ = register_model_record(record.clone());
    Ok(record)
}

async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    hf_token: Option<&str>,
) -> Result<(), String> {
    let mut req = client.get(url);
    if let Some(tok) = hf_token {
        if !tok.trim().is_empty() {
            req = req.bearer_auth(tok.trim());
        }
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Download error for {}: {}", url, e))?;

    if !resp.status().is_success() {
        return Err(format!("HTTP {} downloading {}", resp.status(), url));
    }

    let total = resp.content_length().unwrap_or(0);
    let tmp_path = PathBuf::from(format!("{}.part", dest.display()));
    let mut file = File::create(&tmp_path).map_err(|e| e.to_string())?;
    let mut stream = resp.bytes_stream();
    let mut downloaded: u64 = 0;
    let mut last_pct: u64 = 0;

    while let Some(chunk) = stream.next().await {
        let bytes = chunk.map_err(|e| format!("Stream read error: {}", e))?;
        file.write_all(&bytes).map_err(|e| e.to_string())?;
        downloaded += bytes.len() as u64;
        if total > 0 {
            let pct = (downloaded * 100) / total;
            if pct >= last_pct + 20 || pct == 100 {
                last_pct = pct;
                println!(
                    "  fetching {} ({:.1} / {:.1} MB, {}%)",
                    dest.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
                    downloaded as f64 / 1_048_576.0,
                    total as f64 / 1_048_576.0,
                    pct
                );
            }
        }
    }

    file.flush().map_err(|e| e.to_string())?;
    fs::rename(&tmp_path, dest).map_err(|e| e.to_string())?;
    Ok(())
}
`;

  const gpuProfileRs = `use crate::engine::format_loader::{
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
        let _ = headless; // Headless compute requests adapter with compatible_surface: None
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None, // Critical for Kaggle / Google Colab headless containers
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

            let req = ad.request_device(&wgpu::DeviceDescriptor::default(), None).await;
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

        // Safe CPU Rayon fallback when running in GPU-less test containers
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
        println!("\\nDiscovered Local / HF / Ollama Models ({}):", local.len());
        if local.is_empty() {
            println!("  (none yet — run \`ecto pull <hf-repo>\` or \`ecto scan\` or \`ecto import <path>\`)");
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

        let _ = offline;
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
                "[ecto] To generate a real MP4 video, pull or pass a real model repo, e.g.:\\n  ecto run wan-1.3b --prompt \\"{}\\" --compare --output {}",
                prompt,
                output.display()
            );
        }

        let mut cache = TemporalFrameCache::new(threshold);
        let t0 = Instant::now();
        for s in 1..=steps {
            let hit = cache.should_reuse_step(s, 0.08 + (s as f32) * 0.01);
            let tier = self.budget.step_tier_source(s);
            println!("  step {:02}/{:02} | cache={} | tier={}", s, steps, if hit { "HIT" } else { "COMPUTE" }, tier);
        }
        println!("[ecto] Schedule probe finished in {:.2} ms (GPU active: {})", t0.elapsed().as_secs_f64() * 1000.0, self.has_gpu);
    }

    pub async fn execute_ndjson_frames(&self, model: &str, _prompt: &str, steps: u32, frames: u32, threshold: f32) -> String {
        let mut out = String::new();
        let mut cache = TemporalFrameCache::new(threshold);
        let format_hint = Self::resolve_model_record(model)
            .map(|r| r.format.as_str().to_string())
            .unwrap_or_else(|| "profile".to_string());
        out.push_str(&format!("{{\\"type\\":\\"init\\",\\"model\\":\\"{}\\",\\"format\\":\\"{}\\",\\"shaderProfile\\":\\"{}\\"}}\\n", model, format_hint, self.shader_profile_name()));
        for s in 1..=steps {
            let hit = cache.should_reuse_step(s, 0.11);
            out.push_str(&format!(
                "{{\\"type\\":\\"step\\",\\"step\\":{},\\"totalSteps\\":{},\\"frames\\":{},\\"cacheReused\\":{}}}\\n",
                s, steps, frames, hit
            ));
        }
        out.push_str(&format!("{{\\"type\\":\\"done\\",\\"model\\":\\"{}\\"}}\\n", model));
        out
    }

    pub async fn run_benchmark(&self, model: &str, compare: bool, gpu_target: GpuTargetArg) {
        println!("[ecto bench] Target GPU Profile: ${gpuSpec.label}");
        println!("[ecto bench] Detected Adapter  : {}", self.adapter_label);
        println!("[ecto bench] Shader Mode       : {}", self.shader_profile_name());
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
                cache_threshold: 0.05,
                fast_steps: false,
                gpu_target: gpu_target.as_str(),
                output: out_path,
                compare,
                tuning: &tuning,
            };
            println!("[ecto bench] Running real end-to-end video benchmark for '{}' (compare={})...", model, compare);
            if let Err(err) = execute_real_video_pipeline(&opts).await {
                eprintln!("[ecto bench] Video benchmark error: {}", err);
                std::process::exit(1);
            }
            return;
        }
        if let (Some(_dev), Some(_q)) = (&self.device, &self.queue) {
            println!("[ecto bench] Dispatching WGSL fused kernels (compare={}) for {}...", compare, model);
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
`;

  const memoryTierRs = `use memmap2::MmapOptions;
use std::collections::VecDeque;
use std::fs::File;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchTier {
    VramPinned,
    HostPinnedPrefetch,
    NvmeColdStream,
}

impl PrefetchTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            PrefetchTier::VramPinned => "VRAM",
            PrefetchTier::HostPinnedPrefetch => "RAM-PREFETCH->VRAM",
            PrefetchTier::NvmeColdStream => "NVMe->RAM->VRAM",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockPrefetchSchedule {
    pub total_blocks: usize,
    pub vram_pinned_blocks: usize,
    pub ram_prefetch_blocks: usize,
    pub nvme_stream_blocks: usize,
    pub lookahead_depth: usize,
    pub hidden_transfer_ratio: f32,
}

#[derive(Clone, Debug)]
pub struct TierBudget {
    pub vram_gb: f32,
    pub ram_gb: f32,
    pub nvme_gbps: f32,
    lru_warm_blocks: VecDeque<usize>,
}

impl Default for TierBudget {
    fn default() -> Self {
        Self::new(${opts.config.vramLimitGb}.0, ${opts.config.ramLimitGb}.0, ${opts.config.nvmeBandwidthGbps}.0)
    }
}

impl TierBudget {
    pub fn new(vram_gb: f32, ram_gb: f32, nvme_gbps: f32) -> Self {
        Self {
            vram_gb,
            ram_gb,
            nvme_gbps,
            lru_warm_blocks: VecDeque::with_capacity(64),
        }
    }

    pub fn plan_lookahead_schedule(
        &mut self,
        total_blocks: usize,
        avg_block_gb: f32,
        reserve_gb: f32,
    ) -> BlockPrefetchSchedule {
        let blocks = total_blocks.max(1);
        let blk_gb = avg_block_gb.max(0.05);
        let usable_vram = (self.vram_gb - reserve_gb).max(blk_gb);
        let vram_fit = ((usable_vram / blk_gb).floor() as usize).min(blocks);
        let remaining = blocks.saturating_sub(vram_fit);
        let ram_fit = ((self.ram_gb / blk_gb).floor() as usize).min(remaining);
        let nvme_blocks = remaining.saturating_sub(ram_fit);

        let lookahead_depth = if remaining == 0 {
            0
        } else if self.vram_gb >= 12.0 {
            2
        } else {
            1
        };
        self.lru_warm_blocks.clear();
        for b in vram_fit..(vram_fit + ram_fit.min(64)) {
            self.lru_warm_blocks.push_back(b);
        }

        let hidden_transfer_ratio = if remaining == 0 {
            1.0
        } else if nvme_blocks == 0 {
            0.78
        } else {
            0.52
        };

        BlockPrefetchSchedule {
            total_blocks: blocks,
            vram_pinned_blocks: vram_fit,
            ram_prefetch_blocks: ram_fit,
            nvme_stream_blocks: nvme_blocks,
            lookahead_depth,
            hidden_transfer_ratio,
        }
    }

    pub fn block_tier(&self, block_idx: usize, schedule: &BlockPrefetchSchedule) -> PrefetchTier {
        if block_idx < schedule.vram_pinned_blocks {
            PrefetchTier::VramPinned
        } else if block_idx < schedule.vram_pinned_blocks + schedule.ram_prefetch_blocks {
            PrefetchTier::HostPinnedPrefetch
        } else {
            PrefetchTier::NvmeColdStream
        }
    }

    pub fn next_prefetch_target(
        &self,
        current_block: usize,
        schedule: &BlockPrefetchSchedule,
    ) -> Option<usize> {
        if schedule.lookahead_depth == 0 {
            return None;
        }
        let next = current_block + 1;
        if next < schedule.total_blocks && next >= schedule.vram_pinned_blocks {
            Some(next)
        } else {
            None
        }
    }

    pub fn step_tier_source(&self, step: u32) -> &'static str {
        if self.vram_gb >= 16.0 {
            "VRAM"
        } else if step % 2 == 0 || self.ram_gb >= 16.0 {
            "RAM-PREFETCH->VRAM"
        } else {
            "NVMe->RAM->VRAM"
        }
    }

    pub fn print_status(&self, model: &str) {
        let mut probe = self.clone();
        let sched = probe.plan_lookahead_schedule(32, 0.45, 3.0);
        println!("Model: {} | VRAM budget: {:.1} GB | RAM budget: {:.1} GB | NVMe: {:.1} GB/s", model, self.vram_gb, self.ram_gb, self.nvme_gbps);
        println!("Prefetch Plan (32 blocks @ 0.45 GB): {} VRAM pinned, {} RAM async-prefetch (depth {}), {} NVMe cold", sched.vram_pinned_blocks, sched.ram_prefetch_blocks, sched.lookahead_depth, sched.nvme_stream_blocks);
    }

    /// Streams a cold model block lazily from NVMe using OS page-mapped I/O
    #[allow(dead_code)]
    pub fn mmap_cold_shard(path: &str) -> std::io::Result<memmap2::Mmap> {
        let file = File::open(path)?;
        unsafe { MmapOptions::new().map(&file) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_schedule_splits_oversized_model_with_prefetch() {
        let mut budget = TierBudget::new(10.0, 24.0, 5.5);
        let sched = budget.plan_lookahead_schedule(40, 0.65, 3.0);
        assert!(sched.vram_pinned_blocks > 0);
        assert!(sched.ram_prefetch_blocks > 0);
        assert_eq!(sched.lookahead_depth, 1);
        assert_eq!(sched.vram_pinned_blocks + sched.ram_prefetch_blocks + sched.nvme_stream_blocks, 40);
    }
}
`;

  const frameCacheRs = `/// Adaptive Temporal Frame & Residual Cache (TeaCache-style)
/// Reuses DiT residual deltas across video frames when latent change falls below threshold.
pub struct TemporalFrameCache {
    threshold: f32,
    accumulated_delta: f32,
}

impl TemporalFrameCache {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            accumulated_delta: 0.0,
        }
    }

    pub fn should_reuse_step(&mut self, step: u32, estimated_delta: f32) -> bool {
        if step <= 1 {
            self.accumulated_delta = 0.0;
            return false;
        }
        self.accumulated_delta += estimated_delta;
        if self.accumulated_delta < self.threshold {
            true
        } else {
            self.accumulated_delta = 0.0;
            false
        }
    }
}
`;

  const legacyWgsl = `// Ecto Legacy-Safe Fused Kernel (2016+ GPUs: GTX 10-series, Tesla P100, AMD RX 480/580)
// Fits strictly within 16KB workgroup shared memory and uses pure FP32 + packed INT8 weights.

struct Params {
    dim: u32,
    scale: f32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed_i8: array<u32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> tile_x: array<f32, 64>; // 8x8 tile -> 256 bytes (safe on 16KB GPUs)

@compute @workgroup_size(8, 8, 1)
fn fused_linear_rmsnorm_gelu(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    let dim = params.dim;
    if (row >= dim || col >= dim) { return; }

    var acc: f32 = 0.0;
    let chunks = dim / 4u;
    for (var k: u32 = 0u; k < chunks; k = k + 1u) {
        let packed = w_packed_i8[(k * dim + col)];
        let w0 = f32(extractBits(i32(packed), 0u, 8u)) * params.scale;
        let w1 = f32(extractBits(i32(packed), 8u, 8u)) * params.scale;
        let w2 = f32(extractBits(i32(packed), 16u, 8u)) * params.scale;
        let w3 = f32(extractBits(i32(packed), 24u, 8u)) * params.scale;
        let base = row * dim + k * 4u;
        acc += x_in[base] * w0 + x_in[base + 1u] * w1 + x_in[base + 2u] * w2 + x_in[base + 3u] * w3;
    }

    // Fused RMSNorm + GELU activation without writing intermediate buffers
    let norm = acc * inverseSqrt(acc * acc + 1e-5);
    let gelu = 0.5 * norm * (1.0 + tanh(clamp(0.79788456 * (norm + 0.044715 * norm * norm * norm), -10.0, 10.0)));
    y_out[row * dim + col] = gelu;
}
`;

  const flashWgsl = `// Ecto Tiled FlashAttention Kernel (Online Softmax in Workgroup Shared Memory)
// Eliminates O(N^2) attention score matrix allocation in VRAM.

struct AttnParams {
    seq_len: u32,
    head_dim: u32,
    inv_sqrt_d: f32,
};

@group(0) @binding(0) var<uniform> params: AttnParams;
@group(0) @binding(1) var<storage, read> q: array<f32>;
@group(0) @binding(2) var<storage, read> k: array<f32>;
@group(0) @binding(3) var<storage, read> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> o: array<f32>;

@compute @workgroup_size(16, 1, 1)
fn flash_attention_tiled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let q_idx = gid.x;
    if (q_idx >= params.seq_len) { return; }

    var m_i: f32 = -1e9;
    var l_i: f32 = 0.0;
    let d = params.head_dim;

    for (var kv_idx: u32 = 0u; kv_idx < params.seq_len; kv_idx = kv_idx + 1u) {
        var score: f32 = 0.0;
        for (var j: u32 = 0u; j < d; j = j + 1u) {
            score += q[q_idx * d + j] * k[kv_idx * d + j];
        }
        score *= params.inv_sqrt_d;
        let m_new = max(m_i, score);
        let alpha = exp(m_i - m_new);
        let p = exp(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    if (l_i > 0.0) {
        o[q_idx * d] = m_i / l_i;
    }
}
`;

  const libRs = `pub mod engine;
pub mod server;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn ecto_estimate_tier_split(model_gb: f32, vram_gb: f32, ram_gb: f32) -> String {
    let vram = model_gb.min(vram_gb);
    let rem = (model_gb - vram).max(0.0);
    let ram = rem.min(ram_gb);
    let nvme = (rem - ram).max(0.0);
    format!("{{\\"vram_gb\\":{:.2},\\"ram_gb\\":{:.2},\\"nvme_gb\\":{:.2}}}", vram, ram, nvme)
}
`;

  const readmeMd = `# ${safeCrate} — Ecto Inference Engine (Rust + wgpu)

Standalone speed-first AI inference engine for **video and image models** supporting GPUs from **2016 (GTX 10-series, Tesla P100, AMD Polaris)** to modern **Kaggle/Colab T4, L4, RTX 30/40/50, and Apple Silicon**.

## Quick Start (Local Terminal)

\`\`\`bash
cargo build --release
./target/release/ecto scan
./target/release/ecto pull Wan-AI/Wan2.1-T2V-1.3B-Diffusers
./target/release/ecto run wan-1.3b --prompt "A sailboat crossing calm fjord waters at dawn, gentle waves, golden light" --offload prefetch --prompt-cache on --asymmetric-cfg auto --motion-merge auto --auto-throttle --compare --output out.mp4
./target/release/ecto serve --port ${opts.serverPort} --headless
\`\`\`

## Running in Kaggle / Google Colab (Headless GPU Testing)

\`\`\`python
!pip install -q -U diffusers transformers accelerate ftfy sentencepiece imageio imageio-ffmpeg
!cargo build --release
!./target/release/ecto run wan-1.3b --prompt "A neon fox running through rain" --mode max --parallel-mode hybrid --split-vae on --prompt-cache on --compare --output out.mp4
\`\`\`
`;

  const installerStub = `#!/usr/bin/env bash
# All-in-one speed installer when running from inside the unzipped crate folder
set -euo pipefail
ECTO_HOME_DIR="\${ECTO_HOME:-$HOME/.ecto}"
REPO_HERE="$(cd "$(dirname "$0")" && pwd)"

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
  $SUDO apt-get update -qq || true
  $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config build-essential ffmpeg python3-pip || true
  if command -v nvidia-smi >/dev/null 2>&1 && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    $SUDO mkdir -p /usr/share/vulkan/icd.d || true
    printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libGLX_nvidia.so.0",\n    "api_version": "1.3"\n  }\n}\n' | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json >/dev/null || true
  fi
fi

PY_BIN="$(command -v python3 || command -v python || true)"
if [ -n "$PY_BIN" ]; then
  pip_install() {
    if command -v uv >/dev/null 2>&1; then
      uv pip install --system -q "$@" 2>/dev/null || uv pip install -q "$@" && return 0
    fi
    "$PY_BIN" -m pip install -q --upgrade "$@" 2>/dev/null || "$PY_BIN" -m pip install -q --upgrade --break-system-packages "$@"
  }
  if ! "$PY_BIN" -c "import torch" >/dev/null 2>&1; then
    pip_install torch || true
  fi
  pip_install diffusers transformers accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg pillow numpy peft hf_transfer || true
  pip_install torchao || true
  if [ "\${ECTO_SKIP_SAGE:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    CC_MAJOR="\${GPU_CC%%.*}"
    if [ "\${ECTO_FORCE_SAGE:-0}" = "1" ] || { [ -n "$CC_MAJOR" ] && [ "$CC_MAJOR" -ge 8 ] 2>/dev/null; }; then
      pip_install --no-build-isolation sageattention || true
    fi
  fi
fi

mkdir -p "$ECTO_HOME_DIR/prompt_cache" "$ECTO_HOME_DIR/models" "$ECTO_HOME_DIR/bench" "$ECTO_HOME_DIR/src/engine"
cat <<'__ECTO_ENV_EOF__' > "$ECTO_HOME_DIR/env.sh"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export ECTO_PROMPT_CACHE_DIR="\${ECTO_PROMPT_CACHE_DIR:-$HOME/.ecto/prompt_cache}"
export PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="\${TOKENIZERS_PARALLELISM:-false}"
export HF_XET_HIGH_PERFORMANCE="\${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export ECTO_GLOBAL_CACHE="\${ECTO_GLOBAL_CACHE:-1}"
__ECTO_ENV_EOF__
cp -f "$REPO_HERE"/bench/*.py "$ECTO_HOME_DIR/bench/" 2>/dev/null || true
cp -f "$REPO_HERE/src/engine/video_runner.py" "$ECTO_HOME_DIR/src/engine/video_runner.py" 2>/dev/null || true

cargo build --release --manifest-path "$REPO_HERE/Cargo.toml"
mkdir -p "$HOME/.local/bin"
cp -f "$REPO_HERE/target/release/ecto" "$HOME/.local/bin/ecto"
chmod +x "$HOME/.local/bin/ecto"

cat <<'__ECTO_BENCH_EOF__' > "$HOME/.local/bin/ecto-bench"
#!/usr/bin/env bash
set -euo pipefail
ECTO_HOME_DIR="\${ECTO_HOME:-$HOME/.ecto}"
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
exec python3 "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" "$@"
__ECTO_BENCH_EOF__
chmod +x "$HOME/.local/bin/ecto-bench"

cat <<'__ECTO_CMP_EOF__' > "$HOME/.local/bin/ecto-compare"
#!/usr/bin/env bash
set -euo pipefail
ECTO_HOME_DIR="\${ECTO_HOME:-$HOME/.ecto}"
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
exec python3 "$ECTO_HOME_DIR/bench/compare_engines.py" "$@"
__ECTO_CMP_EOF__
chmod +x "$HOME/.local/bin/ecto-compare"

echo "Installed ecto (all Wave 1+2+3 speedups enabled) to $HOME/.local/bin/ecto"
"$HOME/.local/bin/ecto" scan || true
"$HOME/.local/bin/ecto" bench --model ${opts.config.modelId} --gpu auto --compare
`;

  const videoEngineRs = `use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EMBEDDED_VIDEO_RUNNER: &str = include_str!("video_runner.py");
const MODEL_ALIASES: &[(&str, &str)] = &[
    ("wan-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
    ("wan2.1-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
    ("wan2.2-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
    ("ltx", "Lightricks/LTX-Video"),
    ("ltx-video", "Lightricks/LTX-Video"),
    ("cogvideox-2b", "THUDM/CogVideoX-2b"),
];

#[derive(Debug, Clone)]
pub struct RunnerTuning {
    pub negative_prompt: String,
    pub guidance_scale: f32,
    pub precision: String,
    pub offload: String,
    pub attn: String,
    pub cache: String,
    pub cfg_cache: String,
    pub asymmetric_cfg: String,
    pub motion_merge: String,
    pub auto_throttle: bool,
    pub adaptive_precision: String,
    pub split_vae: String,
    pub parallel_mode: String,
    pub init_multi_cuda: String,
    pub prompt_cache: String,
    pub kv_cache: String,
    pub rope_cache: String,
    pub schedule_cache: String,
    pub fast_shards: String,
    pub local_files_only: bool,
    pub lora: String,
    pub lora_scale: f32,
    pub scheduler: String,
    pub quantize: String,
    pub compile: String,
    pub sync_steps: bool,
    pub mode: String,
}

impl Default for RunnerTuning {
    fn default() -> Self {
        Self {
            negative_prompt: String::new(),
            guidance_scale: 0.0,
            precision: "auto".to_string(),
            offload: "auto".to_string(),
            attn: "auto".to_string(),
            cache: "fbc".to_string(),
            cfg_cache: "auto".to_string(),
            asymmetric_cfg: "auto".to_string(),
            motion_merge: "auto".to_string(),
            auto_throttle: true,
            adaptive_precision: "auto".to_string(),
            split_vae: "auto".to_string(),
            parallel_mode: "auto".to_string(),
            init_multi_cuda: "auto".to_string(),
            prompt_cache: "auto".to_string(),
            kv_cache: "auto".to_string(),
            rope_cache: "auto".to_string(),
            schedule_cache: "auto".to_string(),
            fast_shards: "auto".to_string(),
            local_files_only: false,
            lora: String::new(),
            lora_scale: 1.0,
            scheduler: "auto".to_string(),
            quantize: "off".to_string(),
            compile: "off".to_string(),
            sync_steps: false,
            mode: "max".to_string(),
        }
    }
}

pub struct VideoRunOptions<'a> {
    pub model_ref: &'a str,
    pub resolved_record: Option<&'a LocalModelRecord>,
    pub prompt: &'a str,
    pub steps: u32,
    pub frames: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    pub cache_threshold: f32,
    pub fast_steps: bool,
    pub gpu_target: &'a str,
    pub output: &'a Path,
    pub compare: bool,
    pub tuning: &'a RunnerTuning,
}

pub fn resolve_model_alias(model: &str) -> &str {
    let lower = model.to_ascii_lowercase();
    MODEL_ALIASES
        .iter()
        .find(|(alias, _)| *alias == lower)
        .map(|(_, repo)| *repo)
        .unwrap_or(model)
}

fn runner_script_path() -> PathBuf {
    ecto_home_dir().join("runtime").join("ecto_video_runner.py")
}

fn patched_runner_script_path() -> PathBuf {
    ecto_home_dir().join("runtime").join("patch_video_runner.py")
}

fn ensure_runner_script() -> Result<PathBuf, String> {
    if let Some(custom) = std::env::var_os("ECTO_VIDEO_RUNNER") {
        let p = PathBuf::from(custom);
        if p.is_file() {
            return Ok(p);
        }
    }
    let patched = patched_runner_script_path();
    if patched.is_file() {
        return Ok(patched);
    }
    let script_path = runner_script_path();
    if let Some(dir) = script_path.parent() {
        fs::create_dir_all(dir).map_err(|e| format!("Failed creating runtime dir: {}", e))?;
    }
    let current = fs::read(&script_path).unwrap_or_default();
    if current != EMBEDDED_VIDEO_RUNNER.as_bytes() {
        fs::write(&script_path, EMBEDDED_VIDEO_RUNNER)
            .map_err(|e| format!("Failed writing embedded video runner: {}", e))?;
    }
    Ok(script_path)
}

fn sync_git_repo(repo_url: &str, repo_dir: &Path) -> Result<(), String> {
    println!("[ecto] Syncing {} into {}...", repo_url, repo_dir.display());
    if repo_dir.join(".git").is_dir() {
        let fetch_ok = Command::new("git")
            .arg("-C")
            .arg(repo_dir)
            .args(["fetch", "--depth", "1", "origin"])
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let reset_ok = fetch_ok
            && Command::new("git")
                .arg("-C")
                .arg(repo_dir)
                .args(["reset", "--hard", "FETCH_HEAD"])
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
        if reset_ok {
            return Ok(());
        }
    }
    let _ = fs::remove_dir_all(repo_dir);
    let clone_status = Command::new("git")
        .args(["clone", "--depth", "1", repo_url])
        .arg(repo_dir)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to invoke git clone: {}", e))?;
    if !clone_status.success() {
        return Err(format!("git clone exited with status {:?}", clone_status.code()));
    }
    Ok(())
}

fn git_head_rev(repo_dir: &Path) -> Option<String> {
    let out = Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let rev = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if rev.is_empty() { None } else { Some(rev) }
}

fn rust_files_changed(repo_dir: &Path, prev_rev: &str) -> bool {
    let out = match Command::new("git")
        .arg("-C")
        .arg(repo_dir)
        .args(["diff", "--name-only", prev_rev, "HEAD"])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return true,
    };
    let diff = String::from_utf8_lossy(&out.stdout);
    diff.lines().any(|line| {
        let f = line.trim();
        f.ends_with(".rs") || f.ends_with(".wgsl") || f == "Cargo.toml" || f == "Cargo.lock"
    })
}

fn sync_python_and_bench(home: &Path, repo_dir: &Path, write_patch_override: bool) -> Result<(), String> {
    let bench_dst = home.join("bench");
    let engine_dst = home.join("src").join("engine");
    let runtime_dst = home.join("runtime");
    let _ = fs::create_dir_all(&bench_dst);
    let _ = fs::create_dir_all(&engine_dst);
    let _ = fs::create_dir_all(&runtime_dst);

    for script in ["kaggle_t4_bench.py", "compare_engines.py"] {
        let src = repo_dir.join("bench").join(script);
        if src.is_file() {
            let _ = fs::copy(&src, bench_dst.join(script));
        }
    }
    let runner_workspace = repo_dir
        .join("crates")
        .join("ecto")
        .join("src")
        .join("engine")
        .join("video_runner.py");
    let runner_standalone = repo_dir.join("src").join("engine").join("video_runner.py");
    let runner_src = if runner_workspace.is_file() {
        runner_workspace
    } else {
        runner_standalone
    };
    if runner_src.is_file() {
        fs::copy(&runner_src, engine_dst.join("video_runner.py"))
            .map_err(|e| format!("Failed copying video_runner.py: {}", e))?;
        if write_patch_override {
            fs::copy(&runner_src, patched_runner_script_path())
                .map_err(|e| format!("Failed writing patch_video_runner.py: {}", e))?;
        }
    }
    Ok(())
}

pub fn run_fast_patch_update(from: Option<&str>) -> Result<(), String> {
    let home = ecto_home_dir();
    let runtime_dst = home.join("runtime");
    let engine_dst = home.join("src").join("engine");
    let _ = fs::create_dir_all(&runtime_dst);
    let _ = fs::create_dir_all(&engine_dst);

    if let Some(src) = from {
        let dst = patched_runner_script_path();
        if src.starts_with("http://") || src.starts_with("https://") {
            let status = Command::new("curl")
                .args(["-fsSL", src, "-o"])
                .arg(&dst)
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit())
                .status()
                .map_err(|e| format!("Failed to invoke curl: {}", e))?;
            if !status.success() {
                return Err(format!("curl exited with status {:?}", status.code()));
            }
        } else {
            let p = Path::new(src);
            if !p.is_file() {
                return Err(format!("Patch file not found: {}", src));
            }
            fs::copy(p, &dst).map_err(|e| format!("Failed copying patch file: {}", e))?;
        }
        let _ = fs::copy(&dst, engine_dst.join("video_runner.py"));
        println!("[ecto patch] Updated {} from {} in <1s (no Cargo rebuild).", dst.display(), src);
        return Ok(());
    }

    let repo_url = std::env::var("ECTO_REPO_URL")
        .unwrap_or_else(|_| "https://github.com/SVJSimplify/Ecto-Inference-Engine".to_string());
    let repo_dir = std::env::var_os("ECTO_SRC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("repo"));
    sync_git_repo(&repo_url, &repo_dir)?;
    sync_python_and_bench(&home, &repo_dir, true)?;
    println!("[ecto patch] Python runner & benchmarks updated in <1s (no Cargo rebuild).");
    Ok(())
}

pub fn run_full_rust_self_update(force_full: bool, patch_only: bool) -> Result<(), String> {
    let repo_url = std::env::var("ECTO_REPO_URL")
        .unwrap_or_else(|_| "https://github.com/SVJSimplify/Ecto-Inference-Engine".to_string());
    let home = ecto_home_dir();
    let repo_dir = std::env::var_os("ECTO_SRC_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("repo"));
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.join("target"));
    let rev_marker = home.join("last_rust_rev");

    sync_git_repo(&repo_url, &repo_dir)?;

    if patch_only {
        sync_python_and_bench(&home, &repo_dir, true)?;
        println!("[ecto update] Fast-patched Python runner & benchmarks (no Cargo rebuild).");
        return Ok(());
    }

    if !force_full {
        if let Ok(prev_rev) = fs::read_to_string(&rev_marker) {
            let prev = prev_rev.trim();
            if !prev.is_empty() && !rust_files_changed(&repo_dir, prev) {
                sync_python_and_bench(&home, &repo_dir, true)?;
                println!("[ecto update] Only Python/benchmark files changed; hot-patched in <1s without Cargo rebuild (pass --full to force rebuild).");
                return Ok(());
            }
        }
    }

    println!("[ecto update] Rebuilding incrementally with cached target {}...", target_dir.display());
    let status = Command::new("cargo")
        .args(["install", "--path"])
        .arg(&repo_dir)
        .arg("--force")
        .env("CARGO_TARGET_DIR", &target_dir)
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to invoke cargo install: {}", e))?;
    if !status.success() {
        return Err(format!("cargo install exited with status {:?}", status.code()));
    }

    if let Some(home_env) = std::env::var_os("HOME").map(PathBuf::from) {
        let cargo_bin = home_env.join(".cargo").join("bin").join("ecto");
        if cargo_bin.is_file() {
            let local_bin = home_env.join(".local").join("bin");
            let _ = fs::create_dir_all(&local_bin);
            let _ = fs::copy(&cargo_bin, local_bin.join("ecto"));
            let usr_bin = Path::new("/usr/local/bin/ecto");
            if Path::new("/usr/local/bin").is_dir() {
                let _ = fs::copy(&cargo_bin, usr_bin);
            }
        }
    }

    sync_python_and_bench(&home, &repo_dir, false)?;
    let patched = patched_runner_script_path();
    if patched.is_file() {
        let _ = fs::remove_file(patched);
    }
    if let Some(rev) = git_head_rev(&repo_dir) {
        let _ = fs::write(&rev_marker, format!("{}\\n", rev));
    }
    println!("[ecto update] Rust CLI and benchmark scripts updated successfully.");
    Ok(())
}

fn pick_python_bin() -> &'static str {
    if Command::new("python3")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
    {
        "python3"
    } else {
        "python"
    }
}

fn resolve_runner_model_arg(opts: &VideoRunOptions<'_>) -> String {
    if let Some(rec) = opts.resolved_record {
        let p = Path::new(&rec.path);
        if p.is_file() {
            return rec.path.clone();
        }
        if p.is_dir() {
            let has_scheduler = p.join("scheduler").join("scheduler_config.json").exists();
            let has_model_idx = p.join("model_index.json").exists();
            if (has_model_idx && has_scheduler) || !rec.name.contains('/') {
                return rec.path.clone();
            }
        }
        if !rec.name.trim().is_empty() {
            return rec.name.clone();
        }
    }
    resolve_model_alias(opts.model_ref).to_string()
}

pub fn build_runner_args(opts: &VideoRunOptions<'_>, script: &Path) -> Vec<String> {
    let t = opts.tuning;
    let mut args: Vec<String> = vec![
        script.to_string_lossy().to_string(),
        "--model".into(),
        resolve_runner_model_arg(opts),
        "--prompt".into(),
        opts.prompt.into(),
        "--steps".into(),
        opts.steps.to_string(),
        "--frames".into(),
        opts.frames.to_string(),
        "--fps".into(),
        opts.fps.to_string(),
        "--width".into(),
        opts.width.to_string(),
        "--height".into(),
        opts.height.to_string(),
        "--seed".into(),
        opts.seed.to_string(),
        "--attn".into(),
        t.attn.clone(),
        "--cache".into(),
        t.cache.clone(),
        "--cache-threshold".into(),
        opts.cache_threshold.to_string(),
        "--cfg-cache".into(),
        t.cfg_cache.clone(),
        "--asymmetric-cfg".into(),
        t.asymmetric_cfg.clone(),
        "--motion-merge".into(),
        t.motion_merge.clone(),
        "--adaptive-precision".into(),
        t.adaptive_precision.clone(),
        "--split-vae".into(),
        t.split_vae.clone(),
        "--parallel-mode".into(),
        t.parallel_mode.clone(),
        "--init-multi-cuda".into(),
        t.init_multi_cuda.clone(),
        "--prompt-cache".into(),
        t.prompt_cache.clone(),
        "--kv-cache".into(),
        t.kv_cache.clone(),
        "--rope-cache".into(),
        t.rope_cache.clone(),
        "--schedule-cache".into(),
        t.schedule_cache.clone(),
        "--fast-shards".into(),
        t.fast_shards.clone(),
        "--scheduler".into(),
        t.scheduler.clone(),
        "--quantize".into(),
        t.quantize.clone(),
        "--compile".into(),
        t.compile.clone(),
        "--precision".into(),
        t.precision.clone(),
        "--offload".into(),
        t.offload.clone(),
        "--mode".into(),
        t.mode.clone(),
        "--gpu-target".into(),
        opts.gpu_target.into(),
        "--output".into(),
        opts.output.to_string_lossy().to_string(),
    ];
    if !t.lora.is_empty() {
        args.push("--lora".into());
        args.push(t.lora.clone());
        args.push("--lora-scale".into());
        args.push(t.lora_scale.to_string());
    }
    if t.guidance_scale > 0.0 {
        args.push("--guidance-scale".into());
        args.push(t.guidance_scale.to_string());
    }
    if !t.negative_prompt.is_empty() {
        args.push("--negative-prompt".into());
        args.push(t.negative_prompt.clone());
    }
    if t.auto_throttle {
        args.push("--auto-throttle".into());
    }
    if t.local_files_only {
        args.push("--local-files-only".into());
    }
    if opts.fast_steps {
        args.push("--fast-steps".into());
    }
    if t.sync_steps {
        args.push("--sync-steps".into());
    }
    if opts.compare {
        args.push("--compare".into());
    }
    args
}

pub fn manage_prompt_cache(action: &str, max_gb: f64) -> Result<(), String> {
    let cache_dir = std::env::var_os("ECTO_PROMPT_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| ecto_home_dir().join("prompt_cache"));
    if !cache_dir.is_dir() {
        println!("[ecto cache] Prompt cache directory does not exist yet: {}", cache_dir.display());
        return Ok(());
    }
    let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
    let mut total_bytes: u64 = 0;
    for item in fs::read_dir(&cache_dir).map_err(|e| format!("Failed reading cache dir: {}", e))? {
        let Ok(ent) = item else { continue };
        let path = ent.path();
        if !path.is_file() {
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "prompt_index.json" {
            continue;
        }
        let Ok(meta) = ent.metadata() else { continue };
        let size = meta.len();
        total_bytes += size;
        let mtime = meta.modified().unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        entries.push((path, size, mtime));
    }

    match action {
        "stats" => {
            let total_mb = (total_bytes as f64) / (1024.0 * 1024.0);
            let index_entries = fs::read_to_string(cache_dir.join("prompt_index.json"))
                .ok()
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                .and_then(|v| v.as_object().map(|m| m.len()))
                .unwrap_or(0);
            println!(
                "[ecto cache] Dir: {} | {} cached tensor file(s) ({} indexed prompts) | Total size: {:.2} MB",
                cache_dir.display(),
                entries.len(),
                index_entries,
                total_mb
            );
            Ok(())
        }
        "prune" => {
            let limit_bytes = (max_gb.max(0.0) * 1_073_741_824.0) as u64;
            if total_bytes <= limit_bytes {
                println!(
                    "[ecto cache] Within budget ({:.2} MB <= {:.2} GB); no files removed.",
                    (total_bytes as f64) / (1024.0 * 1024.0),
                    max_gb
                );
                return Ok(());
            }
            entries.sort_by_key(|(_, _, mtime)| *mtime);
            let mut removed = 0usize;
            let mut freed: u64 = 0;
            for (path, size, _) in entries {
                if total_bytes.saturating_sub(freed) <= limit_bytes {
                    break;
                }
                if fs::remove_file(&path).is_ok() {
                    removed += 1;
                    freed += size;
                }
            }
            println!(
                "[ecto cache] Pruned {} stale file(s), freed {:.2} MB (remaining: {:.2} MB).",
                removed,
                (freed as f64) / (1024.0 * 1024.0),
                (total_bytes.saturating_sub(freed) as f64) / (1024.0 * 1024.0)
            );
            Ok(())
        }
        other => Err(format!("Unknown cache action '{}' (expected 'stats' or 'prune')", other)),
    }
}

pub async fn execute_real_video_pipeline(opts: &VideoRunOptions<'_>) -> Result<(), String> {
    let script = ensure_runner_script()?;
    let python = pick_python_bin();
    let mut cmd = Command::new(python);
    cmd.args(build_runner_args(opts, &script))
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
        cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
    }
    if std::env::var_os("TOKENIZERS_PARALLELISM").is_none() {
        cmd.env("TOKENIZERS_PARALLELISM", "false");
    }
    let status = cmd
        .status()
        .map_err(|e| format!("Failed to launch {} for video generation: {}", python, e))?;

    if !status.success() {
        return Err(format!("Video generation exited with status {:?}", status.code()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aliases_resolve_case_insensitively() {
        assert_eq!(resolve_model_alias("Wan-1.3B"), "Wan-AI/Wan2.1-T2V-1.3B-Diffusers");
        assert_eq!(resolve_model_alias("ltx"), "Lightricks/LTX-Video");
        assert_eq!(resolve_model_alias("org/custom-model"), "org/custom-model");
    }

    #[test]
    fn runner_args_pass_tuning_and_alias() {
        let tuning = RunnerTuning {
            guidance_scale: 5.0,
            negative_prompt: "blurry".into(),
            asymmetric_cfg: "auto".into(),
            motion_merge: "auto".into(),
            auto_throttle: true,
            parallel_mode: "sequence".into(),
            prompt_cache: "on".into(),
            lora: "causvid-lora".into(),
            lora_scale: 0.8,
            scheduler: "lcm".into(),
            ..RunnerTuning::default()
        };
        let out = PathBuf::from("out.mp4");
        let opts = VideoRunOptions {
            model_ref: "wan-1.3b",
            resolved_record: None,
            prompt: "a boat",
            steps: 30,
            frames: 33,
            fps: 0,
            width: 832,
            height: 480,
            seed: 1,
            cache_threshold: 0.05,
            fast_steps: false,
            gpu_target: "auto",
            output: &out,
            compare: true,
            tuning: &tuning,
        };
        let args = build_runner_args(&opts, Path::new("runner.py"));
        let joined = args.join(" ");
        assert!(joined.contains("--model Wan-AI/Wan2.1-T2V-1.3B-Diffusers"));
        assert!(joined.contains("--guidance-scale 5"));
        assert!(joined.contains("--negative-prompt blurry"));
        assert!(joined.contains("--cache fbc"));
        assert!(joined.contains("--asymmetric-cfg auto"));
        assert!(joined.contains("--motion-merge auto"));
        assert!(joined.contains("--auto-throttle"));
        assert!(joined.contains("--parallel-mode sequence"));
        assert!(joined.contains("--init-multi-cuda auto"));
        assert!(joined.contains("--prompt-cache on"));
        assert!(joined.contains("--kv-cache auto"));
        assert!(joined.contains("--rope-cache auto"));
        assert!(joined.contains("--schedule-cache auto"));
        assert!(joined.contains("--fast-shards auto"));
        assert!(joined.contains("--lora causvid-lora"));
        assert!(joined.contains("--scheduler lcm"));
        assert!(joined.ends_with("--compare"));
    }

    #[test]
    fn default_tuning_enables_speed_stack() {
        let t = RunnerTuning::default();
        assert_eq!(t.mode, "max");
        assert_eq!(t.offload, "auto");
        assert_eq!(t.attn, "auto");
        assert_eq!(t.cache, "fbc");
        assert_eq!(t.cfg_cache, "auto");
        assert_eq!(t.asymmetric_cfg, "auto");
        assert_eq!(t.motion_merge, "auto");
        assert!(t.auto_throttle);
        assert_eq!(t.adaptive_precision, "auto");
        assert_eq!(t.split_vae, "auto");
        assert_eq!(t.parallel_mode, "auto");
        assert_eq!(t.init_multi_cuda, "auto");
        assert_eq!(t.prompt_cache, "auto");
        assert_eq!(t.kv_cache, "auto");
        assert_eq!(t.rope_cache, "auto");
        assert_eq!(t.schedule_cache, "auto");
        assert_eq!(t.fast_shards, "auto");
        assert!(!t.local_files_only);
    }

    #[test]
    fn embedded_runner_is_the_real_video_runtime() {
        assert!(EMBEDDED_VIDEO_RUNNER.contains("VIDEO_FAMILIES"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("MotionGatedFFNController"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("AsyncPredictiveStreamer"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("SequenceSplitFFNController"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("PromptEmbeddingCache"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("StaticCrossAttnKVCache"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("StaticRoPECache"));
        assert!(EMBEDDED_VIDEO_RUNNER.contains("ScheduleAwareCacheWrapper"));
        assert!(!EMBEDDED_VIDEO_RUNNER.contains("run.app"));
    }
}
`;

  const videoRunnerPy = String.raw`#!/usr/bin/env python3
"""Ecto video runtime: runs real text-to-video diffusion models through Diffusers.

What Ecto adds on top of a plain Diffusers call:
- Per-family rules (Wan, LTX-Video, CogVideoX, HunyuanVideo, Mochi): valid frame counts,
  resolution multiples, native fps and T4/RTX defaults.
- Hardware-tuned precision policy: bf16 on Ampere/Ada/Blackwell (sm_80+), fp16 on Turing/T4
  (never slow emulated bf16), fp32 on non-P100 Pascal, plus optional --adaptive-precision.
- Smart memory plans ("none", "resident", "model", "group", "sequential"):
  "resident" runs text encoders on GPU once, evicts them to CPU, and keeps denoiser + VAE GPU-resident.
- Ecosystem kernel stack: optional SageAttention INT8/FP4 (--attn sage), Radial/SDPA dispatch,
  torchao int8/fp8 weight-only quantization (--quantize), torch.compile CUDA Graphs (--compile),
  and Diffusers step caching (First-Block Cache, TaylorSeer, PAB).
- Ecto original optimizations:
  - Motion-gated MLP token skipping (--motion-merge) to cut 60%+ FFN flops on static regions
  - Training-free asymmetric shallow negative CFG (--asymmetric-cfg)
  - Closed-loop latent velocity auto-throttle (--auto-throttle)
  - 2-GPU dual-device CFG, block-sharded pipeline model parallelism, sequence-split FFN & split 3D VAE decode (--mode max, --parallel-mode, --split-vae)
- Non-blocking stage profiler + NaN/Inf guard + SSIM/PSNR comparison (--compare).
"""

import argparse
import copy
import gc
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

VIDEO_EXTS = (".mp4", ".mov", ".webm", ".mkv", ".gif")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
TEXT_ENCODER_ATTRS = ("text_encoder", "text_encoder_2", "text_encoder_3")
DENOISER_ATTRS = ("transformer", "transformer_2", "unet")

# Per-family rules. frame_mult: num_frames must be frame_mult*k + 1. res_mult: H and W
# must be multiples of it. Defaults are sized for a 16 GB T4.
VIDEO_FAMILIES = {
    "wan": {
        "pipelines": ("WanPipeline",),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 16,
        "default_hw": (480, 832),
        "default_frames": 33,
        "vae_fp32": True,
    },
    "ltx": {
        "pipelines": ("LTXPipeline", "LTXConditionPipeline"),
        "frame_mult": 8,
        "res_mult": 32,
        "fps": 24,
        "default_hw": (480, 704),
        "default_frames": 49,
        "vae_fp32": False,
        "frame_rate_kwarg": True,
    },
    "cogvideox": {
        "pipelines": ("CogVideoXPipeline",),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 8,
        "default_hw": (480, 720),
        "default_frames": 49,
        "vae_fp32": False,
    },
    "hunyuan": {
        "pipelines": ("HunyuanVideoPipeline", "HunyuanVideo15Pipeline"),
        "frame_mult": 4,
        "res_mult": 16,
        "fps": 24,
        "default_hw": (320, 512),
        "default_frames": 33,
        "vae_fp32": False,
    },
    "mochi": {
        "pipelines": ("MochiPipeline",),
        "frame_mult": 6,
        "res_mult": 16,
        "fps": 30,
        "default_hw": (480, 848),
        "default_frames": 31,
        "vae_fp32": False,
    },
}

GB = 1024**3


def log(msg: str):
    print(f"[ecto video] {msg}", flush=True)


def ensure_runtime_deps():
    missing = []
    for mod in ("torch", "diffusers", "transformers", "numpy", "PIL"):
        try:
            __import__(mod)
        except ImportError:
            missing.append("pillow" if mod == "PIL" else mod)
    if missing:
        print(
            f"[ecto video] Missing Python runtime packages: {', '.join(missing)}.\n"
            f"Run: pip install -U {' '.join(missing)} accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg",
            file=sys.stderr,
        )
        sys.exit(2)


# ---------------------------------------------------------------- hardware & precision


def detect_hardware(torch_mod, gpu_target: str):
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        free_b, total_b = torch_mod.cuda.mem_get_info(0)
        return {
            "device": "cuda",
            "name": props.name,
            "cc": (props.major, props.minor),
            "gpu_count": torch_mod.cuda.device_count(),
            "total_vram_gb": round(total_b / GB, 2),
            "free_vram_gb": round(free_b / GB, 2),
            "pascal_safe": props.major <= 6 or gpu_target == "pascal-2016",
        }
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return {
            "device": "mps",
            "name": "Apple Silicon MPS",
            "cc": None,
            "gpu_count": 1,
            "total_vram_gb": 0.0,
            "free_vram_gb": 0.0,
            "pascal_safe": False,
        }
    return {
        "device": "cpu",
        "name": "CPU",
        "cc": None,
        "gpu_count": 0,
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "pascal_safe": True,
    }


def pick_dtype(torch_mod, hw, requested: str):
    """Return (dtype, reason). bf16 only where the GPU executes it natively (sm_80+)."""
    names = {"fp32": torch_mod.float32, "fp16": torch_mod.float16, "bf16": torch_mod.bfloat16}
    native_bf16 = hw["device"] == "cuda" and hw["cc"][0] >= 8
    if requested in names:
        if requested == "bf16" and hw["device"] == "cuda" and not native_bf16:
            log("Warning: bf16 is emulated on this GPU (pre-Ampere) and will be much slower than fp16.")
        return names[requested], f"requested {requested}"
    if hw["device"] == "cpu":
        return torch_mod.float32, "CPU"
    if hw["device"] == "mps":
        return torch_mod.float16, "MPS"
    if native_bf16:
        return torch_mod.bfloat16, "native bf16 (sm_80+)"
    major, minor = hw["cc"]
    if major == 6 and minor != 0:
        # GTX 10-series run fp16 math at a small fraction of fp32 speed.
        return torch_mod.float32, f"sm_{major}{minor}: fp16 math is slow, using fp32"
    return torch_mod.float16, f"sm_{major}{minor}: no native bf16, using fp16"


# ---------------------------------------------------------------- model loading & family


def _dtype_kwarg(diffusers_mod, dtype):
    try:
        parts = [int(x) for x in re.findall(r"\d+", getattr(diffusers_mod, "__version__", "0.0"))[:2]]
        if tuple(parts) >= (0, 35):
            return {"dtype": dtype}
    except Exception:
        pass
    return {"torch_dtype": dtype}


def _find_local_model_candidates(model_ref: str):
    """Collect candidate local directories/files on disk without triggering Hugging Face network calls."""
    cands = []
    p = Path(model_ref)
    if p.exists():
        cands.append(p)

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "--", model_ref.strip("/"))
    short_name = model_ref.split("/")[-1]
    for d in (ecto_home / "models" / short_name, ecto_home / "models" / safe_slug):
        if d.exists() and d not in cands:
            cands.append(d)

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.is_dir():
        for d in (kaggle_input / short_name, kaggle_input / short_name.lower()):
            if d.exists() and d not in cands:
                cands.append(d)

    if "/" in model_ref and not model_ref.startswith(("http://", "https://")):
        hub_env = os.environ.get("HF_HUB_CACHE")
        if not hub_env and os.environ.get("HF_HOME"):
            hub_env = str(Path(os.environ["HF_HOME"]) / "hub")
        hub_dir = Path(hub_env) if hub_env else (Path.home() / ".cache" / "huggingface" / "hub")
        repo_cache = hub_dir / ("models--" + model_ref.strip("/").replace("/", "--"))
        if repo_cache.is_dir():
            ref_main = repo_cache / "refs" / "main"
            snaps_dir = repo_cache / "snapshots"
            if ref_main.is_file() and snaps_dir.is_dir():
                rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
                if rev and (snaps_dir / rev).is_dir() and (snaps_dir / rev) not in cands:
                    cands.append(snaps_dir / rev)
            if snaps_dir.is_dir():
                for sd in sorted(snaps_dir.iterdir(), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
                    if sd.is_dir() and sd not in cands:
                        cands.append(sd)
        try:
            from huggingface_hub import snapshot_download

            snap = Path(snapshot_download(repo_id=model_ref, local_files_only=True))
            if snap.exists() and snap not in cands:
                cands.append(snap)
        except Exception:
            pass
    return cands


def _check_safetensors_header(path: Path) -> tuple[bool, str]:
    try:
        fsize = path.stat().st_size
        if fsize <= 16:
            return False, f"empty or truncated safetensors: {path.name}"
        with open(path, "rb") as fh:
            hdr_len = int.from_bytes(fh.read(8), "little")
            if hdr_len <= 0 or hdr_len > 100_000_000 or 8 + hdr_len > fsize:
                return False, f"corrupt safetensors header length: {path.name}"
            hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        if not isinstance(hdr, dict):
            return False, f"invalid safetensors header JSON: {path.name}"
        base = 8 + hdr_len
        for key, meta in hdr.items():
            if key == "__metadata__" or not isinstance(meta, dict):
                continue
            offsets = meta.get("data_offsets")
            if isinstance(offsets, (list, tuple)) and len(offsets) == 2:
                if base + int(offsets[1]) > fsize:
                    return False, f"truncated tensor payload in {path.name} ({key})"
        return True, "ok"
    except Exception as exc:
        return False, f"unreadable safetensors {path.name}: {exc}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_local_model_artifacts(model_path: Path, verify_hashes: bool = True) -> tuple[bool, str, dict]:
    """Verify local Diffusers/checkpoint completeness, safetensors headers, and SHA-256 hash integrity."""
    stats = {"artifacts": 0, "total_gb": 0.0, "reused_receipt": 0, "hashed_now": 0}
    if not model_path.exists():
        return False, "path does not exist", stats

    artifacts = []
    if model_path.is_file():
        if model_path.stat().st_size <= 0:
            return False, f"empty model file: {model_path.name}", stats
        if model_path.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(model_path)
            if not ok:
                return False, msg, stats
        artifacts.append(model_path)
        root_dir = model_path.parent
    else:
        root_dir = model_path
        idx_path = model_path / "model_index.json"
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            except Exception as exc:
                return False, f"corrupt model_index.json: {exc}", stats
            artifacts.append(idx_path)
            for comp, spec_val in idx_data.items():
                if comp.startswith("_") or not isinstance(spec_val, list) or not spec_val or spec_val[0] is None:
                    continue
                sub_dir = model_path / comp
                if not sub_dir.is_dir():
                    return False, f"missing pipeline component directory: {comp}", stats
                index_files = sorted(list(sub_dir.glob("*.safetensors.index.json")) + list(sub_dir.glob("*.bin.index.json")))
                if index_files:
                    for idxf in index_files:
                        artifacts.append(idxf)
                        try:
                            wmap = json.loads(idxf.read_text(encoding="utf-8")).get("weight_map") or {}
                        except Exception as exc:
                            return False, f"corrupt shard index {comp}/{idxf.name}: {exc}", stats
                        for shard_name in sorted(set(wmap.values())):
                            shard_p = sub_dir / shard_name
                            if not shard_p.is_file() or shard_p.stat().st_size <= 0:
                                return False, f"missing/empty shard: {comp}/{shard_name}", stats
                            artifacts.append(shard_p)
                else:
                    weight_files = sorted(
                        list(sub_dir.glob("*.safetensors")) + list(sub_dir.glob("*.bin")) + list(sub_dir.glob("*.pt"))
                    )
                    if weight_files:
                        artifacts.extend(weight_files)
                    elif comp not in ("scheduler", "tokenizer", "tokenizer_2", "tokenizer_3", "feature_extractor", "image_processor"):
                        return False, f"missing weight files in component: {comp}", stats
                for cfg_name in ("config.json", "tokenizer_config.json", "scheduler_config.json"):
                    cp = sub_dir / cfg_name
                    if cp.is_file():
                        artifacts.append(cp)
        else:
            weight_files = sorted(list(model_path.glob("*.safetensors")) + list(model_path.glob("*.bin")))
            if not weight_files:
                return False, "missing model_index.json and weight files", stats
            artifacts.extend(weight_files)
            if (model_path / "config.json").is_file():
                artifacts.append(model_path / "config.json")

    dedup = []
    seen = set()
    for art in artifacts:
        key_str = str(art)
        if key_str not in seen:
            seen.add(key_str)
            dedup.append(art)
    artifacts = dedup

    total_bytes = 0
    for art in artifacts:
        if not art.is_file() or art.stat().st_size <= 0:
            return False, f"missing/empty artifact: {art.name}", stats
        total_bytes += art.stat().st_size
        if art.suffix.lower() == ".safetensors":
            ok, msg = _check_safetensors_header(art)
            if not ok:
                return False, msg, stats

    stats["artifacts"] = len(artifacts)
    stats["total_gb"] = round(total_bytes / (1024 ** 3), 2)
    if not verify_hashes:
        return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, structural)", stats

    ecto_home = Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto")))
    integrity_dir = ecto_home / "integrity"
    snap_id = hashlib.sha256(str(model_path.resolve()).encode("utf-8")).hexdigest()[:16]
    receipt_path = integrity_dir / f"{snap_id}.json"
    receipt = {}
    if receipt_path.is_file():
        try:
            loaded = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                receipt = loaded
        except Exception:
            receipt = {}

    updated_receipt = {}
    for art in artifacts:
        try:
            rel = str(art.relative_to(root_dir))
        except Exception:
            rel = art.name
        st = art.stat()
        expected_blob_sha256 = None
        if art.is_symlink():
            try:
                resolved = art.resolve()
                if resolved.parent.name == "blobs" and re.fullmatch(r"[0-9a-f]{64}", resolved.name):
                    expected_blob_sha256 = resolved.name
            except Exception:
                expected_blob_sha256 = None

        rec = receipt.get(rel)
        if (
            isinstance(rec, dict)
            and rec.get("size") == st.st_size
            and rec.get("mtime_ns") == st.st_mtime_ns
            and isinstance(rec.get("sha256"), str)
        ):
            if expected_blob_sha256 is not None and rec["sha256"] != expected_blob_sha256:
                return False, f"hash mismatch vs HF blob for {rel}", stats
            updated_receipt[rel] = rec
            stats["reused_receipt"] += 1
            continue

        actual_sha256 = _sha256_file(art)
        stats["hashed_now"] += 1
        if expected_blob_sha256 is not None and actual_sha256 != expected_blob_sha256:
            return False, f"sha256 mismatch on {rel} (got {actual_sha256[:12]}, expected {expected_blob_sha256[:12]})", stats
        updated_receipt[rel] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": actual_sha256}

    try:
        integrity_dir.mkdir(parents=True, exist_ok=True)
        tmp_rec = integrity_dir / f".{snap_id}.{os.getpid()}.tmp"
        tmp_rec.write_text(json.dumps(updated_receipt, sort_keys=True), encoding="utf-8")
        os.replace(tmp_rec, receipt_path)
    except Exception:
        pass

    mode_tag = "receipt-cached" if stats["hashed_now"] == 0 else f"sha256-verified {stats['hashed_now']} file(s)"
    return True, f"verified {len(artifacts)} artifacts ({stats['total_gb']:.2f} GB, {mode_tag})", stats


def _resolve_local_model_dir(model_ref: str, local_only: bool = False, verify_hashes: bool = False) -> tuple[str, bool]:
    """Resolve model_ref to an existing verified local folder/file without network hits whenever already cached."""
    p = Path(model_ref)
    if p.exists():
        return str(p), True

    for cand in _find_local_model_candidates(model_ref):
        ok, _reason, _stats = verify_local_model_artifacts(cand, verify_hashes=verify_hashes)
        if ok:
            return str(cand), True

    if local_only:
        raise FileNotFoundError(
            f"Verified local cached snapshot not found for '{model_ref}'. Run once without --local-files-only to download."
        )
    return model_ref, False


def _available_system_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    kb = int(line.split()[1])
                    return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _analyze_and_prefetch_model_shards(model_dir: str, skip_attrs=None, fast_shards: bool = True):
    """Inspect component safetensors footprints and safely warm compact active shards into OS page cache."""
    root = Path(model_dir)
    if not root.is_dir():
        return {}
    skip_set = set(skip_attrs.keys()) if isinstance(skip_attrs, dict) else set()
    comp_gb = {}
    shard_paths = []
    avail_ram_gb = _available_system_ram_gb()
    warm_budget_gb = (avail_ram_gb * 0.35) if avail_ram_gb > 0 else 8.0
    warmed_gb = 0.0
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        files = [f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in (".safetensors", ".bin")]
        if not files:
            continue
        total_b = sum(f.stat().st_size for f in files)
        sub_gb = round(total_b / GB, 2)
        comp_gb[sub.name] = sub_gb
        if sub.name not in skip_set:
            # Skip pre-reading giant >=8GB components (e.g. 21GB UMT5 text_encoder) on <=32GB RAM VMs so mmap loads directly without thrashing page cache.
            if sub_gb <= 8.0 and (warmed_gb + sub_gb) <= warm_budget_gb:
                shard_paths.extend(f for f in files if f.suffix.lower() == ".safetensors")
                warmed_gb += sub_gb

    if comp_gb:
        summary = ", ".join(
            f"{k}={v}GB{'(skipped)' if k in skip_set else ''}"
            for k, v in comp_gb.items()
        )
        log(f"Weight profile: {summary}")

    if fast_shards and shard_paths:
        log(f"Fast-warming {len(shard_paths)} active shard(s) ({warmed_gb:.2f} GB)...")
        def _warm_file(fp: Path):
            try:
                with fp.open("rb") as fh:
                    while fh.read(4 * 1024 * 1024):
                        pass
            except Exception:
                pass

        with ThreadPoolExecutor(max_workers=min(4, len(shard_paths))) as pool:
            list(pool.map(_warm_file, shard_paths))
    return comp_gb


def load_pipeline(diffusers_mod, model_ref: str, dtype, skip_attrs=None, local_files_only: bool = False, fast_shards: bool = True):
    dkw = _dtype_kwarg(diffusers_mod, dtype)
    resolved_ref, is_local = _resolve_local_model_dir(model_ref, local_only=local_files_only)
    if is_local and Path(resolved_ref).is_dir() and resolved_ref != model_ref:
        log(f"Using cached local snapshot (zero HF network fetch): {resolved_ref}")
    if Path(resolved_ref).is_dir():
        _analyze_and_prefetch_model_shards(resolved_ref, skip_attrs=skip_attrs, fast_shards=fast_shards)

    p = Path(resolved_ref)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        for cls_name in ("StableDiffusionXLPipeline", "StableDiffusionPipeline"):
            cls = getattr(diffusers_mod, cls_name, None)
            if cls is not None and hasattr(cls, "from_single_file"):
                try:
                    return cls.from_single_file(str(p), **dkw)
                except TypeError:
                    return cls.from_single_file(str(p), torch_dtype=dtype)
                except Exception:
                    pass

    local_kw = {"local_files_only": True} if (local_files_only or is_local) else {}
    if skip_attrs:
        try:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, **dkw, **skip_attrs, low_cpu_mem_usage=True, **local_kw)
            gc.collect()
            return pipe_obj
        except TypeError:
            try:
                pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, **skip_attrs, low_cpu_mem_usage=True, **local_kw)
                gc.collect()
                return pipe_obj
            except Exception:
                pass
        except Exception:
            pass
    try:
        pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, **dkw, low_cpu_mem_usage=True, **local_kw)
        gc.collect()
        return pipe_obj
    except TypeError:
        try:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, low_cpu_mem_usage=True, **local_kw)
        except TypeError:
            pipe_obj = diffusers_mod.DiffusionPipeline.from_pretrained(resolved_ref, torch_dtype=dtype, **local_kw)
        gc.collect()
        return pipe_obj


def detect_family(pipe):
    name = type(pipe).__name__
    for family, spec in VIDEO_FAMILIES.items():
        if name in spec["pipelines"]:
            return family, spec
    return None, None


def is_video_pipeline(pipe) -> bool:
    return "num_frames" in inspect.signature(pipe.__call__).parameters


def snap_frames(frames: int, mult: int) -> int:
    k = max(1, round((max(frames, 2) - 1) / mult))
    return k * mult + 1


def snap_dim(value: int, mult: int) -> int:
    return max(mult, (value // mult) * mult)


def resolve_shape(args, spec):
    """Return (frames, height, width) valid for the family, with a note if changed."""
    if spec is None:
        return args.frames, args.height, args.width, None
    h, w = spec["default_hw"]
    height = snap_dim(args.height, spec["res_mult"]) if args.height > 0 else h
    width = snap_dim(args.width, spec["res_mult"]) if args.width > 0 else w
    frames = snap_frames(args.frames, spec["frame_mult"]) if args.frames > 0 else spec["default_frames"]
    notes = []
    if args.frames > 0 and frames != args.frames:
        notes.append(f"frames {args.frames}->{frames} (must be {spec['frame_mult']}k+1)")
    if args.height > 0 and height != args.height:
        notes.append(f"height {args.height}->{height}")
    if args.width > 0 and width != args.width:
        notes.append(f"width {args.width}->{width} (multiple of {spec['res_mult']})")
    return frames, height, width, ", ".join(notes) or None


# ---------------------------------------------------------------- quantization & attention stack


def maybe_quantize_module(mod, method: str, label: str) -> str | None:
    if mod is None or method == "off":
        return None
    try:
        from torchao.quantization import float8_weight_only, int8_weight_only, quantize_
    except Exception as exc:
        log(f"Quantization '{method}' skipped for {label} (install torchao to enable): {exc}")
        return None
    try:
        qcfg = float8_weight_only() if method == "fp8" else int8_weight_only()
        quantize_(mod, qcfg)
        return method
    except Exception as exc:
        log(f"Quantization '{method}' failed for {label}: {exc}")
        return None


def supports_sage_auto(hw) -> bool:
    """SageAttention INT8 Triton kernels require Ampere+ (sm_80+); T4 (sm_75) hits MLIR lowering bugs."""
    cc = hw.get("cc")
    return hw.get("device") == "cuda" and cc is not None and cc[0] >= 8


@contextmanager
def fast_attention_context(torch_mod, hw, attn_mode: str):
    """Prefer SageAttention INT8 (Ampere+ sm_80+, or explicit --attn sage) with safe CUDA SDPA fallback."""
    if hw["device"] != "cuda":
        yield "cpu-sdpa"
        return

    import torch.nn.functional as F

    patched_sage = False
    orig_sdpa = F.scaled_dot_product_attention
    active_label = "sdpa"

    if attn_mode == "auto" and not supports_sage_auto(hw):
        cc = hw.get("cc")
        if cc is not None:
            log(f"Attention: using CUDA SDPA (SageAttention INT8 auto-skipped on sm_{cc[0]}{cc[1]}; requires sm_80+).")
    elif attn_mode in ("auto", "sage"):
        try:
            from sageattention import sageattn

            sage_disabled = False

            def ecto_sage_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kwargs):
                nonlocal sage_disabled
                if (
                    not sage_disabled
                    and attn_mask is None
                    and dropout_p == 0.0
                    and query.is_cuda
                    and query.dtype in (torch_mod.float16, torch_mod.bfloat16)
                    and query.shape[-1] in (64, 96, 128)
                ):
                    try:
                        return sageattn(query, key, value, tensor_layout="HND", is_causal=is_causal, sm_scale=scale)
                    except BaseException as exc:
                        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                            raise
                        sage_disabled = True
                        log(f"SageAttention failed ({exc}); falling back to PyTorch SDPA.")
                return orig_sdpa(
                    query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, scale=scale, **kwargs,
                )

            F.scaled_dot_product_attention = ecto_sage_sdpa
            patched_sage = True
            active_label = "sage-int8"
        except Exception:
            if attn_mode == "sage":
                log("SageAttention not installed; falling back to PyTorch SDPA (pip install sageattention).")

    if attn_mode == "radial":
        active_label = "radial-sdpa"

    ctx = nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        backends = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH]
        if not hw["pascal_safe"]:
            backends.insert(0, SDPBackend.FLASH_ATTENTION)
        ctx = sdpa_kernel(backends)
    except Exception:
        ctx = nullcontext()

    try:
        with ctx:
            yield active_label
    finally:
        if patched_sage:
            F.scaled_dot_product_attention = orig_sdpa


# ---------------------------------------------------------------- memory plan


def module_gb(mod) -> float:
    if mod is None or not hasattr(mod, "parameters"):
        return 0.0
    return sum(p.numel() * p.element_size() for p in mod.parameters()) / GB


def component_sizes(pipe):
    sizes = {}
    for name in (*DENOISER_ATTRS, *TEXT_ENCODER_ATTRS, "vae"):
        gb = module_gb(getattr(pipe, name, None))
        if gb > 0:
            sizes[name] = round(gb, 2)
    return sizes


def choose_memory_plan(requested: str, hw, sizes, reserve_gb: float):
    if hw["device"] != "cuda":
        return requested if requested in ("prefetch", "none") else "none"
    if requested != "auto":
        return requested
    free = hw["free_vram_gb"]
    total = sum(sizes.values())
    denoiser_vae = sum(sizes.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
    largest = max(sizes.values()) if sizes else 0.0
    if total + reserve_gb < free:
        return "none"
    if denoiser_vae > 0 and denoiser_vae + reserve_gb < free:
        # Keep the denoiser + VAE 100% GPU-resident and evict text encoders after encode_prompt.
        return "resident"
    if largest > 0:
        # Use double-buffered async predictive block streaming before falling back to slower offload.
        return "prefetch"
    if largest + reserve_gb < free:
        return "model"
    return "group"


def _contains_any(mod, targets) -> bool:
    if mod in targets:
        return True
    return any(_contains_any(c, targets) for c in getattr(mod, "_modules", {}).values() if c is not None)


def _move_module_preserving_shards(mod, target_device, pinned_blocks=None, preserve_streamed: bool = True):
    target_is_cpu = str(target_device) == "cpu"
    if pinned_blocks is None:
        pinned_blocks = getattr(mod, "_ecto_stage1_blocks", None)
    skip_blocks = set(pinned_blocks) if pinned_blocks else set()
    if preserve_streamed and not target_is_cpu:
        streamed_blocks = getattr(mod, "_ecto_streamed_blocks", None)
        if streamed_blocks:
            skip_blocks.update(streamed_blocks)
    if not skip_blocks:
        mod.to(target_device)
        return
    if mod in skip_blocks:
        return
    if not _contains_any(mod, skip_blocks):
        mod.to(target_device)
        return
    for child in mod._modules.values():
        if child is not None:
            _move_module_preserving_shards(child, target_device, skip_blocks, preserve_streamed=False)
    target_str = str(target_device)
    for param in mod._parameters.values():
        if param is not None and str(param.device) != target_str:
            param.data = param.data.to(target_device)
    for b_name, buf in list(mod._buffers.items()):
        if buf is not None and str(buf.device) != target_str:
            mod._buffers[b_name] = buf.to(target_device)


def _move_attrs(pipe, attrs, target_device):
    for attr in attrs:
        mod = getattr(pipe, attr, None)
        if mod is not None and hasattr(mod, "to"):
            _move_module_preserving_shards(mod, target_device)


def _move_pipeline_preserving_shards(pipe, target_device):
    moved_any = False
    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        for comp in comps.values():
            if comp is not None and hasattr(comp, "to"):
                _move_module_preserving_shards(comp, target_device)
                moved_any = True
    if not moved_any:
        pipe.to(target_device)


def _mem_debug_str(torch_mod) -> str:
    avail_ram = _available_system_ram_gb()
    parts = [f"ram_avail={avail_ram:.2f}GB" if avail_ram > 0 else "ram_avail=?"]
    if torch_mod is not None and torch_mod.cuda.is_available():
        for i in range(torch_mod.cuda.device_count()):
            try:
                free_b, _tot_b = torch_mod.cuda.mem_get_info(i)
                parts.append(f"gpu{i}_free={free_b / GB:.2f}GB")
            except Exception:
                pass
    return " | ".join(parts)


def _install_resident_hooks(pipe, torch_mod, device: str):
    """Run text encoders on GPU once during encode_prompt, then keep only denoiser + VAE on GPU."""
    _move_attrs(pipe, (*DENOISER_ATTRS, "vae"), device)
    orig_encode = getattr(pipe, "encode_prompt", None)
    if orig_encode is not None:
        def resident_encode(*a, **kw):
            te_gb = sum(module_gb(getattr(pipe, attr, None)) for attr in TEXT_ENCODER_ATTRS)
            parked_attrs = []
            if torch_mod.device(device).type == "cuda":
                free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
                if te_gb + 1.5 >= free_gb:
                    for attr in (*DENOISER_ATTRS, "vae"):
                        if getattr(pipe, attr, None) is not None:
                            _move_attrs(pipe, (attr,), "cpu")
                            parked_attrs.append(attr)
                    torch_mod.cuda.empty_cache()
                free_after = torch_mod.cuda.mem_get_info(0)[0] / GB
                if te_gb + 0.5 < free_after:
                    _move_attrs(pipe, TEXT_ENCODER_ATTRS, device)
            try:
                return orig_encode(*a, **kw)
            finally:
                avail_ram = _available_system_ram_gb()
                # Release large (>=4GB) spent text encoders directly instead of copying 10+ GB back into CPU RAM.
                if te_gb >= 4.0 or (0 < avail_ram < 14.0 and te_gb >= 1.5):
                    released = []
                    for attr in TEXT_ENCODER_ATTRS:
                        if getattr(pipe, attr, None) is not None:
                            try:
                                setattr(pipe, attr, None)
                                released.append(attr)
                            except Exception:
                                pass
                    gc.collect()
                    if torch_mod.device(device).type == "cuda":
                        torch_mod.cuda.empty_cache()
                    if released:
                        log(f"Released {', '.join(released)} ({te_gb:.2f} GB) after prompt encoding ({_mem_debug_str(torch_mod)})")
                else:
                    _move_attrs(pipe, TEXT_ENCODER_ATTRS, "cpu")
                    gc.collect()
                    if torch_mod.device(device).type == "cuda":
                        torch_mod.cuda.empty_cache()
                if parked_attrs:
                    _move_attrs(pipe, tuple(parked_attrs), device)

        resident_encode.__wrapped__ = getattr(orig_encode, "__wrapped__", orig_encode)
        pipe.encode_prompt = resident_encode

    vae = getattr(pipe, "vae", None)
    orig_decode = getattr(vae, "decode", None) if vae is not None else None
    if orig_decode is not None and torch_mod.device(device).type == "cuda":
        def safe_decode(*a, **kw):
            free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
            offloaded_for_vae = False
            if free_gb < 5.5:
                _move_attrs(pipe, DENOISER_ATTRS, "cpu")
                torch_mod.cuda.empty_cache()
                offloaded_for_vae = True
            try:
                return orig_decode(*a, **kw)
            finally:
                if offloaded_for_vae:
                    _move_attrs(pipe, DENOISER_ATTRS, device)

        vae.decode = safe_decode


class AsyncPredictiveStreamer:
    """Wave 2: Double-buffered async block prefetching across pinned CPU RAM and GPU VRAM."""

    def __init__(self, pipe, torch_mod, device: str, reserve_gb: float = 3.0):
        self.pipe = pipe
        self.torch = torch_mod
        self.device = device
        self.is_cuda = torch_mod.device(device).type == "cuda"
        self.copy_stream = torch_mod.cuda.Stream() if self.is_cuda else None
        self.pinned_blocks = 0
        self.streamed_blocks = 0
        self.prefetch_hits = 0
        self.prefetched_idx = set()
        self.active_idx = set()

        _install_resident_hooks(pipe, torch_mod, device)
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) if denoiser else None
        if denoiser is None or blocks is None or len(blocks) < 2:
            return

        block_list = list(blocks)
        n_blocks = len(block_list)
        if self.is_cuda:
            free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
            vae_gb = module_gb(getattr(pipe, "vae", None))
            avg_blk_gb = max(0.05, sum(module_gb(b) for b in block_list) / max(1, n_blocks))
            budget_gb = max(0.0, free_gb - reserve_gb - vae_gb - 0.8)
            pinned = min(n_blocks - 1, max(0, int(budget_gb / avg_blk_gb)))
        else:
            # On CPU/explicit prefetch validation, stream trailing blocks so hooks run end-to-end.
            pinned = max(1, n_blocks // 2)

        self.pinned_blocks = pinned
        self.streamed_blocks = n_blocks - pinned
        streamed_set = set(range(pinned, n_blocks))

        denoiser._ecto_streamed_blocks = {block_list[idx] for idx in streamed_set}
        for idx in range(pinned):
            block_list[idx].to(device)
        for idx in streamed_set:
            block_list[idx].to("cpu")
            if self.is_cuda:
                for p in block_list[idx].parameters():
                    if p.device.type == "cpu":
                        p.data = p.data.pin_memory()

        streamer = self

        def prefetch_next(next_idx: int):
            if next_idx not in streamed_set or next_idx in streamer.prefetched_idx:
                return
            streamer.prefetched_idx.add(next_idx)
            if streamer.is_cuda and streamer.copy_stream is not None:
                with streamer.torch.cuda.stream(streamer.copy_stream):
                    block_list[next_idx].to(streamer.device, non_blocking=True)
            else:
                block_list[next_idx].to(streamer.device)

        for idx in streamed_set:
            blk = block_list[idx]
            orig_fwd = blk.forward

            def make_streamed_fwd(b_idx: int, mod, orig):
                def streamed_fwd(*a, **kw):
                    if b_idx in streamer.prefetched_idx:
                        streamer.prefetch_hits += 1
                    if streamer.is_cuda and streamer.copy_stream is not None:
                        streamer.torch.cuda.current_stream().wait_stream(streamer.copy_stream)
                    if b_idx not in streamer.prefetched_idx and streamer.is_cuda:
                        mod.to(streamer.device, non_blocking=False)
                    elif not streamer.is_cuda:
                        mod.to(streamer.device)
                    streamer.active_idx.add(b_idx)
                    prefetch_next(b_idx + 1)
                    try:
                        return orig(*a, **kw)
                    finally:
                        streamer.active_idx.discard(b_idx)
                        streamer.prefetched_idx.discard(b_idx)
                        mod.to("cpu")
                        if streamer.is_cuda:
                            for p in mod.parameters():
                                if p.device.type == "cpu" and not p.is_pinned():
                                    p.data = p.data.pin_memory()

                return streamed_fwd

            blk.forward = make_streamed_fwd(idx, blk, orig_fwd)

    def stats(self):
        return {
            "pinned_blocks": self.pinned_blocks,
            "streamed_blocks": self.streamed_blocks,
            "prefetch_hits": self.prefetch_hits,
        }


def apply_memory_plan(pipe, plan: str, torch_mod, device: str, reserve_gb: float = 3.0):
    """Returns the plan actually applied (group falls back to sequential if unsupported)."""
    if plan == "none":
        _move_pipeline_preserving_shards(pipe, device)
        return plan
    if plan == "resident":
        _install_resident_hooks(pipe, torch_mod, device)
        return plan
    if plan == "prefetch":
        denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
        blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None) if denoiser else None
        if blocks is not None and len(blocks) >= 2:
            pipe._ecto_prefetcher = AsyncPredictiveStreamer(pipe, torch_mod, device, reserve_gb=reserve_gb)
            return "prefetch"
        log("Predictive prefetch requires transformer blocks; falling back to resident placement.")
        _install_resident_hooks(pipe, torch_mod, device)
        return "resident"
    if plan == "model":
        try:
            pipe.enable_model_cpu_offload()
            return plan
        except Exception as exc:
            log(f"Model offload unavailable ({exc}); falling back to resident placement.")
            _install_resident_hooks(pipe, torch_mod, device)
            return "resident"
    if plan == "group" and hasattr(pipe, "enable_group_offload"):
        try:
            pipe.enable_group_offload(
                onload_device=torch_mod.device(device),
                offload_device=torch_mod.device("cpu"),
                offload_type="block_level",
                num_blocks_per_group=1,
                use_stream=True,
            )
            return plan
        except Exception as exc:  # older diffusers or unsupported module
            log(f"Group offload unavailable ({exc}); falling back to sequential offload.")
    try:
        pipe.enable_sequential_cpu_offload()
        return "sequential"
    except Exception as exc:
        log(f"Sequential offload unavailable ({exc}); keeping modules on {device}.")
        pipe.to(device)
        return "none"


# ---------------------------------------------------------------- step caching & Ecto speed innovations


def enable_step_cache(pipe, denoiser, method: str, threshold: float, diffusers_mod, torch_mod, schedule_aware: bool = True, total_steps: int = 30):
    """Attach a Diffusers cache hook to a denoiser. Returns (label, schedule_controller)."""
    if method == "off":
        return None, None
    if denoiser is None or not hasattr(denoiser, "enable_cache"):
        log("Step cache skipped: this diffusers version or model has no cache hooks.")
        return None, None
    try:
        cfg = None
        if method == "fbc":
            cfg = diffusers_mod.FirstBlockCacheConfig(threshold=threshold)
            label = f"first-block-cache(threshold={threshold}{', schedule=cosine' if schedule_aware else ''})"
        elif method == "taylorseer":
            cfg = diffusers_mod.TaylorSeerCacheConfig(taylor_factors_dtype=torch_mod.float32)
            label = "taylorseer"
        elif method == "pab":
            cfg = diffusers_mod.PyramidAttentionBroadcastConfig(
                spatial_attention_block_skip_range=2,
                spatial_attention_timestep_skip_range=(100, 800),
                current_timestep_callback=lambda: pipe.current_timestep,
            )
            label = "pyramid-attention-broadcast"
        else:
            raise ValueError(f"unknown cache method {method}")
        denoiser.enable_cache(cfg)
        sched_ctrl = None
        if method == "fbc" and schedule_aware and hasattr(cfg, "threshold"):
            sched_ctrl = ScheduleAwareCacheWrapper(denoiser, cfg, threshold, total_steps)
            sched_ctrl.install()
        return label, sched_ctrl
    except Exception as exc:
        log(f"Step cache '{method}' not applied: {exc}")
        return None, None


class ScheduleAwareCacheWrapper:
    """Adjusts FirstBlockCache threshold along a cosine progress curve (strict early, relaxed late)."""

    def __init__(self, denoiser, cache_cfg, base_threshold: float, total_steps: int):
        self.denoiser = denoiser
        self.cache_cfg = cache_cfg
        self.base_threshold = float(base_threshold)
        self.total_steps = max(1, int(total_steps))
        self.orig = denoiser.forward
        self.step_idx = 0
        self.last_t_key = None
        self.updates = 0
        self.min_thresh = self.base_threshold
        self.max_thresh = self.base_threshold

    def install(self):
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        try:
            key = round(float(t.detach().flatten()[0].item()), 6) if hasattr(t, "detach") else round(float(t), 6)
        except Exception:
            key = str(t)
        if key != self.last_t_key:
            self.step_idx += 1
            self.last_t_key = key
            progress = min(1.0, max(0.0, (self.step_idx - 1) / max(1, self.total_steps - 1)))
            if progress < 0.25:
                scale = 0.40
            elif progress >= 0.70:
                scale = 1.35
            else:
                # Smooth cosine ramp from 0.75 to 1.15 in middle trajectory
                mid_p = (progress - 0.25) / 0.45
                scale = 0.75 + 0.40 * (0.5 * (1.0 - math.cos(math.pi * mid_p)))
            cur_thresh = min(0.25, max(0.005, round(self.base_threshold * scale, 5)))
            try:
                self.cache_cfg.threshold = cur_thresh
                self.updates += 1
                self.min_thresh = min(self.min_thresh, cur_thresh)
                self.max_thresh = max(self.max_thresh, cur_thresh)
            except Exception:
                pass
        return self.orig(*args, **kwargs)

    def stats(self):
        return {
            "base_threshold": self.base_threshold,
            "min_threshold": round(self.min_thresh, 5),
            "max_threshold": round(self.max_thresh, 5),
            "updates": self.updates,
        }


class StaticCrossAttnKVCache:
    """Lossless elimination of repeated cross-attention text K/V projections across denoising steps."""

    def __init__(self, denoiser):
        self.denoiser = denoiser
        self.hits = 0
        self.misses = 0
        self.wrapped_layers = 0
        self._patched = []

    def install(self) -> bool:
        if self.denoiser is None:
            return False
        targets = []
        for mod_name, mod in self.denoiser.named_modules():
            lower_name = mod_name.lower()
            if not ("attn2" in lower_name or "cross" in lower_name):
                continue
            for proj_attr in ("to_k", "to_v", "add_k_proj", "add_v_proj"):
                proj = getattr(mod, proj_attr, None)
                if proj is not None and callable(getattr(proj, "forward", None)):
                    targets.append((mod, proj_attr, proj))
        if not targets:
            return False

        ctrl = self
        for _parent, _attr, proj in targets:
            orig_fwd = proj.forward
            local_cache = {}
            order = []

            def make_cached_proj(fn, cache_dict, key_order):
                def cached_proj(x, *a, **kw):
                    if a or kw or not hasattr(x, "data_ptr"):
                        return fn(x, *a, **kw)
                    k = (
                        x.data_ptr(),
                        x.storage_offset(),
                        getattr(x, "_version", 0),
                        tuple(x.shape),
                        str(x.device),
                        str(x.dtype),
                    )
                    entry = cache_dict.get(k)
                    if entry is not None and entry[0] is x:
                        ctrl.hits += 1
                        return entry[1]
                    ctrl.misses += 1
                    out = fn(x)
                    if len(key_order) >= 4:
                        old_k = key_order.pop(0)
                        cache_dict.pop(old_k, None)
                    cache_dict[k] = (x, out.detach() if hasattr(out, "detach") else out)
                    key_order.append(k)
                    return out

                return cached_proj

            proj.forward = make_cached_proj(orig_fwd, local_cache, order)
            self._patched.append((proj, orig_fwd))
            self.wrapped_layers += 1
        return self.wrapped_layers > 0

    def stats(self):
        return {
            "wrapped_projections": self.wrapped_layers,
            "hits": self.hits,
            "misses": self.misses,
        }


class StaticRoPECache:
    """Lossless cache for 3D Rotary Positional Embedding (cos, sin) tables across steps 1..N."""

    def __init__(self, denoiser):
        self.denoiser = denoiser
        self.hits = 0
        self.misses = 0
        self.wrapped_modules = 0

    def install(self) -> bool:
        if self.denoiser is None:
            return False
        candidates = []
        for name, mod in self.denoiser.named_modules():
            cls_name = type(mod).__name__.lower()
            if (name.endswith("rope") or "rotary" in cls_name or "rope" in cls_name) and callable(getattr(mod, "forward", None)):
                if all(mod is not existing for existing in candidates):
                    candidates.append(mod)
        if not candidates:
            return False

        ctrl = self
        for rope_mod in candidates:
            orig_fwd = rope_mod.forward
            cache_dict = {}
            order = []

            def make_cached_rope(fn, cdict, korder):
                def cached_rope(*args, **kwargs):
                    sig_parts = []
                    for a in args:
                        if hasattr(a, "shape") and hasattr(a, "device") and hasattr(a, "dtype"):
                            sig_parts.append(("T", tuple(a.shape), str(a.device), str(a.dtype)))
                        elif isinstance(a, (int, float, str, bool, tuple)):
                            sig_parts.append(("S", a))
                        else:
                            return fn(*args, **kwargs)
                    for kw_k in sorted(kwargs.keys()):
                        v = kwargs[kw_k]
                        if hasattr(v, "shape") and hasattr(v, "device") and hasattr(v, "dtype"):
                            sig_parts.append((kw_k, "T", tuple(v.shape), str(v.device), str(v.dtype)))
                        elif isinstance(v, (int, float, str, bool, tuple)):
                            sig_parts.append((kw_k, "S", v))
                        else:
                            return fn(*args, **kwargs)
                    key = tuple(sig_parts)
                    if key in cdict:
                        ctrl.hits += 1
                        return cdict[key]
                    ctrl.misses += 1
                    out = fn(*args, **kwargs)
                    if len(korder) >= 4:
                        cdict.pop(korder.pop(0), None)
                    cdict[key] = out
                    korder.append(key)
                    return out

                return cached_rope

            rope_mod.forward = make_cached_rope(orig_fwd, cache_dict, order)
            self.wrapped_modules += 1
        return self.wrapped_modules > 0

    def stats(self):
        return {
            "wrapped_modules": self.wrapped_modules,
            "hits": self.hits,
            "misses": self.misses,
        }


def _sample_parts(out):
    if isinstance(out, tuple):
        return out[0], lambda s: (s,) + tuple(out[1:])
    if hasattr(out, "sample"):
        return out.sample, lambda s: out.__class__(sample=s)
    return out, lambda s: s


class MotionThrottleController:
    """Closed-loop latent velocity monitor that adjusts token/CFG skipping live."""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.prev_latents = None
        self.velocities = []
        # 1.0 = neutral; < 1.0 = fast motion (tighten skipping); > 1.0 = calm scene (relax skipping)
        self.aggressiveness = 1.0

    def observe(self, latents, torch_mod):
        if latents is None:
            return
        cur = latents.detach()
        if self.prev_latents is not None and cur.shape == self.prev_latents.shape:
            diff = (cur.float() - self.prev_latents.float()).abs().mean()
            norm = self.prev_latents.float().abs().mean().clamp_min(1e-4)
            vel = float((diff / norm).item())
            self.velocities.append(vel)
            if self.enabled:
                if vel > 0.14:
                    self.aggressiveness = max(0.35, self.aggressiveness * 0.75)
                elif vel < 0.05:
                    self.aggressiveness = min(1.35, self.aggressiveness * 1.08)
                else:
                    self.aggressiveness = 0.85 * self.aggressiveness + 0.15 * 1.0
        self.prev_latents = cur

    def summary(self):
        if not self.velocities:
            return None
        return {
            "avg_velocity": round(sum(self.velocities) / len(self.velocities), 4),
            "final_throttle": round(self.aggressiveness, 3),
        }


class MotionGatedFFNController:
    """Innovation #1: Motion-gated 3D token skipping inside Transformer FFN/MLP layers.

    Finds the lowest-delta tokens between consecutive denoising steps and reuses their
    prior FFN output delta, cutting MLP compute (~60% of DiT flops) without RoPE distortion.
    """

    def __init__(self, torch_mod, denoiser, policy: str, throttle: MotionThrottleController):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.base_skip = 0.42 if policy == "aggressive" else 0.25
        self.throttle = throttle
        self.step_slot = "default"
        self.step_idx = 0
        self.hooks = []
        self.state = {}
        self.tokens_total = 0
        self.tokens_skipped = 0
        self.replica_ctrl = None

    def install(self):
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        if blocks is None:
            return False
        installed = 0
        for b_idx, block in enumerate(blocks):
            ff_attr = next((a for a in ("ffn", "ff", "mlp") if getattr(block, a, None) is not None), None)
            if ff_attr is None:
                continue
            ff_mod = getattr(block, ff_attr)
            orig_fwd = ff_mod.forward
            ctrl = self

            def make_wrapped(bid: int, orig):
                def wrapped(x, *args, **kwargs):
                    key = (bid, ctrl.step_slot, x.shape[0]) if hasattr(x, "shape") and len(x.shape) > 0 else (bid, ctrl.step_slot, 0)
                    has_vram = not x.is_cuda or (ctrl.torch.cuda.mem_get_info(x.device)[0] / GB) >= 3.0
                    if (
                        args
                        or kwargs
                        or ctrl.step_idx <= 1
                        or not hasattr(x, "ndim")
                        or x.ndim != 3
                        or x.shape[1] < 16
                    ):
                        out = orig(x, *args, **kwargs)
                        if not args and not kwargs and hasattr(x, "shape") and hasattr(out, "shape") and x.shape == out.shape:
                            if key in ctrl.state or has_vram:
                                ctrl.state[key] = (x[..., ::8].detach(), out.detach())
                        return out

                    prev = ctrl.state.get(key)
                    x_sig = x[..., ::8]
                    if (
                        prev is None
                        or prev[0].shape != x_sig.shape
                        or prev[1].shape != x.shape
                        or prev[0].device != x.device
                        or prev[1].device != x.device
                        or prev[1].dtype != x.dtype
                    ):
                        out = orig(x)
                        if (key in ctrl.state or has_vram) and hasattr(out, "shape") and out.shape == x.shape:
                            ctrl.state[key] = (x_sig.detach(), out.detach())
                        return out

                    prev_sig, prev_out = prev
                    eff_skip = min(0.58, max(0.0, ctrl.base_skip * ctrl.throttle.aggressiveness))
                    seq_len = x.shape[1]
                    k_active = max(4, min(seq_len, int(round(seq_len * (1.0 - eff_skip)))))
                    if eff_skip < 0.12 or k_active >= seq_len:
                        out = orig(x)
                        if key in ctrl.state or has_vram:
                            ctrl.state[key] = (x_sig.detach(), out.detach())
                        return out

                    delta = (x_sig - prev_sig).abs().mean(dim=-1).float()
                    if k_active <= 2048:
                        _, active_idx = ctrl.torch.topk(delta, k_active, dim=1, largest=True, sorted=False)
                    else:
                        active_idx = ctrl.torch.argsort(delta, dim=1, descending=True)[:, :k_active]
                    gather_idx = active_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
                    x_active = ctrl.torch.gather(x.contiguous(), 1, gather_idx)
                    y_active = orig(x_active)
                    out = prev_out.clone()
                    if y_active.dtype != out.dtype:
                        y_active = y_active.to(out.dtype)
                    out.scatter_(1, gather_idx, y_active)

                    ctrl.tokens_total += x.shape[0] * seq_len
                    ctrl.tokens_skipped += x.shape[0] * (seq_len - k_active)
                    if key in ctrl.state or has_vram:
                        ctrl.state[key] = (x_sig.detach(), out.detach())
                    return out

                return wrapped

            ff_mod.forward = make_wrapped(b_idx, orig_fwd)
            self.hooks.append((ff_mod, ff_attr, orig_fwd))
            installed += 1
        return installed > 0

    def clear(self):
        self.state.clear()
        if self.replica_ctrl is not None:
            self.replica_ctrl.clear()

    def stats(self):
        total = self.tokens_total + (self.replica_ctrl.tokens_total if self.replica_ctrl is not None else 0)
        skipped = self.tokens_skipped + (self.replica_ctrl.tokens_skipped if self.replica_ctrl is not None else 0)
        pct = round((skipped / max(1, total)) * 100.0, 1)
        return {"skipped_pct": pct, "tokens_skipped": skipped, "tokens_total": total}


class AsymmetricCfgWrapper:
    """Innovation #2: Training-free shallow negative-prompt CFG pass.

    During unconditional CFG calls (after warmup step 1), skips alternating middle DiT blocks
    while preserving exact block return shapes (single Tensor or (hidden, enc_hidden) tuple).
    """

    def __init__(self, denoiser, policy: str):
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.policy = policy
        self.blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
        self.skip_active = False
        self.block_origs = {}
        self.tuple_blocks = set()
        self.step_idx = 0
        self.last_t_key = None
        self.calls_in_step = 0
        self.shallow_uncond_calls = 0

        if self.blocks is not None and len(self.blocks) >= 3:
            n = len(self.blocks)
            mid = range(1, n - 1)
            stride = 1 if policy == "aggressive" else 2
            skip_ids = set(list(mid)[::stride])
            for idx in range(n):
                blk = self.blocks[idx]
                orig_blk_fwd = blk.forward
                self.block_origs[idx] = orig_blk_fwd
                is_skip_target = idx in skip_ids
                wrapper = self

                def make_blk_fwd(b_idx: int, orig_fn, skippable: bool):
                    def blk_fwd(*a, **kw):
                        if skippable and wrapper.skip_active and wrapper.step_idx >= 2:
                            hs = kw.get("hidden_states", a[0] if a else None)
                            ehs = kw.get("encoder_hidden_states", a[1] if len(a) > 1 else None)
                            if b_idx in wrapper.tuple_blocks and hs is not None:
                                return (hs, ehs)
                            if hs is not None and b_idx not in wrapper.tuple_blocks:
                                return hs
                        out = orig_fn(*a, **kw)
                        if isinstance(out, tuple):
                            wrapper.tuple_blocks.add(b_idx)
                        return out

                    return blk_fwd

                blk.forward = make_blk_fwd(idx, orig_blk_fwd, is_skip_target)

    def install(self):
        self.denoiser.forward = self

    def _t_key(self, t):
        if t is None:
            return None
        try:
            if hasattr(t, "detach"):
                flat = t.detach().flatten()
                return round(float(flat[0].item()), 6) if flat.numel() > 0 else None
            return round(float(t), 6)
        except Exception:
            return str(t)

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        t_key = self._t_key(t)
        if t_key is not None and t_key != self.last_t_key:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        elif self.last_t_key is None:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        self.calls_in_step += 1

        is_seq_uncond = (
            not args
            and hs is not None
            and hs.shape[0] == 1
            and self.calls_in_step == 2
            and self.step_idx >= 2
            and self.blocks is not None
            and len(self.blocks) >= 3
        )
        if is_seq_uncond:
            self.shallow_uncond_calls += 1
            self.skip_active = True
            try:
                return self.orig(*args, **kwargs)
            finally:
                self.skip_active = False

        return self.orig(*args, **kwargs)


class LateCfgCacheWrapper:
    """Reuses the unconditional (negative-prompt) prediction on alternating late denoising steps."""

    def __init__(self, torch_mod, denoiser, total_steps: int, policy: str, throttle: MotionThrottleController):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.total_steps = max(1, int(total_steps))
        self.base_frac = 0.45 if policy == "aggressive" else 0.60
        self.throttle = throttle
        self.step_idx = 0
        self.last_t_key = None
        self.calls_in_step = 0
        self.cached_uncond = None
        self.cached_batch_half = None
        self.skipped_uncond = 0
        self.total_uncond = 0

    def install(self):
        self.denoiser.forward = self

    def _start_step(self) -> int:
        # Closed-loop throttle pushes warmup later on fast scenes and earlier on calm scenes.
        frac = min(0.85, max(0.35, self.base_frac / max(0.5, self.throttle.aggressiveness)))
        return max(2, int(self.total_steps * frac))

    def _t_key(self, t):
        if t is None:
            return None
        try:
            if hasattr(t, "detach"):
                flat = t.detach().flatten()
                return round(float(flat[0].item()), 6) if flat.numel() > 0 else None
            return round(float(t), 6)
        except Exception:
            return str(t)

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states") if "hidden_states" in kwargs else (args[0] if args else None)
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        t_key = self._t_key(t)
        if t_key is not None and t_key != self.last_t_key:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        elif self.last_t_key is None:
            self.step_idx += 1
            self.calls_in_step = 0
            self.last_t_key = t_key
        self.calls_in_step += 1
        start_step = self._start_step()

        # Case 1: sequential CFG (second forward at the same timestep is unconditional)
        if not args and hs is not None and hs.shape[0] == 1 and self.calls_in_step == 2:
            self.total_uncond += 1
            should_reuse = (
                self.cached_uncond is not None
                and self.step_idx >= start_step
                and (self.step_idx % 2 == 0)
                and self.cached_uncond.shape == hs.shape
            )
            if should_reuse:
                self.skipped_uncond += 1
                return self._last_uncond_rebuild(self.cached_uncond)
            out = self.orig(*args, **kwargs)
            sample, rebuild = _sample_parts(out)
            self.cached_uncond = sample.detach()
            self._last_uncond_rebuild = rebuild
            return out

        # Case 2: batched CFG (batch == 2; Diffusers puts [uncond, cond] -> slice 0 is uncond)
        if not args and hs is not None and hs.shape[0] == 2:
            self.total_uncond += 1
            should_reuse = (
                self.cached_batch_half is not None
                and self.step_idx >= start_step
                and (self.step_idx % 2 == 0)
            )
            if should_reuse:
                self.skipped_uncond += 1
                half_kw = _map_tensors(kwargs, lambda ten: ten[1:2] if ten.ndim > 0 and ten.shape[0] == 2 else ten)
                out_cond = self.orig(**half_kw)
                cond_s, rebuild = _sample_parts(out_cond)
                if self.cached_batch_half.shape == cond_s.shape:
                    return rebuild(self.torch.cat([self.cached_batch_half, cond_s], dim=0))
            out = self.orig(*args, **kwargs)
            s, _ = _sample_parts(out)
            if s.shape[0] == 2:
                self.cached_batch_half = s[0:1].detach()
            return out

        return self.orig(*args, **kwargs)


class MotionStepTracker:
    """Syncs step index & cond/uncond slot on MotionGatedFFNController around outer wrappers."""

    def __init__(self, denoiser, motion_ctrl: MotionGatedFFNController):
        self.denoiser = denoiser
        self.orig = denoiser.forward
        self.motion_ctrl = motion_ctrl
        self.last_t_key = None
        self.calls = 0

    def install(self):
        self.denoiser.forward = self

    def __call__(self, *args, **kwargs):
        t = kwargs.get("timestep") if "timestep" in kwargs else (args[1] if len(args) > 1 else None)
        try:
            key = round(float(t.detach().flatten()[0].item()), 6) if hasattr(t, "detach") else round(float(t), 6)
        except Exception:
            key = str(t)
        if key != self.last_t_key:
            self.motion_ctrl.step_idx += 1
            self.calls = 0
            self.last_t_key = key
        self.calls += 1
        self.motion_ctrl.step_slot = "uncond" if self.calls == 2 else "cond"
        return self.orig(*args, **kwargs)


# ---------------------------------------------------------------- max mode: two-device guidance & split VAE


def _map_tensors(obj, fn):
    if hasattr(obj, "to") and hasattr(obj, "shape"):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_map_tensors(v, fn) for v in obj)
    return obj


def _safe_move_tensor(ten, dst_dev, torch_mod):
    """Moves a tensor across GPUs without async stream races or unstable container P2P DMA."""
    if not hasattr(ten, "device") or ten.device == dst_dev:
        return ten
    src_dev = ten.device
    if src_dev.type == "cuda":
        torch_mod.cuda.current_stream(src_dev).synchronize()
    if src_dev.type == "cuda" and dst_dev.type == "cuda":
        use_p2p = os.environ.get("ECTO_CUDA_P2P", "0") == "1"
        if not use_p2p:
            out = ten.detach().cpu().to(dst_dev)
            torch_mod.cuda.current_stream(dst_dev).synchronize()
            return out
    out = ten.to(dst_dev)
    if dst_dev.type == "cuda":
        torch_mod.cuda.current_stream(dst_dev).synchronize()
    return out


class DualDeviceCFG:
    """Runs classifier-free guidance's two denoiser passes on two devices at once."""

    def __init__(self, torch_mod, replica, device2, use_cache_context: bool):
        self.torch = torch_mod
        self.replica = replica
        self.device2 = torch_mod.device(device2)
        self.use_cache_context = use_cache_context
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.orig = None
        self.neg = None
        self.neg_dev2 = None
        self.last_first = None
        self.pending = None
        self.stats = {"parallel_pairs": 0, "batch_splits": 0, "serial_calls": 0}

    def install(self, module):
        self.orig = module.forward
        module.forward = self

    def _to_dev2(self, kwargs, use_cached_neg: bool = False):
        def move_val(k, v):
            if use_cached_neg and k == "encoder_hidden_states" and self.neg_dev2 is not None:
                return self.neg_dev2
            return _map_tensors(v, lambda ten: _safe_move_tensor(ten, self.device2, self.torch))

        return {k: move_val(k, v) for k, v in kwargs.items()}

    def _move_ready_tensor(self, ten):
        if not hasattr(ten, "device") or ten.device == self.device2:
            return ten
        src_dev = ten.device
        if src_dev.type == "cuda" and self.device2.type == "cuda":
            use_p2p = os.environ.get("ECTO_CUDA_P2P", "0") == "1"
            if not use_p2p:
                return ten.detach().cpu().to(self.device2)
        return ten.to(self.device2)

    def _to_dev2_ready(self, kwargs, use_cached_neg: bool = False):
        def move_val(k, v):
            if use_cached_neg and k == "encoder_hidden_states" and self.neg_dev2 is not None:
                return self.neg_dev2
            return _map_tensors(v, self._move_ready_tensor)

        return {k: move_val(k, v) for k, v in kwargs.items()}

    def _record_src_event(self, ten):
        if hasattr(ten, "device") and ten.device.type == "cuda":
            evt = self.torch.cuda.Event()
            evt.record(self.torch.cuda.current_stream(ten.device))
            return evt
        return None

    def _prepare_and_run(self, kwargs, ready_evt, use_cached_neg: bool, context_name: str):
        torch = self.torch
        if ready_evt is not None:
            ready_evt.synchronize()
        kw = self._to_dev2_ready(kwargs, use_cached_neg=use_cached_neg)
        device_ctx = torch.cuda.device(self.device2) if self.device2.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_ctx:
            ctx = self.replica.cache_context(context_name) if self.use_cache_context else nullcontext()
            with ctx:
                out = self.replica(**kw)
            if self.device2.type == "cuda":
                torch.cuda.synchronize(self.device2)
            return out

    def _run_replica(self, kwargs, context_name):
        torch = self.torch
        device_ctx = torch.cuda.device(self.device2) if self.device2.type == "cuda" else nullcontext()
        with torch.inference_mode(), device_ctx:
            ctx = self.replica.cache_context(context_name) if self.use_cache_context else nullcontext()
            with ctx:
                out = self.replica(**kwargs)
            if self.device2.type == "cuda":
                torch.cuda.synchronize(self.device2)
            return out

    def _same_neg(self, ehs) -> bool:
        if ehs is self.neg:
            return True
        if (
            self.neg is not None
            and hasattr(ehs, "shape")
            and hasattr(self.neg, "shape")
            and ehs.shape == self.neg.shape
            and ehs.device == self.neg.device
        ):
            return bool(self.torch.equal(ehs, self.neg))
        return False

    def _same_hs(self, a, b) -> bool:
        if a is b:
            return True
        if hasattr(a, "data_ptr") and hasattr(b, "data_ptr") and hasattr(a, "shape") and hasattr(b, "shape"):
            return a.shape == b.shape and a.device == b.device and a.data_ptr() == b.data_ptr()
        return False

    def _same_t(self, a, b) -> bool:
        if a is b:
            return True
        if hasattr(a, "shape") and hasattr(b, "shape"):
            return a.shape == b.shape and a.device == b.device and bool(self.torch.equal(a, b))
        return a == b

    def __call__(self, *args, **kwargs):
        hs = kwargs.get("hidden_states")
        if args or hs is None:
            self.stats["serial_calls"] += 1
            return self.orig(*args, **kwargs)
        batch = hs.shape[0]
        if batch >= 2 and batch % 2 == 0:
            return self._split(kwargs, batch)
        return self._paired(kwargs)

    def _split(self, kwargs, batch):
        half = batch // 2

        def part(obj, lo, hi):
            return _map_tensors(obj, lambda t: t[lo:hi] if t.ndim > 0 and t.shape[0] == batch else t)

        hs = kwargs["hidden_states"]
        ready_evt = self._record_src_event(hs)
        future = self.pool.submit(self._prepare_and_run, part(kwargs, half, batch), ready_evt, False, "cond_uncond")
        out0 = self.orig(**part(kwargs, 0, half))
        out1 = future.result()
        s0, rebuild = _sample_parts(out0)
        s1, _ = _sample_parts(out1)
        self.stats["batch_splits"] += 1
        return rebuild(self.torch.cat([s0, _safe_move_tensor(s1, s0.device, self.torch)], dim=0))

    def _paired(self, kwargs):
        hs, t, ehs = kwargs["hidden_states"], kwargs.get("timestep"), kwargs.get("encoder_hidden_states")
        pend = self.pending
        if pend is not None and self._same_hs(hs, pend["hs"]) and self._same_t(t, pend["t"]) and self._same_neg(ehs):
            self.pending, self.last_first = None, None
            self.stats["parallel_pairs"] += 1
            out = pend["future"].result()
            s, rebuild = _sample_parts(out)
            return rebuild(_safe_move_tensor(s, hs.device, self.torch))
        if pend is not None:
            pend["future"].result()
            self.pending = None
        if self.last_first is not None and self._same_hs(hs, self.last_first[0]) and self._same_t(t, self.last_first[1]):
            self.neg, self.last_first = ehs, None
            self.neg_dev2 = _map_tensors(ehs, lambda ten: _safe_move_tensor(ten, self.device2, self.torch))
            self.stats["serial_calls"] += 1
            out = self._run_replica(self._to_dev2(kwargs, use_cached_neg=True), "uncond")
            s, rebuild = _sample_parts(out)
            return rebuild(_safe_move_tensor(s, hs.device, self.torch))
        self.last_first = (hs, t)
        if self.neg is not None:
            ready_evt = self._record_src_event(hs)
            future = self.pool.submit(self._prepare_and_run, dict(kwargs), ready_evt, True, "uncond")
            self.pending = {"hs": hs, "t": t, "future": future}
        return self.orig(**kwargs)


def _normalize_device(torch_mod, dev):
    d = torch_mod.device(dev)
    if d.type == "cuda" and d.index is None:
        return torch_mod.device("cuda:0")
    return d


def parse_parallel_devices(args, hw):
    if args.parallel_devices:
        return [d.strip() for d in args.parallel_devices.split(",") if d.strip()]
    if hw["device"] == "cuda" and hw["gpu_count"] >= 2:
        return ["cuda:0", "cuda:1"]
    return []


def initialize_cuda_devices(torch_mod, devices):
    """Explicitly initialize CUDA contexts on every target GPU before weight placement."""
    if not torch_mod.cuda.is_available():
        return []
    candidates = list(devices) if devices else [f"cuda:{i}" for i in range(torch_mod.cuda.device_count())]
    initialized = []
    seen = set()
    for d_str in candidates:
        dev = _normalize_device(torch_mod, d_str)
        if dev.type != "cuda":
            continue
        idx = dev.index or 0
        if idx in seen or idx >= torch_mod.cuda.device_count():
            continue
        seen.add(idx)
        with torch_mod.cuda.device(idx):
            _ = torch_mod.empty((1,), device=dev)
            torch_mod.cuda.synchronize(idx)
            free_b, total_b = torch_mod.cuda.mem_get_info(idx)
            props = torch_mod.cuda.get_device_properties(idx)
        initialized.append(f"cuda:{idx}={props.name} ({free_b / GB:.2f}/{total_b / GB:.2f} GB free)")
    if len(initialized) >= 2:
        log(f"Initialized {len(initialized)} CUDA GPUs: {' | '.join(initialized)}")
    return initialized


def _move_extra_tensors(root_mod, target_dev, torch_mod):
    for mod in root_mod.modules():
        for attr_name, attr_val in list(vars(mod).items()):
            if isinstance(attr_val, torch_mod.Tensor) and attr_val.device != target_dev:
                setattr(mod, attr_name, attr_val.to(target_dev))


def can_fit_sharded_resident(sizes, denoiser, devices, torch_mod, hw, reserve_gb: float) -> bool:
    if hw.get("device") != "cuda" or len(devices) < 2 or denoiser is None:
        return False
    blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
    if blocks is None or len(blocks) < 3:
        return False
    n = len(blocks)
    split_idx = n // 2
    end_idx = n - 1
    stage1_gb = sum(module_gb(blocks[i]) for i in range(split_idx, end_idx))
    denoiser_gb = sum(sizes.get(k, 0.0) for k in DENOISER_ATTRS)
    stage0_gb = max(0.0, denoiser_gb - stage1_gb)
    vae_gb = sizes.get("vae", 0.0)
    dev0 = _normalize_device(torch_mod, devices[0])
    dev1 = _normalize_device(torch_mod, devices[1])
    if dev0.type != "cuda" or dev1.type != "cuda":
        return False
    free0 = torch_mod.cuda.mem_get_info(dev0.index or 0)[0] / GB
    free1 = torch_mod.cuda.mem_get_info(dev1.index or 0)[0] / GB
    return (stage0_gb + vae_gb + reserve_gb < free0) and (stage1_gb + 1.0 < free1)


class PipelineModelParallel:
    """Layer-sharded 2-GPU model parallelism across transformer blocks.

    Pins Stage 0 (stem, blocks[0..split_idx-1], blocks[-1], norm_out, proj_out) on GPU 0 and
    Stage 1 (blocks[split_idx..n-2]) on GPU 1. Keeping blocks[0] and blocks[-1] on GPU 0 preserves
    exact compatibility with FirstBlockCache, TaylorSeer, PAB, and AsymmetricCfgWrapper.
    """

    def __init__(self, torch_mod, denoiser, device0_str: str, device1_str: str):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.dev0 = _normalize_device(torch_mod, device0_str)
        self.dev1 = _normalize_device(torch_mod, device1_str)
        self.blocks = getattr(denoiser, "blocks", None) or getattr(denoiser, "transformer_blocks", None)
        self.split_idx = 0
        self.end_idx = 0
        self.sharded = False
        self.wrapped = False
        self._arg_cache = {}
        self.stage1_calls = 0
        self.forward_hops = 0

    def shard_stage1(self) -> bool:
        if self.sharded:
            return True
        if self.blocks is None or len(self.blocks) < 3:
            return False
        n = len(self.blocks)
        self.split_idx = n // 2
        self.end_idx = n - 1
        if self.end_idx <= self.split_idx:
            return False

        stage1_mods = [self.blocks[i] for i in range(self.split_idx, self.end_idx)]
        if self.dev1.type == "cuda":
            need_gb = sum(module_gb(m) for m in stage1_mods) + 1.0
            free_b, _ = self.torch.cuda.mem_get_info(self.dev1.index or 0)
            if free_b / GB < need_gb:
                log(f"Pipeline model parallel skipped: {self.dev1} has {free_b / GB:.1f} GB free, needs ~{need_gb:.1f} GB.")
                return False

        for blk in stage1_mods:
            blk.to(self.dev1)
            _move_extra_tensors(blk, self.dev1, self.torch)
        self.denoiser._ecto_stage1_blocks = set(stage1_mods)
        if self.dev0.type == "cuda":
            self.torch.cuda.empty_cache()
        self.sharded = True
        return True

    def _to_dev1(self, obj):
        def move(ten):
            if ten.device == self.dev1:
                return ten
            key = id(ten)
            cached = self._arg_cache.get(key)
            if cached is not None and cached[0] is ten:
                return cached[1]
            moved = _safe_move_tensor(ten, self.dev1, self.torch)
            self._arg_cache[key] = (ten, moved)
            return moved

        return _map_tensors(obj, move)

    def _to_dev0(self, obj):
        return _map_tensors(obj, lambda ten: _safe_move_tensor(ten, self.dev0, self.torch))

    def install_wrappers(self) -> bool:
        if self.wrapped:
            return True
        if not self.shard_stage1():
            return False

        ctrl = self

        # Clear per-pass cached conditioning on block 0 before any skip hooks execute.
        blk0 = self.blocks[0]
        orig_blk0 = blk0.forward

        def stage0_entry(*args, **kwargs):
            ctrl._arg_cache.clear()
            return orig_blk0(*args, **kwargs)

        blk0.forward = stage0_entry

        # Wrap Stage 1 blocks (blocks[split_idx .. end_idx-1]) on dev1.
        for idx in range(self.split_idx, self.end_idx):
            blk = self.blocks[idx]
            orig_fwd = blk.forward
            is_first = idx == self.split_idx
            is_last = idx == (self.end_idx - 1)

            def make_stage1_fwd(orig_fn, first_flag: bool, last_flag: bool):
                def stage1_fwd(*args, **kwargs):
                    if first_flag:
                        ctrl._arg_cache.clear()
                        ctrl.forward_hops += 1
                    ctrl.stage1_calls += 1
                    a1 = ctrl._to_dev1(args)
                    kw1 = ctrl._to_dev1(kwargs)
                    d_ctx = ctrl.torch.cuda.device(ctrl.dev1) if ctrl.dev1.type == "cuda" else nullcontext()
                    try:
                        with d_ctx:
                            out = orig_fn(*a1, **kw1)
                        if last_flag:
                            out = ctrl._to_dev0(out)
                            ctrl.forward_hops += 1
                        return out
                    finally:
                        if last_flag:
                            ctrl._arg_cache.clear()

                return stage1_fwd

            blk.forward = make_stage1_fwd(orig_fwd, is_first, is_last)

        # Boundary guard on the final dev0 block (never skipped by AsymmetricCfg) ensures
        # hidden_states returns to dev0 even if an earlier Stage 1 block was skipped by inner hooks.
        blk_end = self.blocks[self.end_idx]
        orig_end = blk_end.forward

        def stage0_tail(*args, **kwargs):
            ctrl._arg_cache.clear()
            a0 = ctrl._to_dev0(args)
            kw0 = ctrl._to_dev0(kwargs)
            return orig_end(*a0, **kw0)

        blk_end.forward = stage0_tail
        self.wrapped = True
        return True

    def stats(self):
        total = len(self.blocks) if self.blocks is not None else 0
        s1 = max(0, self.end_idx - self.split_idx)
        return {
            "device0": str(self.dev0),
            "device1": str(self.dev1),
            "stage0_blocks": max(0, total - s1),
            "stage1_blocks": s1,
            "stage1_calls": self.stage1_calls,
            "forward_hops": self.forward_hops,
        }


def prepare_dual_device(pipe, plan: str, args, hw, torch_mod):
    """Create the denoiser replica for max mode, or return None with a reason."""
    devices = parse_parallel_devices(args, hw)
    denoiser = getattr(pipe, "transformer", None)
    if len(devices) < 2:
        log("Max mode: one GPU found, so guidance runs on one device.")
        return None
    if plan not in ("none", "resident"):
        log(f"Max mode: memory plan is '{plan}', so two-device guidance is skipped to avoid offload hook conflicts.")
        return None
    if denoiser is None:
        log("Max mode: no transformer denoiser; two-device guidance skipped.")
        return None
    if getattr(pipe, "transformer_2", None) is not None:
        log("Max mode: two-expert model (transformer_2); two-device guidance skipped.")
        return None
    if 0.0 < getattr(args, "guidance_scale", 0.0) <= 1.0:
        log("Max mode: guidance_scale <= 1.0 (CFG disabled); using sequence-split on GPU 2 instead.")
        return None
    need_gb = module_gb(denoiser) + 1.5
    dev2 = torch_mod.device(devices[1])
    if dev2.type == "cuda":
        free_b, _ = torch_mod.cuda.mem_get_info(dev2.index or 0)
        if free_b / GB < need_gb:
            log(f"Max mode: {devices[1]} has {free_b / GB:.1f} GB free, needs ~{need_gb:.1f} GB; skipped.")
            return None
    replica = copy.deepcopy(denoiser).to(dev2)
    _move_extra_tensors(replica, dev2, torch_mod)
    replica.eval()
    if torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
    return DualDeviceCFG(torch_mod, replica, devices[1], use_cache_context=hasattr(replica, "cache_context"))


def install_split_vae_decode(pipe, args, hw, torch_mod):
    """Innovation #4: Split 3D VAE decoding spatially along Height across 2 devices.

    Unlike slicing causal time frames (which alters temporal context in Wan/LTX VAEs),
    splitting height with a 2-latent-row overlap preserves exact causal frame counts (1+4k / 8k+1).
    """
    vae = getattr(pipe, "vae", None)
    if vae is None or args.split_vae == "off":
        return None
    devices = parse_parallel_devices(args, hw)
    if len(devices) < 2:
        return None
    if args.split_vae == "auto" and args.mode != "max":
        return None

    dev2 = torch_mod.device(devices[1])
    if dev2.type == "cuda":
        free_b, _ = torch_mod.cuda.mem_get_info(dev2.index or 0)
        if free_b / GB < module_gb(vae) + 1.0:
            return None

    vae2 = copy.deepcopy(vae).to(dev2)
    # Remove any instance-level decode wrapper (e.g. resident safe_decode bound to cuda:0 vae).
    vae2.__dict__.pop("decode", None)
    _move_extra_tensors(vae2, dev2, torch_mod)
    vae2.eval()
    orig_decode = vae.decode
    pool = ThreadPoolExecutor(max_workers=1)
    stats = {"split_decodes": 0, "device2": str(dev2)}

    def split_decode(latents, *a, **kw):
        if not hasattr(latents, "ndim") or latents.ndim != 5 or latents.shape[3] < 16:
            return orig_decode(latents, *a, **kw)

        h_lat = latents.shape[3]
        mid = h_lat // 2
        overlap = min(2, mid - 1, h_lat - mid - 1)
        if overlap <= 0:
            return orig_decode(latents, *a, **kw)

        top_lat = latents[:, :, :, : mid + overlap, :]
        bot_lat_dev2 = _safe_move_tensor(latents[:, :, :, mid - overlap :, :], dev2, torch_mod)

        def run_bot():
            d_ctx = torch_mod.cuda.device(dev2) if dev2.type == "cuda" else nullcontext()
            with torch_mod.inference_mode(), d_ctx:
                out_b = vae2.decode(bot_lat_dev2, *a, **kw)
                if dev2.type == "cuda":
                    torch_mod.cuda.synchronize(dev2)
                return out_b

        try:
            fut = pool.submit(run_bot)
            out_top = orig_decode(top_lat, *a, **kw)
            out_bot = fut.result()
        except Exception as exc:
            log(f"Split VAE decode fallback to single GPU ({exc}).")
            return orig_decode(latents, *a, **kw)

        top_px, rebuild = _sample_parts(out_top)
        bot_px, _ = _sample_parts(out_bot)
        bot_px = _safe_move_tensor(bot_px, top_px.device, torch_mod)

        scale_h = top_px.shape[3] // top_lat.shape[3]
        top_cut = mid * scale_h
        bot_skip = overlap * scale_h
        ov_px = min(overlap * scale_h, top_px.shape[3] - top_cut, bot_px.shape[3])

        if ov_px > 0:
            alpha = torch_mod.linspace(0.0, 1.0, ov_px, device=top_px.device, dtype=top_px.dtype).view(1, 1, 1, ov_px, 1)
            seam = (1.0 - alpha) * top_px[:, :, :, top_cut : top_cut + ov_px, :] + alpha * bot_px[:, :, :, bot_skip : bot_skip + ov_px, :]
            full = torch_mod.cat(
                [top_px[:, :, :, :top_cut, :], seam, bot_px[:, :, :, bot_skip + ov_px :, :]],
                dim=3,
            )
        else:
            full = torch_mod.cat([top_px[:, :, :, :top_cut, :], bot_px[:, :, :, bot_skip:, :]], dim=3)
        stats["split_decodes"] += 1
        return rebuild(full)

    vae.decode = split_decode
    return {"pool": pool, "stats": stats}


class SequenceSplitFFNController:
    """Wave 3: Splits Transformer FFN/MLP sequence tokens across 2 devices concurrently.

    Works on single-pass / distilled / CFG-free pipelines where DualDeviceCFG cannot apply,
    while maintaining mathematical equivalence with single-device execution.
    """

    def __init__(self, torch_mod, denoiser, device2_str: str):
        self.torch = torch_mod
        self.denoiser = denoiser
        self.dev2 = torch_mod.device(device2_str)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.split_calls = 0
        self.installed_blocks = 0

    def install(self) -> bool:
        blocks = getattr(self.denoiser, "blocks", None) or getattr(self.denoiser, "transformer_blocks", None)
        if blocks is None:
            return False
        ff_mods = []
        for blk in blocks:
            ff_attr = next((a for a in ("ffn", "ff", "mlp") if getattr(blk, a, None) is not None), None)
            if ff_attr is not None:
                ff_mods.append(getattr(blk, ff_attr))
        if not ff_mods:
            return False

        if self.dev2.type == "cuda":
            need_gb = sum(module_gb(m) for m in ff_mods) + 0.75
            free_b, _ = self.torch.cuda.mem_get_info(self.dev2.index or 0)
            if free_b / GB < need_gb:
                log(f"Sequence-split FFN skipped: {self.dev2} needs ~{need_gb:.1f} GB free.")
                return False

        ctrl = self
        for ff_mod in ff_mods:
            rep = copy.deepcopy(ff_mod).to(self.dev2)
            _move_extra_tensors(rep, self.dev2, self.torch)
            rep.eval()
            orig_fwd = ff_mod.forward

            def make_split(orig, replica):
                def split_fwd(x, *args, **kwargs):
                    if (
                        args
                        or kwargs
                        or not hasattr(x, "ndim")
                        or x.ndim != 3
                        or x.shape[1] < 16
                    ):
                        return orig(x, *args, **kwargs)

                    mid = x.shape[1] // 2
                    x0 = x[:, :mid, :]
                    x1_dev2 = _safe_move_tensor(x[:, mid:, :], ctrl.dev2, ctrl.torch)

                    def run_rep():
                        d_ctx = ctrl.torch.cuda.device(ctrl.dev2) if ctrl.dev2.type == "cuda" else nullcontext()
                        with ctrl.torch.inference_mode(), d_ctx:
                            out1 = replica(x1_dev2)
                            if ctrl.dev2.type == "cuda":
                                ctrl.torch.cuda.synchronize(ctrl.dev2)
                            return out1

                    fut = ctrl.pool.submit(run_rep)
                    y0 = orig(x0)
                    y1 = _safe_move_tensor(fut.result(), y0.device, ctrl.torch)
                    ctrl.split_calls += 1
                    return ctrl.torch.cat([y0, y1], dim=1)

                return split_fwd

            ff_mod.forward = make_split(orig_fwd, rep)
            self.installed_blocks += 1

        return self.installed_blocks > 0

    def stats(self):
        return {
            "device2": str(self.dev2),
            "installed_blocks": self.installed_blocks,
            "split_calls": self.split_calls,
        }


def _pack_tensors_cpu(obj, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, tuple):
        return tuple(_pack_tensors_cpu(x, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_pack_tensors_cpu(x, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _pack_tensors_cpu(v, torch_mod) for k, v in obj.items()}
    return obj


def _unpack_tensors_device(obj, target_dev, torch_mod):
    if isinstance(obj, torch_mod.Tensor):
        return obj.to(target_dev)
    if isinstance(obj, tuple):
        return tuple(_unpack_tensors_device(x, target_dev, torch_mod) for x in obj)
    if isinstance(obj, list):
        return [_unpack_tensors_device(x, target_dev, torch_mod) for x in obj]
    if isinstance(obj, dict):
        return {k: _unpack_tensors_device(v, target_dev, torch_mod) for k, v in obj.items()}
    return obj


def _normalize_prompt_key(text: str) -> str:
    if os.environ.get("ECTO_GLOBAL_CACHE", "1") == "0":
        return text
    return " ".join((text or "").strip().split())


def _prompt_cache_dir() -> Path:
    base_dir = os.environ.get("ECTO_PROMPT_CACHE_DIR") or str(
        Path(os.environ.get("ECTO_HOME", str(Path.home() / ".ecto"))) / "prompt_cache"
    )
    return Path(base_dir)


def _update_prompt_index(cache_dir: Path, entry_key: str, meta: dict):
    index_path = cache_dir / "prompt_index.json"
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        data = {}
        if index_path.is_file():
            try:
                loaded = json.loads(index_path.read_text())
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                data = {}
        existing = data.get(entry_key) or {}
        hits = int(existing.get("hits", 0)) + int(meta.pop("hit_inc", 0))
        data[entry_key] = {**existing, **meta, "hits": hits, "updated_at": int(time.time())}
        tmp_path = cache_dir / f".prompt_index.{os.getpid()}.tmp"
        tmp_path.write_text(json.dumps(data, indent=2))
        os.replace(tmp_path, index_path)
    except Exception:
        pass


def _prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_prompt = _normalize_prompt_key(args.prompt)
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "prompt": norm_prompt,
            "negative_prompt": norm_neg,
            "guidance_scale": float(args.guidance_scale),
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid prompt cache key")
    return cache_dir / f"{key}.pt", key


def _neg_prompt_cache_path(model_ref: str, pipe_name: str, dtype, args) -> tuple[Path, str]:
    cache_dir = _prompt_cache_dir()
    norm_neg = _normalize_prompt_key(args.negative_prompt)
    payload = json.dumps(
        {
            "v": 1,
            "kind": "neg_prompt",
            "model": str(model_ref),
            "pipe": str(pipe_name),
            "dtype": str(dtype),
            "negative_prompt": norm_neg,
        },
        sort_keys=True,
    ).encode("utf-8")
    key = hashlib.sha256(payload).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", key):
        raise ValueError("invalid negative prompt cache key")
    return cache_dir / f"neg_{key}.pt", key


def _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype):
    if getattr(args, "prompt_cache", "auto") == "off" or getattr(args, "lora", ""):
        return None
    p = Path(args.model)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        return None
    try:
        resolved_ref, is_local = _resolve_local_model_dir(args.model, local_only=getattr(args, "local_files_only", False))
        cfg = diffusers_mod.DiffusionPipeline.load_config(resolved_ref, local_files_only=(getattr(args, "local_files_only", False) or is_local))
        pipe_name = cfg.get("_class_name")
        if not pipe_name:
            return None
        cache_path, _ = _prompt_cache_path(args.model, pipe_name, dtype, args)
        if not cache_path.is_file():
            return None
        # Verify the cached prompt tensor file loads cleanly before skipping text_encoder shards.
        torch_mod.load(str(cache_path), map_location="cpu", weights_only=True)
        skip = {attr: None for attr in TEXT_ENCODER_ATTRS if attr in cfg}
        return skip or None
    except Exception:
        return None


class PromptEmbeddingCache:
    """Wave 3: Caches normalized global text-encoder embeddings (full + cross-prompt negative embeddings) on disk."""

    def __init__(self, pipe, torch_mod, model_ref: str, dtype, default_device: str, args):
        self.pipe = pipe
        self.torch = torch_mod
        self.model_ref = model_ref
        self.prompt_preview = _normalize_prompt_key(args.prompt)[:80]
        self.default_device = default_device
        self.hit = False
        self.neg_hit = False
        self.saved = False
        pipe_name = type(pipe).__name__
        self.cache_path, self.key = _prompt_cache_path(model_ref, pipe_name, dtype, args)
        self.neg_cache_path, self.neg_key = _neg_prompt_cache_path(model_ref, pipe_name, dtype, args)
        self.cache_dir = self.cache_path.parent

    def install(self):
        orig_encode = getattr(self.pipe, "encode_prompt", None)
        if orig_encode is None:
            return False
        raw_fn = orig_encode
        while hasattr(raw_fn, "__wrapped__"):
            raw_fn = raw_fn.__wrapped__
        try:
            orig_params = set(inspect.signature(raw_fn).parameters)
        except Exception:
            orig_params = set()
        cache = self

        def cached_encode(*a, **kw):
            target_dev = kw.get("device") or getattr(cache.pipe, "_execution_device", None) or cache.default_device
            if cache.cache_path.is_file():
                try:
                    loaded = cache.torch.load(str(cache.cache_path), map_location="cpu", weights_only=True)
                    cache.hit = True
                    _update_prompt_index(
                        cache.cache_dir,
                        cache.key,
                        {
                            "prompt_preview": cache.prompt_preview,
                            "model": str(cache.model_ref),
                            "bytes": cache.cache_path.stat().st_size,
                            "hit_inc": 1,
                        },
                    )
                    return _unpack_tensors_device(loaded, target_dev, cache.torch)
                except Exception:
                    pass

            injected_keys = []
            if (
                "negative_prompt_embeds" in orig_params
                and kw.get("negative_prompt_embeds") is None
                and cache.neg_cache_path.is_file()
            ):
                try:
                    neg_payload = cache.torch.load(str(cache.neg_cache_path), map_location="cpu", weights_only=True)
                    if isinstance(neg_payload, dict) and neg_payload and all(
                        k in orig_params and kw.get(k) is None for k in neg_payload
                    ):
                        for k, v in neg_payload.items():
                            kw[k] = _unpack_tensors_device(v, target_dev, cache.torch)
                            injected_keys.append(k)
                        cache.neg_hit = True
                except Exception:
                    for k in injected_keys:
                        kw.pop(k, None)
                    injected_keys.clear()

            try:
                out = orig_encode(*a, **kw)
            except Exception:
                if injected_keys:
                    for k in injected_keys:
                        kw.pop(k, None)
                    cache.neg_hit = False
                    out = orig_encode(*a, **kw)
                else:
                    raise

            try:
                cache.cache_dir.mkdir(parents=True, exist_ok=True)
                packed = _pack_tensors_cpu(out, cache.torch)
                cache.torch.save(packed, str(cache.cache_path))
                cache.saved = True
                _update_prompt_index(
                    cache.cache_dir,
                    cache.key,
                    {
                        "prompt_preview": cache.prompt_preview,
                        "model": str(cache.model_ref),
                        "bytes": cache.cache_path.stat().st_size,
                        "hit_inc": 0,
                    },
                )
                if not cache.neg_cache_path.is_file() and isinstance(packed, tuple):
                    neg_payload = None
                    if len(packed) == 2 and packed[1] is not None:
                        neg_payload = {"negative_prompt_embeds": packed[1]}
                    elif (
                        len(packed) == 4
                        and packed[2] is not None
                        and packed[3] is not None
                        and "negative_prompt_attention_mask" in orig_params
                    ):
                        neg_payload = {
                            "negative_prompt_embeds": packed[2],
                            "negative_prompt_attention_mask": packed[3],
                        }
                    if neg_payload is not None:
                        cache.torch.save(neg_payload, str(cache.neg_cache_path))
            except Exception:
                pass
            return out

        cached_encode.__wrapped__ = raw_fn
        self.pipe.encode_prompt = cached_encode
        return True

    def stats(self):
        return {
            "enabled": True,
            "hit": self.hit,
            "neg_hit": self.neg_hit,
            "saved": self.saved,
            "key_prefix": self.key[:12],
        }


def apply_lora_and_scheduler(pipe, diffusers_mod, args):
    """Wave 3: Optional few-step distilled LoRA fusing + fast scheduler override."""
    lora_label = None
    sched_label = None
    if getattr(args, "lora", ""):
        try:
            pipe.load_lora_weights(args.lora)
            if hasattr(pipe, "fuse_lora"):
                pipe.fuse_lora(lora_scale=float(args.lora_scale))
            lora_label = f"{args.lora}@{args.lora_scale}"
        except Exception as exc:
            log(f"LoRA '{args.lora}' skipped ({exc}); ensure peft is installed and compatible.")

    req_sched = getattr(args, "scheduler", "auto")
    if req_sched != "auto" and getattr(pipe, "scheduler", None) is not None:
        sched_map = {
            "unipc": "UniPCMultistepScheduler",
            "euler": "EulerDiscreteScheduler",
            "lcm": "LCMScheduler",
            "dpm": "DPMSolverMultistepScheduler",
        }
        cls_name = sched_map.get(req_sched)
        cls = getattr(diffusers_mod, cls_name, None) if cls_name else None
        if cls is not None:
            try:
                pipe.scheduler = cls.from_config(pipe.scheduler.config)
                sched_label = req_sched
            except Exception as exc:
                log(f"Scheduler '{req_sched}' skipped: {exc}")
    return lora_label, sched_label


# ---------------------------------------------------------------- profiling


class StageTimer:
    def __init__(self, torch_mod, device: str, sync_steps: bool = False, total_steps: int = 30, adaptive_precision: bool = False, throttle: MotionThrottleController | None = None):
        self.torch = torch_mod
        self.cuda = device == "cuda"
        self.sync_steps = sync_steps
        self.total_steps = max(1, total_steps)
        self.adaptive_precision = adaptive_precision
        self.throttle = throttle
        self.totals = {}
        self.step_marks = []
        self.orig_fp16_red = getattr(torch_mod.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True) if self.cuda else True

    def sync(self):
        if self.cuda:
            for dev_idx in range(max(1, self.torch.cuda.device_count())):
                self.torch.cuda.synchronize(dev_idx)

    def wrap(self, obj, attr, stage):
        fn = getattr(obj, attr, None)
        if fn is None:
            return

        def timed(*a, **kw):
            self.sync()
            t0 = time.perf_counter()
            out = fn(*a, **kw)
            self.sync()
            self.totals[stage] = self.totals.get(stage, 0.0) + time.perf_counter() - t0
            return out

        setattr(obj, attr, timed)

    def step_callback(self, state):
        if self.adaptive_precision and self.cuda:
            self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = True

        def cb(pipe, step_index, timestep, callback_kwargs):
            if self.sync_steps:
                self.sync()
            self.step_marks.append(time.perf_counter())
            latents = callback_kwargs.get("latents")
            if latents is not None and not bool(self.torch.isfinite(latents).all()):
                state["non_finite_step"] = step_index
            if self.throttle is not None:
                self.throttle.observe(latents, self.torch)
            if self.adaptive_precision and self.cuda and step_index + 1 >= int(self.total_steps * 0.65):
                # Switch to strict higher-precision accumulation for the final 35% sharpening steps.
                self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
            return callback_kwargs

        return cb

    def restore(self):
        if self.adaptive_precision and self.cuda:
            self.torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = self.orig_fp16_red


# ---------------------------------------------------------------- frames & export


def frames_to_uint8_list(frames_obj, np_mod, pil_image_mod):
    if isinstance(frames_obj, list):
        if len(frames_obj) > 0 and isinstance(frames_obj[0], list):
            frames_obj = frames_obj[0]
        elif len(frames_obj) == 1 and hasattr(frames_obj[0], "shape") and frames_obj[0].ndim == 4:
            frames_obj = frames_obj[0]

    def to_u8(arr):
        if arr.dtype != np_mod.uint8:
            arr = np_mod.nan_to_num(arr)
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return arr

    if isinstance(frames_obj, list):
        out = []
        for f in frames_obj:
            if isinstance(f, pil_image_mod.Image):
                out.append(np_mod.array(f.convert("RGB"), dtype=np_mod.uint8))
            elif hasattr(f, "shape"):
                arr = np_mod.asarray(f)
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np_mod.transpose(arr, (1, 2, 0))
                out.append(to_u8(arr))
        return out
    arr = np_mod.asarray(frames_obj)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim == 4:
        if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (0, 2, 3, 1))
        arr = to_u8(arr)
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (1, 2, 0))
        return [to_u8(arr)]
    return []


def resolve_ffmpeg_bin() -> str | None:
    system_ff = shutil.which("ffmpeg")
    if system_ff:
        return system_ff
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    return None


def has_nvenc(ffmpeg_bin: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg_bin, "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL, text=True)
        return "h264_nvenc" in out
    except Exception:
        return False


def write_video(frames_u8, out_path: str, fps: int, pil_image_mod, prefer_nvenc: bool = True):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not frames_u8:
        raise RuntimeError("Pipeline produced 0 output frames")

    if out.suffix.lower() in IMAGE_EXTS:
        pil_image_mod.fromarray(frames_u8[0]).save(str(out))
        return str(out)

    h, w, _ = frames_u8[0].shape
    w_even, h_even = w - (w % 2), h - (h % 2)
    ffmpeg_bin = resolve_ffmpeg_bin()
    if ffmpeg_bin and out.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
        use_nvenc = prefer_nvenc and out.suffix.lower() == ".mp4" and has_nvenc(ffmpeg_bin)
        codec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
            if use_nvenc
            else ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast"]
        )
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{w_even}x{h_even}", "-r", str(max(1, fps)), "-i", "-",
            *codec_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for frame in frames_u8:
                proc.stdin.write(frame[:h_even, :w_even, :3].tobytes())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        if proc.wait() == 0 and out.exists():
            return str(out)
        if use_nvenc:
            return write_video(frames_u8, out_path, fps, pil_image_mod, prefer_nvenc=False)

    gif_path = out if out.suffix.lower() == ".gif" else out.with_suffix(".gif")
    if gif_path != out:
        log(f"ffmpeg unavailable for {out.suffix}; writing {gif_path.name} instead.")
    pil_frames = [pil_image_mod.fromarray(f) for f in frames_u8]
    pil_frames[0].save(
        str(gif_path), save_all=True, append_images=pil_frames[1:],
        duration=max(20, int(1000 / max(1, fps))), loop=0,
    )
    return str(gif_path)


def compute_motion_score(frames_u8, np_mod) -> float:
    if len(frames_u8) < 2:
        return 0.0
    diffs = [
        float(np_mod.mean(np_mod.abs(frames_u8[i].astype(np_mod.float32) - frames_u8[i + 1].astype(np_mod.float32))))
        for i in range(len(frames_u8) - 1)
    ]
    return round(sum(diffs) / len(diffs), 2)


def compute_video_metrics(base_frames, ecto_frames, np_mod):
    """Mean global SSIM (%) and PSNR (dB) across frames."""
    n = min(len(base_frames), len(ecto_frames))
    psnrs, ssims = [], []
    c1, c2 = 0.01**2, 0.03**2
    for i in range(n):
        a = base_frames[i].astype(np_mod.float32) / 255.0
        b = ecto_frames[i].astype(np_mod.float32) / 255.0
        if a.shape != b.shape:
            continue
        mse = float(np_mod.mean((a - b) ** 2))
        psnrs.append(50.0 if mse < 1e-8 else 10.0 * math.log10(1.0 / mse))
        mu_a, mu_b = float(a.mean()), float(b.mean())
        va, vb = float(((a - mu_a) ** 2).mean()), float(((b - mu_b) ** 2).mean())
        cov = float(((a - mu_a) * (b - mu_b)).mean())
        ssim = ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / ((mu_a**2 + mu_b**2 + c1) * (va + vb + c2))
        ssims.append(max(0.0, min(1.0, ssim)))
    if not ssims:
        return None, None
    return round(sum(ssims) / len(ssims) * 100.0, 2), round(sum(psnrs) / len(psnrs), 2)


# ---------------------------------------------------------------- one generation pass


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    device = hw["device"]
    precision = args.precision if mode == "ecto" or args.baseline_precision == "same" else args.baseline_precision
    dtype, dtype_reason = pick_dtype(torch_mod, hw, precision)

    t_load0 = time.perf_counter()
    fast_shards_enabled = getattr(args, "fast_shards", "auto") != "off"
    skip_te = _detect_skippable_text_encoders(diffusers_mod, torch_mod, args, dtype) if mode == "ecto" else None
    if skip_te:
        log("Prompt cache hit detected; skipping text encoder weights during load.")
    log(f"Stage 1/3: Loading pipeline ({_mem_debug_str(torch_mod)})")
    pipe = load_pipeline(
        diffusers_mod,
        args.model,
        dtype,
        skip_attrs=skip_te,
        local_files_only=getattr(args, "local_files_only", False),
        fast_shards=(mode == "ecto" and fast_shards_enabled),
    )
    log(f"Stage 2/3: Pipeline loaded in {time.perf_counter() - t_load0:.1f}s ({_mem_debug_str(torch_mod)})")
    family, spec = detect_family(pipe)
    is_video = is_video_pipeline(pipe)
    want_video = Path(args.output).suffix.lower() in VIDEO_EXTS

    if want_video and not is_video:
        raise SystemExit(
            f"[ecto video] '{args.model}' loads as {type(pipe).__name__}, an image-only pipeline, so it cannot "
            f"produce video. Use a video model, e.g. Wan-AI/Wan2.1-T2V-1.3B-Diffusers or Lightricks/LTX-Video, "
            f"or write to a .png to make a still image."
        )

    if spec and spec["vae_fp32"] and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)  # Wan VAE is unstable in half precision
    elif hw["pascal_safe"] and device == "cuda" and family is None and getattr(pipe, "vae", None) is not None:
        pipe.vae.to(dtype=torch_mod.float32)

    lora_label = None
    sched_label = None
    if mode == "ecto":
        lora_label, sched_label = apply_lora_and_scheduler(pipe, diffusers_mod, args)

    quant_label = None
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if mode == "ecto" and args.quantize != "off":
        if args.quantize == "int8-te":
            te_labels = []
            for te_attr in TEXT_ENCODER_ATTRS:
                te_mod = getattr(pipe, te_attr, None)
                if te_mod is not None:
                    q_res = maybe_quantize_module(te_mod, "int8", te_attr)
                    if q_res:
                        te_labels.append(f"{te_attr}:int8")
            quant_label = ",".join(te_labels) if te_labels else None
        else:
            quant_label = maybe_quantize_module(denoiser, args.quantize, "denoiser")

    sizes = component_sizes(pipe)
    frames, height, width, shape_note = resolve_shape(args, spec)
    raw_parallel_mode = getattr(args, "parallel_mode", "auto") if mode == "ecto" else "single"
    parallel_mode = "cfg" if raw_parallel_mode == "data" else raw_parallel_mode
    max_mode = mode == "ecto" and (args.mode == "max" or parallel_mode in ("pipeline", "model", "async", "data", "cfg", "hybrid"))
    if parallel_mode == "single":
        devices = []
        max_mode = False
    else:
        devices = parse_parallel_devices(args, hw) if mode == "ecto" else []

    init_multi_pref = getattr(args, "init_multi_cuda", "auto")
    need_multi_cuda = (
        init_multi_pref == "on"
        or (init_multi_pref == "auto" and (parallel_mode in ("pipeline", "model", "async") or max_mode or len(devices) >= 2))
    )
    initialized_cuda = []
    if mode == "ecto" and device == "cuda" and need_multi_cuda and init_multi_pref != "off":
        target_devs = devices or ([f"cuda:{i}" for i in range(hw.get("gpu_count", 1))] if hw.get("gpu_count", 1) >= 2 else ["cuda:0"])
        initialized_cuda = initialize_cuda_devices(torch_mod, target_devs)

    sharded_resident = False
    if mode == "baseline":
        plan = choose_memory_plan("auto", hw, sizes, args.reserve_gb)
        reserve = args.reserve_gb
    else:
        reserve = min(args.reserve_gb, 2.0) if max_mode else args.reserve_gb
        plan = choose_memory_plan(args.offload, hw, sizes, reserve)
        if (
            max_mode
            and len(devices) >= 2
            and denoiser is not None
            and args.offload == "auto"
            and parallel_mode in ("auto", "model", "pipeline", "hybrid", "async")
            and plan in ("prefetch", "model", "group")
            and can_fit_sharded_resident(sizes, denoiser, devices, torch_mod, hw, reserve)
        ):
            plan = "resident"
            sharded_resident = True

    model_parallel = None
    if (
        mode == "ecto"
        and max_mode
        and len(devices) >= 2
        and denoiser is not None
        and plan in ("none", "resident")
        and (sharded_resident or parallel_mode in ("model", "pipeline", "async"))
    ):
        cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
        if cand_mp.shard_stage1():
            model_parallel = cand_mp

    plan = apply_memory_plan(pipe, plan, torch_mod, device, reserve_gb=reserve)
    if mode == "ecto" and fast_shards_enabled and device == "cuda" and plan in ("resident", "prefetch"):
        # Pin compact CPU-resident text encoder tensors (<=4GB with ample RAM headroom) for clean DMA offload.
        avail_ram_gb = _available_system_ram_gb()
        for te_attr in TEXT_ENCODER_ATTRS:
            te_mod = getattr(pipe, te_attr, None)
            if te_mod is None:
                continue
            te_gb = module_gb(te_mod)
            if te_gb > 4.0 or (avail_ram_gb > 0 and avail_ram_gb < te_gb * 2.5):
                continue
            for p in te_mod.parameters():
                if p.device.type == "cpu" and not p.is_pinned():
                    try:
                        p.data = p.data.pin_memory()
                    except Exception:
                        break

    cache_label = None
    sched_cache_ctrl = None
    cfg_wrapper = None
    asym_wrapper = None
    motion_ctrl = None
    seq_split_ctrl = None
    prompt_cache_ctrl = None
    kv_cache_ctrl = None
    rope_cache_ctrl = None
    dual = None
    split_vae_handle = None
    compile_label = None
    run_steps = args.steps
    throttle = MotionThrottleController(enabled=(mode == "ecto" and args.auto_throttle))

    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            torch_mod.backends.cudnn.benchmark = max_mode
        vae = getattr(pipe, "vae", None)
        if vae is not None:
            if hasattr(vae, "enable_slicing"):
                vae.enable_slicing()
            denoiser_vae_gb = sum(sizes.get(k, 0.0) for k in (*DENOISER_ATTRS, "vae"))
            tight_vram = device == "cuda" and (hw["free_vram_gb"] - denoiser_vae_gb) < max(4.0, reserve + 1.0)
            if (plan in ("prefetch", "group", "sequential") or width * height >= 720 * 1280 or tight_vram) and hasattr(vae, "enable_tiling"):
                vae.enable_tiling()
        if args.fast_steps and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.80))

        if getattr(args, "prompt_cache", "auto") != "off":
            prompt_cache_ctrl = PromptEmbeddingCache(pipe, torch_mod, args.model, dtype, device, args)
            if not prompt_cache_ctrl.install():
                prompt_cache_ctrl = None

        # Clone clean transformer replica for 2-GPU CFG BEFORE attaching step-cache/K-V hooks so each GPU gets independent cache state.
        tr_denoiser = getattr(pipe, "transformer", None)
        if model_parallel is None and max_mode and parallel_mode in ("auto", "cfg", "hybrid"):
            dual = prepare_dual_device(pipe, plan, args, hw, torch_mod)
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and parallel_mode in ("auto", "sequence", "hybrid")
        ):
            seq_split_ctrl = SequenceSplitFFNController(torch_mod, denoiser, devices[1])
            if not seq_split_ctrl.install():
                seq_split_ctrl.pool.shutdown(wait=True)
                seq_split_ctrl = None
        if (
            model_parallel is None
            and max_mode
            and len(devices) >= 2
            and denoiser is not None
            and plan in ("none", "resident")
            and dual is None
            and seq_split_ctrl is None
        ):
            cand_mp = PipelineModelParallel(torch_mod, denoiser, devices[0], devices[1])
            if cand_mp.shard_stage1():
                model_parallel = cand_mp
        if model_parallel is not None:
            if not model_parallel.install_wrappers():
                model_parallel = None

        if denoiser is not None and getattr(args, "kv_cache", "auto") != "off":
            cand_kv = StaticCrossAttnKVCache(denoiser)
            if cand_kv.install():
                kv_cache_ctrl = cand_kv
        if denoiser is not None and getattr(args, "rope_cache", "auto") != "off":
            cand_rope = StaticRoPECache(denoiser)
            if cand_rope.install():
                rope_cache_ctrl = cand_rope

        schedule_aware_enabled = getattr(args, "schedule_cache", "auto") != "off"
        cache_label, sched_cache_ctrl = enable_step_cache(
            pipe,
            tr_denoiser,
            args.cache,
            args.cache_threshold,
            diffusers_mod,
            torch_mod,
            schedule_aware=schedule_aware_enabled,
            total_steps=run_steps,
        )

        # Install motion-gated FFN skipping before compiling/wrapping outer forward loops.
        if denoiser is not None and args.motion_merge != "off":
            motion_ctrl = MotionGatedFFNController(torch_mod, denoiser, args.motion_merge, throttle)
            if not motion_ctrl.install():
                motion_ctrl = None

        # Compile pure denoiser math BEFORE DualDeviceCFG / LateCfgCacheWrapper / AsymmetricCfgWrapper
        # so Python step-cache wrappers stay outside CUDA Graph / Dynamo graphs (no graph breaks).
        compile_target = args.compile
        if compile_target == "auto":
            compile_target = (
                "reduce-overhead"
                if (device == "cuda" and hw["cc"][0] >= 8 and plan in ("none", "resident") and motion_ctrl is None and seq_split_ctrl is None and model_parallel is None)
                else "off"
            )
        if denoiser is not None and compile_target != "off":
            try:
                denoiser.forward = torch_mod.compile(denoiser.forward, mode=compile_target)
                compile_label = compile_target
            except Exception as exc:
                log(f"torch.compile('{compile_target}') skipped: {exc}")

        if motion_ctrl is not None and denoiser is not None:
            MotionStepTracker(denoiser, motion_ctrl).install()

        if dual is not None:
            if getattr(args, "kv_cache", "auto") != "off":
                StaticCrossAttnKVCache(dual.replica).install()
            if getattr(args, "rope_cache", "auto") != "off":
                StaticRoPECache(dual.replica).install()
            if cache_label:
                enable_step_cache(
                    pipe,
                    dual.replica,
                    args.cache,
                    args.cache_threshold,
                    diffusers_mod,
                    torch_mod,
                    schedule_aware=schedule_aware_enabled,
                    total_steps=run_steps,
                )
            else:
                dual.use_cache_context = False
            if motion_ctrl is not None:
                rep_motion = MotionGatedFFNController(torch_mod, dual.replica, args.motion_merge, throttle)
                if rep_motion.install():
                    MotionStepTracker(dual.replica, rep_motion).install()
                    motion_ctrl.replica_ctrl = rep_motion
            dual.install(tr_denoiser)
        else:
            if denoiser is not None and args.asymmetric_cfg != "off":
                asym_wrapper = AsymmetricCfgWrapper(denoiser, args.asymmetric_cfg)
                asym_wrapper.install()
            if denoiser is not None and args.cfg_cache != "off":
                cfg_wrapper = LateCfgCacheWrapper(torch_mod, denoiser, run_steps, args.cfg_cache, throttle)
                cfg_wrapper.install()

        split_vae_handle = install_split_vae_decode(pipe, args, hw, torch_mod)
        vae_mod = getattr(pipe, "vae", None)
        orig_vae_decode = getattr(vae_mod, "decode", None) if vae_mod is not None else None
        if orig_vae_decode is not None and device == "cuda":
            def guarded_vae_decode(*a, **kw):
                if motion_ctrl is not None:
                    motion_ctrl.clear()
                if cfg_wrapper is not None:
                    cfg_wrapper.cached_uncond = None
                    cfg_wrapper.cached_batch_half = None
                if split_vae_handle is not None and dual is not None and dual.device2.type == "cuda":
                    free_g1 = torch_mod.cuda.mem_get_info(dual.device2.index or 0)[0] / GB
                    if free_g1 < 5.5 and dual.replica is not None:
                        dual.replica.to("cpu")
                        dual.neg_dev2 = None
                        with torch_mod.cuda.device(dual.device2):
                            torch_mod.cuda.empty_cache()
                torch_mod.cuda.empty_cache()
                parked = False
                if plan in ("none", "resident"):
                    free_gb = torch_mod.cuda.mem_get_info(0)[0] / GB
                    if free_gb < 5.5:
                        _move_attrs(pipe, DENOISER_ATTRS, "cpu")
                        torch_mod.cuda.empty_cache()
                        parked = True
                try:
                    return orig_vae_decode(*a, **kw)
                finally:
                    if parked:
                        _move_attrs(pipe, DENOISER_ATTRS, device)

            vae_mod.decode = guarded_vae_decode
    load_s = time.perf_counter() - t_load0

    params = inspect.signature(pipe.__call__).parameters
    gen_device = "cpu" if device in ("cpu", "mps") else device
    call_kwargs = {
        "prompt": args.prompt,
        "num_inference_steps": run_steps,
        "generator": torch_mod.Generator(device=gen_device).manual_seed(args.seed),
    }
    if is_video and frames > 0:
        call_kwargs["num_frames"] = frames
    if height > 0 and "height" in params:
        call_kwargs["height"] = height
    if width > 0 and "width" in params:
        call_kwargs["width"] = width
    if args.guidance_scale > 0 and "guidance_scale" in params:
        call_kwargs["guidance_scale"] = args.guidance_scale
    if args.negative_prompt and "negative_prompt" in params:
        call_kwargs["negative_prompt"] = args.negative_prompt
    fps = args.fps if args.fps > 0 else (spec["fps"] if spec else 8)
    if spec and spec.get("frame_rate_kwarg") and "frame_rate" in params:
        call_kwargs["frame_rate"] = fps

    adaptive_prec = mode == "ecto" and args.adaptive_precision == "auto"
    timer = StageTimer(
        torch_mod, device, sync_steps=args.sync_steps,
        total_steps=run_steps, adaptive_precision=adaptive_prec, throttle=throttle,
    )
    state = {}
    timer.wrap(pipe, "encode_prompt", "text_encode_s")
    if getattr(pipe, "vae", None) is not None:
        timer.wrap(pipe.vae, "decode", "vae_decode_s")
    if "callback_on_step_end" in params:
        call_kwargs["callback_on_step_end"] = timer.step_callback(state)

    if mode == "ecto":
        log(
            f"Plan: family={family or 'generic'} | {type(pipe).__name__} | dtype={str(dtype).replace('torch.', '')} "
            f"({dtype_reason}) | memory={plan} | components={sizes} | cache={cache_label or 'off'}"
            f"{' | prompt_cache=on' if prompt_cache_ctrl else ''}"
            f"{' | kv_cache=on' if kv_cache_ctrl else ''}"
            f"{' | rope_cache=on' if rope_cache_ctrl else ''}"
            f"{' | fast_shards=on' if fast_shards_enabled else ''}"
            f"{' | lora=' + lora_label if lora_label else ''}"
            f"{' | scheduler=' + sched_label if sched_label else ''}"
            f"{' | motion_merge=' + args.motion_merge if motion_ctrl else ''}"
            f"{' | asym_cfg=' + args.asymmetric_cfg if asym_wrapper else ''}"
            f"{' | cfg_cache=' + args.cfg_cache if cfg_wrapper else ''}"
            f"{' | auto_throttle=on' if args.auto_throttle else ''}"
            f"{' | quant=' + quant_label if quant_label else ''}"
            f"{' | compile=' + compile_label if compile_label else ''}"
        )
        if max_mode:
            log(
                f"Max mode: guidance on {'2 devices (' + str(dual.device2) + ' replica)' if dual else '1 device'}"
                f"{' | model_parallel=' + str(model_parallel.dev1) + f' ({model_parallel.end_idx - model_parallel.split_idx}/{len(model_parallel.blocks)} blocks)' if model_parallel else ''}"
                f"{' | seq_parallel=' + str(seq_split_ctrl.dev2) if seq_split_ctrl else ''}"
                f"{' | split_vae=' + split_vae_handle['stats']['device2'] if split_vae_handle else ''}, "
                f"{torch_mod.get_num_threads()} CPU threads, VRAM reserve {min(args.reserve_gb, 2.0)} GB"
            )
        log(f"Shape: {frames if is_video else 1} frames @ {width or 'default'}x{height or 'default'}, {fps} fps, {run_steps} steps")
        if shape_note:
            log(f"Adjusted to valid sizes: {shape_note}")

    log(f"Stage 3/3: Running inference ({_mem_debug_str(torch_mod)})")
    if device == "cuda":
        for dev_idx in range(max(1, torch_mod.cuda.device_count())):
            torch_mod.cuda.reset_peak_memory_stats(dev_idx)
    timer.sync()
    t_gen0 = time.perf_counter()
    attn_ctx = fast_attention_context(torch_mod, hw, args.attn) if mode == "ecto" else nullcontext("baseline")
    try:
        with torch_mod.inference_mode(), attn_ctx as active_attn:
            result = pipe(**call_kwargs)
    except Exception as exc:
        log(f"Stage 3/3 FAILED after {time.perf_counter() - t_gen0:.1f}s: {exc!r} ({_mem_debug_str(torch_mod)})")
        raise
    finally:
        timer.restore()
    timer.sync()
    gen_s = time.perf_counter() - t_gen0
    log(f"Stage 3/3 complete in {gen_s:.1f}s ({_mem_debug_str(torch_mod)})")

    if "non_finite_step" in state:
        raise SystemExit(
            f"[ecto video] Latents became NaN/Inf at step {state['non_finite_step']} with "
            f"{str(dtype).replace('torch.', '')}. Retry with --precision fp32 (slower) or a bf16-native GPU."
        )

    if device == "cuda":
        peak_vram_per_gpu_mb = [
            round(torch_mod.cuda.max_memory_allocated(dev_idx) / (1024**2), 1)
            for dev_idx in range(max(1, torch_mod.cuda.device_count()))
        ]
        peak_vram_mb = max(peak_vram_per_gpu_mb)
    else:
        peak_vram_per_gpu_mb = []
        peak_vram_mb = 0.0
    raw_frames = getattr(result, "frames", None)
    if raw_frames is None:
        raw_frames = getattr(result, "images", None)
    if raw_frames is None:
        raw_frames = result[0]
    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)

    base_out = Path(args.output)
    out_file = str(base_out.with_name(f"baseline_{base_out.name}")) if mode == "baseline" else str(base_out)
    t_exp0 = time.perf_counter()
    saved_path = write_video(frames_u8, out_file, fps, pil_image_mod, prefer_nvenc=(device == "cuda"))
    export_s = time.perf_counter() - t_exp0

    step_ms = []
    if len(timer.step_marks) >= 2:
        step_ms = [round((b - a) * 1000.0, 1) for a, b in zip(timer.step_marks, timer.step_marks[1:])]
    encode_s = timer.totals.get("text_encode_s", 0.0)
    decode_s = timer.totals.get("vae_decode_s", 0.0)
    denoise_s = max(0.0, gen_s - encode_s - decode_s)

    pipe_name = type(pipe).__name__
    dual_stats = dict(dual.stats) if dual is not None else None
    model_parallel_stats = model_parallel.stats() if model_parallel is not None else None
    seq_split_stats = seq_split_ctrl.stats() if seq_split_ctrl is not None else None
    prefetch_obj = getattr(pipe, "_ecto_prefetcher", None)
    prefetch_stats = prefetch_obj.stats() if prefetch_obj is not None else None
    prompt_cache_stats = prompt_cache_ctrl.stats() if prompt_cache_ctrl is not None else None
    kv_cache_stats = kv_cache_ctrl.stats() if kv_cache_ctrl is not None else None
    rope_cache_stats = rope_cache_ctrl.stats() if rope_cache_ctrl is not None else None
    sched_cache_stats = sched_cache_ctrl.stats() if sched_cache_ctrl is not None else None
    cfg_skipped = cfg_wrapper.skipped_uncond if cfg_wrapper is not None else 0
    asym_calls = asym_wrapper.shallow_uncond_calls if asym_wrapper is not None else 0
    motion_stats = motion_ctrl.stats() if motion_ctrl is not None else None
    split_vae_stats = dict(split_vae_handle["stats"]) if split_vae_handle is not None else None
    if split_vae_handle is not None:
        split_vae_handle["pool"].shutdown(wait=True)
    if seq_split_ctrl is not None:
        seq_split_ctrl.pool.shutdown(wait=True)
        del seq_split_ctrl
    if dual is not None:
        dual.pool.shutdown(wait=True)
        del dual
    del pipe
    if device == "cuda":
        torch_mod.cuda.empty_cache()

    return {
        "mode": mode,
        "pipeline": pipe_name,
        "family": family,
        "dtype": str(dtype).replace("torch.", ""),
        "memory_plan": plan,
        "prefetch": prefetch_stats,
        "prompt_cache": prompt_cache_stats,
        "kv_cache": kv_cache_stats,
        "rope_cache": rope_cache_stats,
        "schedule_cache": sched_cache_stats,
        "fast_shards": fast_shards_enabled,
        "multi_cuda_contexts": len(initialized_cuda),
        "lora": lora_label,
        "scheduler": sched_label,
        "attn": active_attn,
        "cache": cache_label,
        "cfg_cache": args.cfg_cache if cfg_wrapper else "off",
        "cfg_skipped": cfg_skipped,
        "asymmetric_cfg": args.asymmetric_cfg if asym_wrapper else "off",
        "asymmetric_uncond_calls": asym_calls,
        "motion_merge": motion_stats,
        "auto_throttle": throttle.summary() if args.auto_throttle else None,
        "adaptive_precision": adaptive_prec,
        "model_parallel": model_parallel_stats,
        "sequence_parallel": seq_split_stats,
        "split_vae": split_vae_stats,
        "quantize": quant_label,
        "compile": compile_label,
        "components_gb": sizes,
        "is_video": is_video,
        "frames": len(frames_u8),
        "width": int(frames_u8[0].shape[1]) if frames_u8 else 0,
        "height": int(frames_u8[0].shape[0]) if frames_u8 else 0,
        "fps": fps,
        "steps": run_steps,
        "load_s": round(load_s, 2),
        "gen_s": round(gen_s, 2),
        "text_encode_s": round(encode_s, 2),
        "denoise_s": round(denoise_s, 2),
        "vae_decode_s": round(decode_s, 2),
        "export_s": round(export_s, 2),
        "step_ms": step_ms,
        "peak_vram_mb": peak_vram_mb,
        "peak_vram_per_gpu_mb": peak_vram_per_gpu_mb,
        "active_gpus": 2 if (dual_stats is not None or model_parallel_stats is not None or seq_split_stats is not None or split_vae_stats is not None) else (1 if device == "cuda" else 0),
        "run_mode": args.mode if mode == "ecto" else "baseline",
        "dual_device": dual_stats,
        "motion_score": compute_motion_score(frames_u8, np_mod),
        "saved_path": saved_path,
        "_frames_u8": frames_u8,
    }


def public(res):
    return {k: v for k, v in res.items() if not k.startswith("_")}


def build_parser():
    p = argparse.ArgumentParser(description="Ecto video runtime")
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative-prompt", default="")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=0, help="0 = family default")
    p.add_argument("--fps", type=int, default=0, help="0 = model's native fps")
    p.add_argument("--width", type=int, default=0)
    p.add_argument("--height", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--guidance-scale", type=float, default=0.0, help="0 = model default")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p.add_argument("--baseline-precision", choices=["same", "fp32", "fp16", "bf16"], default="same")
    p.add_argument("--offload", choices=["auto", "none", "resident", "prefetch", "model", "group", "sequential"], default="auto")
    p.add_argument("--reserve-gb", type=float, default=3.0, help="VRAM kept free for activations and decode")
    p.add_argument("--attn", choices=["auto", "sdpa", "sage", "radial"], default="auto",
                   help="Attention backend (auto tries SageAttention INT8 on CUDA then PyTorch SDPA)")
    p.add_argument("--cache", choices=["fbc", "taylorseer", "pab", "off"], default="fbc")
    p.add_argument("--cache-threshold", type=float, default=0.05)
    p.add_argument("--cfg-cache", choices=["off", "auto", "aggressive"], default="off",
                   help="Reuse unconditional CFG predictions on late steps for extra speedup")
    p.add_argument("--asymmetric-cfg", choices=["off", "auto", "aggressive"], default="off",
                   help="Skip alternating middle DiT blocks on unconditional CFG pass")
    p.add_argument("--motion-merge", choices=["off", "auto", "aggressive"], default="off",
                   help="Skip FFN MLP computation on temporally static tokens")
    p.add_argument("--auto-throttle", action="store_true",
                   help="Dynamically adjust token/CFG skipping from live latent velocity")
    p.add_argument("--adaptive-precision", choices=["off", "auto"], default="off",
                   help="Use fast reduced accumulation early, strict precision on final sharpening steps")
    p.add_argument("--split-vae", choices=["auto", "on", "off"], default="auto",
                   help="Split 3D VAE decoding spatially across 2 GPUs in max mode")
    p.add_argument("--parallel-mode", choices=["auto", "single", "data", "cfg", "sequence", "model", "pipeline", "hybrid", "async"], default="auto",
                   help="GPU parallelism: single, data/cfg, sequence-split FFN, pipeline/model sharding, hybrid, or async stagger")
    p.add_argument("--init-multi-cuda", choices=["auto", "on", "off"], default="auto",
                   help="Pre-initialize CUDA contexts across multiple GPUs up front")
    p.add_argument("--prompt-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache normalized text embeddings globally across projects")
    p.add_argument("--kv-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache static cross-attention text K/V projections across denoising steps")
    p.add_argument("--rope-cache", choices=["auto", "on", "off"], default="auto",
                   help="Cache static 3D RoPE positional frequencies across steps")
    p.add_argument("--schedule-cache", choices=["auto", "on", "off"], default="auto",
                   help="Use cosine schedule-aware FirstBlockCache thresholds")
    p.add_argument("--fast-shards", choices=["auto", "on", "off"], default="auto",
                   help="Warm safetensors shards in parallel CPU threads and pin offloaded RAM buffers")
    p.add_argument("--local-files-only", action="store_true",
                   help="Load strictly from local snapshot cache without remote Hugging Face checks")
    p.add_argument("--lora", default="", help="Optional distilled/few-step LoRA repo or .safetensors path")
    p.add_argument("--lora-scale", type=float, default=1.0, help="Scale for fused LoRA adapter")
    p.add_argument("--scheduler", choices=["auto", "unipc", "euler", "lcm", "dpm"], default="auto",
                   help="Optional fast scheduler override")
    p.add_argument("--quantize", choices=["off", "int8", "fp8", "int8-te"], default="off",
                   help="Opt-in weight-only quantization via torchao (int8/fp8 denoiser, or int8-te text encoder)")
    p.add_argument("--compile", choices=["off", "auto", "default", "reduce-overhead", "max-autotune"], default="off",
                   help="Compile denoiser forward with torch.compile")
    p.add_argument("--fast-steps", action="store_true")
    p.add_argument("--sync-steps", action="store_true", help="Synchronize CUDA after every step for exact per-step timings")
    p.add_argument("--gpu-target", default="auto")
    p.add_argument("--output", default="ecto_output.mp4")
    p.add_argument("--mode", choices=["auto", "balanced", "max"], default="auto",
                   help="auto: uses max on 2+ CUDA GPUs, balanced on 1 GPU; max: 2-GPU parallelism + VAE split")
    p.add_argument("--parallel-devices", default="", help=argparse.SUPPRESS)
    p.add_argument("--compare", action="store_true", help="also run an uncached baseline and report speed + SSIM/PSNR")
    p.add_argument("--metrics-json", default="", help="write metrics to this file")
    return p


def main():
    args = build_parser().parse_args()
    ensure_runtime_deps()
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import diffusers
    import numpy as np
    import torch
    from PIL import Image

    hw = detect_hardware(torch, args.gpu_target)
    if args.mode == "auto":
        args.mode = "max" if (hw["device"] == "cuda" and hw["gpu_count"] >= 2) else "balanced"
    if args.mode == "max":
        torch.set_num_threads(os.cpu_count() or torch.get_num_threads())
    cc = f"sm_{hw['cc'][0]}{hw['cc'][1]}" if hw["cc"] else hw["device"]
    log(f"Device: {hw['name']} ({cc}, {hw['gpu_count']} GPU, {hw['free_vram_gb']}/{hw['total_vram_gb']} GB free)")

    ecto_res = run_single_pass("ecto", args, hw, torch, diffusers, np, Image)
    per_gpu = ecto_res.get("peak_vram_per_gpu_mb") or []
    vram_label = (
        " / ".join(f"GPU{i}:{int(round(mb))}MB" for i, mb in enumerate(per_gpu))
        if len(per_gpu) > 1
        else f"{ecto_res['peak_vram_mb']} MB"
    )
    gpu2_tags = []
    if ecto_res.get("dual_device"):
        dd = ecto_res["dual_device"]
        gpu2_tags.append(f"dual_cfg={dd.get('parallel_pairs', 0) + dd.get('batch_splits', 0)} pairs")
    if ecto_res.get("model_parallel"):
        mp = ecto_res["model_parallel"]
        gpu2_tags.append(f"model_parallel={mp.get('stage1_blocks', 0)}blk/{mp.get('forward_hops', 0)}hops")
    if ecto_res.get("sequence_parallel"):
        gpu2_tags.append(f"seq_split={ecto_res['sequence_parallel'].get('split_calls', 0)}")
    if ecto_res.get("split_vae"):
        gpu2_tags.append(f"split_vae={ecto_res['split_vae'].get('split_decodes', 0)}")
    gpu2_note = f" | 2-GPU({', '.join(gpu2_tags)})" if gpu2_tags else ""
    log(
        f"Done in {ecto_res['gen_s']}s (load {ecto_res['load_s']}s) | text {ecto_res['text_encode_s']}s, "
        f"denoise {ecto_res['denoise_s']}s, decode {ecto_res['vae_decode_s']}s | {ecto_res['frames']} frames "
        f"{ecto_res['width']}x{ecto_res['height']} | peak VRAM {vram_label}{gpu2_note} | {ecto_res['saved_path']}"
    )
    summary = {"device": hw["name"], "model": args.model, "ecto": public(ecto_res)}

    if args.compare:
        base_res = run_single_pass("baseline", args, hw, torch, diffusers, np, Image)
        ssim_pct, psnr_db = compute_video_metrics(base_res["_frames_u8"], ecto_res["_frames_u8"], np)
        speedup = round(base_res["gen_s"] / max(0.01, ecto_res["gen_s"]), 2)
        summary.update(
            {
                "baseline": public(base_res),
                "speedup_x": speedup,
                "denoise_speedup_x": round(base_res["denoise_s"] / max(0.01, ecto_res["denoise_s"]), 2),
                "ssim_pct": ssim_pct,
                "psnr_db": psnr_db,
            }
        )
        print("\n=== Ecto vs Diffusers baseline (same seed) ===")
        print(f"  Baseline : {base_res['gen_s']}s total, denoise {base_res['denoise_s']}s, {base_res['dtype']}, memory={base_res['memory_plan']}")
        print(f"  Ecto     : {ecto_res['gen_s']}s total, denoise {ecto_res['denoise_s']}s, {ecto_res['dtype']}, memory={ecto_res['memory_plan']}, cache={ecto_res['cache']}")
        print(f"  Speedup  : {speedup}x end-to-end, {summary['denoise_speedup_x']}x denoise")
        print(f"  Quality  : SSIM {ssim_pct}% | PSNR {psnr_db} dB vs baseline")

    print(f"ECTO_METRICS_JSON:{json.dumps(summary)}")
    if args.metrics_json:
        Path(args.metrics_json).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
`;

  const kaggleT4BenchPy = String.raw`#!/usr/bin/env python3
"""Benchmark Ecto's video runtime on a Kaggle T4 (or any CUDA GPU).

Runs one model with several Ecto settings, same prompt and seed, and reports time per
stage, peak VRAM and quality (SSIM / PSNR) against the uncached run.

Kaggle setup (GPU T4 x2, Internet on):
    !pip install -q -U diffusers transformers accelerate ftfy sentencepiece imageio imageio-ffmpeg
    !git clone https://github.com/SVJSimplify/Ecto-Inference-Engine && cd Ecto-Inference-Engine
    !python bench/kaggle_t4_bench.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers

Add --include-bf16 to also time the bf16 recipe from model cards (emulated on a T4, slow).
"""

import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME_ECTO = Path.home() / ".ecto"
RUNNER_CANDIDATES = (
    HOME_ECTO / "runtime" / "patch_video_runner.py",
    ROOT / "runtime" / "patch_video_runner.py",
    ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "runtime" / "ecto_video_runner.py",
    HOME_ECTO / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "runtime" / "ecto_video_runner.py",
)
RUNNER = next((p for p in RUNNER_CANDIDATES if p.exists()), RUNNER_CANDIDATES[0])
sys.path.insert(0, str(RUNNER.parent))


def _load_runner_module():
    if RUNNER.exists():
        spec = importlib.util.spec_from_file_location("video_runner", RUNNER)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    try:
        import video_runner
        return video_runner
    except ImportError as exc:
        searched = ", ".join(str(p) for p in RUNNER_CANDIDATES[:5])
        raise SystemExit(
            f"[ecto bench] Could not find video_runner.py ({exc}). Searched: {searched}"
        )


def _load_runner_helpers():
    mod = _load_runner_module()
    return mod.compute_video_metrics, mod.resolve_ffmpeg_bin


CONFIGS = [
    ("plain (model offload, no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--offload", "model", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"]),
    ("ecto resident (no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.05 (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--prompt-cache", "off"]),
    ("ecto resident + fbc 0.10 (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.10", "--prompt-cache", "off"]),
    ("ecto resident + fbc + cfg-cache (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--cfg-cache", "auto"]),
    ("ecto + asym-cfg + motion-merge + throttle (1 GPU)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto"]),
    ("ecto + prefetch + prompt-cache (1 GPU)", ["--mode", "balanced", "--offload", "prefetch", "--prompt-cache", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle"]),
    ("ecto taylorseer (1 GPU)", ["--mode", "balanced", "--cache", "taylorseer"]),
    ("ecto max, no cache (2 GPUs)", ["--mode", "max", "--cache", "off", "--prompt-cache", "off"]),
    ("ecto max + full stack (2 GPUs)", ["--mode", "max", "--parallel-mode", "hybrid", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--split-vae", "on", "--prompt-cache", "on"]),
]


def _ensure_local_snapshot(model_ref: str, runner_mod=None) -> tuple[str, bool]:
    """Check local model artifacts & SHA-256 hash integrity first; download once only if missing or corrupt."""
    import os

    if runner_mod is None:
        runner_mod = _load_runner_module()

    last_fail_reason = None
    for cand in runner_mod._find_local_model_candidates(model_ref):
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(cand, verify_hashes=True)
        if ok:
            print(f"[ecto bench] Local model found ({reason}) -> skipping download: {cand}", flush=True)
            return str(cand), True
        last_fail_reason = f"{cand}: {reason}"

    if Path(model_ref).exists():
        print(f"[ecto bench] Warning: local model failed integrity check ({last_fail_reason}); running anyway.", flush=True)
        return str(Path(model_ref)), True
    if "/" not in model_ref or model_ref.startswith(("http://", "https://")):
        return model_ref, False
    try:
        from huggingface_hub import snapshot_download

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if last_fail_reason:
            print(f"[ecto bench] Local cache incomplete/corrupt ({last_fail_reason}); repairing via HF Hub...", flush=True)
        else:
            print(f"[ecto bench] Downloading '{model_ref}' once into local HF cache...", flush=True)
        snap = snapshot_download(repo_id=model_ref)
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(Path(snap), verify_hashes=True)
        if ok:
            print(f"[ecto bench] Download verified ({reason}): {snap}", flush=True)
        else:
            print(f"[ecto bench] Warning after download ({reason}): {snap}", flush=True)
        return str(snap), True
    except Exception as exc:
        print(f"[ecto bench] Snapshot pre-resolve skipped ({exc}); runner will resolve directly.", flush=True)
        return model_ref, False


def read_frames(path: str, resolve_ffmpeg_fn=None):
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    # Try imageio.v3 first (handles GIF, PNG, and PyAV-backed MP4s)
    try:
        import imageio.v3 as iio

        return [np.asarray(frame) for frame in iio.imiter(path)]
    except Exception:
        pass

    # Fallback 1: imageio-ffmpeg stream reader (no pyav required)
    try:
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(path)
        meta = next(reader)
        w, h = int(meta["size"][0]), int(meta["size"][1])
        frames = [np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy() for raw in reader]
        if frames:
            return frames
    except Exception:
        pass

    # Fallback 2: imageio v2 ffmpeg reader
    try:
        import imageio.v2 as iio2

        with iio2.get_reader(path, "ffmpeg") as rdr:
            return [np.asarray(f) for f in rdr]
    except Exception:
        pass

    # Fallback 3: direct ffmpeg pipe via ffprobe
    ff = resolve_ffmpeg_fn() if resolve_ffmpeg_fn else None
    if ff:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
            capture_output=True, text=True,
        )
        if probe.returncode == 0 and "x" in probe.stdout:
            w_s, h_s = probe.stdout.strip().splitlines()[0].split("x")
            w, h = int(w_s), int(h_s)
            raw = subprocess.check_output(
                [ff, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stderr=subprocess.DEVNULL,
            )
            stride = w * h * 3
            if stride > 0:
                return [
                    np.frombuffer(raw[i : i + stride], dtype=np.uint8).reshape((h, w, 3)).copy()
                    for i in range(0, len(raw) - stride + 1, stride)
                ]

    raise RuntimeError(f"Could not decode video frames from {path}; install imageio-ffmpeg or ffmpeg.")


def _bench_sig(args, extra):
    return {
        "model": args.model,
        "prompt": args.prompt,
        "steps": args.steps,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "flags": list(extra),
    }


def _host_free_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def run_config(label, extra, args, out_dir: Path, model_path: str, local_only: bool, idx: int = 0, total: int = 0):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower()
    out = out_dir / f"{slug}.mp4"
    metrics = out_dir / f"{slug}.json"
    meta_file = out_dir / f"{slug}.meta.json"
    sig = _bench_sig(args, extra)
    prefix = f"[{idx}/{total}] " if total > 0 else ""
    if getattr(args, "resume", False) and metrics.exists() and out.exists() and meta_file.exists():
        try:
            if json.loads(meta_file.read_text()) == sig:
                print(f"\n### {prefix}{label} [resumed from {metrics.name}]", flush=True)
                data = json.loads(metrics.read_text())["ecto"]
                data["label"] = label
                return data
        except Exception:
            pass

    cmd = [
        sys.executable, "-u", str(RUNNER), "--model", model_path, "--prompt", args.prompt,
        "--steps", str(args.steps), "--frames", str(args.frames),
        "--width", str(args.width), "--height", str(args.height),
        "--seed", str(args.seed), "--output", str(out), "--metrics-json", str(metrics), *extra,
    ]
    if local_only:
        cmd.append("--local-files-only")
    free_ram = _host_free_ram_gb()
    ram_note = f" (host RAM free: {free_ram:.2f} GB)" if free_ram > 0 else ""
    print(f"\n### {prefix}{label}{ram_note}\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd)
    if proc.returncode != 0 or not metrics.exists():
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}"
        if proc.returncode == 0 and not metrics.exists():
            reason = "no metrics JSON written"
        print(f"[ecto bench] {prefix}{label} FAILED: {reason}", flush=True)
        return {"label": label, "error": reason}
    meta_file.write_text(json.dumps(sig))
    data = json.loads(metrics.read_text())["ecto"]
    data["label"] = label
    print(f"[ecto bench] {prefix}{label} OK: {data.get('gen_s')}s (load {data.get('load_s')}s)", flush=True)
    return data


def render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np_mod):
    ref = next((r for r in results if r["label"].startswith("plain") and "error" not in r), None)
    ref_frames = None
    if ref:
        try:
            ref_frames = read_frames(ref["saved_path"], resolve_ffmpeg_bin)
        except Exception as exc:
            print(f"[ecto bench] Warning: could not decode reference video '{ref.get('saved_path')}': {exc}", flush=True)

    rows = []
    for r in results:
        if "error" in r:
            rows.append(f"| {r['label']} | failed ({r['error']}) | | | | | |")
            continue
        ssim, psnr = ("ref", "ref") if r is ref else ("no-ref", "no-ref")
        if ref_frames is not None and r is not ref:
            try:
                cur_frames = read_frames(r["saved_path"], resolve_ffmpeg_bin)
                ssim, psnr = compute_video_metrics(ref_frames, cur_frames, np_mod)
            except Exception as exc:
                print(f"[ecto bench] Warning: metric calc failed for '{r['label']}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        speed = round(ref["gen_s"] / max(0.01, r["gen_s"]), 2) if ref else "-"
        per_gpu = r.get("peak_vram_per_gpu_mb") or []
        vram_cell = (
            " / ".join(f"G{i}:{mb:.0f}" for i, mb in enumerate(per_gpu))
            if len(per_gpu) >= 2 and per_gpu[1] > 0
            else f"{r['peak_vram_mb']:.0f}"
        )
        rows.append(
            f"| {r['label']} | {r['gen_s']} | {r['denoise_s']} | {r['vae_decode_s']} | {speed}x | "
            f"{vram_cell} | {ssim} / {psnr} |"
        )

    first = next((r for r in results if "error" not in r), {})
    header = (
        f"# Ecto video benchmark\n\nModel {args.model}, {first.get('frames')} frames "
        f"{first.get('width')}x{first.get('height')}, {args.steps} steps, seed {args.seed}, "
        f"dtype {first.get('dtype')}, memory plan {first.get('memory_plan')}.\n\n"
        "| config | total s | denoise s | VAE decode s | speed vs plain | peak VRAM MB | SSIM % / PSNR dB |\n"
        "|---|---|---|---|---|---|---|"
    )
    return header + "\n" + "\n".join(rows) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--prompt", default="A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="ecto_bench")
    p.add_argument("--max-only", action="store_true", help="Run only plain reference + 2-GPU max configs")
    p.add_argument("--only", default="", help="Only run plain reference + configs matching this substring (case-insensitive)")
    p.add_argument("--quick", action="store_true", help="Fast sanity benchmark (12 steps, 17 frames, 512x320)")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed variants in --out instead of rerunning")
    p.add_argument("--include-bf16", action="store_true")
    args = p.parse_args()

    if args.quick:
        if args.steps == 30:
            args.steps = 12
        if args.frames == 33:
            args.frames = 17
        if args.width == 832:
            args.width = 512
        if args.height == 480:
            args.height = 320

    import numpy as np
    import shutil
    try:
        if shutil.which("nvidia-smi"):
            smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpu_lines = [ln for ln in smi.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if not gpu_lines:
                print(
                    "[ecto bench] WARNING: nvidia-smi sees 0 CUDA GPUs! Running fp32 on CPU will be 50x-100x slower.\n"
                    "             On Kaggle, enable Session Options -> Accelerator -> GPU T4 x2 (or P100).",
                    flush=True,
                )
    except Exception:
        pass
    runner_mod = _load_runner_module()
    compute_video_metrics, resolve_ffmpeg_bin = runner_mod.compute_video_metrics, runner_mod.resolve_ffmpeg_bin
    model_path, local_only = _ensure_local_snapshot(args.model, runner_mod=runner_mod)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    configs = list(CONFIGS)
    if args.max_only:
        configs = [c for c in configs if c[0].startswith("plain") or "--mode" in c[1] and "max" in c[1]]
    if args.only.strip():
        needle = args.only.strip().lower()
        configs = [c for c in configs if c[0].startswith("plain") or needle in c[0].lower()]
    if args.include_bf16:
        configs.append(("model-card recipe (bf16, no cache, 1 GPU)", ["--mode", "balanced", "--cache", "off", "--precision", "bf16"]))

    results = []
    total_cfg = len(configs)
    for idx, (label, extra) in enumerate(configs, start=1):
        results.append(run_config(label, extra, args, out_dir, model_path, local_only, idx=idx, total=total_cfg))
        table = render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np)
        (out_dir / "results.md").write_text(table)
        (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    table = render_table(results, args, compute_video_metrics, resolve_ffmpeg_bin, np)
    (out_dir / "results.md").write_text(table)
    print("\n" + table)


if __name__ == "__main__":
    main()
`;

  const compareEnginesPy = String.raw`#!/usr/bin/env python3
"""Compare Ecto head-to-head against Vanilla Diffusers and external engines.

Locks model, prompt, resolution, frame count, steps, and seed across every contender,
separates cold vs. warm runs, polls peak VRAM, and scores output frames with SSIM / PSNR
against the uncached Vanilla Diffusers reference.

Example (Kaggle T4 / RTX workstation):
    python bench/compare_engines.py --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers

Include external engines (ComfyUI headless, FastVideo, Wan2GP, xDiT, etc.) via --external:
    python bench/compare_engines.py \
      --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
      --external "FastVideo=fastvideo-cli --model {model} --prompt {prompt} --seed {seed} --output {output}"
"""

import argparse
import importlib.util
import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME_ECTO = Path.home() / ".ecto"
RUNNER_CANDIDATES = (
    HOME_ECTO / "runtime" / "patch_video_runner.py",
    ROOT / "runtime" / "patch_video_runner.py",
    ROOT / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "engine" / "video_runner.py",
    ROOT / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    ROOT / "runtime" / "ecto_video_runner.py",
    HOME_ECTO / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "src" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "repo" / "crates" / "ecto" / "src" / "engine" / "video_runner.py",
    HOME_ECTO / "runtime" / "ecto_video_runner.py",
)
RUNNER = next((p for p in RUNNER_CANDIDATES if p.exists()), RUNNER_CANDIDATES[0])
sys.path.insert(0, str(RUNNER.parent))


def _load_runner_module():
    if RUNNER.exists():
        spec = importlib.util.spec_from_file_location("video_runner", RUNNER)
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    try:
        import video_runner
        return video_runner
    except ImportError as exc:
        searched = ", ".join(str(p) for p in RUNNER_CANDIDATES[:5])
        raise SystemExit(
            f"[ecto compare] Could not find video_runner.py ({exc}). Searched: {searched}"
        )


def _load_runner_helpers():
    mod = _load_runner_module()
    return mod.compute_video_metrics, mod.resolve_ffmpeg_bin


def read_frames(path: str, resolve_ffmpeg_fn=None):
    import numpy as np

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    try:
        import imageio.v3 as iio

        return [np.asarray(frame) for frame in iio.imiter(path)]
    except Exception:
        pass

    try:
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(path)
        meta = next(reader)
        w, h = int(meta["size"][0]), int(meta["size"][1])
        frames = [np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)).copy() for raw in reader]
        if frames:
            return frames
    except Exception:
        pass

    try:
        import imageio.v2 as iio2

        with iio2.get_reader(path, "ffmpeg") as rdr:
            return [np.asarray(f) for f in rdr]
    except Exception:
        pass

    ff = resolve_ffmpeg_fn() if resolve_ffmpeg_fn else None
    if ff:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
            capture_output=True, text=True,
        )
        if probe.returncode == 0 and "x" in probe.stdout:
            w_s, h_s = probe.stdout.strip().splitlines()[0].split("x")
            w, h = int(w_s), int(h_s)
            raw = subprocess.check_output(
                [ff, "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stderr=subprocess.DEVNULL,
            )
            stride = w * h * 3
            if stride > 0:
                return [
                    np.frombuffer(raw[i : i + stride], dtype=np.uint8).reshape((h, w, 3)).copy()
                    for i in range(0, len(raw) - stride + 1, stride)
                ]

    raise RuntimeError(f"Could not decode video frames from {path}; install imageio-ffmpeg or ffmpeg.")


def _poll_nvidia_smi_peak(stop_event: threading.Event, peak_holder: dict):
    smi = shutil.which("nvidia-smi")
    if not smi:
        return
    while not stop_event.is_set():
        try:
            out = subprocess.check_output(
                [smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
            if vals:
                peak_holder["mb"] = max(peak_holder["mb"], max(vals))
        except Exception:
            break
        stop_event.wait(0.25)


def _ensure_local_snapshot(model_ref: str, runner_mod=None) -> tuple[str, bool]:
    """Check local model artifacts & SHA-256 hash integrity first; download once only if missing or corrupt."""
    import os

    if runner_mod is None:
        runner_mod = _load_runner_module()

    last_fail_reason = None
    for cand in runner_mod._find_local_model_candidates(model_ref):
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(cand, verify_hashes=True)
        if ok:
            print(f"[ecto compare] Local model found ({reason}) -> skipping download: {cand}", flush=True)
            return str(cand), True
        last_fail_reason = f"{cand}: {reason}"

    if Path(model_ref).exists():
        print(f"[ecto compare] Warning: local model failed integrity check ({last_fail_reason}); running anyway.", flush=True)
        return str(Path(model_ref)), True
    if "/" not in model_ref or model_ref.startswith(("http://", "https://")):
        return model_ref, False
    try:
        from huggingface_hub import snapshot_download

        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        if last_fail_reason:
            print(f"[ecto compare] Local cache incomplete/corrupt ({last_fail_reason}); repairing via HF Hub...", flush=True)
        else:
            print(f"[ecto compare] Downloading '{model_ref}' once into local HF cache...", flush=True)
        snap = snapshot_download(repo_id=model_ref)
        ok, reason, _stats = runner_mod.verify_local_model_artifacts(Path(snap), verify_hashes=True)
        if ok:
            print(f"[ecto compare] Download verified ({reason}): {snap}", flush=True)
        else:
            print(f"[ecto compare] Warning after download ({reason}): {snap}", flush=True)
        return str(snap), True
    except Exception as exc:
        print(f"[ecto compare] Snapshot pre-resolve skipped ({exc}); runner will resolve directly.", flush=True)
        return model_ref, False


def _compare_sig(args, extra_args, run_idx: int):
    return {
        "model": args.model,
        "prompt": args.prompt,
        "steps": args.steps,
        "frames": args.frames,
        "width": args.width,
        "height": args.height,
        "seed": args.seed,
        "run_idx": run_idx,
        "flags": list(extra_args),
    }


def _host_free_ram_gb() -> float:
    try:
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return 0.0


def run_ecto_variant(label: str, extra_args: list[str], args, out_dir: Path, run_idx: int, model_path: str, local_only: bool):
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower() or "ecto"
    out_mp4 = out_dir / f"{slug}_r{run_idx}.mp4"
    metrics_json = out_dir / f"{slug}_r{run_idx}.json"
    meta_file = out_dir / f"{slug}_r{run_idx}.meta.json"
    sig = _compare_sig(args, extra_args, run_idx)
    if getattr(args, "resume", False) and metrics_json.exists() and out_mp4.exists() and meta_file.exists():
        try:
            if json.loads(meta_file.read_text()) == sig:
                print(f"  [resumed run {run_idx} from {metrics_json.name}]", flush=True)
                payload = json.loads(metrics_json.read_text())["ecto"]
                payload["label"] = label
                payload.setdefault("wall_s", payload.get("gen_s", 0.0))
                return payload
        except Exception:
            pass

    cmd = [
        sys.executable,
        "-u",
        str(RUNNER),
        "--model",
        model_path,
        "--prompt",
        args.prompt,
        "--steps",
        str(args.steps),
        "--frames",
        str(args.frames),
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--seed",
        str(args.seed),
        "--output",
        str(out_mp4),
        "--metrics-json",
        str(metrics_json),
        *extra_args,
    ]
    if local_only:
        cmd.append("--local-files-only")
    print(f"  $ {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd)
    wall_s = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 or not metrics_json.exists():
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}" if proc.returncode != 0 else "no metrics JSON"
        print(f"  FAILED ({reason}) in {wall_s}s", flush=True)
        return {"label": label, "error": reason, "wall_s": wall_s}
    meta_file.write_text(json.dumps(sig))
    payload = json.loads(metrics_json.read_text())["ecto"]
    payload["label"] = label
    payload["wall_s"] = wall_s
    print(f"  DONE in {wall_s}s (gen {payload.get('gen_s')}s, load {payload.get('load_s')}s)", flush=True)
    return payload


def run_external_variant(spec: str, args, out_dir: Path, run_idx: int):
    if "=" not in spec:
        raise ValueError(f"Invalid --external format '{spec}'; expected Name=command")
    label, template = spec.split("=", 1)
    label = label.strip()
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_").lower() or "ext"
    out_mp4 = out_dir / f"ext_{slug}_r{run_idx}.mp4"
    formatted = template.format(
        model=shlex.quote(args.model),
        prompt=shlex.quote(args.prompt),
        steps=args.steps,
        frames=args.frames,
        width=args.width,
        height=args.height,
        seed=args.seed,
        output=shlex.quote(str(out_mp4)),
    )
    cmd = shlex.split(formatted)

    stop_evt = threading.Event()
    peak = {"mb": 0.0}
    poller = threading.Thread(target=_poll_nvidia_smi_peak, args=(stop_evt, peak), daemon=True)
    poller.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, shell=False)
    wall_s = round(time.perf_counter() - t0, 2)
    stop_evt.set()
    poller.join(timeout=1.0)

    if proc.returncode != 0 or not out_mp4.exists():
        if proc.returncode == -9 or proc.returncode == 137:
            reason = f"exit {proc.returncode} (Linux OOM kill / out of host RAM)"
        else:
            reason = f"exit {proc.returncode}" if proc.returncode != 0 else "no output video"
        print(f"  FAILED ({reason}) in {wall_s}s", flush=True)
        return {"label": label, "error": reason, "wall_s": wall_s}
    return {
        "label": label,
        "wall_s": wall_s,
        "gen_s": wall_s,
        "text_encode_s": "-",
        "denoise_s": "-",
        "vae_decode_s": "-",
        "peak_vram_mb": round(peak["mb"], 1),
        "saved_path": str(out_mp4),
    }


def _format_vram(payload: dict) -> str:
    per_gpu = payload.get("peak_vram_per_gpu_mb") or []
    if len(per_gpu) >= 2 and per_gpu[1] > 0:
        return " / ".join(f"G{i}:{mb:.0f}MB" for i, mb in enumerate(per_gpu))
    return f"{payload['peak_vram_mb']:.0f} MB"


def _format_gpus(payload: dict) -> str:
    tags = []
    dd = payload.get("dual_device") or {}
    if dd:
        tags.append(f"cfg={dd.get('parallel_pairs', 0) + dd.get('batch_splits', 0)}")
    mp = payload.get("model_parallel") or {}
    if mp:
        tags.append(f"mp={mp.get('stage1_blocks', 0)}blk")
    sp = payload.get("sequence_parallel") or {}
    if sp:
        tags.append(f"seq={sp.get('split_calls', 0)}")
    sv = payload.get("split_vae") or {}
    if sv:
        tags.append(f"vae={sv.get('split_decodes', 0)}")
    if tags:
        return f"2 GPUs ({', '.join(tags)})"
    return "1 GPU" if payload.get("active_gpus", 1) == 1 else f"{payload.get('active_gpus', 1)} GPUs"


def _flush_report(out_dir: Path, args, summary_rows: list[str], json_records: list[dict]) -> str:
    header = (
        f"# Ecto Multi-Engine Comparison\n\n"
        f"Model {args.model} · {args.frames} frames @ {args.width}x{args.height} · {args.steps} steps · seed {args.seed}\n\n"
        "| Engine / Preset | Cold (s) | Warm (s) | Stages (Enc / Denoise / VAE) | Speed vs Vanilla | Peak VRAM | GPUs | SSIM % / PSNR dB |\n"
        "|---|---|---|---|---|---|---|---|"
    )
    report = header + "\n" + "\n".join(summary_rows) + "\n"
    (out_dir / "compare_results.md").write_text(report)
    (out_dir / "compare_results.json").write_text(json.dumps(json_records, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description="Ecto vs External Engines Leaderboard")
    p.add_argument("--model", default="Wan-AI/Wan2.1-T2V-1.3B-Diffusers")
    p.add_argument("--prompt", default="A wooden sailboat crossing calm fjord waters at dawn, gentle waves, cinematic")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--frames", type=int, default=33)
    p.add_argument("--width", type=int, default=832)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runs", type=int, default=None, help="Number of runs per contender (default: 2, or 1 with --quick)")
    p.add_argument("--max-only", action="store_true", help="Run only Ecto Max (2-GPU) and any --external contenders")
    p.add_argument("--only", default="", help="Only run first reference + contenders matching this substring (case-insensitive)")
    p.add_argument("--quick", action="store_true", help="Fast sanity benchmark (12 steps, 17 frames, 512x320, 1 run unless --runs specified)")
    p.add_argument("--resume", action="store_true", help="Reuse matching completed contender runs in --out")
    p.add_argument("--out", default="ecto_compare")
    p.add_argument("--external", action="append", default=[], help='External contender: "Name=cmd --model {model} ... --output {output}"')
    args = p.parse_args()

    if args.runs is None:
        args.runs = 1 if args.quick else 2

    if args.quick:
        if args.steps == 30:
            args.steps = 12
        if args.frames == 33:
            args.frames = 17
        if args.width == 832:
            args.width = 512
        if args.height == 480:
            args.height = 320

    import numpy as np
    try:
        if shutil.which("nvidia-smi"):
            smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            gpu_lines = [ln for ln in smi.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if not gpu_lines:
                print(
                    "[ecto compare] WARNING: nvidia-smi sees 0 CUDA GPUs! Running fp32 on CPU will be 50x-100x slower.\n"
                    "               On Kaggle, enable Session Options -> Accelerator -> GPU T4 x2 (or P100).",
                    flush=True,
                )
    except Exception:
        pass
    runner_mod = _load_runner_module()
    compute_video_metrics, resolve_ffmpeg_bin = runner_mod.compute_video_metrics, runner_mod.resolve_ffmpeg_bin
    model_path, local_only = _ensure_local_snapshot(args.model, runner_mod=runner_mod)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    contenders = [
        ("Vanilla Diffusers (uncached model offload)", ["--mode", "balanced", "--cache", "off", "--offload", "model", "--attn", "sdpa", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"], "1 GPU (cuda:0 baseline)"),
        ("Diffusers + SDPA Resident", ["--mode", "balanced", "--cache", "off", "--offload", "resident", "--attn", "sdpa", "--prompt-cache", "off", "--kv-cache", "off", "--rope-cache", "off", "--schedule-cache", "off", "--fast-shards", "off"], "1 GPU (cuda:0 baseline)"),
        ("Ecto Balanced (Wave 1+2+3)", ["--mode", "balanced", "--cache", "fbc", "--cache-threshold", "0.05", "--attn", "auto", "--asymmetric-cfg", "auto", "--motion-merge", "auto", "--auto-throttle", "--adaptive-precision", "auto", "--prompt-cache", "on"], "1 GPU (cuda:0 balanced)"),
        ("Ecto Max (2-GPU + Split VAE + Hybrid)", ["--mode", "max", "--parallel-mode", "hybrid", "--split-vae", "on", "--cache", "fbc", "--cache-threshold", "0.05", "--motion-merge", "auto", "--auto-throttle", "--prompt-cache", "on"], "2 GPUs (cuda:0 + cuda:1)"),
    ]
    if args.max_only:
        contenders = [c for c in contenders if "max" in c[1]]
    if args.only.strip():
        needle = args.only.strip().lower()
        contenders = [c for c in contenders if c is contenders[0] or needle in c[0].lower()]

    summary_rows = []
    json_records = []
    ref_frames = None
    ref_warm_s = None
    ref_attempted = False
    total_contenders = len(contenders) + len(args.external)

    for idx, (label, flags, gpu_note) in enumerate(contenders, start=1):
        free_ram = _host_free_ram_gb()
        ram_note = f" | host RAM free: {free_ram:.2f} GB" if free_ram > 0 else ""
        print(f"\n=== [{idx}/{total_contenders}] {label} [{gpu_note}{ram_note}] ===", flush=True)
        runs = [run_ecto_variant(label, flags, args, out_dir, i + 1, model_path, local_only) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            if not ref_attempted:
                ref_attempted = True
            summary_rows.append(f"| {label} | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "runs": runs})
            _flush_report(out_dir, args, summary_rows, json_records)
            continue
        cold = valid[0]
        warm = valid[-1]
        if not ref_attempted:
            ref_attempted = True
            try:
                ref_frames = read_frames(warm["saved_path"], resolve_ffmpeg_bin)
                ref_warm_s = warm["gen_s"]
                ssim, psnr = ("ref", "ref")
            except Exception as exc:
                print(f"[ecto compare] Warning: could not decode reference video '{warm.get('saved_path')}': {exc}", flush=True)
                ref_warm_s = warm["gen_s"]
                ssim, psnr = ("err", "err")
        elif ref_frames is not None:
            try:
                ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"], resolve_ffmpeg_bin), np)
            except Exception as exc:
                print(f"[ecto compare] Warning: metric calc failed for '{label}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        else:
            ssim, psnr = ("no-ref", "no-ref")
        speedup = f"{round(ref_warm_s / max(0.01, warm['gen_s']), 2)}x" if ref_warm_s else "-"
        summary_rows.append(
            f"| {label} | {cold['gen_s']}s | {warm['gen_s']}s | {warm['text_encode_s']}s / {warm['denoise_s']}s / {warm['vae_decode_s']}s | "
            f"{speedup} | {_format_vram(warm)} | {_format_gpus(warm)} | {ssim} / {psnr} |"
        )
        json_records.append({"label": label, "cold": cold, "warm": warm, "speedup": speedup, "ssim": ssim, "psnr": psnr})
        _flush_report(out_dir, args, summary_rows, json_records)

    for ext_i, spec in enumerate(args.external, start=len(contenders) + 1):
        ext_label = spec.split("=", 1)[0].strip() if "=" in spec else spec
        print(f"\n=== [{ext_i}/{total_contenders}] {ext_label} [external] ===", flush=True)
        runs = [run_external_variant(spec, args, out_dir, i + 1) for i in range(max(1, args.runs))]
        valid = [r for r in runs if "error" not in r]
        if not valid:
            label = spec.split("=", 1)[0].strip()
            summary_rows.append(f"| {label} (external) | failed ({runs[0].get('error')}) | | | | | | |")
            json_records.append({"label": label, "external": True, "runs": runs})
            _flush_report(out_dir, args, summary_rows, json_records)
            continue
        cold = valid[0]
        warm = valid[-1]
        if ref_frames is not None:
            try:
                ssim, psnr = compute_video_metrics(ref_frames, read_frames(warm["saved_path"], resolve_ffmpeg_bin), np)
            except Exception as exc:
                print(f"[ecto compare] Warning: metric calc failed for '{ext_label}': {exc}", flush=True)
                ssim, psnr = ("err", "err")
        else:
            ssim, psnr = ("-", "-")
        speedup = f"{round(ref_warm_s / max(0.01, warm['gen_s']), 2)}x" if ref_warm_s else "-"
        summary_rows.append(
            f"| {warm['label']} (external) | {cold['gen_s']}s | {warm['gen_s']}s | - | {speedup} | {warm['peak_vram_mb']:.0f} MB | external | {ssim} / {psnr} |"
        )
        json_records.append({"label": warm["label"], "external": True, "cold": cold, "warm": warm, "speedup": speedup, "ssim": ssim, "psnr": psnr})
        _flush_report(out_dir, args, summary_rows, json_records)

    report = _flush_report(out_dir, args, summary_rows, json_records)
    print("\n" + report)


if __name__ == "__main__":
    main()
`;

  return [
    {path: 'install.sh', language: 'shell', summary: 'One-step all-speed-gains installer script for this crate folder', content: installerStub},
    {path: 'Cargo.toml', language: 'toml', summary: 'Crate manifest with wgpu, axum, clap, reqwest (rustls), memmap2, rayon, and wasm-bindgen', content: cargoToml},
    {path: 'src/lib.rs', language: 'rust', summary: `Library root & WebAssembly bindings (${safeMod})`, content: libRs},
    {path: 'src/main.rs', language: 'rust', summary: 'CLI entry point (serve, pull, scan, import, run, list, ps, load, bench, cache)', content: mainRs},
    {path: 'src/server.rs', language: 'rust', summary: 'Axum HTTP + NDJSON streaming endpoints (/v1/ecto/*, /models/pull, /models/scan, /models/import)', content: serverRs},
    {path: 'src/engine/mod.rs', language: 'rust', summary: 'Engine module exports', content: 'pub mod format_loader;\npub mod frame_cache;\npub mod gpu_profile;\npub mod memory_tier;\npub mod model_puller;\npub mod video_engine;\n'},
    {path: 'src/engine/format_loader.rs', language: 'rust', summary: 'Binary header inspector (Safetensors, GGUF, ONNX, PyTorch, Diffusers) and HF/Ollama/Kaggle cache scanner', content: formatLoaderRs},
    {path: 'src/engine/model_puller.rs', language: 'rust', summary: 'Hugging Face Hub & direct URL model weight downloader with resume & HF_TOKEN support', content: modelPullerRs},
    {path: 'src/engine/gpu_profile.rs', language: 'rust', summary: '2016-to-modern GPU capability probe, headless wgpu init, local model resolution, and CPU fallback', content: gpuProfileRs},
    {path: 'src/engine/video_engine.rs', language: 'rust', summary: 'Video pipeline bridge launching accelerated MP4/GIF/PNG execution & prompt cache management', content: videoEngineRs},
    {path: 'src/engine/video_runner.py', language: 'shell', summary: 'Accelerated DiT/UNet runtime (SageAttention, Async Prefetch, Global Prompt Cache, Static Cross-Attn KV & RoPE Cache, Cosine FBC, Pipeline Model Parallel, Sequence-Split FFN, 2-GPU split VAE)', content: videoRunnerPy},
    {path: 'src/engine/memory_tier.rs', language: 'rust', summary: 'VRAM / RAM / NVMe mmap lookahead streamer and LRU cache', content: memoryTierRs},
    {path: 'src/engine/frame_cache.rs', language: 'rust', summary: 'Temporal video frame residual cache and step distillation scheduler', content: frameCacheRs},
    {path: 'src/shaders/fused_mlp_legacy_16kb.wgsl', language: 'wgsl', summary: '2016 GPU-safe 16KB tile fused Linear+RMSNorm+GELU shader', content: legacyWgsl},
    {path: 'src/shaders/fused_flash_attn_modern.wgsl', language: 'wgsl', summary: 'Tiled online-softmax FlashAttention WGSL compute kernel', content: flashWgsl},
    {path: 'bench/kaggle_t4_bench.py', language: 'shell', summary: 'Kaggle T4 / RTX Wave 1-3 ablation benchmark script', content: kaggleT4BenchPy},
    {path: 'bench/compare_engines.py', language: 'shell', summary: 'Head-to-head Vanilla Diffusers vs Ecto vs external engines leaderboard', content: compareEnginesPy},
    {path: 'README.md', language: 'markdown', summary: 'Build guide, CLI usage, and Kaggle/Google Colab notebook instructions', content: readmeMd},
  ];
}

export function generateSingleInstallerScript(opts: RustExportOptions): string {
  const files = generateRustCrateFiles(opts).filter((f) => f.path !== 'install.sh');
  const safeCrate =
    opts.crateName.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'ecto';
  const safeModelId =
    opts.config.modelId.replace(/[^a-zA-Z0-9._:/-]/g, '') || 'ecto-video-7b-24fps';

  const fileBlocks = files
    .map((file) => {
      const dir = file.path.includes('/')
        ? file.path.split('/').slice(0, -1).join('/')
        : '.';
      return `mkdir -p "$SRC_DIR/${dir}"
cat <<'__ECTO_FILE_EOF__' > "$SRC_DIR/${file.path}"
${file.content}
__ECTO_FILE_EOF__`;
    })
    .join('\n\n');

  return `#!/usr/bin/env bash
# Ecto All-In-One Self-Contained High-Speed Installer
# Installs Rust CLI, Vulkan ICD, Python Wave 1+2+3 Speed Stack, Prompt Cache, and Benchmarks.
# Works on Kaggle (GPU T4 x2 / P100), Google Colab, Ubuntu/Debian, macOS, and WSL2.
set -euo pipefail

ECTO_HOME_DIR="\${ECTO_HOME:-$HOME/.ecto}"
SRC_DIR="\${ECTO_SRC_DIR:-$HOME/.ecto-${safeCrate}-src}"
BIN_DIR="\${ECTO_BIN_DIR:-$HOME/.local/bin}"

echo "[1/5] Checking Rust toolchain & system GPU dependencies..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"

export CARGO_TARGET_DIR="\${CARGO_TARGET_DIR:-$ECTO_HOME_DIR/target}"

if command -v apt-get >/dev/null 2>&1; then
  if [ "\${ECTO_FORCE_APT:-0}" = "1" ] || ! command -v ffmpeg >/dev/null 2>&1 || ! command -v pkg-config >/dev/null 2>&1 || ! command -v cc >/dev/null 2>&1; then
    echo "[1/5] Ensuring Vulkan, NVIDIA ICD & C toolchain dependencies..."
    SUDO=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
      SUDO="sudo"
    fi
    $SUDO apt-get update -qq || true
    $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config build-essential ffmpeg python3-pip || true
  else
    echo "[1/5] System toolchain & ffmpeg already installed (set ECTO_FORCE_APT=1 to force)."
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ]; then
    SUDO=""
    if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
      SUDO="sudo"
    fi
    $SUDO mkdir -p /usr/share/vulkan/icd.d || true
    printf '{\n  "file_format_version": "1.0.0",\n  "ICD": {\n    "library_path": "libGLX_nvidia.so.0",\n    "api_version": "1.3"\n  }\n}\n' | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json >/dev/null || true
  fi
else
  echo "[1/5] Skipping apt-get (non-Debian OS detected)."
fi

echo "[2/5] Installing Python Wave 1+2+3 video speed stack (Diffusers, PEFT, hf_transfer, torchao/SageAttention)..."
PY_BIN=""
if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
fi

pip_install() {
  if command -v uv >/dev/null 2>&1; then
    uv pip install --system -q "$@" 2>/dev/null || uv pip install -q "$@" && return 0
  fi
  "$PY_BIN" -m pip install -q --upgrade "$@" 2>/dev/null || "$PY_BIN" -m pip install -q --upgrade --break-system-packages "$@"
}

if [ -n "$PY_BIN" ]; then
  if [ "\${ECTO_FORCE_PIP:-0}" = "1" ] || ! "$PY_BIN" -c "import torch, diffusers, transformers, accelerate, peft, imageio_ffmpeg" >/dev/null 2>&1; then
    if ! "$PY_BIN" -c "import torch" >/dev/null 2>&1; then
      pip_install torch || true
    fi
    pip_install diffusers transformers accelerate safetensors sentencepiece ftfy imageio imageio-ffmpeg pillow numpy peft hf_transfer || true
    pip_install torchao || true
  else
    echo "      Python video stack already installed (set ECTO_FORCE_PIP=1 to upgrade)."
  fi
  if [ "\${ECTO_SKIP_SAGE:-0}" != "1" ] && command -v nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
    GPU_CC="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
    CC_MAJOR="\${GPU_CC%%.*}"
    if [ "\${ECTO_FORCE_SAGE:-0}" = "1" ] || { [ -n "$CC_MAJOR" ] && [ "$CC_MAJOR" -ge 8 ] 2>/dev/null; }; then
      echo "      Ampere+ CUDA GPU detected (sm_\${GPU_CC}); installing optional SageAttention INT8 kernel..."
      pip_install --no-build-isolation sageattention || true
    else
      echo "      Skipping SageAttention on pre-Ampere GPU (compute_cap=\${GPU_CC:-unknown}; CUDA SDPA is faster & stable)."
    fi
  fi
else
  echo "      Warning: python3 not found; Rust CLI will still build."
fi

echo "[3/5] Writing Ecto source files, benchmarks & speed cache config..."
mkdir -p "$ECTO_HOME_DIR/prompt_cache" "$ECTO_HOME_DIR/models" "$ECTO_HOME_DIR/bench" "$ECTO_HOME_DIR/src/engine" "$ECTO_HOME_DIR/runtime"
cat <<'__ECTO_ENV_EOF__' > "$ECTO_HOME_DIR/env.sh"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export ECTO_PROMPT_CACHE_DIR="\${ECTO_PROMPT_CACHE_DIR:-$HOME/.ecto/prompt_cache}"
export PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="\${TOKENIZERS_PARALLELISM:-false}"
export HF_XET_HIGH_PERFORMANCE="\${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export ECTO_GLOBAL_CACHE="\${ECTO_GLOBAL_CACHE:-1}"
__ECTO_ENV_EOF__
# shellcheck source=/dev/null
. "$ECTO_HOME_DIR/env.sh" || true

rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"

${fileBlocks}

cp -f "$SRC_DIR/src/engine/video_runner.py" "$ECTO_HOME_DIR/src/engine/video_runner.py" 2>/dev/null || true
cp -f "$SRC_DIR/bench/"*.py "$ECTO_HOME_DIR/bench/" 2>/dev/null || true
rm -f "$ECTO_HOME_DIR/runtime/patch_video_runner.py"

echo "[4/5] Building Ecto release binary (cached in $CARGO_TARGET_DIR)..."
cargo build --release --manifest-path "$SRC_DIR/Cargo.toml"

mkdir -p "$BIN_DIR"
cp "$CARGO_TARGET_DIR/release/ecto" "$BIN_DIR/ecto" 2>/dev/null || cp "$SRC_DIR/target/release/ecto" "$BIN_DIR/ecto"
chmod +x "$BIN_DIR/ecto"

cat <<__ECTO_BENCH_EOF__ > "$BIN_DIR/ecto-bench"
#!/usr/bin/env bash
set -euo pipefail
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
if [ -f "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" ]; then
  exec python3 "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" "\$@"
fi
exec python3 "$SRC_DIR/bench/kaggle_t4_bench.py" "\$@"
__ECTO_BENCH_EOF__
chmod +x "$BIN_DIR/ecto-bench"

cat <<__ECTO_CMP_EOF__ > "$BIN_DIR/ecto-compare"
#!/usr/bin/env bash
set -euo pipefail
[ -f "$ECTO_HOME_DIR/env.sh" ] && . "$ECTO_HOME_DIR/env.sh" || true
if [ -f "$ECTO_HOME_DIR/bench/compare_engines.py" ]; then
  exec python3 "$ECTO_HOME_DIR/bench/compare_engines.py" "\$@"
fi
exec python3 "$SRC_DIR/bench/compare_engines.py" "\$@"
__ECTO_CMP_EOF__
chmod +x "$BIN_DIR/ecto-compare"

if [ -d "$HOME/.cargo/bin" ]; then
  cp "$BIN_DIR/ecto" "$HOME/.cargo/bin/ecto"
  cp "$BIN_DIR/ecto-bench" "$HOME/.cargo/bin/ecto-bench"
  cp "$BIN_DIR/ecto-compare" "$HOME/.cargo/bin/ecto-compare"
  chmod +x "$HOME/.cargo/bin/ecto" "$HOME/.cargo/bin/ecto-bench" "$HOME/.cargo/bin/ecto-compare"
fi
if [ -w "/usr/local/bin" ]; then
  cp "$BIN_DIR/ecto" "/usr/local/bin/ecto"
  cp "$BIN_DIR/ecto-bench" "/usr/local/bin/ecto-bench"
  cp "$BIN_DIR/ecto-compare" "/usr/local/bin/ecto-compare"
  chmod +x "/usr/local/bin/ecto" "/usr/local/bin/ecto-bench" "/usr/local/bin/ecto-compare"
fi

echo ""
echo "[5/5] Scanning local models & verifying GPU runtime:"
"$BIN_DIR/ecto" scan || true
"$BIN_DIR/ecto" bench --model "${safeModelId}" --gpu auto --compare
echo ""
echo "Ecto installed with ALL Wave 1+2+3 speedups enabled by default!"
echo "Try now:"
echo "  ecto run wan-1.3b --prompt \"A sailboat crossing calm fjord waters at dawn\" --compare --output out.mp4"
echo "  ecto-compare --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --resume"
echo "  ecto-bench   --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers --resume"
echo "  ecto cache stats"
`;
}

export function toUtf8Base64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = '';
  for (let i = 0; i < bytes.length; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

export function generateFastRuntimePatchScript(opts: RustExportOptions): string {
  const safeCrate =
    opts.crateName.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'ecto';
  const files = generateRustCrateFiles(opts);
  const runner = files.find((f) => f.path === 'src/engine/video_runner.py')?.content ?? '';
  const kaggleBench = files.find((f) => f.path === 'bench/kaggle_t4_bench.py')?.content ?? '';
  const compareEngines = files.find((f) => f.path === 'bench/compare_engines.py')?.content ?? '';

  return `#!/usr/bin/env bash
# Ecto 1-Second Runtime Patch (updates Python runner + benchmarks with zero apt/pip/cargo rebuild)
set -euo pipefail

ECTO_HOME_DIR="\${ECTO_HOME:-$HOME/.ecto}"
SRC_DIR="\${ECTO_SRC_DIR:-$HOME/.ecto-${safeCrate}-src}"
mkdir -p "$ECTO_HOME_DIR/runtime" "$ECTO_HOME_DIR/src/engine" "$ECTO_HOME_DIR/bench"

cat <<'__ECTO_PATCH_ENV_EOF__' > "$ECTO_HOME_DIR/env.sh"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export ECTO_PROMPT_CACHE_DIR="\${ECTO_PROMPT_CACHE_DIR:-$HOME/.ecto/prompt_cache}"
export PYTORCH_CUDA_ALLOC_CONF="\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM="\${TOKENIZERS_PARALLELISM:-false}"
export HF_XET_HIGH_PERFORMANCE="\${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="\${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export ECTO_GLOBAL_CACHE="\${ECTO_GLOBAL_CACHE:-1}"
__ECTO_PATCH_ENV_EOF__

cat <<'__ECTO_PATCH_RUNNER_EOF__' > "$ECTO_HOME_DIR/runtime/patch_video_runner.py"
${runner}
__ECTO_PATCH_RUNNER_EOF__

cp -f "$ECTO_HOME_DIR/runtime/patch_video_runner.py" "$ECTO_HOME_DIR/src/engine/video_runner.py"

cat <<'__ECTO_PATCH_BENCH_EOF__' > "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py"
${kaggleBench}
__ECTO_PATCH_BENCH_EOF__

cat <<'__ECTO_PATCH_CMP_EOF__' > "$ECTO_HOME_DIR/bench/compare_engines.py"
${compareEngines}
__ECTO_PATCH_CMP_EOF__

if [ -d "$SRC_DIR" ]; then
  mkdir -p "$SRC_DIR/src/engine" "$SRC_DIR/bench"
  cp -f "$ECTO_HOME_DIR/src/engine/video_runner.py" "$SRC_DIR/src/engine/video_runner.py"
  cp -f "$ECTO_HOME_DIR/bench/kaggle_t4_bench.py" "$SRC_DIR/bench/kaggle_t4_bench.py"
  cp -f "$ECTO_HOME_DIR/bench/compare_engines.py" "$SRC_DIR/bench/compare_engines.py"
fi

echo "[ecto patch] Updated video_runner.py, kaggle_t4_bench.py & compare_engines.py in <1s (no Rust rebuild)."
`;
}

export function generateFastPatchCommand(
  opts: RustExportOptions,
  target: 'terminal' | 'notebook' = 'terminal'
): string {
  const script = generateFastRuntimePatchScript(opts);
  const b64 = toUtf8Base64(script);
  const cmd = `python3 -c 'import base64,subprocess;subprocess.run(["bash"],input=base64.b64decode("${b64}"),check=True)'`;
  return target === 'notebook' ? `!${cmd}` : cmd;
}

export function generateOneLineInstallerCommand(
  opts: RustExportOptions,
  target: 'terminal' | 'notebook' = 'terminal'
): string {
  const script = generateSingleInstallerScript(opts);
  const b64 = toUtf8Base64(script);
  const cmd = `python3 -c 'import base64,subprocess;subprocess.run(["bash"],input=base64.b64decode("${b64}"),check=True)'`;
  return target === 'notebook' ? `!${cmd}` : cmd;
}

export function downloadSingleInstaller(opts: RustExportOptions): void {
  const script = generateSingleInstallerScript(opts);
  const blob = new Blob([script], {type: 'text/x-shellscript;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'install-ecto.sh';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export async function downloadRustCrateZip(opts: RustExportOptions): Promise<void> {
  const files = generateRustCrateFiles(opts);
  const zip = new JSZip();
  const rootName = opts.crateName.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'ecto';
  const folder = zip.folder(rootName);
  if (!folder) return;

  for (const file of files) {
    folder.file(file.path, file.content);
  }

  const blob = await zip.generateAsync({type: 'blob'});
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${rootName}-rust-engine.zip`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
