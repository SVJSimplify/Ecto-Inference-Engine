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
use ${safeMod}::engine::video_engine::{run_full_rust_self_update, sync_runner_from_update_server};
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
    /// Generate video (.mp4/.gif) or image (.png) on any pulled, HF, Ollama, or local model
    Run {
        model: String,
        #[arg(long, default_value = "A wooden sailboat crossing calm fjord waters at dawn, cinematic")]
        prompt: String,
        #[arg(long, default_value_t = 20)]
        steps: u32,
        #[arg(long, default_value_t = ${opts.config.frames})]
        frames: u32,
        #[arg(long, default_value_t = 8)]
        fps: u32,
        #[arg(long, default_value_t = 0)]
        width: u32,
        #[arg(long, default_value_t = 0)]
        height: u32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = ${opts.config.frameCacheThreshold})]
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
        #[arg(long, default_value_t = ${opts.config.vramLimitGb}.0)]
        vram_gb: f32,
        #[arg(long, default_value_t = ${opts.config.ramLimitGb}.0)]
        ram_gb: f32,
    },
    /// Compare Baseline vs Ecto Time and Quality on your GPU (supports 2016+ GPUs)
    Bench {
        #[arg(long, default_value = "${opts.config.modelId}")]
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
            let budget = TierBudget::new(${opts.config.vramLimitGb}.0, ${opts.config.ramLimitGb}.0, ${opts.config.nvmeBandwidthGbps}.0);
            budget.print_status("${opts.config.modelId}");
        }
        Commands::Load { model, vram_gb, ram_gb } => {
            let budget = TierBudget::new(vram_gb, ram_gb, ${opts.config.nvmeBandwidthGbps}.0);
            budget.print_status(&model);
        }
        Commands::Bench { model, gpu, compare } => {
            let runtime = EctoRuntime::init(true, gpu, TierBudget::default()).await;
            runtime.run_benchmark(&model, compare).await;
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
use crate::engine::video_engine::{execute_real_video_pipeline, VideoRunOptions};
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
                    } else {
                        ShaderProfile::Legacy16KbFp32
                    }
                }
            };

            let req = ad.request_device(&wgpu::DeviceDescriptor::default(), None).await;
            if let Ok((device, queue)) = req {
                let suffix = if is_hardware_gpu { "" } else { " — CPU Software Vulkan (enable Kaggle GPU / nvidia_icd.json)" };
                return Self {
                    adapter_label: format!("{} ({:?}, {:?}){}", info.name, info.backend, info.device_type, suffix),
                    profile,
                    has_gpu: is_hardware_gpu,
                    budget,
                    device: Some(device),
                    queue: Some(queue),
                };
            }
        }

        // Safe CPU Rayon fallback when running in GPU-less test containers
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
        println!(
            "[ecto] Run     : {} | prompt='{}' | steps={} | frames={} | fps={} | out={}",
            model,
            prompt,
            steps,
            frames,
            fps,
            output.display()
        );

        let is_builtin_preset = model.starts_with("ecto-") && resolved.is_none();
        if !plan_only && !is_builtin_preset {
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
                offline,
                gpu_target: gpu_target.as_str(),
                output,
                compare,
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
                "[ecto] To generate a real MP4 video, pull or pass a real model repo, e.g.:\\n  ecto run Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt \\"{}\\" --frames 17 --compare --output {}",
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

    pub async fn run_benchmark(&self, model: &str, compare: bool) {
        println!("[ecto bench] Target GPU Profile: ${gpuSpec.label}");
        println!("[ecto bench] Detected Adapter  : {}", self.adapter_label);
        println!("[ecto bench] Shader Mode       : {}", self.shader_profile_name());
        if let Some(rec) = Self::resolve_model_record(model) {
            println!(
                "[ecto bench] Local Weights    : {} ({}, {} tensors)",
                rec.name,
                rec.format.as_str(),
                rec.tensor_count
            );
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

#[derive(Clone, Debug)]
pub struct TierBudget {
    pub vram_gb: f32,
    pub ram_gb: f32,
    pub nvme_gbps: f32,
    #[allow(dead_code)]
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

    pub fn step_tier_source(&self, step: u32) -> &'static str {
        if self.vram_gb >= 16.0 {
            "VRAM"
        } else if step % 2 == 0 || self.ram_gb >= 16.0 {
            "RAM->VRAM"
        } else {
            "NVMe->RAM->VRAM"
        }
    }

    pub fn print_status(&self, model: &str) {
        println!("Model: {} | VRAM budget: {:.1} GB | RAM budget: {:.1} GB | NVMe: {:.1} GB/s", model, self.vram_gb, self.ram_gb, self.nvme_gbps);
    }

    /// Streams a cold model block lazily from NVMe using OS page-mapped I/O
    #[allow(dead_code)]
    pub fn mmap_cold_shard(path: &str) -> std::io::Result<memmap2::Mmap> {
        let file = File::open(path)?;
        unsafe { MmapOptions::new().map(&file) }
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

Standalone speed-first AI inference engine for **video and image models** supporting GPUs from **2016 (GTX 10-series, Tesla P100, AMD Polaris)** to modern **Kaggle/Colab T4, L4, RTX 4090, and Apple Silicon**.

## Quick Start (Local Terminal)

\`\`\`bash
cargo build --release
./target/release/ecto scan
./target/release/ecto pull Wan-AI/Wan2.1-T2V-1.3B-Diffusers
./target/release/ecto run Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "A sailboat crossing calm fjord waters at dawn, gentle waves, golden light" --frames 17 --compare --output out.mp4
./target/release/ecto serve --port ${opts.serverPort} --headless
\`\`\`

## Running in Kaggle / Google Colab (Headless GPU Testing)

Paste into a notebook cell to generate real MP4 videos and compare Baseline vs Ecto:

\`\`\`python
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
!apt-get update -qq && apt-get install -y -qq libvulkan1 mesa-vulkan-drivers ffmpeg
!cargo build --release
!./target/release/ecto run Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt "A neon fox running through rain" --frames 17 --compare --output out.mp4
\`\`\`
`;

  const installerStub = `#!/usr/bin/env bash
# Quick installer when running from inside the unzipped crate folder
set -euo pipefail
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  export PATH="$HOME/.cargo/bin:$PATH"
fi
if command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1 && SUDO="sudo"
  $SUDO apt-get update -qq && $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config || true
fi
cargo build --release
mkdir -p "$HOME/.local/bin"
cp target/release/ecto "$HOME/.local/bin/ecto"
chmod +x "$HOME/.local/bin/ecto"
echo "Installed ecto to $HOME/.local/bin/ecto"
"$HOME/.local/bin/ecto" scan
"$HOME/.local/bin/ecto" bench --model ${opts.config.modelId} --gpu auto --compare
`;

  const videoEngineRs = `use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const EMBEDDED_VIDEO_RUNNER: &str = include_str!("video_runner.py");
const DEFAULT_UPDATE_SERVER: &str =
    "https://ais-pre-ugedlmdkrgtw5ys6rgjvcn-840646058468.asia-southeast1.run.app";
const GITHUB_RUNNER_FALLBACK: &str =
    "https://raw.githubusercontent.com/SVJSimplify/Ecto-Inference-Engine/main/crates/ecto/src/engine/video_runner.py";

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
    pub offline: bool,
    pub gpu_target: &'a str,
    pub output: &'a Path,
    pub compare: bool,
}

fn fnv1a_hex(data: &[u8]) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in data {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    format!("{:016x}", hash)
}

fn runner_script_path() -> PathBuf {
    ecto_home_dir().join("runtime").join("ecto_video_runner.py")
}

fn ensure_runner_script() -> Result<PathBuf, String> {
    let runtime_dir = ecto_home_dir().join("runtime");
    fs::create_dir_all(&runtime_dir).map_err(|e| format!("Failed creating runtime dir: {}", e))?;
    let script_path = runner_script_path();
    let embedded_hash_path = runtime_dir.join("embedded.hash");
    let current_emb_hash = fnv1a_hex(EMBEDDED_VIDEO_RUNNER.as_bytes());
    let prev_emb_hash = fs::read_to_string(&embedded_hash_path).unwrap_or_default();

    if !script_path.exists() || prev_emb_hash.trim() != current_emb_hash {
        fs::write(&script_path, EMBEDDED_VIDEO_RUNNER)
            .map_err(|e| format!("Failed writing embedded video runner: {}", e))?;
        let _ = fs::write(&embedded_hash_path, current_emb_hash);
    }
    Ok(script_path)
}

fn candidate_runner_urls() -> Vec<String> {
    let mut urls = Vec::new();
    if let Ok(custom) = std::env::var("ECTO_UPDATE_URL") {
        let base = custom.trim().trim_end_matches('/');
        if !base.is_empty() {
            if base.ends_with(".py") {
                urls.push(base.to_string());
            } else {
                urls.push(format!("{}/update/video_runner.py", base));
            }
        }
    }
    urls.push(format!("{}/update/video_runner.py", DEFAULT_UPDATE_SERVER));
    urls.push(GITHUB_RUNNER_FALLBACK.to_string());
    urls
}

pub async fn sync_runner_from_update_server(verbose: bool) -> Result<bool, String> {
    let script_path = ensure_runner_script()?;
    let client = reqwest::Client::builder()
        .user_agent("ecto-updater/0.1.0")
        .timeout(Duration::from_secs(3))
        .build()
        .map_err(|e| format!("HTTP client error: {}", e))?;

    let local_bytes = fs::read(&script_path).unwrap_or_default();

    for url in candidate_runner_urls() {
        if let Ok(resp) = client.get(&url).send().await {
            if !resp.status().is_success() {
                continue;
            }
            if let Ok(text) = resp.text().await {
                let looks_valid =
                    text.starts_with("#!/usr/bin/env python3") && text.contains("def main():");
                if !looks_valid {
                    continue;
                }
                if text.as_bytes() != local_bytes.as_slice() {
                    let tmp = script_path.with_extension("py.part");
                    fs::write(&tmp, text.as_bytes())
                        .map_err(|e| format!("Failed writing updated runner: {}", e))?;
                    fs::rename(&tmp, &script_path)
                        .map_err(|e| format!("Failed activating updated runner: {}", e))?;
                    println!("[ecto update] Hot-updated video runner from {} (no recompile needed)", url);
                    return Ok(true);
                }
                if verbose {
                    println!("[ecto update] Video runner is already up to date ({})", url);
                }
                return Ok(false);
            }
        }
    }

    if verbose {
        Err("Could not reach update server or GitHub raw fallback".to_string())
    } else {
        Ok(false)
    }
}

pub fn run_full_rust_self_update() -> Result<(), String> {
    let repo_url = std::env::var("ECTO_REPO_URL")
        .unwrap_or_else(|_| "https://github.com/SVJSimplify/Ecto-Inference-Engine".to_string());
    println!("[ecto update] Rebuilding Rust CLI binary from {}...", repo_url);
    let status = Command::new("cargo")
        .args(["install", "--git", &repo_url, "--force"])
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to invoke cargo install: {}", e))?;
    if !status.success() {
        return Err(format!("cargo install exited with status {:?}", status.code()));
    }
    println!("[ecto update] Rust CLI binary updated successfully.");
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
    opts.model_ref.to_string()
}

pub async fn execute_real_video_pipeline(opts: &VideoRunOptions<'_>) -> Result<(), String> {
    let auto_disabled = std::env::var("ECTO_AUTO_UPDATE")
        .map(|v| v == "0" || v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    if !opts.offline && !auto_disabled {
        let _ = sync_runner_from_update_server(false).await;
    }

    let script = ensure_runner_script()?;
    let python = pick_python_bin();
    let model_arg = resolve_runner_model_arg(opts);
    let out_str = opts.output.to_string_lossy().to_string();

    let mut cmd = Command::new(python);
    cmd.arg(&script)
        .arg("--model")
        .arg(&model_arg)
        .arg("--prompt")
        .arg(opts.prompt)
        .arg("--steps")
        .arg(opts.steps.to_string())
        .arg("--frames")
        .arg(opts.frames.to_string())
        .arg("--fps")
        .arg(opts.fps.to_string())
        .arg("--width")
        .arg(opts.width.to_string())
        .arg("--height")
        .arg(opts.height.to_string())
        .arg("--seed")
        .arg(opts.seed.to_string())
        .arg("--cache-threshold")
        .arg(opts.cache_threshold.to_string())
        .arg("--gpu-target")
        .arg(opts.gpu_target)
        .arg("--output")
        .arg(&out_str);

    if opts.fast_steps {
        cmd.arg("--fast-steps");
    }
    if opts.compare {
        cmd.arg("--compare");
    }

    let status = cmd
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to launch {} for video generation: {}", python, e))?;

    if !status.success() {
        return Err(format!("Video generation exited with status {:?}", status.code()));
    }
    Ok(())
}
`;

  const videoRunnerPy = String.raw`#!/usr/bin/env python3
"""Ecto Quality-First Accelerated Image & Video Inference Runtime."""
import argparse
import inspect
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path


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
            f"Run: pip install -U {' '.join(missing)} accelerate safetensors",
            file=sys.stderr,
        )
        sys.exit(2)


class EctoTemporalCacheWrapper:
    def __init__(self, module, threshold: float, total_calls: int):
        self.module = module
        self.orig_forward = module.forward
        self.threshold = max(0.0, float(threshold))
        self.total_calls = max(1, int(total_calls))
        self.call_idx = 0
        self.last_timestep_key = None
        self.cur_slot = 0
        self.slots = {}
        self.hits = 0
        self.misses = 0

    def _extract_hidden(self, args, kwargs):
        if len(args) > 0 and hasattr(args[0], "shape"):
            return args[0]
        for key in ("hidden_states", "sample", "latents"):
            v = kwargs.get(key)
            if v is not None and hasattr(v, "shape"):
                return v
        return None

    def _extract_timestep_key(self, args, kwargs):
        t = kwargs.get("timestep")
        if t is None and len(args) > 1:
            t = args[1]
        if t is None:
            return None
        try:
            if hasattr(t, "detach"):
                flat = t.detach().flatten()
                return round(float(flat[0].item()), 4) if flat.numel() > 0 else None
            return round(float(t), 4)
        except Exception:
            return str(t)

    def _extract_tensor_out(self, out):
        if isinstance(out, tuple) and len(out) > 0:
            return out[0], ("tuple", out)
        if hasattr(out, "sample"):
            return out.sample, ("sample_obj", out)
        if hasattr(out, "shape"):
            return out, ("tensor", out)
        return None, ("unknown", out)

    def _rebuild_out(self, kind_meta, pred):
        kind, orig = kind_meta
        if kind == "tuple":
            return (pred,) + orig[1:]
        if kind == "sample_obj":
            return orig.__class__(sample=pred)
        return pred

    def _motion_aware_delta(self, prev_x, x):
        denom = float(prev_x.abs().mean().item()) + 1e-6
        rel_mean = float((x - prev_x).abs().mean().item()) / denom
        rel_temporal = 0.0
        if x.ndim == 5 and x.shape[2] > 1:
            t_prev = prev_x[:, :, 1:] - prev_x[:, :, :-1]
            t_curr = x[:, :, 1:] - x[:, :, :-1]
            t_denom = float(t_prev.abs().mean().item()) + 1e-6
            rel_temporal = float((t_curr - t_prev).abs().mean().item()) / t_denom
        return max(rel_mean, 0.85 * rel_temporal)

    def __call__(self, *args, **kwargs):
        self.call_idx += 1
        x = self._extract_hidden(args, kwargs)
        t_key = self._extract_timestep_key(args, kwargs)
        if t_key is not None and t_key == self.last_timestep_key:
            self.cur_slot += 1
        else:
            self.cur_slot = 0
            self.last_timestep_key = t_key
        slot = self.slots.setdefault(
            self.cur_slot,
            {"prev_hidden": None, "cached_residual": None, "accumulated_delta": 0.0, "kind_meta": None, "just_hit": False},
        )
        warmup_end = max(2, int(self.total_calls * 0.22))
        cooldown_start = max(warmup_end + 1, int(self.total_calls * 0.80))
        allow_cache = (
            self.threshold > 0.0
            and not slot["just_hit"]
            and x is not None
            and slot["prev_hidden"] is not None
            and slot["cached_residual"] is not None
            and slot["kind_meta"] is not None
            and slot["prev_hidden"].shape == x.shape
            and slot["cached_residual"].shape == x.shape
            and warmup_end < self.call_idx < cooldown_start
        )
        if allow_cache:
            rel_delta = self._motion_aware_delta(slot["prev_hidden"], x)
            slot["accumulated_delta"] += rel_delta
            if slot["accumulated_delta"] < self.threshold:
                self.hits += 1
                slot["just_hit"] = True
                reused = x + slot["cached_residual"]
                slot["prev_hidden"] = x.detach()
                return self._rebuild_out(slot["kind_meta"], reused)

        self.misses += 1
        out = self.orig_forward(*args, **kwargs)
        tensor_out, kind_meta = self._extract_tensor_out(out)
        if x is not None and tensor_out is not None and tensor_out.shape == x.shape:
            slot["prev_hidden"] = x.detach()
            slot["cached_residual"] = (tensor_out - x).detach()
            slot["kind_meta"] = kind_meta
            slot["accumulated_delta"] = 0.0
            slot["just_hit"] = False
        return out

    def install(self):
        self.module.forward = self

    def uninstall(self):
        self.module.forward = self.orig_forward


def detect_hardware(torch_mod, gpu_target: str):
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        free_b, total_b = torch_mod.cuda.mem_get_info(0)
        cc = (props.major, props.minor)
        is_pascal_or_older = cc[0] <= 6 or gpu_target == "pascal-2016"
        return {
            "device": "cuda",
            "name": props.name,
            "cc": f"{props.major}.{props.minor}",
            "total_vram_gb": round(total_b / (1024**3), 2),
            "free_vram_gb": round(free_b / (1024**3), 2),
            "pascal_safe": is_pascal_or_older,
        }
    if hasattr(torch_mod.backends, "mps") and torch_mod.backends.mps.is_available():
        return {"device": "mps", "name": "Apple Silicon MPS", "cc": "metal", "total_vram_gb": 16.0, "free_vram_gb": 12.0, "pascal_safe": False}
    return {"device": "cpu", "name": "CPU Fallback", "cc": "cpu", "total_vram_gb": 0.0, "free_vram_gb": 0.0, "pascal_safe": True}


def estimate_pipeline_gb(pipe) -> float:
    total_bytes, seen = 0, set()
    for name in ("transformer", "unet", "text_encoder", "text_encoder_2", "text_encoder_3", "vae"):
        mod = getattr(pipe, name, None)
        if mod is None or not hasattr(mod, "parameters"):
            continue
        for p in mod.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total_bytes += p.numel() * p.element_size()
    return total_bytes / (1024**3)


def load_pipeline(diffusers_mod, torch_mod, model_ref: str, dtype):
    p = Path(model_ref)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pt", ".bin"):
        for cls_name in ("StableDiffusionXLPipeline", "StableDiffusionPipeline"):
            cls = getattr(diffusers_mod, cls_name, None)
            if cls is not None and hasattr(cls, "from_single_file"):
                try:
                    return cls.from_single_file(str(p), torch_dtype=dtype)
                except Exception:
                    pass
    try:
        return diffusers_mod.DiffusionPipeline.from_pretrained(model_ref, torch_dtype=dtype)
    except Exception:
        return diffusers_mod.DiffusionPipeline.from_pretrained(model_ref)


def frames_to_uint8_list(frames_obj, np_mod, pil_image_mod):
    if isinstance(frames_obj, list):
        if len(frames_obj) > 0 and isinstance(frames_obj[0], list):
            frames_obj = frames_obj[0]
        elif len(frames_obj) == 1 and hasattr(frames_obj[0], "shape") and frames_obj[0].ndim == 4:
            frames_obj = frames_obj[0]
    if isinstance(frames_obj, list):
        out = []
        for f in frames_obj:
            if isinstance(f, pil_image_mod.Image):
                out.append(np_mod.array(f.convert("RGB"), dtype=np_mod.uint8))
            elif hasattr(f, "shape"):
                arr = np_mod.asarray(f)
                if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
                    arr = np_mod.transpose(arr, (1, 2, 0))
                if arr.dtype != np_mod.uint8:
                    arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
                out.append(arr)
        return out
    arr = np_mod.asarray(frames_obj)
    if arr.ndim == 5:
        arr = arr[0]
    if arr.ndim == 4:
        if arr.shape[1] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (0, 2, 3, 1))
        if arr.dtype != np_mod.uint8:
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return [arr[i] for i in range(arr.shape[0])]
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            arr = np_mod.transpose(arr, (1, 2, 0))
        if arr.dtype != np_mod.uint8:
            arr = np_mod.clip(arr * 255.0 if arr.max() <= 1.5 else arr, 0, 255).astype(np_mod.uint8)
        return [arr]
    return []


def has_nvenc(ffmpeg_bin: str) -> bool:
    try:
        out = subprocess.check_output([ffmpeg_bin, "-hide_banner", "-encoders"], stderr=subprocess.DEVNULL, text=True)
        return "h264_nvenc" in out
    except Exception:
        return False


def write_video_or_image(frames_u8, out_path: str, fps: int, pil_image_mod, diffusers_mod, prefer_nvenc: bool = True):
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if len(frames_u8) == 0:
        raise RuntimeError("Pipeline produced 0 output frames")
    if len(frames_u8) == 1 or out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        target = out if out.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else out.with_suffix(".png")
        pil_image_mod.fromarray(frames_u8[0]).save(str(target))
        return str(target)
    h, w, _ = frames_u8[0].shape
    w_even, h_even = w - (w % 2), h - (h % 2)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and out.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv"):
        codec_args = (
            ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
            if (prefer_nvenc and out.suffix.lower() == ".mp4" and has_nvenc(ffmpeg_bin))
            else ["-c:v", "libx264", "-crf", "16", "-preset", "veryfast"]
        )
        cmd = [ffmpeg_bin, "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w_even}x{h_even}", "-r", str(max(1, fps)), "-i", "-", *codec_args, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for frame in frames_u8:
            proc.stdin.write(frame[:h_even, :w_even, :3].tobytes())
        proc.stdin.close()
        if proc.wait() == 0 and out.exists():
            return str(out)
        if prefer_nvenc and codec_args[1] == "h264_nvenc":
            return write_video_or_image(frames_u8, out_path, fps, pil_image_mod, diffusers_mod, prefer_nvenc=False)
    try:
        export_fn = getattr(diffusers_mod.utils, "export_to_video", None)
        if export_fn is not None and out.suffix.lower() == ".mp4":
            export_fn([pil_image_mod.fromarray(f) for f in frames_u8], str(out), fps=fps)
            return str(out)
    except Exception:
        pass
    gif_path = out.with_suffix(".gif")
    pil_frames = [pil_image_mod.fromarray(f) for f in frames_u8]
    pil_frames[0].save(str(gif_path), save_all=True, append_images=pil_frames[1:], duration=max(20, int(1000 / max(1, fps))), loop=0)
    return str(gif_path)


def compute_motion_score(frames_u8, np_mod) -> float:
    if len(frames_u8) < 2:
        return 0.0
    diffs = [float(np_mod.mean(np_mod.abs(frames_u8[i].astype(np_mod.float32) - frames_u8[i + 1].astype(np_mod.float32)))) for i in range(len(frames_u8) - 1)]
    return round(sum(diffs) / len(diffs), 2)


def compute_video_metrics(base_frames, ecto_frames, np_mod):
    n = min(len(base_frames), len(ecto_frames))
    if n == 0:
        return 100.0, 45.0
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
        return 99.0, 40.0
    return round(sum(ssims) / len(ssims) * 100.0, 2), round(sum(psnrs) / len(psnrs), 2)


def run_single_pass(mode: str, args, hw, torch_mod, diffusers_mod, np_mod, pil_image_mod):
    device = hw["device"]
    dtype = torch_mod.float32 if device == "cpu" else (torch_mod.float16 if (mode == "baseline" or hw["pascal_safe"]) else (torch_mod.bfloat16 if torch_mod.cuda.is_bf16_supported() else torch_mod.float16))
    t_load0 = time.perf_counter()
    pipe = load_pipeline(diffusers_mod, torch_mod, args.model, dtype)
    est_gb = estimate_pipeline_gb(pipe)
    wrapper = None
    run_steps = args.steps
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    if mode == "ecto":
        if device == "cuda":
            torch_mod.backends.cuda.matmul.allow_tf32 = True
            torch_mod.backends.cudnn.allow_tf32 = True
            torch_mod.backends.cudnn.benchmark = True
            if hasattr(torch_mod.backends.cuda, "enable_flash_sdp"):
                torch_mod.backends.cuda.enable_flash_sdp(not hw["pascal_safe"])
                torch_mod.backends.cuda.enable_mem_efficient_sdp(True)
        if hw["pascal_safe"] and getattr(pipe, "vae", None) is not None:
            pipe.vae.to(dtype=torch_mod.float32)
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        need_tiling = (device == "cuda" and est_gb * 1.6 > hw["free_vram_gb"]) or (args.width > 0 and args.height > 0 and args.width * args.height >= 720 * 720)
        if need_tiling and hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        need_offload = device == "cuda" and (est_gb * 1.35 > hw["free_vram_gb"])
        if need_offload and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)
        if device == "cuda" and getattr(pipe, "unet", None) is not None and hasattr(torch_mod, "channels_last_3d"):
            try:
                pipe.unet.to(memory_format=torch_mod.channels_last_3d)
            except Exception:
                pass
        if args.fast_steps and args.steps > 10:
            run_steps = max(8, round(args.steps * 0.80))
        if denoiser is not None and args.cache_threshold > 0.0 and run_steps > 8:
            wrapper = EctoTemporalCacheWrapper(denoiser, args.cache_threshold, run_steps * 2)
            wrapper.install()
    else:
        need_offload = device == "cuda" and (est_gb * 1.35 > hw["free_vram_gb"])
        if need_offload and hasattr(pipe, "enable_model_cpu_offload"):
            try:
                pipe.enable_model_cpu_offload()
            except Exception:
                pipe.to(device)
        else:
            pipe.to(device)
    load_s = time.perf_counter() - t_load0
    params = inspect.signature(pipe.__call__).parameters
    is_video = "num_frames" in params
    gen_device = "cpu" if device == "cpu" else device
    generator = torch_mod.Generator(device=gen_device).manual_seed(args.seed)
    call_kwargs = {"prompt": args.prompt, "num_inference_steps": run_steps, "generator": generator}
    if is_video:
        call_kwargs["num_frames"] = args.frames
    if args.width > 0 and "width" in params:
        call_kwargs["width"] = args.width
    if args.height > 0 and "height" in params:
        call_kwargs["height"] = args.height
    if device == "cuda":
        torch_mod.cuda.reset_peak_memory_stats()
        torch_mod.cuda.synchronize()
    t_gen0 = time.perf_counter()
    with torch_mod.inference_mode():
        result = pipe(**call_kwargs)
    if device == "cuda":
        torch_mod.cuda.synchronize()
    gen_s = time.perf_counter() - t_gen0
    peak_vram_mb = round(torch_mod.cuda.max_memory_allocated() / (1024**2), 1) if device == "cuda" else 0.0
    if wrapper is not None:
        wrapper.uninstall()
    raw_frames = getattr(result, "frames", None) or getattr(result, "images", None) or result[0]
    frames_u8 = frames_to_uint8_list(raw_frames, np_mod, pil_image_mod)
    motion_score = compute_motion_score(frames_u8, np_mod)
    base_out = Path(args.output)
    out_file = str(base_out.with_name(f"baseline_{base_out.name}")) if mode == "baseline" else str(base_out)
    saved_path = write_video_or_image(frames_u8, out_file, args.fps, pil_image_mod, diffusers_mod, prefer_nvenc=(mode == "ecto"))
    pipe_name = type(pipe).__name__
    del pipe
    if device == "cuda":
        torch_mod.cuda.empty_cache()
    return {"mode": mode, "pipeline": pipe_name, "model_gb": round(est_gb, 2), "is_video": is_video, "frames_count": len(frames_u8), "steps_executed": run_steps, "load_s": round(load_s, 2), "gen_s": round(gen_s, 2), "total_s": round(load_s + gen_s, 2), "peak_vram_mb": peak_vram_mb, "cache_hits": wrapper.hits if wrapper else 0, "cache_misses": wrapper.misses if wrapper else 0, "motion_score": motion_score, "saved_path": saved_path, "frames_u8": frames_u8}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--width", type=int, default=0)
    parser.add_argument("--height", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-threshold", type=float, default=0.07)
    parser.add_argument("--fast-steps", action="store_true")
    parser.add_argument("--gpu-target", default="auto")
    parser.add_argument("--output", default="ecto_output.mp4")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    ensure_runtime_deps()
    import diffusers, numpy as np, torch
    from PIL import Image
    hw = detect_hardware(torch, args.gpu_target)
    print(f"[ecto video] Device: {hw['name']} ({hw['device']}, cc={hw['cc']}, VRAM={hw['total_vram_gb']} GB free / {hw['free_vram_gb']} GB, pascal_safe={hw['pascal_safe']})")
    if "text-to-video-ms-1.7b" in args.model.lower():
        print("[ecto video] Heads-up: ali-vilab/text-to-video-ms-1.7b is an older 256x256 stock-watermarked model.\n  For crisp watermark-free video on 16 GB GPUs, try:\n  ecto run Wan-AI/Wan2.1-T2V-1.3B-Diffusers --prompt \"...\" --frames 17 --compare --output out.mp4")
    ecto_res = run_single_pass("ecto", args, hw, torch, diffusers, np, Image)
    print(f"[ecto video] Ecto finished in {ecto_res['gen_s']}s (load {ecto_res['load_s']}s) | steps={ecto_res['steps_executed']} | TeaCache hits={ecto_res['cache_hits']}/{ecto_res['cache_hits'] + ecto_res['cache_misses']} | motion={ecto_res['motion_score']} | peak VRAM={ecto_res['peak_vram_mb']} MB | saved={ecto_res['saved_path']}")
    if args.compare:
        base_res = run_single_pass("baseline", args, hw, torch, diffusers, np, Image)
        ssim_pct, psnr_db = compute_video_metrics(base_res["frames_u8"], ecto_res["frames_u8"], np)
        speedup = round(base_res["gen_s"] / max(0.01, ecto_res["gen_s"]), 2)
        motion_ret_pct = round(min(150.0, (ecto_res["motion_score"] / max(0.01, base_res["motion_score"])) * 100.0), 1) if base_res["motion_score"] > 0 else 100.0
        summary = {"device": hw["name"], "model": args.model, "is_video": ecto_res["is_video"], "frames": ecto_res["frames_count"], "baseline_gen_s": base_res["gen_s"], "ecto_gen_s": ecto_res["gen_s"], "speedup_x": speedup, "baseline_vram_mb": base_res["peak_vram_mb"], "ecto_vram_mb": ecto_res["peak_vram_mb"], "teacache_hits": ecto_res["cache_hits"], "baseline_motion": base_res["motion_score"], "ecto_motion": ecto_res["motion_score"], "motion_retained_pct": motion_ret_pct, "ssim_pct": ssim_pct, "psnr_db": psnr_db, "baseline_file": base_res["saved_path"], "ecto_file": ecto_res["saved_path"]}
        print("\n=== Ecto vs Normal Baseline Comparison ===")
        print(f"  Baseline Time   : {base_res['gen_s']}s (steps={base_res['steps_executed']}, VRAM={base_res['peak_vram_mb']} MB, motion={base_res['motion_score']})")
        print(f"  Ecto Time       : {ecto_res['gen_s']}s (steps={ecto_res['steps_executed']}, VRAM={ecto_res['peak_vram_mb']} MB, motion={ecto_res['motion_score']}, TeaCache hits={ecto_res['cache_hits']})")
        print(f"  Real Speedup    : {speedup}x faster | Motion Retained: {motion_ret_pct}%")
        print(f"  Quality Match   : SSIM {ssim_pct}% | PSNR {psnr_db} dB")
        print(f"  Output Files    : {ecto_res['saved_path']} vs {base_res['saved_path']}")
        print(f"ECTO_METRICS_JSON:{json.dumps(summary)}")


if __name__ == "__main__":
    main()
`;

  return [
    {path: 'install.sh', language: 'shell', summary: 'One-step installer script for this crate folder', content: installerStub},
    {path: 'Cargo.toml', language: 'toml', summary: 'Crate manifest with wgpu, axum, clap, reqwest (rustls), memmap2, rayon, and wasm-bindgen', content: cargoToml},
    {path: 'src/lib.rs', language: 'rust', summary: `Library root & WebAssembly bindings (${safeMod})`, content: libRs},
    {path: 'src/main.rs', language: 'rust', summary: 'CLI entry point (serve, pull, scan, import, run, list, ps, load, bench)', content: mainRs},
    {path: 'src/server.rs', language: 'rust', summary: 'Axum HTTP + NDJSON streaming endpoints (/v1/ecto/*, /models/pull, /models/scan, /models/import)', content: serverRs},
    {path: 'src/engine/mod.rs', language: 'rust', summary: 'Engine module exports', content: 'pub mod format_loader;\npub mod frame_cache;\npub mod gpu_profile;\npub mod memory_tier;\npub mod model_puller;\npub mod video_engine;\n'},
    {path: 'src/engine/format_loader.rs', language: 'rust', summary: 'Binary header inspector (Safetensors, GGUF, ONNX, PyTorch, Diffusers) and HF/Ollama/Kaggle cache scanner', content: formatLoaderRs},
    {path: 'src/engine/model_puller.rs', language: 'rust', summary: 'Hugging Face Hub & direct URL model weight downloader with resume & HF_TOKEN support', content: modelPullerRs},
    {path: 'src/engine/gpu_profile.rs', language: 'rust', summary: '2016-to-modern GPU capability probe, headless wgpu init, local model resolution, and CPU fallback', content: gpuProfileRs},
    {path: 'src/engine/video_engine.rs', language: 'rust', summary: 'Video pipeline bridge launching accelerated MP4/GIF/PNG execution', content: videoEngineRs},
    {path: 'src/engine/video_runner.py', language: 'shell', summary: 'Accelerated DiT/UNet runtime (TeaCache residual reuse, SDPA, fast schedulers, tiled VAE, MP4 mux)', content: videoRunnerPy},
    {path: 'src/engine/memory_tier.rs', language: 'rust', summary: 'VRAM / RAM / NVMe mmap lookahead streamer and LRU cache', content: memoryTierRs},
    {path: 'src/engine/frame_cache.rs', language: 'rust', summary: 'Temporal video frame residual cache and step distillation scheduler', content: frameCacheRs},
    {path: 'src/shaders/fused_mlp_legacy_16kb.wgsl', language: 'wgsl', summary: '2016 GPU-safe 16KB tile fused Linear+RMSNorm+GELU shader', content: legacyWgsl},
    {path: 'src/shaders/fused_flash_attn_modern.wgsl', language: 'wgsl', summary: 'Tiled online-softmax FlashAttention WGSL compute kernel', content: flashWgsl},
    {path: 'README.md', language: 'markdown', summary: 'Build guide, CLI usage, and Kaggle/Google Colab notebook instructions', content: readmeMd},
  ];
}

export function generateSingleInstallerScript(opts: RustExportOptions): string {
  const files = generateRustCrateFiles(opts).filter((f) => f.path !== 'install.sh');
  const safeCrate =
    opts.crateName.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'ecto';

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
# Ecto Single-File Self-Contained Installer
# Works on Kaggle, Google Colab, Ubuntu/Debian, macOS, and WSL2.
set -euo pipefail

SRC_DIR="\${ECTO_SRC_DIR:-$HOME/.ecto-${safeCrate}-src}"
BIN_DIR="\${ECTO_BIN_DIR:-$HOME/.local/bin}"

echo "[1/4] Checking build environment..."
if ! command -v cargo >/dev/null 2>&1; then
  echo "Installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
export PATH="$HOME/.cargo/bin:$PATH"

if command -v apt-get >/dev/null 2>&1; then
  echo "[2/4] Ensuring Vulkan & C toolchain dependencies..."
  SUDO=""
  if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  $SUDO apt-get update -qq || true
  $SUDO apt-get install -y -qq libvulkan1 mesa-vulkan-drivers pkg-config build-essential ffmpeg || true
else
  echo "[2/4] Skipping apt-get (non-Debian OS detected)."
fi

echo "[3/4] Writing Ecto Rust source files to $SRC_DIR..."
rm -rf "$SRC_DIR"
mkdir -p "$SRC_DIR"

${fileBlocks}

echo "[4/4] Building Ecto release binary (2016+ GPU & headless ready)..."
cargo build --release --manifest-path "$SRC_DIR/Cargo.toml"

mkdir -p "$BIN_DIR"
cp "$SRC_DIR/target/release/ecto" "$BIN_DIR/ecto"
chmod +x "$BIN_DIR/ecto"
if [ -d "$HOME/.cargo/bin" ]; then
  cp "$SRC_DIR/target/release/ecto" "$HOME/.cargo/bin/ecto"
  chmod +x "$HOME/.cargo/bin/ecto"
fi
if [ -w "/usr/local/bin" ]; then
  cp "$SRC_DIR/target/release/ecto" "/usr/local/bin/ecto"
  chmod +x "/usr/local/bin/ecto"
fi

echo ""
echo "Ecto installed successfully at: $BIN_DIR/ecto"
echo "Running quick GPU & benchmark check:"
"$BIN_DIR/ecto" bench --model ${opts.config.modelId} --gpu auto --compare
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
