use serde::{Deserialize, Serialize};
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
        let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        let tensor_count = if n >= 16 {
            u64::from_le_bytes([
                head[8], head[9], head[10], head[11], head[12], head[13], head[14], head[15],
            ]) as usize
        } else {
            0
        };
        let label = custom_name.unwrap_or(&file_name).to_string();
        let modality = infer_modality(&format!("{} {}", label, path.display()), "gguf");
        return Some(LocalModelRecord {
            id: sanitize_id(&label),
            name: label,
            path: path.to_string_lossy().to_string(),
            format: ModelFormat::Gguf,
            source: source.to_string(),
            modality,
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
                        let modality = infer_modality(&format!("{} {}", label, path.display()), "safetensors");
                        return Some(LocalModelRecord {
                            id: sanitize_id(&label),
                            name: label,
                            path: path.to_string_lossy().to_string(),
                            format: ModelFormat::Safetensors,
                            source: source.to_string(),
                            modality,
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
    let is_zip = n >= 4 && &head[0..4] == b"PK\x03\x04";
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

    // 1. Existing Ecto registry entries
    for m in load_registry().models {
        if Path::new(&m.path).exists() {
            push_unique(m);
        }
    }

    // 2. Ecto local store (~/.ecto/models/*)
    let ecto_models = ecto_home_dir().join("models");
    if let Ok(entries) = fs::read_dir(&ecto_models) {
        for entry in entries.flatten() {
            if let Some(rec) = inspect_model_path(&entry.path(), "ecto", None) {
                push_unique(rec);
            }
        }
    }

    // 3. Hugging Face cache ($HF_HOME/hub or ~/.cache/huggingface/hub)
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

    // 4. Ollama local model store ($OLLAMA_MODELS or ~/.ollama/models)
    let ollama_dir = std::env::var("OLLAMA_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(&home).join(".ollama").join("models"));
    for rec in scan_ollama_store(&ollama_dir) {
        push_unique(rec);
    }

    // 5. Kaggle / Colab / custom scan paths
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
                                let friendly = format!("ollama:{}", rel.replace('\\', "/"));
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
