use crate::engine::format_loader::{
    ecto_home_dir, inspect_model_path, register_model_record, sanitize_id, LocalModelRecord,
};
use futures_util::StreamExt;
use serde::Deserialize;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Live progress of one pull (bytes on disk so far, bytes in all, the file being fetched).
#[derive(Default)]
pub struct PullProgress {
    pub done: AtomicU64,
    pub total: AtomicU64,
    pub file: Mutex<String>,
}

impl PullProgress {
    fn set_file(&self, name: &str) {
        if let Ok(mut f) = self.file.lock() {
            *f = name.to_string();
        }
    }
}

/// Hugging Face's address, or a mirror set with HF_ENDPOINT (the variable huggingface_hub uses too).
fn hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .filter(|e| !e.trim().is_empty())
        .map(|e| e.trim().trim_end_matches('/').to_string())
        .unwrap_or_else(|| "https://huggingface.co".to_string())
}

/// The Hugging Face hub cache that diffusers reads ($HF_HUB_CACHE, $HF_HOME/hub or ~/.cache/huggingface/hub).
pub fn hf_hub_dir() -> PathBuf {
    if let Ok(h) = std::env::var("HF_HUB_CACHE") {
        if !h.trim().is_empty() {
            return PathBuf::from(h);
        }
    }
    if let Ok(h) = std::env::var("HF_HOME") {
        if !h.trim().is_empty() {
            return PathBuf::from(h).join("hub");
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache").join("huggingface").join("hub")
}

/// The hub cache folder of a repo: models--org--name.
pub fn hf_repo_cache(repo: &str) -> PathBuf {
    hf_hub_dir().join(format!("models--{}", repo.trim_matches('/').replace('/', "--")))
}

/// True once a pull (Ecto's or Hugging Face's own) finished the repo: refs/main points at a snapshot on disk.
pub fn hf_repo_downloaded(repo: &str) -> bool {
    let dir = hf_repo_cache(repo);
    fs::read_to_string(dir.join("refs").join("main"))
        .map(|rev| {
            let rev = rev.trim();
            !rev.is_empty() && dir.join("snapshots").join(rev).is_dir()
        })
        .unwrap_or(false)
}

/// Free bytes on the disk that holds `dir` (Linux and macOS, from `df`); None where unknown.
fn free_bytes(dir: &Path) -> Option<u64> {
    let mut probe = dir.to_path_buf();
    while !probe.exists() {
        probe = probe.parent()?.to_path_buf();
    }
    let out = std::process::Command::new("df").arg("-Pk").arg(&probe).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let kb: u64 = text.lines().nth(1)?.split_whitespace().nth(3)?.parse().ok()?;
    Some(kb * 1024)
}

/// Which files of a diffusers repo to fetch: everything a pipeline loads, skipping docs, pictures and
/// .bin/.pt copies of weights a folder also has as .safetensors.
fn diffusers_files(siblings: &[HfRepoTreeEntry]) -> Vec<&HfRepoTreeEntry> {
    let folder = |f: &str| f.rsplit_once('/').map(|(d, _)| d.to_string()).unwrap_or_default();
    let safe_dirs: std::collections::HashSet<String> = siblings
        .iter()
        .filter(|s| s.filename.ends_with(".safetensors"))
        .map(|s| folder(&s.filename))
        .collect();
    siblings
        .iter()
        .filter(|s| {
            let f = s.filename.to_lowercase();
            let name = f.rsplit('/').next().unwrap_or(&f);
            if name.starts_with('.') || f.ends_with(".md") {
                return false;
            }
            if [".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".pdf"].iter().any(|e| f.ends_with(e)) {
                return false;
            }
            let legacy = [".bin", ".pt", ".pth", ".ckpt"].iter().any(|e| f.ends_with(e));
            !(legacy && safe_dirs.contains(&folder(&s.filename)))
        })
        .collect()
}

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
    sha: String,
    #[serde(default)]
    siblings: Vec<HfRepoTreeEntry>,
}

/// Pulls a model from Hugging Face Hub (`owner/repo` or `hf://owner/repo`) or a direct HTTPS URL.
pub async fn pull_model(
    source: &str,
    hf_token: Option<&str>,
    include_all: bool,
) -> Result<LocalModelRecord, String> {
    pull_model_with(source, hf_token, include_all, None).await
}

/// `pull_model` that reports its progress. Diffusers repos (video and image pipelines) go into the Hugging
/// Face hub cache, where the video runtime and diffusers find them; other models go into ~/.ecto/models.
pub async fn pull_model_with(
    source: &str,
    hf_token: Option<&str>,
    include_all: bool,
    progress: Option<&PullProgress>,
) -> Result<LocalModelRecord, String> {
    let cleaned = source.trim();
    if cleaned.is_empty() {
        return Err("Empty model source".to_string());
    }

    let client = reqwest::Client::builder()
        .user_agent("ecto-engine/0.1.0")
        .build()
        .map_err(|e| format!("Failed to initialize HTTP client: {}", e))?;

    // Case 1: Direct URL to a single weight file (.safetensors, .gguf, .onnx, .pt, .bin)
    // Includes Hugging Face direct file links (/resolve/ or /blob/)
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
            .next_back()
            .filter(|s| !s.is_empty())
            .unwrap_or("model.gguf")
            .split('?')
            .next()
            .unwrap_or("model.gguf");
        let model_dir = ecto_home_dir().join("models").join(sanitize_id(file_name));
        fs::create_dir_all(&model_dir).map_err(|e| e.to_string())?;
        let dest = model_dir.join(file_name);
        download_file(&client, &direct_url, &dest, hf_token, progress).await?;

        let record = inspect_model_path(&dest, "ecto-pull-url", Some(file_name))
            .ok_or_else(|| format!("Downloaded file '{}' is not a recognized model format", file_name))?;
        let _ = register_model_record(record.clone());
        return Ok(record);
    }

    // Case 2: Hugging Face Hub repo (`owner/repo`, `hf://owner/repo`, or `https://huggingface.co/owner/repo`)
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

    let api_url = format!("{}/api/models/{}?blobs=true", hf_endpoint(), repo_id);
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

    if info.siblings.iter().any(|s| s.filename == "model_index.json") {
        return pull_diffusers(&client, &repo_id, &info, hf_token, progress).await;
    }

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
        // Fallback to .bin / .pt / .ckpt + configs when a repo has no .safetensors/.gguf/.onnx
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

    if let Some(p) = progress {
        p.total.store(targets.iter().map(|e| e.size).sum(), Ordering::Relaxed);
    }
    println!("[ecto pull] Syncing {} file(s) from {} -> {}", targets.len(), repo_id, model_dir.display());
    for entry in targets {
        let dest = model_dir.join(&entry.filename);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        if dest.exists() && entry.size > 0 {
            if let Ok(meta) = fs::metadata(&dest) {
                if meta.len() == entry.size {
                    if let Some(p) = progress {
                        p.done.fetch_add(entry.size, Ordering::Relaxed);
                    }
                    println!("  cached   {}", entry.filename);
                    continue;
                }
            }
        }
        let file_url = format!(
            "{}/{}/resolve/main/{}",
            hf_endpoint(), repo_id, entry.filename
        );
        download_file(&client, &file_url, &dest, hf_token, progress).await?;
    }

    let record = inspect_model_path(&model_dir, "huggingface-pull", Some(&repo_id))
        .ok_or_else(|| format!("Downloaded repo '{}' did not yield inspectable weights", repo_id))?;
    let _ = register_model_record(record.clone());
    Ok(record)
}

/// Fetches a diffusers repo into the hub cache layout (snapshots/<sha>/..., refs/main written last), checking
/// disk space first and skipping files already complete, so a stopped pull picks up where it left off.
async fn pull_diffusers(
    client: &reqwest::Client,
    repo_id: &str,
    info: &HfModelInfo,
    hf_token: Option<&str>,
    progress: Option<&PullProgress>,
) -> Result<LocalModelRecord, String> {
    let rev = if info.sha.trim().is_empty() { "main".to_string() } else { info.sha.trim().to_string() };
    let cache = hf_repo_cache(repo_id);
    let snap = cache.join("snapshots").join(&rev);
    let files = diffusers_files(&info.siblings);
    let have = |e: &HfRepoTreeEntry| {
        fs::metadata(snap.join(&e.filename)).map(|m| e.size > 0 && m.len() == e.size).unwrap_or(false)
    };
    let total: u64 = files.iter().map(|e| e.size).sum();
    let done: u64 = files.iter().filter(|e| have(e)).map(|e| e.size).sum();
    if let Some(p) = progress {
        p.total.store(total, Ordering::Relaxed);
        p.done.store(done, Ordering::Relaxed);
    }
    let need = total.saturating_sub(done);
    if let Some(free) = free_bytes(&cache) {
        if need > free {
            return Err(format!(
                "Not enough disk space for {}: it needs {:.1} GB more and {:.1} GB is free.",
                repo_id,
                need as f64 / 1e9,
                free as f64 / 1e9
            ));
        }
    }
    println!(
        "[ecto pull] {} file(s), {:.1} GB from {} -> {}",
        files.len(),
        total as f64 / 1e9,
        repo_id,
        snap.display()
    );
    for e in &files {
        if have(e) {
            continue;
        }
        let dest = snap.join(&e.filename);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|err| err.to_string())?;
        }
        let url = format!("{}/{}/resolve/{}/{}", hf_endpoint(), repo_id, rev, e.filename);
        download_file(client, &url, &dest, hf_token, progress).await?;
    }
    fs::create_dir_all(cache.join("refs")).map_err(|err| err.to_string())?;
    fs::write(cache.join("refs").join("main"), &rev).map_err(|err| err.to_string())?;
    let record = inspect_model_path(&snap, "huggingface-pull", Some(repo_id))
        .ok_or_else(|| format!("Downloaded {} but could not read its weights", repo_id))?;
    let _ = register_model_record(record.clone());
    Ok(record)
}

async fn download_file(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    hf_token: Option<&str>,
    progress: Option<&PullProgress>,
) -> Result<(), String> {
    if let Some(p) = progress {
        p.set_file(dest.file_name().and_then(|s| s.to_str()).unwrap_or("file"));
    }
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
        if let Some(p) = progress {
            p.done.fetch_add(bytes.len() as u64, Ordering::Relaxed);
        }
        if let Some(pct) = (downloaded * 100).checked_div(total) {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn e(name: &str) -> HfRepoTreeEntry {
        HfRepoTreeEntry { filename: name.to_string(), size: 1 }
    }

    #[test]
    fn diffusers_files_skip_docs_and_duplicate_bins() {
        let s = vec![
            e("model_index.json"),
            e("README.md"),
            e(".gitattributes"),
            e("assets/pic.png"),
            e("transformer/config.json"),
            e("transformer/diffusion_pytorch_model.safetensors"),
            e("transformer/diffusion_pytorch_model.bin"),
            e("text_encoder/pytorch_model.bin"),
            e("tokenizer/spiece.model"),
        ];
        let got: Vec<&str> = diffusers_files(&s).iter().map(|x| x.filename.as_str()).collect();
        assert_eq!(
            got,
            vec![
                "model_index.json",
                "transformer/config.json",
                "transformer/diffusion_pytorch_model.safetensors",
                "text_encoder/pytorch_model.bin",
                "tokenizer/spiece.model",
            ]
        );
    }

    #[test]
    fn repo_cache_uses_hub_layout() {
        assert!(hf_repo_cache("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
            .ends_with("models--Wan-AI--Wan2.2-TI2V-5B-Diffusers"));
    }
}
