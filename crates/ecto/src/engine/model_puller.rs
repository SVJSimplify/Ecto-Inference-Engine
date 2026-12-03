use crate::engine::format_loader::{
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

/// Pulls a model from Hugging Face Hub (`owner/repo` or `hf://owner/repo`) or a direct HTTPS URL.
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
