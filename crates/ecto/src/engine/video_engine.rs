use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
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

    // Only write embedded script when missing or after a fresh Rust binary compile,
    // so live hot-updated scripts from `ecto update` / auto-sync are preserved.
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

/// Checks the Ecto update server (or GitHub raw fallback) for a newer video_runner.py and hot-swaps it.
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
                // Validate that we received actual Python runner code (not an HTML error/login page)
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

/// Converts CLI model id or local path into the exact reference expected by Diffusers/Safetensors loader.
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
        return Err(format!(
            "Video generation exited with status {:?}",
            status.code()
        ));
    }
    Ok(())
}
