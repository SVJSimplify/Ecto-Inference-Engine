use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EMBEDDED_VIDEO_RUNNER: &str = include_str!("video_runner.py");
/// Short names for video models that run well on 16 GB GPUs such as a Kaggle T4.
const MODEL_ALIASES: &[(&str, &str)] = &[
    ("wan-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
    ("wan2.1-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
    ("wan2.2-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
    ("ltx", "Lightricks/LTX-Video"),
    ("ltx-video", "Lightricks/LTX-Video"),
    ("cogvideox-2b", "THUDM/CogVideoX-2b"),
];

/// Runner settings that pass straight through to video_runner.py.
#[derive(Debug, Clone)]
pub struct RunnerTuning {
    pub negative_prompt: String,
    pub guidance_scale: f32,
    pub precision: String,
    pub offload: String,
    pub cache: String,
    pub mode: String,
}

impl Default for RunnerTuning {
    fn default() -> Self {
        Self {
            negative_prompt: String::new(),
            guidance_scale: 0.0,
            precision: "auto".to_string(),
            offload: "auto".to_string(),
            cache: "fbc".to_string(),
            mode: "balanced".to_string(),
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

/// Writes the runner compiled into this binary. Remote hot-updates were removed: the runner
/// executes with the user's privileges, so it only changes when the signed-off binary does
/// (`ecto update` rebuilds from the GitHub repo).
fn ensure_runner_script() -> Result<PathBuf, String> {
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
        "--cache".into(),
        t.cache.clone(),
        "--cache-threshold".into(),
        opts.cache_threshold.to_string(),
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
    if t.guidance_scale > 0.0 {
        args.push("--guidance-scale".into());
        args.push(t.guidance_scale.to_string());
    }
    if !t.negative_prompt.is_empty() {
        args.push("--negative-prompt".into());
        args.push(t.negative_prompt.clone());
    }
    if opts.fast_steps {
        args.push("--fast-steps".into());
    }
    if opts.compare {
        args.push("--compare".into());
    }
    args
}

pub async fn execute_real_video_pipeline(opts: &VideoRunOptions<'_>) -> Result<(), String> {
    let script = ensure_runner_script()?;
    let python = pick_python_bin();
    let status = Command::new(python)
        .args(build_runner_args(opts, &script))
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
        assert!(joined.ends_with("--compare"));
    }

    #[test]
    fn embedded_runner_is_the_real_video_runtime() {
        assert!(EMBEDDED_VIDEO_RUNNER.contains("VIDEO_FAMILIES"));
        assert!(!EMBEDDED_VIDEO_RUNNER.contains("run.app"));
    }
}
