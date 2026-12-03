use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EMBEDDED_VIDEO_RUNNER: &str = include_str!("video_runner.py");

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
    pub gpu_target: &'a str,
    pub output: &'a Path,
    pub compare: bool,
}

fn ensure_runner_script() -> Result<PathBuf, String> {
    let runtime_dir = ecto_home_dir().join("runtime");
    fs::create_dir_all(&runtime_dir).map_err(|e| format!("Failed creating runtime dir: {}", e))?;
    let script_path = runtime_dir.join("ecto_video_runner.py");
    fs::write(&script_path, EMBEDDED_VIDEO_RUNNER)
        .map_err(|e| format!("Failed writing embedded video runner: {}", e))?;
    Ok(script_path)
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
fn resolve_runner_model_arg<'a>(opts: &'a VideoRunOptions<'a>) -> String {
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

pub fn execute_real_video_pipeline(opts: &VideoRunOptions<'_>) -> Result<(), String> {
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
