use crate::engine::format_loader::{ecto_home_dir, LocalModelRecord};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EMBEDDED_VIDEO_RUNNER: &str = include_str!("video_runner.py");
/// The runtime package that video_runner.py loads, written next to it at run time.
const EMBEDDED_RUNTIME: &[(&str, &str)] = &[
    ("__init__.py", include_str!("ecto_runtime/__init__.py")),
    ("attention.py", include_str!("ecto_runtime/attention.py")),
    ("base.py", include_str!("ecto_runtime/base.py")),
    ("catalog.py", include_str!("ecto_runtime/catalog.py")),
    ("cli.py", include_str!("ecto_runtime/cli.py")),
    ("doctor.py", include_str!("ecto_runtime/doctor.py")),
    ("guidance.py", include_str!("ecto_runtime/guidance.py")),
    ("loading.py", include_str!("ecto_runtime/loading.py")),
    ("local_models.py", include_str!("ecto_runtime/local_models.py")),
    ("long_video.py", include_str!("ecto_runtime/long_video.py")),
    ("lora.py", include_str!("ecto_runtime/lora.py")),
    ("memory.py", include_str!("ecto_runtime/memory.py")),
    ("models.json", MODEL_CATALOG_JSON),
    ("output.py", include_str!("ecto_runtime/output.py")),
    ("parallel.py", include_str!("ecto_runtime/parallel.py")),
    ("profile.py", include_str!("ecto_runtime/profile.py")),
    ("pipeline.py", include_str!("ecto_runtime/pipeline.py")),
    ("quant.py", include_str!("ecto_runtime/quant.py")),
    ("refine.py", include_str!("ecto_runtime/refine.py")),
    ("region_edit.py", include_str!("ecto_runtime/region_edit.py")),
    ("studio_ops.py", include_str!("ecto_runtime/studio_ops.py")),
    ("state.py", include_str!("ecto_runtime/state.py")),
    ("step_cache.py", include_str!("ecto_runtime/step_cache.py")),
    ("text_encoders.py", include_str!("ecto_runtime/text_encoders.py")),
    ("vae.py", include_str!("ecto_runtime/vae.py")),
];
/// The model catalog shared with the Python runtime: aliases, licences, memory needs.
pub const MODEL_CATALOG_JSON: &str = include_str!("ecto_runtime/models.json");

#[derive(Debug, Clone, serde::Deserialize)]
pub struct CatalogLicence {
    pub id: String,
    #[serde(default)]
    pub accept: bool,
    #[serde(default)]
    pub url: String,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct CatalogModel {
    pub aliases: Vec<String>,
    pub repo: String,
    pub family: String,
    pub licence: CatalogLicence,
    pub min_vram_gb: f64,
    pub t4: String,
    pub speedups: String,
    pub runnable: bool,
    #[serde(default)]
    pub note: String,
}

#[derive(serde::Deserialize)]
struct Catalog {
    models: Vec<CatalogModel>,
}

/// Every model Ecto knows by name (parsed once from the embedded models.json).
pub fn model_catalog() -> &'static [CatalogModel] {
    static CATALOG: std::sync::OnceLock<Vec<CatalogModel>> = std::sync::OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str::<Catalog>(MODEL_CATALOG_JSON)
            .expect("models.json is valid (checked by tests)")
            .models
    })
}

/// The catalog entry for an alias or repo id, case-insensitive.
pub fn catalog_entry(model: &str) -> Option<&'static CatalogModel> {
    let lower = model.to_ascii_lowercase();
    model_catalog()
        .iter()
        .find(|m| m.repo.to_ascii_lowercase() == lower || m.aliases.contains(&lower))
}

/// Runner settings that pass straight through to video_runner.py.
#[derive(Debug, Clone)]
pub struct RunnerTuning {
    /// Extra runner options passed through verbatim, after the ones below (last one wins in the runner).
    pub extra: Vec<String>,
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
            extra: Vec::new(),
            negative_prompt: String::new(),
            guidance_scale: 0.0,
            precision: "auto".to_string(),
            offload: "auto".to_string(),
            attn: "auto".to_string(),
            cache: "fbc".to_string(),
            cfg_cache: "off".to_string(),
            asymmetric_cfg: "off".to_string(),
            motion_merge: "off".to_string(),
            auto_throttle: false,
            adaptive_precision: "off".to_string(),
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
            compile: "auto".to_string(),
            sync_steps: false,
            mode: "auto".to_string(),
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

/// The first NVIDIA GPU's name and memory in GB, from nvidia-smi; None without a driver.
pub fn first_gpu_vram() -> Option<(String, f64)> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let mut cols = text.lines().next()?.split(',').map(str::trim);
    let name = cols.next()?.to_string();
    let mb: f64 = cols.next()?.parse().ok()?;
    Some((name, mb / 1024.0))
}

/// Licence and memory checks before a download. `accepted` maps repo -> licence id the user accepted.
/// Ok(true) means the caller should record the acceptance.
pub fn check_catalog_entry(
    m: &CatalogModel,
    accepted: &std::collections::HashMap<String, String>,
    accept: bool,
    gpu: Option<&(String, f64)>,
) -> Result<bool, String> {
    if !m.runnable {
        return Err(format!("{} isn't supported by Ecto yet. {}", m.repo, m.note));
    }
    if let Some((name, have)) = gpu {
        if m.min_vram_gb > have + 0.5 && std::env::var("ECTO_SKIP_VRAM_CHECK").as_deref() != Ok("1") {
            let fits: Vec<&str> = model_catalog()
                .iter()
                .filter(|o| o.runnable && o.min_vram_gb <= *have)
                .map(|o| o.aliases[0].as_str())
                .collect();
            return Err(format!(
                "{} needs about {} GB of GPU memory and this GPU ({}) has {:.0} GB. Models that fit: {}. \
                 Set ECTO_SKIP_VRAM_CHECK=1 to try anyway.",
                m.repo,
                m.min_vram_gb,
                name,
                have,
                fits.join(", ")
            ));
        }
    }
    if m.licence.accept && accepted.get(&m.repo) != Some(&m.licence.id) {
        if !accept {
            return Err(format!(
                "{} uses the {} licence, which you need to read and accept first: {}. \
                 Run again with --accept-licence once you have.",
                m.repo, m.licence.id, m.licence.url
            ));
        }
        return Ok(true);
    }
    Ok(false)
}

/// `ecto pull <alias>`: the checks above, with acceptances kept in ~/.ecto/licences.json (shared with the runtime).
pub fn gate_catalog_pull(model: &str, accept: bool) -> Result<String, String> {
    gate_catalog(model, accept, true)
}

/// For downloads started from Studio or another computer: the licence check only. Whether the model fits
/// the GPU is checked when a clip runs, since Ecto can spread a model over several GPUs or offload it.
pub fn gate_catalog_download(model: &str, accept: bool) -> Result<String, String> {
    gate_catalog(model, accept, false)
}

fn gate_catalog(model: &str, accept: bool, check_vram: bool) -> Result<String, String> {
    let Some(m) = catalog_entry(model) else {
        return Ok(model.to_string());
    };
    let path = ecto_home_dir().join("licences.json");
    let mut accepted: std::collections::HashMap<String, String> = fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let gpu = if check_vram { first_gpu_vram() } else { None };
    if check_catalog_entry(m, &accepted, accept, gpu.as_ref())? {
        accepted.insert(m.repo.clone(), m.licence.id.clone());
        let _ = fs::create_dir_all(ecto_home_dir());
        fs::write(&path, serde_json::to_string_pretty(&accepted).unwrap_or_default()).map_err(|e| e.to_string())?;
        println!("[ecto pull] Recorded that you accepted the {} licence for {}.", m.licence.id, m.repo);
    }
    if m.t4 != "tested" {
        println!("[ecto pull] Note: {} is {} on a T4.", m.repo, m.t4.replace('_', " "));
    }
    Ok(m.repo.clone())
}

pub fn resolve_model_alias(model: &str) -> &str {
    let lower = model.to_ascii_lowercase();
    model_catalog()
        .iter()
        .find(|m| m.aliases.contains(&lower))
        .map(|m| m.repo.as_str())
        .unwrap_or(model)
}

fn runner_script_path() -> PathBuf {
    ecto_home_dir().join("runtime").join("ecto_video_runner.py")
}

fn patched_runner_script_path() -> PathBuf {
    ecto_home_dir().join("runtime").join("patch_video_runner.py")
}

/// Resolves the video runner script: explicit ECTO_VIDEO_RUNNER override,
/// local fast-patch (~/.ecto/runtime/patch_video_runner.py), or embedded runner.
pub fn ensure_runner_script() -> Result<PathBuf, String> {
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
    if let Some(dir) = script_path.parent() {
        let pkg = dir.join("ecto_runtime");
        fs::create_dir_all(&pkg).map_err(|e| format!("Failed creating runtime package dir: {}", e))?;
        for (name, body) in EMBEDDED_RUNTIME {
            write_if_changed(&pkg.join(name), body)?;
        }
    }
    // The entry script goes last, so it never runs against an older package.
    write_if_changed(&script_path, EMBEDDED_VIDEO_RUNNER)?;
    Ok(script_path)
}

fn write_if_changed(path: &Path, body: &str) -> Result<(), String> {
    if fs::read(path).unwrap_or_default() != body.as_bytes() {
        fs::write(path, body).map_err(|e| format!("Failed writing {}: {}", path.display(), e))?;
    }
    Ok(())
}

/// Branch that `ecto update` follows: ECTO_BRANCH, else the one install.sh saved in ~/.ecto/branch, else main.
pub fn install_branch() -> String {
    let saved = fs::read_to_string(ecto_home_dir().join("branch")).ok();
    pick_branch(std::env::var("ECTO_BRANCH").ok(), saved)
}

fn pick_branch(env: Option<String>, saved: Option<String>) -> String {
    [env, saved]
        .into_iter()
        .flatten()
        .map(|b| b.trim().to_string())
        .find(|b| is_valid_branch(b))
        .unwrap_or_else(|| "main".to_string())
}

fn is_valid_branch(b: &str) -> bool {
    !b.is_empty() && !b.starts_with('-') && b.chars().all(|c| c.is_ascii_alphanumeric() || "._/-".contains(c))
}

fn sync_git_repo(repo_url: &str, repo_dir: &Path) -> Result<(), String> {
    let branch = install_branch();
    println!("[ecto] Syncing {} (branch {}) into {}...", repo_url, branch, repo_dir.display());
    if repo_dir.join(".git").is_dir() {
        let fetch_ok = Command::new("git")
            .arg("-C")
            .arg(repo_dir)
            .args(["fetch", "--depth", "1", "origin", &branch])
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
        .args(["clone", "--depth", "1", "--branch", &branch, repo_url])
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
        let _ = fs::write(&rev_marker, format!("{}\n", rev));
    }
    println!("[ecto update] Rust CLI and benchmark scripts updated successfully.");
    Ok(())
}

pub fn pick_python_bin() -> &'static str {
    // On Windows "python3" can be the Microsoft Store stub, which runs but fails: require success.
    if Command::new("python3")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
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
    // Only options the user changed are forwarded, so runner presets (--preset) can set the rest.
    let t = opts.tuning;
    let d = RunnerTuning::default();
    let mut args: Vec<String> = vec![
        script.to_string_lossy().to_string(),
        "--model".into(),
        resolve_runner_model_arg(opts),
        "--prompt".into(),
        opts.prompt.into(),
        "--output".into(),
        opts.output.to_string_lossy().to_string(),
    ];
    let mut push = |flag: &str, value: String| {
        args.push(flag.into());
        args.push(value);
    };
    if opts.steps != 30 {
        push("--steps", opts.steps.to_string());
    }
    for (flag, v) in [("--frames", opts.frames), ("--fps", opts.fps), ("--width", opts.width), ("--height", opts.height)] {
        if v > 0 {
            push(flag, v.to_string());
        }
    }
    if opts.seed != 42 {
        push("--seed", opts.seed.to_string());
    }
    if (opts.cache_threshold - 0.15).abs() > 1e-6 {
        push("--cache-threshold", opts.cache_threshold.to_string());
    }
    if opts.gpu_target != "auto" {
        push("--gpu-target", opts.gpu_target.into());
    }
    for (flag, v, dv) in [
        ("--attn", &t.attn, &d.attn),
        ("--cache", &t.cache, &d.cache),
        ("--cfg-cache", &t.cfg_cache, &d.cfg_cache),
        ("--asymmetric-cfg", &t.asymmetric_cfg, &d.asymmetric_cfg),
        ("--motion-merge", &t.motion_merge, &d.motion_merge),
        ("--adaptive-precision", &t.adaptive_precision, &d.adaptive_precision),
        ("--split-vae", &t.split_vae, &d.split_vae),
        ("--parallel-mode", &t.parallel_mode, &d.parallel_mode),
        ("--init-multi-cuda", &t.init_multi_cuda, &d.init_multi_cuda),
        ("--prompt-cache", &t.prompt_cache, &d.prompt_cache),
        ("--kv-cache", &t.kv_cache, &d.kv_cache),
        ("--rope-cache", &t.rope_cache, &d.rope_cache),
        ("--schedule-cache", &t.schedule_cache, &d.schedule_cache),
        ("--fast-shards", &t.fast_shards, &d.fast_shards),
        ("--scheduler", &t.scheduler, &d.scheduler),
        ("--quantize", &t.quantize, &d.quantize),
        ("--compile", &t.compile, &d.compile),
        ("--precision", &t.precision, &d.precision),
        ("--offload", &t.offload, &d.offload),
        ("--mode", &t.mode, &d.mode),
    ] {
        if v != dv {
            push(flag, v.clone());
        }
    }
    if !t.lora.is_empty() {
        push("--lora", t.lora.clone());
        push("--lora-scale", t.lora_scale.to_string());
    }
    if t.guidance_scale > 0.0 {
        push("--guidance-scale", t.guidance_scale.to_string());
    }
    if !t.negative_prompt.is_empty() {
        push("--negative-prompt", t.negative_prompt.clone());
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
    args.extend(t.extra.iter().cloned());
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

/// `ecto doctor`: run the runner's one-minute hardware profile (writes ~/.ecto/profile.json).
pub fn run_doctor() -> Result<(), String> {
    let script = ensure_runner_script()?;
    let python = pick_python_bin();
    let status = Command::new(python)
        .arg(&script)
        .arg("--doctor")
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .map_err(|e| format!("Failed to launch {}: {}", python, e))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("doctor exited with status {:?}", status.code()))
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
        return Err(format!(
            "Video generation exited with status {:?}",
            status.code()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_runtime_module_is_embedded() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/ecto/src/engine/ecto_runtime");
        let mut on_disk: Vec<String> = fs::read_dir(&dir)
            .expect("ecto_runtime dir")
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.ends_with(".py") || n.ends_with(".json"))
            .collect();
        on_disk.sort();
        let mut embedded: Vec<String> = EMBEDDED_RUNTIME.iter().map(|(n, _)| n.to_string()).collect();
        embedded.sort();
        assert_eq!(on_disk, embedded, "add new ecto_runtime modules to EMBEDDED_RUNTIME");
    }

    use super::*;

    #[test]
    fn catalog_keeps_the_old_aliases_and_is_consistent() {
        for (alias, repo) in [
            ("wan-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
            ("wan2.1-1.3b", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
            ("wan2.2-5b", "Wan-AI/Wan2.2-TI2V-5B-Diffusers"),
            ("ltx", "Lightricks/LTX-Video"),
            ("ltx-video", "Lightricks/LTX-Video"),
            ("cogvideox-2b", "THUDM/CogVideoX-2b"),
            ("WAN-1.3B", "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"),
        ] {
            assert_eq!(resolve_model_alias(alias), repo);
        }
        assert_eq!(resolve_model_alias("some/other-repo"), "some/other-repo");
        let mut seen = std::collections::HashSet::new();
        for m in model_catalog() {
            assert!(!m.aliases.is_empty(), "{} has no alias", m.repo);
            for a in &m.aliases {
                assert_eq!(*a, a.to_ascii_lowercase(), "aliases are lower case");
                assert!(seen.insert(a.clone()), "alias {a} used twice");
            }
            assert!(["tested", "untested", "too_big"].contains(&m.t4.as_str()), "{}: t4", m.repo);
            assert!(["full", "plain"].contains(&m.speedups.as_str()), "{}: speedups", m.repo);
            assert!(m.min_vram_gb > 0.0);
            assert!(!m.licence.accept || m.licence.url.starts_with("https://"), "{}: licence url", m.repo);
            assert!(m.runnable || !m.note.is_empty(), "{}: say why it isn't runnable", m.repo);
        }
        assert_eq!(catalog_entry("Kandinsky5-Lite").map(|m| m.family.as_str()), Some("kandinsky5"));
    }

    #[test]
    fn pull_checks_licence_memory_and_support() {
        let none = std::collections::HashMap::new();
        let t4 = ("Tesla T4".to_string(), 15.0);
        let ltx2 = catalog_entry("ltx-2.5").unwrap();
        let err = check_catalog_entry(ltx2, &none, true, Some(&t4)).unwrap_err();
        assert!(err.contains("24 GB") && err.contains("wan-1.3b"), "{err}");
        let big = ("A100".to_string(), 80.0);
        assert!(check_catalog_entry(ltx2, &none, false, Some(&big)).unwrap_err().contains("--accept-licence"));
        assert_eq!(check_catalog_entry(ltx2, &none, true, Some(&big)), Ok(true));
        let done: std::collections::HashMap<String, String> =
            [(ltx2.repo.clone(), ltx2.licence.id.clone())].into_iter().collect();
        assert_eq!(check_catalog_entry(ltx2, &done, false, Some(&big)), Ok(false));
        assert_eq!(check_catalog_entry(catalog_entry("wan-1.3b").unwrap(), &none, false, Some(&t4)), Ok(false));
        assert!(check_catalog_entry(catalog_entry("minimax-h3").unwrap(), &none, true, None).is_err());
    }

    #[test]
    fn update_branch_prefers_env_then_saved_then_main() {
        assert_eq!(pick_branch(Some("ecto-next".into()), Some("other".into())), "ecto-next");
        assert_eq!(pick_branch(None, Some("ecto-next\n".into())), "ecto-next");
        assert_eq!(pick_branch(None, None), "main");
        assert_eq!(pick_branch(Some("--upload-pack=x".into()), None), "main");
        assert_eq!(pick_branch(Some("bad branch".into()), Some("feat/x".into())), "feat/x");
    }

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
            cache_threshold: 0.10,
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
        assert!(joined.contains("--asymmetric-cfg auto"));
        assert!(joined.contains("--motion-merge auto"));
        assert!(joined.contains("--auto-throttle"));
        assert!(joined.contains("--parallel-mode sequence"));
        assert!(joined.contains("--prompt-cache on"));
        assert!(joined.contains("--lora causvid-lora"));
        assert!(joined.contains("--scheduler lcm"));
        assert!(joined.contains("--seed 1"));
        assert!(joined.contains("--cache-threshold 0.1"));
        // Unchanged defaults stay with the runner, so its presets can set them.
        for absent in ["--cache ", "--kv-cache", "--rope-cache", "--mode ", "--steps", "--fps", "--init-multi-cuda"] {
            assert!(!joined.contains(absent), "{absent} should not be forwarded");
        }
        assert!(joined.ends_with("--compare"));
    }

    #[test]
    fn extra_runner_options_come_last() {
        let tuning = RunnerTuning { extra: vec!["--preset".into(), "lightning".into(), "--nag-scale".into(), "4".into()], ..RunnerTuning::default() };
        let out = PathBuf::from("o.mp4");
        let opts = VideoRunOptions {
            model_ref: "wan-1.3b", resolved_record: None, prompt: "p", steps: 30, frames: 0, fps: 0, width: 0, height: 0,
            seed: 42, cache_threshold: 0.15, fast_steps: false, gpu_target: "auto", output: &out, compare: false, tuning: &tuning,
        };
        let args = build_runner_args(&opts, Path::new("runner.py"));
        assert_eq!(&args[args.len() - 4..], &["--preset", "lightning", "--nag-scale", "4"]);
        assert_eq!(args.len(), 7 + 4);
    }

    #[test]
    fn default_tuning_enables_speed_stack() {
        let t = RunnerTuning::default();
        assert_eq!(t.mode, "auto");
        assert_eq!(t.offload, "auto");
        assert_eq!(t.attn, "auto");
        assert_eq!(t.cache, "fbc");
        assert_eq!(t.cfg_cache, "off");
        // Quality-unsafe on Wan T4 bench (SSIM 57.6%); opt-in only.
        assert_eq!(t.asymmetric_cfg, "off");
        assert_eq!(t.motion_merge, "off");
        // Defaults = the benchmarked quality path (FBC 0.15 + compile + fp16 VAE); extras are opt-in.
        assert!(!t.auto_throttle);
        assert_eq!(t.adaptive_precision, "off");
        assert_eq!(t.compile, "auto");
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
        let all: String = std::iter::once(EMBEDDED_VIDEO_RUNNER)
            .chain(EMBEDDED_RUNTIME.iter().map(|(_, b)| *b))
            .collect();
        assert!(EMBEDDED_VIDEO_RUNNER.contains("ecto_runtime"));
        assert!(all.contains("VIDEO_FAMILIES"));
        assert!(all.contains("MotionGatedFFNController"));
        assert!(all.contains("AsyncPredictiveStreamer"));
        assert!(all.contains("SequenceSplitFFNController"));
        assert!(all.contains("PromptEmbeddingCache"));
        assert!(all.contains("StaticCrossAttnKVCache"));
        assert!(all.contains("StaticRoPECache"));
        assert!(all.contains("ScheduleAwareCacheWrapper"));
        assert!(!all.contains("run.app"));
    }
}
