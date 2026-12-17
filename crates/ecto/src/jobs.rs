//! Video job queue behind `ecto serve`: one persistent Python worker (`video_runner.py --serve`)
//! keeps models loaded between jobs; jobs run one at a time in submission order.
//!
//! Worker protocol (stdout lines): `ECTO_SERVE_READY`, `ECTO_PROGRESS {json}`,
//! `ECTO_METRICS_JSON:{json}`, `ECTO_JOB_DONE {json}`, `ECTO_JOB_ERROR {json}`, `ECTO_JOB_CANCELLED {json}`.

use crate::engine::format_loader::ecto_home_dir;
use crate::engine::video_engine::{ensure_runner_script, pick_python_bin, resolve_model_alias};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{broadcast, mpsc, Mutex, Notify};

const LOG_TAIL: usize = 40;
const READY_TIMEOUT: Duration = Duration::from_secs(900);
/// Finished jobs kept in ~/.ecto/jobs/history.json, so Studio's Library survives a restart.
const HISTORY_KEEP: usize = 500;

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct JobView {
    pub id: String,
    pub status: String, // queued | running | done | error | cancelled
    pub request: Value,
    pub stage: Option<String>,
    pub step: Option<u64>,
    pub total_steps: Option<u64>,
    /// Latest live-preview JPEG (a file name under /v1/video/outputs/) while the job renders.
    pub preview: Option<String>,
    /// Finished chunks of a long clip, in order (file names under /v1/video/outputs/).
    #[serde(default)]
    pub chunks: Vec<String>,
    pub output: Option<String>,
    pub metrics: Option<Value>,
    pub error: Option<String>,
    pub log_tail: Vec<String>,
    pub created_ms: u128,
    pub finished_ms: Option<u128>,
}

struct State {
    jobs: HashMap<String, JobView>,
    order: Vec<String>,
    queue: VecDeque<String>,
}

pub struct JobManager {
    state: Mutex<State>,
    wake: Notify,
    events: broadcast::Sender<String>,
    counter: AtomicU64,
    pub outputs_dir: PathBuf,
    jobs_dir: PathBuf,
    default_model: String,
    /// One worker per entry; Some(i) pins that worker to GPU i (CUDA_VISIBLE_DEVICES).
    worker_gpus: Vec<Option<usize>>,
    /// Per worker: "starting" | "ready" | "failed", with the failure message. Read by /v1/video/status.
    worker_state: std::sync::Mutex<Vec<(String, Option<String>)>>,
}

/// Whether the engine can render now, for Studio's status pill and Create button.
#[derive(Serialize, Debug, PartialEq)]
pub struct EngineStatus {
    /// "ready" (a worker is up), "starting" (Python, PyTorch and the GPU are loading), "failed" (no worker could start).
    pub worker: String,
    pub error: Option<String>,
    pub queued: usize,
    pub running: usize,
}

/// Summarise per-worker states: ready if any worker is ready, failed only if every worker failed.
pub fn summarize_workers(states: &[(String, Option<String>)]) -> (String, Option<String>) {
    if states.iter().any(|(s, _)| s == "ready") {
        return ("ready".into(), None);
    }
    if !states.is_empty() && states.iter().all(|(s, _)| s == "failed") {
        return ("failed".into(), states.iter().find_map(|(_, e)| e.clone()));
    }
    ("starting".into(), None)
}

/// Finished jobs worth keeping: done clips whose file still exists, errors and stops. Newest last.
pub fn restorable(jobs: Vec<JobView>) -> Vec<JobView> {
    jobs.into_iter()
        .filter(|j| match j.status.as_str() {
            "done" => j.output.as_deref().map(|o| std::path::Path::new(o).is_file()).unwrap_or(false),
            "error" | "cancelled" => true,
            _ => false,
        })
        .collect()
}

/// GPUs visible to this machine (via nvidia-smi); 0 when there is no NVIDIA driver.
pub fn count_gpus() -> usize {
    std::process::Command::new("nvidia-smi")
        .arg("-L")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("GPU ")).count())
        .unwrap_or(0)
}

/// "1" (default), "auto" (one per GPU) or a number. More than one worker pins each to its own GPU.
pub fn worker_gpus(spec: &str) -> Vec<Option<usize>> {
    let gpus = count_gpus();
    let n = match spec.trim() {
        "auto" => gpus.max(1),
        s => s.parse::<usize>().unwrap_or(1).max(1),
    };
    if n == 1 {
        vec![None]
    } else {
        (0..n).map(|i| if gpus > 0 { Some(i % gpus) } else { None }).collect()
    }
}

/// A parsed worker stdout/stderr line.
#[derive(Debug, PartialEq)]
pub enum WorkerMsg {
    Ready,
    Progress(Value),
    Metrics(Value),
    Done(Value),
    Error(Value),
    Cancelled(Value),
    Log(String),
}

pub fn parse_worker_line(line: &str) -> WorkerMsg {
    let line = line.trim_end();
    let tagged = |prefix: &str| -> Option<Value> {
        line.strip_prefix(prefix).and_then(|rest| serde_json::from_str(rest.trim()).ok())
    };
    if line == "ECTO_SERVE_READY" {
        WorkerMsg::Ready
    } else if let Some(v) = tagged("ECTO_PROGRESS ") {
        WorkerMsg::Progress(v)
    } else if let Some(v) = tagged("ECTO_METRICS_JSON:") {
        WorkerMsg::Metrics(v)
    } else if let Some(v) = tagged("ECTO_JOB_DONE ") {
        WorkerMsg::Done(v)
    } else if let Some(v) = tagged("ECTO_JOB_ERROR ") {
        WorkerMsg::Error(v)
    } else if let Some(v) = tagged("ECTO_JOB_CANCELLED ") {
        WorkerMsg::Cancelled(v)
    } else {
        WorkerMsg::Log(line.to_string())
    }
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    rx: mpsc::UnboundedReceiver<WorkerMsg>,
}

impl JobManager {
    pub fn new(default_model: &str) -> Arc<Self> {
        Self::with_workers(default_model, vec![None])
    }

    pub fn with_workers(default_model: &str, worker_gpus: Vec<Option<usize>>) -> Arc<Self> {
        let home = ecto_home_dir();
        let outputs_dir = home.join("outputs");
        let jobs_dir = home.join("jobs");
        let _ = std::fs::create_dir_all(&outputs_dir);
        let _ = std::fs::create_dir_all(&jobs_dir);
        let (events, _) = broadcast::channel(512);
        let mut jobs = HashMap::new();
        let mut order = Vec::new();
        let saved: Vec<JobView> = std::fs::read_to_string(jobs_dir.join("history.json"))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        for j in restorable(saved) {
            order.push(j.id.clone());
            jobs.insert(j.id.clone(), j);
        }
        let n_workers = worker_gpus.len().max(1);
        Arc::new(Self {
            state: Mutex::new(State { jobs, order, queue: VecDeque::new() }),
            wake: Notify::new(),
            events,
            counter: AtomicU64::new(0),
            outputs_dir,
            jobs_dir,
            default_model: resolve_model_alias(default_model).to_string(),
            worker_gpus: if worker_gpus.is_empty() { vec![None] } else { worker_gpus },
            worker_state: std::sync::Mutex::new(vec![("starting".into(), None); n_workers]),
        })
    }

    pub async fn status(&self) -> EngineStatus {
        let (worker, error) = summarize_workers(&self.worker_state.lock().unwrap());
        let st = self.state.lock().await;
        let running = st.jobs.values().filter(|j| j.status == "running").count();
        EngineStatus { worker, error, queued: st.queue.len(), running }
    }

    fn set_worker_state(&self, idx: usize, state: &str, error: Option<String>) {
        if let Some(slot) = self.worker_state.lock().unwrap().get_mut(idx) {
            *slot = (state.into(), error);
        }
    }

    /// Writes finished jobs to history.json (atomically, newest HISTORY_KEEP).
    async fn save_history(&self) {
        let list: Vec<JobView> = {
            let st = self.state.lock().await;
            let done: Vec<JobView> = st
                .order
                .iter()
                .filter_map(|id| st.jobs.get(id))
                .filter(|j| matches!(j.status.as_str(), "done" | "error" | "cancelled"))
                .cloned()
                .collect();
            let skip = done.len().saturating_sub(HISTORY_KEEP);
            done.into_iter().skip(skip).collect()
        };
        let path = self.jobs_dir.join("history.json");
        let tmp = self.jobs_dir.join("history.json.part");
        if let Ok(text) = serde_json::to_string(&list) {
            if std::fs::write(&tmp, text).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }

    /// Saves a clip made elsewhere (a Kaggle clip downloaded by Studio) into the outputs folder, so it can be
    /// opened, revealed and kept like a local one. MP4, WebM and GIF are accepted, by their bytes; the name and
    /// extension are made here.
    pub fn import_output(&self, bytes: &[u8]) -> Result<PathBuf, String> {
        let ext = media_kind(bytes).ok_or("send an MP4, WebM or GIF file")?;
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        let path = self.outputs_dir.join(format!("kaggle-{}-{}.{}", now_ms(), n, ext));
        std::fs::write(&path, bytes).map_err(|e| format!("could not save the clip: {}", e))?;
        Ok(path)
    }

    /// Saves a picture sent by Studio (PNG, JPEG or WebP) for image-to-video, and returns its path.
    pub fn import_input(&self, bytes: &[u8]) -> Result<PathBuf, String> {
        let ext = if bytes.starts_with(b"\x89PNG") {
            "png"
        } else if bytes.starts_with(&[0xFF, 0xD8]) {
            "jpg"
        } else if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            "webp"
        } else {
            return Err("send a PNG, JPEG or WebP picture".into());
        };
        let dir = self.outputs_dir.join("inputs");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        let path = dir.join(format!("image-{}-{}.{}", now_ms(), n, ext));
        std::fs::write(&path, bytes).map_err(|e| format!("could not save the picture: {}", e))?;
        Ok(path)
    }

    pub fn subscribe(&self) -> broadcast::Receiver<String> {
        self.events.subscribe()
    }

    fn emit(&self, job: &JobView, kind: &str) {
        let _ = self.events.send(json!({ "kind": kind, "job": job }).to_string());
    }

    /// Queue a job. `request` holds runner overrides (prompt, preset, seed, width, model, ...).
    pub async fn submit(&self, mut request: Value) -> Result<JobView, String> {
        let obj = request.as_object_mut().ok_or("request must be a JSON object")?;
        match obj.get("prompt").and_then(Value::as_str) {
            Some(p) if !p.trim().is_empty() => {}
            _ => return Err("'prompt' is required".into()),
        }
        for reserved in ["job_id", "cancel_file", "serve"] {
            if obj.contains_key(reserved) {
                return Err(format!("'{}' is set by the server", reserved));
            }
        }
        if let Some(m) = obj.get("model").and_then(Value::as_str) {
            let resolved = resolve_model_alias(m).to_string();
            obj.insert("model".into(), Value::String(resolved));
        }
        let n = self.counter.fetch_add(1, Ordering::SeqCst);
        let id = format!("job-{}-{}", now_ms(), n);
        if !obj.contains_key("output") {
            let out = self.outputs_dir.join(format!("{}.mp4", id));
            obj.insert("output".into(), Value::String(out.to_string_lossy().into()));
        }
        let view = JobView {
            id: id.clone(),
            status: "queued".into(),
            request,
            stage: None,
            step: None,
            total_steps: None,
            preview: None,
            chunks: Vec::new(),
            output: None,
            metrics: None,
            error: None,
            log_tail: Vec::new(),
            created_ms: now_ms(),
            finished_ms: None,
        };
        {
            let mut st = self.state.lock().await;
            st.jobs.insert(id.clone(), view.clone());
            st.order.push(id.clone());
            st.queue.push_back(id.clone());
        }
        self.emit(&view, "queued");
        self.wake.notify_one();
        Ok(view)
    }

    pub async fn get(&self, id: &str) -> Option<JobView> {
        self.state.lock().await.jobs.get(id).cloned()
    }

    pub async fn list(&self) -> Vec<JobView> {
        let st = self.state.lock().await;
        st.order.iter().rev().filter_map(|id| st.jobs.get(id).cloned()).collect()
    }

    /// Queued jobs are removed at once; a running job stops at its next denoising step.
    pub async fn cancel(&self, id: &str) -> Result<JobView, String> {
        let mut st = self.state.lock().await;
        let status = st.jobs.get(id).map(|j| j.status.clone()).ok_or("no such job")?;
        match status.as_str() {
            "queued" => {
                st.queue.retain(|q| q != id);
                let job = st.jobs.get_mut(id).unwrap();
                job.status = "cancelled".into();
                job.finished_ms = Some(now_ms());
                let view = job.clone();
                drop(st);
                self.emit(&view, "cancelled");
                self.save_history().await;
                Ok(view)
            }
            "running" => {
                let _ = std::fs::write(self.cancel_file(id), b"cancel");
                Ok(st.jobs.get(id).unwrap().clone())
            }
            _ => Err(format!("job is already {}", status)),
        }
    }

    fn cancel_file(&self, id: &str) -> PathBuf {
        self.jobs_dir.join(format!("{}.cancel", id))
    }

    async fn spawn_worker(&self, gpu: Option<usize>) -> Result<Worker, String> {
        let script = ensure_runner_script()?;
        let python = std::env::var("ECTO_PYTHON").unwrap_or_else(|_| pick_python_bin().to_string());
        let mut cmd = Command::new(&python);
        cmd.arg("-u")
            .arg(&script)
            .args(["--serve", "--model", &self.default_model, "--prompt", "idle"])
            .arg("--output")
            .arg(self.outputs_dir.join("_unused.mp4"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console window popping up behind Studio
        if let Some(g) = gpu {
            // Each worker owns one GPU: two T4s = two videos at once instead of one split video.
            cmd.env("CUDA_VISIBLE_DEVICES", g.to_string());
        }
        if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
            cmd.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
        }
        let mut child = cmd.spawn().map_err(|e| format!("failed to start {}: {}", python, e))?;
        let stdin = child.stdin.take().ok_or("worker has no stdin")?;
        let (tx, rx) = mpsc::unbounded_channel();
        for stream in [
            Box::new(child.stdout.take().ok_or("no stdout")?) as Box<dyn tokio::io::AsyncRead + Unpin + Send>,
            Box::new(child.stderr.take().ok_or("no stderr")?),
        ] {
            let tx = tx.clone();
            tokio::spawn(async move {
                let mut lines = BufReader::new(stream).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    if tx.send(parse_worker_line(&line)).is_err() {
                        break;
                    }
                }
            });
        }
        let mut worker = Worker { child, stdin, rx };
        let ready = tokio::time::timeout(READY_TIMEOUT, async {
            while let Some(msg) = worker.rx.recv().await {
                match msg {
                    WorkerMsg::Ready => return Ok(()),
                    WorkerMsg::Log(l) => println!("[ecto worker] {}", l),
                    _ => {}
                }
            }
            Err("worker exited before it was ready".to_string())
        })
        .await;
        match ready {
            Ok(Ok(())) => Ok(worker),
            Ok(Err(e)) => Err(e),
            Err(_) => Err("worker did not become ready in time".into()),
        }
    }

    async fn update<F: FnOnce(&mut JobView)>(&self, id: &str, kind: &str, f: F) {
        let view = {
            let mut st = self.state.lock().await;
            match st.jobs.get_mut(id) {
                // A job ends exactly once: after done, error or cancelled, late progress, logs or a second
                // ending from a slow worker change nothing.
                Some(job) if is_terminal(&job.status) => return,
                Some(job) => {
                    f(job);
                    job.clone()
                }
                None => return,
            }
        };
        self.emit(&view, kind);
        if matches!(kind, "done" | "error" | "cancelled") {
            self.save_history().await;
        }
    }

    async fn next_job(&self) -> String {
        loop {
            if let Some(view) = self.claim_next().await {
                self.emit(&view, "running");
                return view.id;
            }
            self.wake.notified().await;
        }
    }

    /// Takes the next queued job and marks it running under the same lock, so a Stop can never land between
    /// the two: a cancelled job is never handed to a worker, and Stop on a claimed job goes through the
    /// cancel file, which is checked again just before the job is sent.
    async fn claim_next(&self) -> Option<JobView> {
        let mut st = self.state.lock().await;
        while let Some(id) = st.queue.pop_front() {
            if let Some(job) = st.jobs.get_mut(&id) {
                if job.status == "queued" {
                    job.status = "running".into();
                    job.stage = Some("starting".into());
                    return Some(job.clone());
                }
            }
        }
        None
    }

    /// True when Stop was pressed for this job (its cancel file exists).
    fn cancel_requested(&self, id: &str) -> bool {
        self.cancel_file(id).exists()
    }

    async fn mark_cancelled(&self, id: &str) {
        let _ = std::fs::remove_file(self.cancel_file(id));
        self.update(id, "cancelled", |j| {
            j.status = "cancelled".into();
            j.stage = None;
            j.finished_ms = Some(now_ms());
        })
        .await;
    }

    /// Runs forever: one loop per worker (per GPU when several), each taking the next queued job.
    pub async fn run(self: Arc<Self>) {
        let gpus = self.worker_gpus.clone();
        if gpus.len() > 1 {
            println!("[ecto serve] {} workers: {:?}", gpus.len(), gpus);
        }
        let mut handles = Vec::new();
        for (idx, gpu) in gpus.into_iter().enumerate() {
            handles.push(tokio::spawn(self.clone().worker_loop(idx, gpu)));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    /// Takes queued jobs and feeds them to this loop's worker, restarting it if it dies.
    async fn worker_loop(self: Arc<Self>, idx: usize, gpu: Option<usize>) {
        // Start the worker right away (Python, PyTorch, the GPU) instead of on the first job, so the status
        // Studio shows is real: "ready" means a clip can start now, "failed" says why it can't.
        let mut worker: Option<Worker> = match self.spawn_worker(gpu).await {
            Ok(w) => {
                self.set_worker_state(idx, "ready", None);
                Some(w)
            }
            Err(e) => {
                self.set_worker_state(idx, "failed", Some(e));
                None
            }
        };
        loop {
            let id = self.next_job().await;
            if worker.is_none() {
                if self.cancel_requested(&id) {
                    self.mark_cancelled(&id).await;
                    continue;
                }
                self.set_worker_state(idx, "starting", None);
                self.update(&id, "progress", |j| j.stage = Some("starting worker".into())).await;
                match self.spawn_worker(gpu).await {
                    Ok(w) => {
                        self.set_worker_state(idx, "ready", None);
                        worker = Some(w)
                    }
                    Err(e) => {
                        self.set_worker_state(idx, "failed", Some(e.clone()));
                        self.update(&id, "error", |j| {
                            j.status = "error".into();
                            j.error = Some(e);
                            j.finished_ms = Some(now_ms());
                        })
                        .await;
                        continue;
                    }
                }
            }
            let w = worker.as_mut().unwrap();
            let request = match self.get(&id).await {
                Some(j) => j.request,
                None => continue,
            };
            let mut line = request.clone();
            if let Some(obj) = line.as_object_mut() {
                obj.insert("job_id".into(), Value::String(id.clone()));
                obj.insert("cancel_file".into(), Value::String(self.cancel_file(&id).to_string_lossy().into()));
            }
            // Stop pressed while the worker was starting: no GPU work for this job.
            if self.cancel_requested(&id) {
                self.mark_cancelled(&id).await;
                continue;
            }
            self.update(&id, "progress", |j| j.stage = Some("queued on worker".into())).await;
            let write = async {
                w.stdin.write_all(format!("{}\n", line).as_bytes()).await?;
                w.stdin.flush().await
            };
            if write.await.is_err() {
                self.finish_crashed(&id).await;
                worker = None;
                continue;
            }
            let mut finished = false;
            let mut hard_stopped = false;
            let mut cancel_seen: Option<std::time::Instant> = None;
            let cancel_path = self.cancel_file(&id);
            loop {
                // Stop must always work: if the worker hasn't stopped 10 s after Stop (stuck in a download or a
                // GPU call), end it. The next job starts a fresh worker. The deadline is checked on every pass,
                // so a worker that keeps printing logs cannot hold it off.
                if cancel_path.exists() {
                    let t = *cancel_seen.get_or_insert_with(std::time::Instant::now);
                    if t.elapsed() > STOP_GRACE {
                        hard_stopped = true;
                        break;
                    }
                }
                let msg = match tokio::time::timeout(std::time::Duration::from_secs(1), w.rx.recv()).await {
                    Ok(m) => m,
                    Err(_) => continue,
                };
                let Some(msg) = msg else { break };
                match msg {
                    WorkerMsg::Progress(v) => {
                        let kind = v.get("kind").and_then(Value::as_str).unwrap_or("").to_string();
                        self.update(&id, "progress", |j| match kind.as_str() {
                            "step" => {
                                j.stage = Some("generating".into());
                                j.step = v.get("step").and_then(Value::as_u64);
                                j.total_steps = v.get("total").and_then(Value::as_u64);
                            }
                            "stage" => j.stage = v.get("stage").and_then(Value::as_str).map(String::from),
                            "preview" => j.preview = v.get("file").and_then(Value::as_str).map(String::from),
                            "chunk" => {
                                if let Some(f) = v.get("file").and_then(Value::as_str) {
                                    j.chunks.push(f.to_string());
                                    let total = v.get("total").and_then(Value::as_u64).unwrap_or(0);
                                    j.stage = Some(format!("chunk {} of {} done", j.chunks.len(), total));
                                }
                            }
                            _ => {}
                        })
                        .await;
                    }
                    WorkerMsg::Metrics(v) => {
                        self.update(&id, "metrics", |j| j.metrics = v.get("ecto").cloned().or(Some(v))).await;
                    }
                    WorkerMsg::Done(v) => {
                        let out = v.get("output").and_then(Value::as_str).map(String::from);
                        self.update(&id, "done", |j| {
                            j.status = "done".into();
                            j.stage = None;
                            j.output = out;
                            j.finished_ms = Some(now_ms());
                        })
                        .await;
                        finished = true;
                    }
                    WorkerMsg::Error(v) => {
                        let err = v.get("error").and_then(Value::as_str).unwrap_or("unknown error").to_string();
                        self.update(&id, "error", |j| {
                            j.status = "error".into();
                            j.error = Some(err);
                            j.finished_ms = Some(now_ms());
                        })
                        .await;
                        finished = true;
                    }
                    WorkerMsg::Cancelled(_) => {
                        self.update(&id, "cancelled", |j| {
                            j.status = "cancelled".into();
                            j.stage = None;
                            j.finished_ms = Some(now_ms());
                        })
                        .await;
                        finished = true;
                    }
                    WorkerMsg::Log(l) => {
                        // Full log per job (the live view keeps only the last lines): ~/.ecto/jobs/<id>.log
                        {
                            use std::io::Write;
                            if let Ok(mut f) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open(self.jobs_dir.join(format!("{}.log", id)))
                            {
                                let _ = writeln!(f, "{}", l);
                            }
                        }
                        self.update(&id, "log", |j| {
                            j.log_tail.push(l);
                            let n = j.log_tail.len();
                            if n > LOG_TAIL {
                                j.log_tail.drain(..n - LOG_TAIL);
                            }
                        })
                        .await;
                    }
                    WorkerMsg::Ready => {}
                }
                if finished {
                    break;
                }
            }
            let _ = std::fs::remove_file(self.cancel_file(&id));
            if hard_stopped {
                if let Some(mut dead) = worker.take() {
                    let _ = dead.child.kill().await;
                }
                self.mark_cancelled(&id).await;
                continue;
            }
            if !finished {
                self.finish_crashed(&id).await;
                if let Some(mut dead) = worker.take() {
                    let _ = dead.child.kill().await;
                }
            }
        }
    }

    async fn finish_crashed(&self, id: &str) {
        self.update(id, "error", |j| {
            j.status = "error".into();
            j.error = Some("the worker process exited during this job (see log_tail)".into());
            j.finished_ms = Some(now_ms());
        })
        .await;
    }
}

const STOP_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

fn is_terminal(status: &str) -> bool {
    matches!(status, "done" | "error" | "cancelled")
}

/// The file type of a finished clip, from its first bytes: "mp4", "webm" or "gif".
pub fn media_kind(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        Some("mp4")
    } else if bytes.len() >= 4 && bytes[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        Some("webm")
    } else if bytes.len() >= 6 && (bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a")) {
        Some("gif")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_worker_protocol_lines() {
        assert_eq!(parse_worker_line("ECTO_SERVE_READY"), WorkerMsg::Ready);
        assert!(matches!(parse_worker_line(r#"ECTO_PROGRESS {"job":"a","kind":"step","step":3}"#), WorkerMsg::Progress(_)));
        assert!(matches!(parse_worker_line(r#"ECTO_METRICS_JSON:{"ecto":{}}"#), WorkerMsg::Metrics(_)));
        assert!(matches!(parse_worker_line(r#"ECTO_JOB_DONE {"job":"a"}"#), WorkerMsg::Done(_)));
        assert!(matches!(parse_worker_line(r#"ECTO_JOB_CANCELLED {"job":"a"}"#), WorkerMsg::Cancelled(_)));
        assert_eq!(parse_worker_line("[ecto video] hello"), WorkerMsg::Log("[ecto video] hello".into()));
        // malformed JSON after a tag is kept as a log line, not dropped
        assert!(matches!(parse_worker_line("ECTO_JOB_DONE {broken"), WorkerMsg::Log(_)));
    }

    #[test]
    fn worker_count_spec() {
        assert_eq!(worker_gpus("1"), vec![None]);
        assert_eq!(worker_gpus("garbage"), vec![None]);
        assert_eq!(worker_gpus("2").len(), 2);
        assert!(!worker_gpus("auto").is_empty());
    }
}

#[cfg(test)]
mod studio_wave_a_tests {
    use super::*;

    #[test]
    fn worker_summary() {
        let s = |v: &[(&str, Option<&str>)]| {
            summarize_workers(&v.iter().map(|(a, b)| (a.to_string(), b.map(|x| x.to_string()))).collect::<Vec<_>>())
        };
        assert_eq!(s(&[("starting", None), ("ready", None)]).0, "ready");
        assert_eq!(s(&[("failed", Some("no GPU")), ("starting", None)]).0, "starting");
        assert_eq!(s(&[("failed", Some("no GPU")), ("failed", None)]), ("failed".into(), Some("no GPU".into())));
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    fn manager() -> Arc<JobManager> {
        let dir = std::env::temp_dir().join(format!("ecto-test-{}-{}", std::process::id(), now_ms()));
        // ECTO_HOME is read once here; each test gets its own folder so no real history is touched.
        std::env::set_var("ECTO_HOME", &dir);
        JobManager::new("wan-1.3b")
    }

    #[test]
    fn media_kinds_by_signature() {
        assert_eq!(media_kind(b"\0\0\0\x18ftypisom\0\0\0\0"), Some("mp4"));
        assert_eq!(media_kind(&[0x1A, 0x45, 0xDF, 0xA3, 0, 0]), Some("webm"));
        assert_eq!(media_kind(b"GIF89a\x01\0"), Some("gif"));
        assert_eq!(media_kind(b"GIF8"), None);
        assert_eq!(media_kind(b"<html>not a video</html>"), None);
        assert_eq!(media_kind(b""), None);
    }

    #[tokio::test]
    async fn import_keeps_the_real_type() {
        let m = manager();
        let gif = m.import_output(b"GIF89a\x01\0\x01\0\0\0\0;").unwrap();
        assert_eq!(gif.extension().unwrap(), "gif");
        let webm = m.import_output(&[0x1A, 0x45, 0xDF, 0xA3, 1, 2, 3, 4]).unwrap();
        assert_eq!(webm.extension().unwrap(), "webm");
        assert!(m.import_output(b"PK\x03\x04 zip pretending").is_err());
    }

    #[tokio::test]
    async fn cancelled_queued_job_is_never_claimed() {
        let m = manager();
        let a = m.submit(json!({ "prompt": "a" })).await.unwrap();
        let b = m.submit(json!({ "prompt": "b" })).await.unwrap();
        m.cancel(&a.id).await.unwrap();
        let claimed = m.claim_next().await.unwrap();
        assert_eq!(claimed.id, b.id, "the next valid job runs");
        assert_eq!(claimed.status, "running");
        assert!(m.claim_next().await.is_none());
        assert_eq!(m.get(&a.id).await.unwrap().status, "cancelled");
    }

    #[tokio::test]
    async fn stop_after_claim_goes_through_the_cancel_file() {
        let m = manager();
        let a = m.submit(json!({ "prompt": "a" })).await.unwrap();
        let claimed = m.claim_next().await.unwrap();
        // Stop lands after the claim but before dispatch: it must not be lost.
        m.cancel(&a.id).await.unwrap();
        assert!(m.cancel_requested(&claimed.id));
        m.mark_cancelled(&claimed.id).await;
        let j = m.get(&a.id).await.unwrap();
        assert_eq!(j.status, "cancelled");
        assert!(!m.cancel_requested(&a.id), "cancel file cleaned up");
    }

    #[tokio::test]
    async fn a_job_ends_exactly_once() {
        let m = manager();
        let a = m.submit(json!({ "prompt": "a" })).await.unwrap();
        m.claim_next().await.unwrap();
        let mut rx = m.events.subscribe();
        m.update(&a.id, "done", |j| {
            j.status = "done".into();
            j.output = Some("a.mp4".into());
        })
        .await;
        // Late progress, logs and a second ending from a slow worker are ignored.
        m.update(&a.id, "progress", |j| j.step = Some(3)).await;
        m.update(&a.id, "error", |j| j.status = "error".into()).await;
        m.mark_cancelled(&a.id).await;
        let j = m.get(&a.id).await.unwrap();
        assert_eq!(j.status, "done");
        assert_eq!(j.output.as_deref(), Some("a.mp4"));
        assert_eq!(j.step, None);
        let mut n = 0;
        while rx.try_recv().is_ok() {
            n += 1;
        }
        assert_eq!(n, 1, "one terminal event only");
    }
}
