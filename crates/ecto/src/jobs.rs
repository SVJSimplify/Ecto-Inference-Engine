//! Video job queue behind `ecto serve`: one persistent Python worker (`video_runner.py --serve`)
//! keeps models loaded between jobs; jobs run one at a time in submission order.
//!
//! Worker protocol (stdout lines): `ECTO_SERVE_READY`, `ECTO_PROGRESS {json}`,
//! `ECTO_METRICS_JSON:{json}`, `ECTO_JOB_DONE {json}`, `ECTO_JOB_ERROR {json}`, `ECTO_JOB_CANCELLED {json}`.

use crate::engine::format_loader::ecto_home_dir;
use crate::engine::video_engine::{ensure_runner_script, pick_python_bin, resolve_model_alias};
use serde::Serialize;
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

#[derive(Clone, Serialize, Debug)]
pub struct JobView {
    pub id: String,
    pub status: String, // queued | running | done | error | cancelled
    pub request: Value,
    pub stage: Option<String>,
    pub step: Option<u64>,
    pub total_steps: Option<u64>,
    /// Latest live-preview JPEG (a file name under /v1/video/outputs/) while the job renders.
    pub preview: Option<String>,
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
        Arc::new(Self {
            state: Mutex::new(State { jobs: HashMap::new(), order: Vec::new(), queue: VecDeque::new() }),
            wake: Notify::new(),
            events,
            counter: AtomicU64::new(0),
            outputs_dir,
            jobs_dir,
            default_model: resolve_model_alias(default_model).to_string(),
            worker_gpus: if worker_gpus.is_empty() { vec![None] } else { worker_gpus },
        })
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
                Some(job) => {
                    f(job);
                    job.clone()
                }
                None => return,
            }
        };
        self.emit(&view, kind);
    }

    async fn next_job(&self) -> String {
        loop {
            if let Some(id) = self.state.lock().await.queue.pop_front() {
                return id;
            }
            self.wake.notified().await;
        }
    }

    /// Runs forever: one loop per worker (per GPU when several), each taking the next queued job.
    pub async fn run(self: Arc<Self>) {
        let gpus = self.worker_gpus.clone();
        if gpus.len() > 1 {
            println!("[ecto serve] {} workers: {:?}", gpus.len(), gpus);
        }
        let mut handles = Vec::new();
        for gpu in gpus {
            handles.push(tokio::spawn(self.clone().worker_loop(gpu)));
        }
        for h in handles {
            let _ = h.await;
        }
    }

    /// Takes queued jobs and feeds them to this loop's worker, restarting it if it dies.
    async fn worker_loop(self: Arc<Self>, gpu: Option<usize>) {
        let mut worker: Option<Worker> = None;
        loop {
            let id = self.next_job().await;
            if worker.is_none() {
                self.update(&id, "progress", |j| j.stage = Some("starting worker".into())).await;
                match self.spawn_worker(gpu).await {
                    Ok(w) => worker = Some(w),
                    Err(e) => {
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
            self.update(&id, "running", |j| {
                j.status = "running".into();
                j.stage = Some("queued on worker".into());
            })
            .await;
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
                // GPU call), end it. The next job starts a fresh worker.
                let msg = tokio::select! {
                    m = w.rx.recv() => m,
                    _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {
                        if cancel_path.exists() {
                            let t = *cancel_seen.get_or_insert_with(std::time::Instant::now);
                            if t.elapsed() > std::time::Duration::from_secs(10) {
                                hard_stopped = true;
                                break;
                            }
                        }
                        continue;
                    }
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
                self.update(&id, "cancelled", |j| {
                    j.status = "cancelled".into();
                    j.stage = None;
                    j.finished_ms = Some(now_ms());
                })
                .await;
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
