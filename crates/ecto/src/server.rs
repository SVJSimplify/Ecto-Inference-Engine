use crate::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use crate::engine::gpu_profile::EctoRuntime;
use crate::engine::model_puller::{hf_repo_downloaded, pull_model_with, PullProgress};
use crate::jobs::JobManager;
use axum::{
    body::Body,
    extract::{Path as UrlPath, Query, State},
    http::StatusCode,
    response::sse::{Event, KeepAlive, Sse},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use std::convert::Infallible;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Deserialize)]
pub struct PullRequest {
    pub source: String,
    pub token: Option<String>,
    #[serde(default)]
    pub include_all: bool,
    /// The person accepted the model's licence on Hugging Face (catalog models whose licence needs it).
    #[serde(default)]
    pub accept_licence: bool,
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

#[derive(Serialize)]
struct HealthResponse<'a> {
    engine: &'a str,
    status: &'a str,
    shader_profile: &'a str,
    adapter: String,
}

/// Video job API (used by the desktop app and scripts). Jobs run one at a time on a persistent worker.
pub fn video_router(jobs: Arc<JobManager>) -> Router {
    Router::new()
        .route("/v1/video/jobs", post(submit_job).get(list_jobs))
        .route("/v1/video/jobs/:id", get(get_job))
        .route("/v1/video/jobs/:id/cancel", post(cancel_job))
        .route("/v1/video/events", get(job_events))
        .route("/v1/video/outputs/:file", get(get_output))
        .route("/v1/video/loras", get(list_loras))
        .route("/v1/video/status", get(engine_status))
        .route(
            "/v1/video/outputs/import",
            post(import_output).layer(axum::extract::DefaultBodyLimit::max(300 * 1024 * 1024)),
        )
        .route(
            "/v1/video/inputs",
            post(import_input).layer(axum::extract::DefaultBodyLimit::max(30 * 1024 * 1024)),
        )
        .with_state(jobs)
}

/// Ecto Studio (studio/ui/index.html), built into the binary: open http://127.0.0.1:PORT/ in a browser.
async fn studio_page() -> axum::response::Html<&'static str> {
    axum::response::Html(include_str!("../../../studio/ui/index.html"))
}

/// This PC's `ecto doctor` profile (~/.ecto/profile.json), or {} before the first run.
async fn profile() -> Json<serde_json::Value> {
    let home = crate::engine::format_loader::ecto_home_dir(); // HOME, or USERPROFILE on Windows
    let v = std::fs::read_to_string(home.join("profile.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}));
    Json(v)
}

/// The desktop app's window runs on its own origin (tauri://localhost, or http://tauri.localhost on Windows),
/// so it needs CORS to call the engine. Only those origins (and the Vite dev server) are allowed.
fn studio_origin(origin: &str) -> bool {
    matches!(origin, "tauri://localhost" | "http://tauri.localhost" | "https://tauri.localhost" | "http://localhost:1420")
}

async fn studio_cors(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    use axum::http::{header, HeaderValue, Method};
    let origin = req
        .headers()
        .get(header::ORIGIN)
        .and_then(|v| v.to_str().ok())
        .filter(|o| studio_origin(o))
        .map(String::from);
    let mut res = if req.method() == Method::OPTIONS && origin.is_some() {
        StatusCode::NO_CONTENT.into_response()
    } else {
        next.run(req).await
    };
    if let Some(o) = origin {
        let h = res.headers_mut();
        if let Ok(v) = HeaderValue::from_str(&o) {
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, v);
        }
        h.insert(header::ACCESS_CONTROL_ALLOW_METHODS, HeaderValue::from_static("GET, POST, OPTIONS"));
        h.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, HeaderValue::from_static("content-type"));
        h.insert(header::VARY, HeaderValue::from_static("origin"));
    }
    res
}

pub async fn serve_http_on(runtime: Arc<EctoRuntime>, host: &str, port: u16, default_model: &str, workers: &str) {
    let jobs = JobManager::with_workers(default_model, crate::jobs::worker_gpus(workers));
    tokio::spawn(jobs.clone().run());
    let app = Router::new()
        .route("/", get(studio_page))
        .route("/studio", get(studio_page))
        .route("/v1/ecto/profile", get(profile))
        .route("/v1/ecto/health", get(health))
        .route("/v1/ecto/models", get(list_models))
        .route("/v1/ecto/models/pull", post(pull_model_route))
        .route("/v1/ecto/models/pulls", get(list_pulls))
        .route("/v1/ecto/models/scan", post(scan_models_route))
        .route("/v1/ecto/models/import", post(import_model_route))
        .with_state(runtime)
        .merge(video_router(jobs))
        .layer(axum::middleware::from_fn(studio_cors));

    let addr = format!("{}:{}", host, port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            eprintln!("[ecto serve] Port {} is already in use: another `ecto serve` is probably running.", port);
            eprintln!("[ecto serve] Stop it, or pick another port with --port.");
            std::process::exit(1);
        }
        Err(e) => {
            eprintln!("[ecto serve] Could not listen on {}: {}", addr, e);
            std::process::exit(1);
        }
    };
    println!("Ecto daemon listening on http://{}", addr);
    axum::serve(listener, app).await.unwrap();
}

/// Whether a clip can start now: Studio's status pill and Create button use this.
async fn engine_status(State(jobs): State<Arc<JobManager>>) -> Json<crate::jobs::EngineStatus> {
    Json(jobs.status().await)
}

/// Saves an MP4 sent by Studio (a clip made on Kaggle) into the outputs folder; answers with its file name.
async fn import_output(State(jobs): State<Arc<JobManager>>, body: axum::body::Bytes) -> Response {
    match jobs.import_output(&body) {
        Ok(p) => Json(serde_json::json!({
            "path": p.to_string_lossy(),
            "file": p.file_name().map(|f| f.to_string_lossy().to_string()),
        }))
        .into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": e }))).into_response(),
    }
}

async fn import_input(State(jobs): State<Arc<JobManager>>, body: axum::body::Bytes) -> Response {
    match jobs.import_input(&body) {
        Ok(p) => Json(serde_json::json!({ "path": p.to_string_lossy() })).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": e }))).into_response(),
    }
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
        "catalog": video_catalog(&local),
        "localModels": local
    }))
}

/// The video models Studio can pick from: the runnable catalog, each marked downloaded when its
/// Hugging Face cache folder (models--org--name) is on disk.
fn video_catalog(local: &[crate::engine::format_loader::LocalModelRecord]) -> Vec<serde_json::Value> {
    crate::engine::video_engine::model_catalog()
        .iter()
        .filter(|m| m.runnable)
        .map(|m| {
            let folder = format!("models--{}", m.repo.replace('/', "--")).to_ascii_lowercase();
            let downloaded = hf_repo_downloaded(&m.repo)
                || local.iter().any(|r| r.path.to_ascii_lowercase().contains(&folder));
            serde_json::json!({
                "id": m.aliases.first().cloned().unwrap_or_else(|| m.repo.clone()),
                "repo": m.repo,
                "family": m.family,
                "min_vram_gb": m.min_vram_gb,
                "t4": m.t4,
                "note": m.note,
                "licence_accept": m.licence.accept,
                "downloaded": downloaded,
            })
        })
        .collect()
}

/// One model download started from Studio or `ecto pull --server`; it runs in the background.
struct PullEntry {
    id: String,
    source: String,
    repo: String,
    state: &'static str,
    error: String,
    started_ms: u64,
    finished_ms: u64,
    progress: Arc<PullProgress>,
}

fn pulls() -> &'static std::sync::Mutex<Vec<PullEntry>> {
    static PULLS: std::sync::OnceLock<std::sync::Mutex<Vec<PullEntry>>> = std::sync::OnceLock::new();
    PULLS.get_or_init(|| std::sync::Mutex::new(Vec::new()))
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn pull_json(p: &PullEntry) -> serde_json::Value {
    use std::sync::atomic::Ordering;
    serde_json::json!({
        "id": p.id,
        "source": p.source,
        "repo": p.repo,
        "state": p.state,
        "error": p.error,
        "done_bytes": p.progress.done.load(Ordering::Relaxed),
        "total_bytes": p.progress.total.load(Ordering::Relaxed),
        "file": p.progress.file.lock().map(|f| f.clone()).unwrap_or_default(),
        "started_ms": p.started_ms,
        "finished_ms": p.finished_ms,
    })
}

/// Starts a download (catalog alias, owner/repo, Hugging Face link or direct file URL) and answers at once
/// with its id; `GET /v1/ecto/models/pulls` shows its progress. The same model already downloading is reused.
async fn pull_model_route(Json(req): Json<PullRequest>) -> (StatusCode, Json<serde_json::Value>) {
    let source = req.source.trim().to_string();
    let repo = match tokio::task::spawn_blocking({
        let s = source.clone();
        move || crate::engine::video_engine::gate_catalog_download(&s, req.accept_licence)
    })
    .await
    {
        Ok(Ok(r)) => r,
        Ok(Err(err)) => return (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": err }))),
        Err(err) => return (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({ "error": err.to_string() }))),
    };
    let progress = Arc::new(PullProgress::default());
    let id = {
        let mut list = pulls().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = list.iter().find(|p| p.repo == repo && p.state == "running") {
            return (StatusCode::ACCEPTED, Json(serde_json::json!({ "status": "running", "id": p.id })));
        }
        let id = format!("pull-{}", now_ms());
        list.push(PullEntry {
            id: id.clone(),
            source: source.clone(),
            repo: repo.clone(),
            state: "running",
            error: String::new(),
            started_ms: now_ms(),
            finished_ms: 0,
            progress: progress.clone(),
        });
        let keep = list.len().saturating_sub(50);
        list.drain(..keep);
        id
    };
    let token = req.token.filter(|t| !t.trim().is_empty()).or_else(|| std::env::var("HF_TOKEN").ok());
    let job = id.clone();
    tokio::spawn(async move {
        let res = pull_model_with(&repo, token.as_deref(), req.include_all, Some(&progress)).await;
        let mut list = pulls().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = list.iter_mut().find(|p| p.id == job) {
            p.finished_ms = now_ms();
            match res {
                Ok(_) => p.state = "done",
                Err(err) => {
                    p.state = "error";
                    p.error = err;
                }
            }
        }
    });
    (StatusCode::ACCEPTED, Json(serde_json::json!({ "status": "started", "id": id })))
}

async fn list_pulls() -> Json<serde_json::Value> {
    let list = pulls().lock().unwrap_or_else(|e| e.into_inner());
    Json(serde_json::json!({ "pulls": list.iter().rev().map(pull_json).collect::<Vec<_>>() }))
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

async fn submit_job(State(jobs): State<Arc<JobManager>>, Json(req): Json<serde_json::Value>) -> Response {
    match jobs.submit(req).await {
        Ok(job) => (StatusCode::CREATED, Json(serde_json::json!(job))).into_response(),
        Err(e) => (StatusCode::BAD_REQUEST, Json(serde_json::json!({ "error": e }))).into_response(),
    }
}

async fn list_jobs(State(jobs): State<Arc<JobManager>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "jobs": jobs.list().await }))
}

async fn get_job(State(jobs): State<Arc<JobManager>>, UrlPath(id): UrlPath<String>) -> Response {
    match jobs.get(&id).await {
        Some(job) => Json(serde_json::json!(job)).into_response(),
        None => (StatusCode::NOT_FOUND, Json(serde_json::json!({ "error": "no such job" }))).into_response(),
    }
}

async fn cancel_job(State(jobs): State<Arc<JobManager>>, UrlPath(id): UrlPath<String>) -> Response {
    match jobs.cancel(&id).await {
        Ok(job) => Json(serde_json::json!(job)).into_response(),
        Err(e) => (StatusCode::CONFLICT, Json(serde_json::json!({ "error": e }))).into_response(),
    }
}

#[derive(Deserialize)]
struct EventsQuery {
    job: Option<String>,
}

/// Server-sent events: one JSON message per job change (`kind` + full `job`). `?job=<id>` filters.
async fn job_events(
    State(jobs): State<Arc<JobManager>>,
    Query(q): Query<EventsQuery>,
) -> Sse<impl futures_util::Stream<Item = Result<Event, Infallible>>> {
    let rx = jobs.subscribe();
    let stream = futures_util::stream::unfold((rx, q.job), |(mut rx, filter)| async move {
        loop {
            match rx.recv().await {
                Ok(msg) => {
                    if let Some(f) = &filter {
                        if !event_is_for_job(&msg, f) {
                            continue;
                        }
                    }
                    return Some((Ok(Event::default().data(msg)), (rx, filter)));
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

/// True when a job event (`{"kind": ..., "job": {"id": ...}}`) belongs to job `id`.
/// Compares the job's own id field, so text elsewhere in the event (such as the request) can't match.
pub fn event_is_for_job(msg: &str, id: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(msg)
        .ok()
        .and_then(|v| v.get("job")?.get("id")?.as_str().map(|j| j == id))
        .unwrap_or(false)
}

/// Output names are plain file names made by the job server: no paths, no hidden files.
pub fn is_safe_output_name(file: &str) -> bool {
    !file.is_empty()
        && !file.starts_with('.')
        && file.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
}

/// Streams an output file from disk. Supports HTTP Range requests, so a player can seek in a clip
/// without the whole file being loaded into memory first.
async fn get_output(
    State(jobs): State<Arc<JobManager>>,
    UrlPath(file): UrlPath<String>,
    req: axum::extract::Request,
) -> Response {
    serve_output(&jobs.outputs_dir, &file, req).await
}

/// Serves `dir/file` with Range support, or 404 for unsafe names and missing files.
pub async fn serve_output(dir: &std::path::Path, file: &str, req: axum::extract::Request) -> Response {
    let path = dir.join(file);
    if !is_safe_output_name(file) || !path.is_file() {
        return (StatusCode::NOT_FOUND, Json(serde_json::json!({ "error": "no such output" }))).into_response();
    }
    match tower::ServiceExt::oneshot(tower_http::services::ServeFile::new(&path), req).await {
        Ok(res) => res.map(Body::new).into_response(),
        Err(_) => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({ "error": "could not read output" }))).into_response(),
    }
}

/// LoRAs in the local library (~/.ecto/loras). Jobs can use them by name: {"lora": "name"}.
async fn list_loras() -> Json<serde_json::Value> {
    let dir = crate::engine::format_loader::ecto_home_dir().join("loras");
    let mut loras = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) == Some("safetensors") {
                let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                let name = p.file_stem().and_then(|x| x.to_str()).unwrap_or("").to_string();
                loras.push(serde_json::json!({ "name": name, "path": p, "bytes": size }));
            }
        }
    }
    Json(serde_json::json!({ "dir": dir, "loras": loras }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::{header, Request};

    #[test]
    fn job_event_filter_matches_only_the_job_id() {
        let ev = serde_json::json!({ "kind": "update", "job": { "id": "7", "request": { "id": "9" } } }).to_string();
        assert!(event_is_for_job(&ev, "7"));
        assert!(!event_is_for_job(&ev, "9"), "an id inside the request must not match");
        assert!(!event_is_for_job("not json", "7"));
    }

    #[test]
    fn output_names_reject_paths_and_hidden_files() {
        assert!(is_safe_output_name("job_12.mp4"));
        for bad in ["", ".env", "../x.mp4", "a/b.mp4", "a\\b.mp4", "x y.mp4"] {
            assert!(!is_safe_output_name(bad), "{bad:?} should be rejected");
        }
    }

    fn temp_outputs(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ecto-test-{}-{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("clip.mp4"), b"0123456789").unwrap();
        dir
    }

    async fn body_bytes(res: Response) -> Vec<u8> {
        axum::body::to_bytes(res.into_body(), 1 << 20).await.unwrap().to_vec()
    }

    #[tokio::test]
    async fn outputs_stream_whole_files_and_ranges() {
        let dir = temp_outputs("range");
        let full = serve_output(&dir, "clip.mp4", Request::new(axum::body::Body::empty())).await;
        assert_eq!(full.status(), StatusCode::OK);
        assert_eq!(full.headers()[header::CONTENT_TYPE], "video/mp4");
        assert_eq!(body_bytes(full).await, b"0123456789");

        let req = Request::builder().header(header::RANGE, "bytes=2-5").body(axum::body::Body::empty()).unwrap();
        let part = serve_output(&dir, "clip.mp4", req).await;
        assert_eq!(part.status(), StatusCode::PARTIAL_CONTENT);
        assert_eq!(body_bytes(part).await, b"2345");

        let missing = serve_output(&dir, "nope.mp4", Request::new(axum::body::Body::empty())).await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let unsafe_name = serve_output(&dir, "../clip.mp4", Request::new(axum::body::Body::empty())).await;
        assert_eq!(unsafe_name.status(), StatusCode::NOT_FOUND);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
