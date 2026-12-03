use crate::engine::format_loader::{
    inspect_model_path, register_model_record, scan_all_local_caches,
};
use crate::engine::gpu_profile::EctoRuntime;
use crate::engine::model_puller::pull_model;
use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Deserialize)]
pub struct InferRequest {
    pub model: String,
    pub prompt: String,
    #[serde(default = "default_steps")]
    pub steps: u32,
    #[serde(default = "default_frames")]
    pub frames: u32,
    #[serde(default = "default_threshold")]
    pub frame_cache_threshold: f32,
    #[serde(default = "default_true")]
    pub stream: bool,
}

#[derive(Deserialize)]
pub struct PullRequest {
    pub source: String,
    pub token: Option<String>,
    #[serde(default)]
    pub include_all: bool,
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

fn default_steps() -> u32 {
    8
}
fn default_frames() -> u32 {
    24
}
fn default_threshold() -> f32 {
    0.14
}
fn default_true() -> bool {
    true
}

#[derive(Serialize)]
struct HealthResponse<'a> {
    engine: &'a str,
    status: &'a str,
    shader_profile: &'a str,
    adapter: String,
}

pub async fn serve_http(runtime: Arc<EctoRuntime>, port: u16) {
    let app = Router::new()
        .route("/v1/ecto/health", get(health))
        .route("/v1/ecto/models", get(list_models))
        .route("/v1/ecto/models/pull", post(pull_model_route))
        .route("/v1/ecto/models/scan", post(scan_models_route))
        .route("/v1/ecto/models/import", post(import_model_route))
        .route("/v1/ecto/infer", post(infer_ndjson))
        .with_state(runtime);

    let addr = format!("0.0.0.0:{}", port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    println!("Ecto daemon listening on http://{}", addr);
    axum::serve(listener, app).await.unwrap();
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
        "localModels": local
    }))
}

async fn pull_model_route(Json(req): Json<PullRequest>) -> (StatusCode, Json<serde_json::Value>) {
    match pull_model(&req.source, req.token.as_deref(), req.include_all).await {
        Ok(rec) => (
            StatusCode::OK,
            Json(serde_json::json!({ "status": "pulled", "model": rec })),
        ),
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": err })),
        ),
    }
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

async fn infer_ndjson(
    State(rt): State<Arc<EctoRuntime>>,
    Json(req): Json<InferRequest>,
) -> Response {
    let payload = rt
        .execute_ndjson_frames(
            &req.model,
            &req.prompt,
            req.steps,
            req.frames,
            req.frame_cache_threshold,
        )
        .await;
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .body(Body::from(payload))
        .unwrap()
}
