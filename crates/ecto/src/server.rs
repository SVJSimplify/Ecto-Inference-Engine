use crate::engine::gpu_profile::EctoRuntime;
use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::Response,
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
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
    Json(serde_json::json!({
        "engine": "ecto",
        "models": [
            "ecto-dit-image-12b",
            "ecto-video-7b-24fps",
            "ecto-turbo-rectified-4step",
            "ecto-cinema-video-14b"
        ]
    }))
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
