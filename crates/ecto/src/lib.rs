pub mod engine;
pub mod native;
pub mod server;

#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn ecto_estimate_tier_split(model_gb: f32, vram_gb: f32, ram_gb: f32) -> String {
    let vram = model_gb.min(vram_gb);
    let rem = (model_gb - vram).max(0.0);
    let ram = rem.min(ram_gb);
    let nvme = (rem - ram).max(0.0);
    format!(
        "{{\"vram_gb\":{:.2},\"ram_gb\":{:.2},\"nvme_gb\":{:.2}}}",
        vram, ram, nvme
    )
}
