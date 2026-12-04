//! Loading Diffusers-format weights (single or sharded safetensors).

use candle_core::{DType, Device};
use candle_nn::VarBuilder;
use std::path::{Path, PathBuf};

/// Safetensors files of a Diffusers model folder, handling `*.safetensors.index.json` shards.
pub fn safetensor_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let index = dir.join("diffusion_pytorch_model.safetensors.index.json");
    if index.exists() {
        let text = std::fs::read_to_string(&index).map_err(|e| e.to_string())?;
        let json: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let mut files: Vec<PathBuf> = json["weight_map"]
            .as_object()
            .ok_or("index.json has no weight_map")?
            .values()
            .filter_map(|v| v.as_str())
            .map(|f| dir.join(f))
            .collect();
        files.sort();
        files.dedup();
        return Ok(files);
    }
    let single = dir.join("diffusion_pytorch_model.safetensors");
    if single.exists() {
        return Ok(vec![single]);
    }
    Err(format!("no diffusion_pytorch_model safetensors in {}", dir.display()))
}

/// Memory-maps the weights of a Diffusers model folder, converted to `dtype` on `device`.
pub fn load_var_builder(dir: &Path, dtype: DType, device: &Device) -> Result<VarBuilder<'static>, String> {
    let files = safetensor_files(dir)?;
    // SAFETY: the files are only read, and must not be modified while mapped.
    unsafe { VarBuilder::from_mmaped_safetensors(&files, dtype, device) }.map_err(|e| e.to_string())
}

pub fn read_config<T: serde::de::DeserializeOwned>(dir: &Path) -> Result<T, String> {
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| e.to_string())?;
    serde_json::from_str(&text).map_err(|e| e.to_string())
}
