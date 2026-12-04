//! Small building blocks shared by native models.

use candle_core::{DType, Result, Tensor, D};

/// LayerNorm over the last dim, computed in f32 (Diffusers' FP32LayerNorm), optional affine.
pub fn layer_norm_f32(x: &Tensor, weight: Option<(&Tensor, &Tensor)>, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let mean = x.mean_keepdim(D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    let mut y = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
    if let Some((w, b)) = weight {
        y = y
            .broadcast_mul(&w.to_dtype(DType::F32)?)?
            .broadcast_add(&b.to_dtype(DType::F32)?)?;
    }
    y.to_dtype(dtype)
}

/// RMSNorm over the last dim with a learned scale, computed in f32.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = x.dtype();
    let x = x.to_dtype(DType::F32)?;
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    x.broadcast_div(&rms)?
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(dtype)
}

/// Softmax attention over [batch, heads, seq, head_dim] tensors.
///
/// Queries are processed in chunks so the score matrix never exceeds
/// `chunk * kv_len` per head, which keeps long video sequences within 16 GB GPUs.
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor, chunk: usize) -> Result<Tensor> {
    let (_, _, n, d) = q.dims4()?;
    let scale = 1.0 / (d as f64).sqrt();
    let kt = k.t()?.contiguous()?;
    let mut outs = Vec::new();
    let mut start = 0;
    while start < n {
        let len = chunk.min(n - start);
        let qc = q.narrow(2, start, len)?;
        let scores = (qc.matmul(&kt)? * scale)?;
        let probs = candle_nn::ops::softmax_last_dim(&scores.to_dtype(DType::F32)?)?.to_dtype(v.dtype())?;
        outs.push(probs.matmul(v)?);
        start += len;
    }
    Tensor::cat(&outs, 2)
}
