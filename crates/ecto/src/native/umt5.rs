//! UMT5 text encoder (transformers `UMT5EncoderModel`), as used by Wan.
//!
//! T5-style encoder with a separate relative-position bias in every layer, unscaled
//! attention, RMS layer norms and a gated-GELU feed-forward. The feed-forward output
//! projection runs in f32, as transformers keeps `wo` in fp32 for half-precision stability.

use candle_core::{DType, Device, Module, Result, Tensor, D};
use candle_nn::{Embedding, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Umt5Config {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_kv: usize,
    pub d_ff: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    #[serde(default = "default_buckets")]
    pub relative_attention_num_buckets: usize,
    #[serde(default = "default_max_distance")]
    pub relative_attention_max_distance: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f64,
}

fn default_buckets() -> usize {
    32
}
fn default_max_distance() -> usize {
    128
}
fn default_eps() -> f64 {
    1e-6
}

/// T5 layer norm: no mean subtraction, no bias; variance in f32.
fn t5_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let dtype = weight.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
    let y = xf.broadcast_div(&(var + eps)?.sqrt()?)?.to_dtype(dtype)?;
    y.broadcast_mul(weight)
}

fn no_bias_linear(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    x.broadcast_matmul(&w.t()?)
}

/// Bidirectional T5 bucket for a relative position (key - query).
fn relative_bucket(rel: i64, num_buckets: usize, max_distance: usize) -> u32 {
    let half = (num_buckets / 2) as i64;
    let mut bucket = if rel > 0 { half } else { 0 };
    let n = rel.abs();
    let max_exact = half / 2;
    if n < max_exact {
        bucket += n;
    } else {
        // Same f32 arithmetic as transformers, so bucket edges match exactly.
        let ratio = ((n as f32) / max_exact as f32).ln() / ((max_distance as f64 / max_exact as f64).ln() as f32);
        let large = max_exact + (ratio * (half - max_exact) as f32) as i64;
        bucket += large.min(half - 1);
    }
    bucket as u32
}

struct Layer {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    rel_bias: Embedding,
    attn_norm: Tensor,
    wi_0: Tensor,
    wi_1: Tensor,
    wo: Tensor,
    ff_norm: Tensor,
}

pub struct Umt5Encoder {
    cfg: Umt5Config,
    embed: Embedding,
    layers: Vec<Layer>,
    final_norm: Tensor,
}

impl Umt5Encoder {
    pub fn new(cfg: Umt5Config, vb: VarBuilder) -> Result<Self> {
        let (d, inner, ff) = (cfg.d_model, cfg.num_heads * cfg.d_kv, cfg.d_ff);
        let embed_w = vb
            .get((cfg.vocab_size, d), "encoder.embed_tokens.weight")
            .or_else(|_| vb.get((cfg.vocab_size, d), "shared.weight"))?;
        let enc = vb.pp("encoder");
        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let b = enc.pp(format!("block.{i}.layer"));
            let att = b.pp("0.SelfAttention");
            let ffn = b.pp("1.DenseReluDense");
            layers.push(Layer {
                q: att.get((inner, d), "q.weight")?,
                k: att.get((inner, d), "k.weight")?,
                v: att.get((inner, d), "v.weight")?,
                o: att.get((d, inner), "o.weight")?,
                rel_bias: Embedding::new(
                    att.get((cfg.relative_attention_num_buckets, cfg.num_heads), "relative_attention_bias.weight")?,
                    cfg.num_heads,
                ),
                attn_norm: b.get(d, "0.layer_norm.weight")?,
                wi_0: ffn.get((ff, d), "wi_0.weight")?,
                wi_1: ffn.get((ff, d), "wi_1.weight")?,
                wo: ffn.get((d, ff), "wo.weight")?,
                ff_norm: b.get(d, "1.layer_norm.weight")?,
            });
        }
        Ok(Self {
            embed: Embedding::new(embed_w, d),
            final_norm: enc.get(d, "final_layer_norm.weight")?,
            layers,
            cfg,
        })
    }

    fn bucket_ids(&self, len: usize, device: &Device) -> Result<Tensor> {
        let mut ids = Vec::with_capacity(len * len);
        for q in 0..len as i64 {
            for k in 0..len as i64 {
                ids.push(relative_bucket(
                    k - q,
                    self.cfg.relative_attention_num_buckets,
                    self.cfg.relative_attention_max_distance,
                ));
            }
        }
        Tensor::from_vec(ids, (len, len), device)
    }

    /// ids [b, seq] (u32), mask [b, seq] (1 = token, 0 = padding) -> hidden [b, seq, d_model].
    pub fn forward(&self, ids: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, n) = ids.dims2()?;
        let device = ids.device();
        let (h, dk) = (self.cfg.num_heads, self.cfg.d_kv);
        let eps = self.cfg.layer_norm_epsilon;
        let buckets = self.bucket_ids(n, device)?;
        // Padded keys get a large negative score.
        let key_mask = ((mask.to_dtype(DType::F32)? - 1.0)? * 1e9)?.reshape((b, 1, 1, n))?;

        let mut x = self.embed.forward(ids)?;
        for layer in &self.layers {
            let hn = t5_norm(&x, &layer.attn_norm, eps)?;
            let split = |t: Tensor| -> Result<Tensor> { t.reshape((b, n, h, dk))?.transpose(1, 2)?.contiguous() };
            let q = split(no_bias_linear(&hn, &layer.q)?)?.to_dtype(DType::F32)?;
            let k = split(no_bias_linear(&hn, &layer.k)?)?.to_dtype(DType::F32)?;
            let v = split(no_bias_linear(&hn, &layer.v)?)?;
            let bias = layer
                .rel_bias
                .forward(&buckets)? // [n, n, h]
                .permute((2, 0, 1))?
                .unsqueeze(0)?
                .to_dtype(DType::F32)?;
            let scores = q
                .matmul(&k.t()?.contiguous()?)?
                .broadcast_add(&bias)?
                .broadcast_add(&key_mask)?;
            let probs = candle_nn::ops::softmax_last_dim(&scores)?.to_dtype(v.dtype())?;
            let att = probs.matmul(&v)?.transpose(1, 2)?.reshape((b, n, h * dk))?;
            x = (x + no_bias_linear(&att, &layer.o)?)?;
            x = clamp_half(x)?;

            let hn = t5_norm(&x, &layer.ff_norm, eps)?;
            let gate = no_bias_linear(&hn, &layer.wi_0)?.gelu()?;
            let lin = no_bias_linear(&hn, &layer.wi_1)?;
            let ff = (gate * lin)?.to_dtype(DType::F32)?;
            let out = no_bias_linear(&ff, &layer.wo.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?;
            x = clamp_half((x + out)?)?;
        }
        t5_norm(&x, &self.final_norm, eps)
    }
}

/// Keeps f16 activations finite, as transformers does for T5-family models.
fn clamp_half(x: Tensor) -> Result<Tensor> {
    if x.dtype() == DType::F16 {
        x.clamp(-64504f32, 64504f32)
    } else {
        Ok(x)
    }
}
