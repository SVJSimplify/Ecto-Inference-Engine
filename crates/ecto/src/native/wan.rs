//! Wan 2.1 text-to-video transformer (Diffusers `WanTransformer3DModel`) on Candle.
//!
//! Mirrors the Diffusers forward pass: patch embedding, time + text conditioning,
//! 3D RoPE, blocks of (modulated self-attention, cross-attention, modulated FFN),
//! modulated output norm, projection and unpatchify.

use super::nn::{attention, layer_norm_f32, rms_norm};
use candle_core::{DType, Device, Module, Result, Tensor};
use candle_nn::{linear, Linear, VarBuilder};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct WanConfig {
    pub patch_size: [usize; 3],
    pub num_attention_heads: usize,
    pub attention_head_dim: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub text_dim: usize,
    pub freq_dim: usize,
    pub ffn_dim: usize,
    pub num_layers: usize,
    #[serde(default)]
    pub cross_attn_norm: bool,
    #[serde(default = "default_eps")]
    pub eps: f64,
    #[serde(default = "default_rope_len")]
    pub rope_max_seq_len: usize,
    #[serde(default)]
    pub added_kv_proj_dim: Option<usize>,
    #[serde(default)]
    pub image_dim: Option<usize>,
}

fn default_eps() -> f64 {
    1e-6
}
fn default_rope_len() -> usize {
    1024
}

impl WanConfig {
    pub fn inner_dim(&self) -> usize {
        self.num_attention_heads * self.attention_head_dim
    }
}

/// Query chunk for attention; bounds the score matrix on 16 GB GPUs.
const ATTN_QUERY_CHUNK: usize = 2048;

struct Attention {
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
    norm_q: Tensor,
    norm_k: Tensor,
    heads: usize,
    head_dim: usize,
    eps: f64,
}

impl Attention {
    fn new(dim: usize, heads: usize, head_dim: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        let inner = heads * head_dim;
        Ok(Self {
            to_q: linear(dim, inner, vb.pp("to_q"))?,
            to_k: linear(dim, inner, vb.pp("to_k"))?,
            to_v: linear(dim, inner, vb.pp("to_v"))?,
            to_out: linear(inner, dim, vb.pp("to_out.0"))?,
            norm_q: vb.get(inner, "norm_q.weight")?,
            norm_k: vb.get(inner, "norm_k.weight")?,
            heads,
            head_dim,
            eps,
        })
    }

    fn forward(&self, x: &Tensor, context: Option<&Tensor>, rope: Option<&Rope>) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let (b, n, _) = x.dims3()?;
        let m = ctx.dim(1)?;
        let q = rms_norm(&self.to_q.forward(x)?, &self.norm_q, self.eps)?;
        let k = rms_norm(&self.to_k.forward(ctx)?, &self.norm_k, self.eps)?;
        let v = self.to_v.forward(ctx)?;
        let mut q = q.reshape((b, n, self.heads, self.head_dim))?;
        let mut k = k.reshape((b, m, self.heads, self.head_dim))?;
        let v = v.reshape((b, m, self.heads, self.head_dim))?;
        if let Some(rope) = rope {
            q = rope.apply(&q)?;
            k = rope.apply(&k)?;
        }
        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = v.transpose(1, 2)?.contiguous()?;
        let out = attention(&q, &k, &v, ATTN_QUERY_CHUNK)?;
        let out = out.transpose(1, 2)?.reshape((b, n, self.heads * self.head_dim))?;
        self.to_out.forward(&out)
    }
}

/// Precomputed rotary tables for one video shape: cos/sin of shape [tokens, head_dim / 2].
pub struct Rope {
    cos: Tensor,
    sin: Tensor,
}

impl Rope {
    /// Wan splits each head into time, height and width parts and rotates each by its index.
    pub fn new(head_dim: usize, frames: usize, height: usize, width: usize, device: &Device) -> Result<Self> {
        let h_dim = 2 * (head_dim / 6);
        let w_dim = h_dim;
        let t_dim = head_dim - h_dim - w_dim;
        let theta: f64 = 10000.0;
        let freqs = |dim: usize| -> Vec<f64> {
            (0..dim / 2)
                .map(|i| 1.0 / theta.powf((2 * i) as f64 / dim as f64))
                .collect()
        };
        let (ft, fh, fw) = (freqs(t_dim), freqs(h_dim), freqs(w_dim));
        let half = head_dim / 2;
        let tokens = frames * height * width;
        let mut cos = Vec::with_capacity(tokens * half);
        let mut sin = Vec::with_capacity(tokens * half);
        for f in 0..frames {
            for h in 0..height {
                for w in 0..width {
                    for (pos, fr) in [(f, &ft), (h, &fh), (w, &fw)] {
                        for &freq in fr.iter() {
                            let angle = pos as f64 * freq;
                            cos.push(angle.cos() as f32);
                            sin.push(angle.sin() as f32);
                        }
                    }
                }
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (1, tokens, 1, half), device)?,
            sin: Tensor::from_vec(sin, (1, tokens, 1, half), device)?,
        })
    }

    /// Rotates adjacent pairs (x[2i], x[2i+1]) of a [batch, tokens, heads, head_dim] tensor.
    fn apply(&self, x: &Tensor) -> Result<Tensor> {
        let (b, n, h, d) = x.dims4()?;
        let dtype = x.dtype();
        let pairs = x.to_dtype(DType::F32)?.reshape((b, n, h, d / 2, 2))?;
        let x1 = pairs.narrow(4, 0, 1)?.squeeze(4)?;
        let x2 = pairs.narrow(4, 1, 1)?.squeeze(4)?;
        let o1 = (x1.broadcast_mul(&self.cos)? - x2.broadcast_mul(&self.sin)?)?;
        let o2 = (x1.broadcast_mul(&self.sin)? + x2.broadcast_mul(&self.cos)?)?;
        Tensor::stack(&[o1, o2], 4)?.reshape((b, n, h, d))?.to_dtype(dtype)
    }
}

struct FeedForward {
    up: Linear,
    down: Linear,
}

impl FeedForward {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.down.forward(&self.up.forward(x)?.gelu()?)
    }
}

struct Block {
    attn1: Attention,
    attn2: Attention,
    norm2: Option<(Tensor, Tensor)>,
    ffn: FeedForward,
    scale_shift_table: Tensor,
    eps: f64,
}

impl Block {
    fn new(cfg: &WanConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.added_kv_proj_dim.is_some() {
            candle_core::bail!("image-to-video Wan (added_kv_proj_dim) is not supported natively yet");
        }
        let dim = cfg.inner_dim();
        let (heads, hd) = (cfg.num_attention_heads, cfg.attention_head_dim);
        let norm2 = if cfg.cross_attn_norm {
            Some((vb.get(dim, "norm2.weight")?, vb.get(dim, "norm2.bias")?))
        } else {
            None
        };
        Ok(Self {
            attn1: Attention::new(dim, heads, hd, cfg.eps, vb.pp("attn1"))?,
            attn2: Attention::new(dim, heads, hd, cfg.eps, vb.pp("attn2"))?,
            norm2,
            ffn: FeedForward {
                up: linear(dim, cfg.ffn_dim, vb.pp("ffn.net.0.proj"))?,
                down: linear(cfg.ffn_dim, dim, vb.pp("ffn.net.2"))?,
            },
            scale_shift_table: vb.get((1, 6, dim), "scale_shift_table")?,
            eps: cfg.eps,
        })
    }

    /// `temb` is the [batch, 6, dim] timestep projection.
    fn forward(&self, x: &Tensor, context: &Tensor, temb: &Tensor, rope: &Rope) -> Result<Tensor> {
        let dtype = x.dtype();
        let mods = self
            .scale_shift_table
            .to_dtype(DType::F32)?
            .broadcast_add(&temb.to_dtype(DType::F32)?)?;
        let m = |i: usize| mods.narrow(1, i, 1); // [batch, 1, dim]
        let (shift, scale, gate) = (m(0)?, m(1)?, m(2)?);
        let (c_shift, c_scale, c_gate) = (m(3)?, m(4)?, m(5)?);

        let xf = x.to_dtype(DType::F32)?;
        let h = layer_norm_f32(&xf, None, self.eps)?
            .broadcast_mul(&(scale + 1.0)?)?
            .broadcast_add(&shift)?
            .to_dtype(dtype)?;
        let attn = self.attn1.forward(&h, None, Some(rope))?;
        let x = (xf + attn.to_dtype(DType::F32)?.broadcast_mul(&gate)?)?.to_dtype(dtype)?;

        let h = match &self.norm2 {
            Some((w, b)) => layer_norm_f32(&x, Some((w, b)), self.eps)?,
            None => x.clone(),
        };
        let x = (&x + self.attn2.forward(&h, Some(context), None)?)?;

        let xf = x.to_dtype(DType::F32)?;
        let h = layer_norm_f32(&xf, None, self.eps)?
            .broadcast_mul(&(c_scale + 1.0)?)?
            .broadcast_add(&c_shift)?
            .to_dtype(dtype)?;
        let ff = self.ffn.forward(&h)?;
        (xf + ff.to_dtype(DType::F32)?.broadcast_mul(&c_gate)?)?.to_dtype(dtype)
    }
}

pub struct WanTransformer {
    cfg: WanConfig,
    patch_weight: Tensor,
    patch_bias: Tensor,
    time_linear_1: Linear,
    time_linear_2: Linear,
    time_proj: Linear,
    text_linear_1: Linear,
    text_linear_2: Linear,
    blocks: Vec<Block>,
    proj_out: Linear,
    scale_shift_table: Tensor,
}

impl WanTransformer {
    pub fn new(cfg: WanConfig, vb: VarBuilder) -> Result<Self> {
        let dim = cfg.inner_dim();
        let [pt, ph, pw] = cfg.patch_size;
        let patch_in = cfg.in_channels * pt * ph * pw;
        let ce = vb.pp("condition_embedder");
        let blocks = (0..cfg.num_layers)
            .map(|i| Block::new(&cfg, vb.pp(format!("blocks.{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_weight: vb
                .get((dim, cfg.in_channels, pt, ph, pw), "patch_embedding.weight")?
                .reshape((dim, patch_in))?,
            patch_bias: vb.get(dim, "patch_embedding.bias")?,
            time_linear_1: linear(cfg.freq_dim, dim, ce.pp("time_embedder.linear_1"))?,
            time_linear_2: linear(dim, dim, ce.pp("time_embedder.linear_2"))?,
            time_proj: linear(dim, dim * 6, ce.pp("time_proj"))?,
            text_linear_1: linear(cfg.text_dim, dim, ce.pp("text_embedder.linear_1"))?,
            text_linear_2: linear(dim, dim, ce.pp("text_embedder.linear_2"))?,
            blocks,
            proj_out: linear(dim, cfg.out_channels * pt * ph * pw, vb.pp("proj_out"))?,
            scale_shift_table: vb.get((1, 2, dim), "scale_shift_table")?,
            cfg,
        })
    }

    pub fn config(&self) -> &WanConfig {
        &self.cfg
    }

    /// Sinusoidal timestep features, [cos, sin] order (flip_sin_to_cos), in f32.
    fn timestep_features(&self, timestep: &Tensor) -> Result<Tensor> {
        let half = self.cfg.freq_dim / 2;
        let device = timestep.device();
        let idx = Tensor::arange(0u32, half as u32, device)?.to_dtype(DType::F32)?;
        let freqs = ((idx * (-(10000f64).ln()))? / half as f64)?.exp()?;
        let args = timestep
            .to_dtype(DType::F32)?
            .unsqueeze(1)?
            .broadcast_mul(&freqs.unsqueeze(0)?)?;
        Tensor::cat(&[args.cos()?, args.sin()?], 1)
    }

    /// latents [b, c, f, h, w], timestep [b], text [b, seq, text_dim] -> prediction [b, c_out, f, h, w].
    pub fn forward(&self, latents: &Tensor, timestep: &Tensor, text: &Tensor) -> Result<Tensor> {
        let dtype = self.patch_weight.dtype();
        let (b, c, f, h, w) = latents.dims5()?;
        let [pt, ph, pw] = self.cfg.patch_size;
        let (nf, nh, nw) = (f / pt, h / ph, w / pw);
        let dim = self.cfg.inner_dim();

        // Patchify: stride == kernel, so the Conv3d is a reshape plus one matmul.
        let patches = latents
            .to_dtype(dtype)?
            .reshape(vec![b, c, nf, pt, nh, ph, nw, pw])?
            .permute(vec![0, 2, 4, 6, 1, 3, 5, 7])?
            .contiguous()?
            .reshape((b, nf * nh * nw, c * pt * ph * pw))?;
        let mut x = patches
            .broadcast_matmul(&self.patch_weight.t()?)?
            .broadcast_add(&self.patch_bias)?;

        let rope = Rope::new(self.cfg.attention_head_dim, nf, nh, nw, latents.device())?;

        let t_feat = self.timestep_features(timestep)?.to_dtype(dtype)?;
        let temb = self.time_linear_2.forward(&self.time_linear_1.forward(&t_feat)?.silu()?)?;
        let tproj = self.time_proj.forward(&temb.silu()?)?.reshape((b, 6, dim))?;
        let context = self
            .text_linear_2
            .forward(&self.text_linear_1.forward(&text.to_dtype(dtype)?)?.gelu()?)?;

        for block in &self.blocks {
            x = block.forward(&x, &context, &tproj, &rope)?;
        }

        let mods = self
            .scale_shift_table
            .to_dtype(DType::F32)?
            .broadcast_add(&temb.to_dtype(DType::F32)?.unsqueeze(1)?)?;
        let (shift, scale) = (mods.narrow(1, 0, 1)?, mods.narrow(1, 1, 1)?);
        let x = layer_norm_f32(&x, None, self.cfg.eps)?
            .to_dtype(DType::F32)?
            .broadcast_mul(&(scale + 1.0)?)?
            .broadcast_add(&shift)?
            .to_dtype(dtype)?;
        let x = self.proj_out.forward(&x)?;

        let c_out = self.cfg.out_channels;
        x.reshape(vec![b, nf, nh, nw, pt, ph, pw, c_out])?
            .permute(vec![0, 7, 1, 4, 2, 5, 3, 6])?
            .contiguous()?
            .reshape((b, c_out, f, h, w))?
            .to_dtype(DType::F32)
    }
}
