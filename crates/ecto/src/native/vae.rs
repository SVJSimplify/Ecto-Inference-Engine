//! Wan 2.1 VAE decoder (Diffusers `AutoencoderKLWan`, non-residual variant).
//!
//! Decodes one latent frame at a time, carrying the last two frames of every causal
//! convolution's input in a cache, exactly like Diffusers. The first latent frame becomes
//! one video frame; each later one becomes four. Causal 3D convolutions are computed as a
//! sum of 2D convolutions over the temporal taps.

use super::nn::attention;
use candle_core::{DType, Result, Tensor};
use candle_nn::VarBuilder;
use serde::Deserialize;

const CACHE_T: usize = 2;

#[derive(Debug, Clone, Deserialize)]
pub struct WanVaeConfig {
    pub base_dim: usize,
    #[serde(default)]
    pub decoder_base_dim: Option<usize>,
    pub z_dim: usize,
    pub dim_mult: Vec<usize>,
    pub num_res_blocks: usize,
    pub temperal_downsample: Vec<bool>,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    #[serde(default)]
    pub is_residual: bool,
    #[serde(default = "default_out")]
    pub out_channels: usize,
}

fn default_out() -> usize {
    3
}

enum Slot {
    Empty,
    Rep,
    Frames(Tensor),
}

struct Cache {
    slots: Vec<Slot>,
    idx: usize,
}

impl Cache {
    fn slot(&mut self) -> &mut Slot {
        if self.idx >= self.slots.len() {
            self.slots.resize_with(self.idx + 1, || Slot::Empty);
        }
        &mut self.slots[self.idx]
    }
}

fn last_frames(x: &Tensor, n: usize) -> Result<Tensor> {
    let t = x.dim(2)?;
    x.narrow(2, t.saturating_sub(n), t.min(n))
}

struct CausalConv3d {
    taps: Vec<Tensor>, // one [out, in, kh, kw] kernel per temporal tap
    bias: Tensor,
    pad_t: usize,
    pad_hw: usize,
}

impl CausalConv3d {
    fn new(cin: usize, cout: usize, k: (usize, usize, usize), pad: (usize, usize), vb: VarBuilder) -> Result<Self> {
        let w = vb.get((cout, cin, k.0, k.1, k.2), "weight")?;
        let taps = (0..k.0)
            .map(|i| w.narrow(2, i, 1)?.squeeze(2)?.contiguous())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { taps, bias: vb.get(cout, "bias")?, pad_t: 2 * pad.0, pad_hw: pad.1 })
    }

    fn cube(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        Self::new(cin, cout, (3, 3, 3), (1, 1), vb)
    }

    fn forward(&self, x: &Tensor, cache: Option<&Tensor>) -> Result<Tensor> {
        self.forward_with_budget(x, cache, 1 << 30)
    }

    fn forward_with_budget(&self, x: &Tensor, cache: Option<&Tensor>, budget: usize) -> Result<Tensor> {
        let mut x = x.clone();
        let mut left = self.pad_t;
        if let (Some(c), true) = (cache, left > 0) {
            left = left.saturating_sub(c.dim(2)?);
            x = Tensor::cat(&[c, &x], 2)?;
        }
        if left > 0 {
            let (b, c, _, h, w) = x.dims5()?;
            let zeros = Tensor::zeros((b, c, left, h, w), x.dtype(), x.device())?;
            x = Tensor::cat(&[&zeros, &x], 2)?;
        }
        let (b, c, t, h, w) = x.dims5()?;
        let kt = self.taps.len();
        let t_out = t + 1 - kt;
        let (kh, kw) = (self.taps[0].dim(2)?, self.taps[0].dim(3)?);
        // Convolution scratch grows with frames * pixels * channels * kernel area; slice the
        // frames so it stays near 1 GB at full video resolution on 16 GB GPUs.
        let per_frame = h * w * c * kh * kw * 4;
        let slice = budget.checked_div(per_frame).unwrap_or(1).max(1);
        let mut acc: Option<Tensor> = None;
        for (i, tap) in self.taps.iter().enumerate() {
            let xi = x
                .narrow(2, i, t_out)?
                .permute((0, 2, 1, 3, 4))?
                .contiguous()?
                .reshape((b * t_out, c, h, w))?;
            let n = b * t_out;
            let yi = if n <= slice {
                xi.conv2d(tap, self.pad_hw, 1, 1, 1)?
            } else {
                let parts = (0..n)
                    .step_by(slice)
                    .map(|s| xi.narrow(0, s, slice.min(n - s))?.conv2d(tap, self.pad_hw, 1, 1, 1))
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&parts, 0)?
            };
            acc = Some(match acc {
                Some(a) => (a + yi)?,
                None => yi,
            });
        }
        let y = acc.expect("kernel has at least one tap");
        let (_, co, ho, wo) = y.dims4()?;
        y.broadcast_add(&self.bias.reshape((1, co, 1, 1))?)?
            .reshape((b, t_out, co, ho, wo))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }

    /// The Diffusers caching pattern: remember the last two input frames for the next chunk.
    fn forward_cached(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let slot = cache.slot();
        let mut keep = last_frames(x, CACHE_T)?;
        let prev = match slot {
            Slot::Frames(p) => Some(p.clone()),
            _ => None,
        };
        if keep.dim(2)? < CACHE_T {
            if let Some(p) = &prev {
                keep = Tensor::cat(&[&last_frames(p, 1)?, &keep], 2)?;
            }
        }
        let out = self.forward(x, prev.as_ref())?;
        *slot = Slot::Frames(keep);
        cache.idx += 1;
        Ok(out)
    }
}

/// Channel RMS norm: F.normalize over channels, times sqrt(dim) and a learned gain.
struct RmsNorm {
    gamma: Tensor, // broadcastable [1, dim, 1, ...]
    scale: f64,
}

impl RmsNorm {
    fn new(dim: usize, images: bool, vb: VarBuilder) -> Result<Self> {
        let gamma = if images {
            vb.get((dim, 1, 1), "gamma")?.unsqueeze(0)?
        } else {
            vb.get((dim, 1, 1, 1), "gamma")?.unsqueeze(0)?
        };
        Ok(Self { gamma, scale: (dim as f64).sqrt() })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let norm = xf.sqr()?.sum_keepdim(1)?.sqrt()?.maximum(1e-12)?;
        (xf.broadcast_div(&norm)?.to_dtype(dtype)? * self.scale)?.broadcast_mul(&self.gamma)
    }
}

struct ResBlock {
    norm1: RmsNorm,
    conv1: CausalConv3d,
    norm2: RmsNorm,
    conv2: CausalConv3d,
    shortcut: Option<CausalConv3d>,
}

impl ResBlock {
    fn new(cin: usize, cout: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm1: RmsNorm::new(cin, false, vb.pp("norm1"))?,
            conv1: CausalConv3d::cube(cin, cout, vb.pp("conv1"))?,
            norm2: RmsNorm::new(cout, false, vb.pp("norm2"))?,
            conv2: CausalConv3d::cube(cout, cout, vb.pp("conv2"))?,
            shortcut: if cin != cout {
                Some(CausalConv3d::new(cin, cout, (1, 1, 1), (0, 0), vb.pp("conv_shortcut"))?)
            } else {
                None
            },
        })
    }

    fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let h = match &self.shortcut {
            Some(s) => s.forward(x, None)?,
            None => x.clone(),
        };
        let y = self.norm1.forward(x)?.silu()?;
        let y = self.conv1.forward_cached(&y, cache)?;
        let y = self.norm2.forward(&y)?.silu()?;
        let y = self.conv2.forward_cached(&y, cache)?;
        y + h
    }
}

struct AttnBlock {
    norm: RmsNorm,
    to_qkv_w: Tensor,
    to_qkv_b: Tensor,
    proj_w: Tensor,
    proj_b: Tensor,
}

impl AttnBlock {
    fn new(dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            norm: RmsNorm::new(dim, true, vb.pp("norm"))?,
            to_qkv_w: vb.get((dim * 3, dim, 1, 1), "to_qkv.weight")?,
            to_qkv_b: vb.get(dim * 3, "to_qkv.bias")?,
            proj_w: vb.get((dim, dim, 1, 1), "proj.weight")?,
            proj_b: vb.get(dim, "proj.bias")?,
        })
    }

    /// Self-attention within each frame.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, t, h, w) = x.dims5()?;
        let frames = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, c, h, w))?;
        let y = self.norm.forward(&frames)?;
        let qkv = y
            .conv2d(&self.to_qkv_w, 0, 1, 1, 1)?
            .broadcast_add(&self.to_qkv_b.reshape((1, 3 * c, 1, 1))?)?
            .reshape((b * t, 3 * c, h * w))?
            .transpose(1, 2)?; // [bt, hw, 3c]
        let part = |i: usize| -> Result<Tensor> { qkv.narrow(2, i * c, c)?.unsqueeze(1)?.contiguous() };
        let out = attention(&part(0)?, &part(1)?, &part(2)?, 4096)?; // [bt, 1, hw, c]
        let out = out.squeeze(1)?.transpose(1, 2)?.contiguous()?.reshape((b * t, c, h, w))?;
        let out = out
            .conv2d(&self.proj_w, 0, 1, 1, 1)?
            .broadcast_add(&self.proj_b.reshape((1, c, 1, 1))?)?;
        out.reshape((b, t, c, h, w))?.permute((0, 2, 1, 3, 4))? + x
    }
}

struct Resample {
    temporal: Option<CausalConv3d>,
    conv_w: Tensor,
    conv_b: Tensor,
}

impl Resample {
    fn new(dim: usize, temporal: bool, vb: VarBuilder) -> Result<Self> {
        let out = dim / 2;
        Ok(Self {
            temporal: if temporal {
                Some(CausalConv3d::new(dim, dim * 2, (3, 1, 1), (1, 0), vb.pp("time_conv"))?)
            } else {
                None
            },
            conv_w: vb.get((out, dim, 3, 3), "resample.1.weight")?,
            conv_b: vb.get(out, "resample.1.bias")?,
        })
    }

    fn forward(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        let mut x = x.clone();
        if let Some(time_conv) = &self.temporal {
            let slot = cache.slot();
            match slot {
                Slot::Empty => *slot = Slot::Rep, // first chunk: no temporal upsampling
                _ => {
                    let mut keep = last_frames(&x, CACHE_T)?;
                    if keep.dim(2)? < CACHE_T {
                        let pad = match &*slot {
                            Slot::Frames(p) => last_frames(p, 1)?,
                            _ => keep.zeros_like()?,
                        };
                        keep = Tensor::cat(&[&pad, &keep], 2)?;
                    }
                    let y = match &*slot {
                        Slot::Frames(p) => time_conv.forward(&x, Some(p))?,
                        _ => time_conv.forward(&x, None)?,
                    };
                    *slot = Slot::Frames(keep);
                    let (b, c2, t, h, w) = y.dims5()?;
                    let c = c2 / 2;
                    let y = y.reshape(vec![b, 2, c, t, h, w])?;
                    let a = y.narrow(1, 0, 1)?.squeeze(1)?;
                    let bb = y.narrow(1, 1, 1)?.squeeze(1)?;
                    x = Tensor::stack(&[a, bb], 3)?.reshape((b, c, t * 2, h, w))?;
                }
            }
            cache.idx += 1;
        }
        let (b, c, t, h, w) = x.dims5()?;
        let frames = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * t, c, h, w))?;
        let up = frames
            .to_dtype(DType::F32)?
            .upsample_nearest2d(h * 2, w * 2)?
            .to_dtype(x.dtype())?;
        let y = up
            .conv2d(&self.conv_w, 1, 1, 1, 1)?
            .broadcast_add(&self.conv_b.reshape((1, self.conv_b.dim(0)?, 1, 1))?)?;
        let (_, co, ho, wo) = y.dims4()?;
        y.reshape((b, t, co, ho, wo))?.permute((0, 2, 1, 3, 4))?.contiguous()
    }
}

struct UpBlock {
    resnets: Vec<ResBlock>,
    upsampler: Option<Resample>,
}

pub struct WanVaeDecoder {
    cfg: WanVaeConfig,
    post_quant_conv: CausalConv3d,
    conv_in: CausalConv3d,
    mid_res0: ResBlock,
    mid_attn: AttnBlock,
    mid_res1: ResBlock,
    up_blocks: Vec<UpBlock>,
    norm_out: RmsNorm,
    conv_out: CausalConv3d,
}

impl WanVaeDecoder {
    pub fn new(cfg: WanVaeConfig, vb: VarBuilder) -> Result<Self> {
        if cfg.is_residual {
            candle_core::bail!("residual Wan VAE (Wan 2.2 TI2V) is not supported natively yet");
        }
        let base = cfg.decoder_base_dim.unwrap_or(cfg.base_dim);
        let mut mults = vec![*cfg.dim_mult.last().unwrap()];
        mults.extend(cfg.dim_mult.iter().rev());
        let dims: Vec<usize> = mults.iter().map(|m| base * m).collect();
        let temporal_up: Vec<bool> = cfg.temperal_downsample.iter().rev().copied().collect();
        let d = vb.pp("decoder");

        let mut up_blocks = Vec::new();
        for i in 0..dims.len() - 1 {
            let in_dim = if i > 0 { dims[i] / 2 } else { dims[i] };
            let out_dim = dims[i + 1];
            let ub = d.pp(format!("up_blocks.{i}"));
            let mut resnets = Vec::new();
            let mut cur = in_dim;
            for j in 0..cfg.num_res_blocks + 1 {
                resnets.push(ResBlock::new(cur, out_dim, ub.pp(format!("resnets.{j}")))?);
                cur = out_dim;
            }
            let up_flag = i != cfg.dim_mult.len() - 1;
            let upsampler = if up_flag {
                Some(Resample::new(out_dim, temporal_up[i], ub.pp("upsamplers.0"))?)
            } else {
                None
            };
            up_blocks.push(UpBlock { resnets, upsampler });
        }
        let last = *dims.last().unwrap();
        Ok(Self {
            post_quant_conv: CausalConv3d::new(cfg.z_dim, cfg.z_dim, (1, 1, 1), (0, 0), vb.pp("post_quant_conv"))?,
            conv_in: CausalConv3d::cube(cfg.z_dim, dims[0], d.pp("conv_in"))?,
            mid_res0: ResBlock::new(dims[0], dims[0], d.pp("mid_block.resnets.0"))?,
            mid_attn: AttnBlock::new(dims[0], d.pp("mid_block.attentions.0"))?,
            mid_res1: ResBlock::new(dims[0], dims[0], d.pp("mid_block.resnets.1"))?,
            up_blocks,
            norm_out: RmsNorm::new(last, false, d.pp("norm_out"))?,
            conv_out: CausalConv3d::cube(last, cfg.out_channels, d.pp("conv_out"))?,
            cfg,
        })
    }

    pub fn config(&self) -> &WanVaeConfig {
        &self.cfg
    }

    fn decode_chunk(&self, x: &Tensor, cache: &mut Cache) -> Result<Tensor> {
        cache.idx = 0;
        let mut x = self.conv_in.forward_cached(x, cache)?;
        x = self.mid_res0.forward(&x, cache)?;
        x = self.mid_attn.forward(&x)?;
        x = self.mid_res1.forward(&x, cache)?;
        for ub in &self.up_blocks {
            for r in &ub.resnets {
                x = r.forward(&x, cache)?;
            }
            if let Some(u) = &ub.upsampler {
                x = u.forward(&x, cache)?;
            }
        }
        let x = self.norm_out.forward(&x)?.silu()?;
        self.conv_out.forward_cached(&x, cache)
    }

    /// Normalized latents [b, z, t, h, w] -> video in [-1, 1], [b, 3, 1 + 4(t-1), 8h, 8w].
    pub fn decode(&self, z: &Tensor) -> Result<Tensor> {
        let x = self.post_quant_conv.forward(z, None)?;
        let mut cache = Cache { slots: Vec::new(), idx: 0 };
        let mut outs = Vec::new();
        for i in 0..x.dim(2)? {
            outs.push(self.decode_chunk(&x.narrow(2, i, 1)?, &mut cache)?);
        }
        Tensor::cat(&outs, 2)?.clamp(-1f32, 1f32)
    }

    /// Undoes Wan's latent normalization: z * std + mean, per channel.
    pub fn denormalize(&self, latents: &Tensor) -> Result<Tensor> {
        let c = self.cfg.z_dim;
        let dev = latents.device();
        let mean = Tensor::from_vec(self.cfg.latents_mean.clone(), (1, c, 1, 1, 1), dev)?.to_dtype(latents.dtype())?;
        let std = Tensor::from_vec(self.cfg.latents_std.clone(), (1, c, 1, 1, 1), dev)?.to_dtype(latents.dtype())?;
        latents.broadcast_mul(&std)?.broadcast_add(&mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;
    use std::collections::HashMap;

    #[test]
    fn sliced_conv_equals_unsliced() {
        let dev = Device::Cpu;
        let mut t = HashMap::new();
        t.insert("weight".to_string(), Tensor::randn(0f32, 1.0, (5, 4, 3, 3, 3), &dev).unwrap());
        t.insert("bias".to_string(), Tensor::randn(0f32, 1.0, 5, &dev).unwrap());
        let vb = VarBuilder::from_tensors(t, DType::F32, &dev);
        let conv = CausalConv3d::cube(4, 5, vb).unwrap();
        let x = Tensor::randn(0f32, 1.0, (1, 4, 6, 7, 9), &dev).unwrap();
        let whole = conv.forward_with_budget(&x, None, usize::MAX).unwrap();
        let sliced = conv.forward_with_budget(&x, None, 1).unwrap(); // one frame per conv call
        let diff = (whole - sliced).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-5, "diff {diff}");
    }
}
