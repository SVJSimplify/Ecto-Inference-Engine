//! Flow-matching Euler sampler (Diffusers `FlowMatchEulerDiscreteScheduler`, static shift).

use candle_core::{DType, Result, Tensor};

pub struct FlowMatchEuler {
    /// Model timesteps (sigma * 1000), one per step.
    pub timesteps: Vec<f32>,
    /// Noise levels, one per step plus a final 0.
    pub sigmas: Vec<f32>,
}

impl FlowMatchEuler {
    pub fn new(steps: usize, shift: f64) -> Self {
        let train_steps = 1000.0f64;
        let shifted = |s: f64| shift * s / (1.0 + (shift - 1.0) * s);
        let sigma_max = shifted(1.0);
        let sigma_min = shifted(1.0 / train_steps);
        let (t_max, t_min) = (sigma_max * train_steps, sigma_min * train_steps);
        let mut sigmas: Vec<f32> = (0..steps)
            .map(|i| {
                let frac = if steps > 1 { i as f64 / (steps - 1) as f64 } else { 0.0 };
                let t = t_max + (t_min - t_max) * frac;
                // Diffusers stores the linspace as f32 before shifting.
                shifted((t as f32 / train_steps as f32) as f64) as f32
            })
            .collect();
        let timesteps = sigmas.iter().map(|s| s * train_steps as f32).collect();
        sigmas.push(0.0);
        Self { timesteps, sigmas }
    }

    /// One Euler step: x_next = x + (sigma_next - sigma) * velocity, in f32.
    pub fn step(&self, index: usize, velocity: &Tensor, sample: &Tensor) -> Result<Tensor> {
        let dt = (self.sigmas[index + 1] - self.sigmas[index]) as f64;
        let x = sample.to_dtype(DType::F32)?;
        x + (velocity.to_dtype(DType::F32)? * dt)?
    }
}
