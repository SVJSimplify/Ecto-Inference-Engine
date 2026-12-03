/// Adaptive Temporal Frame & Residual Cache (TeaCache-style)
/// Reuses DiT residual deltas across video frames when latent change falls below threshold.
pub struct TemporalFrameCache {
    threshold: f32,
    accumulated_delta: f32,
}

impl TemporalFrameCache {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            accumulated_delta: 0.0,
        }
    }

    pub fn should_reuse_step(&mut self, step: u32, estimated_delta: f32) -> bool {
        if step <= 1 {
            self.accumulated_delta = 0.0;
            return false;
        }
        self.accumulated_delta += estimated_delta;
        if self.accumulated_delta < self.threshold {
            true
        } else {
            self.accumulated_delta = 0.0;
            false
        }
    }
}
