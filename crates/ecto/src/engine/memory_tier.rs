use memmap2::MmapOptions;
use std::collections::VecDeque;
use std::fs::File;

#[derive(Clone, Debug)]
pub struct TierBudget {
    pub vram_gb: f32,
    pub ram_gb: f32,
    pub nvme_gbps: f32,
    #[allow(dead_code)]
    lru_warm_blocks: VecDeque<usize>,
}

impl Default for TierBudget {
    fn default() -> Self {
        Self::new(16.0, 32.0, 5.5)
    }
}

impl TierBudget {
    pub fn new(vram_gb: f32, ram_gb: f32, nvme_gbps: f32) -> Self {
        Self {
            vram_gb,
            ram_gb,
            nvme_gbps,
            lru_warm_blocks: VecDeque::with_capacity(64),
        }
    }

    pub fn step_tier_source(&self, step: u32) -> &'static str {
        if self.vram_gb >= 16.0 {
            "VRAM"
        } else if step % 2 == 0 || self.ram_gb >= 16.0 {
            "RAM->VRAM"
        } else {
            "NVMe->RAM->VRAM"
        }
    }

    pub fn print_status(&self, model: &str) {
        println!(
            "Model: {} | VRAM budget: {:.1} GB | RAM budget: {:.1} GB | NVMe: {:.1} GB/s",
            model, self.vram_gb, self.ram_gb, self.nvme_gbps
        );
    }

    #[allow(dead_code)]
    pub fn mmap_cold_shard(path: &str) -> std::io::Result<memmap2::Mmap> {
        let file = File::open(path)?;
        unsafe { MmapOptions::new().map(&file) }
    }
}
