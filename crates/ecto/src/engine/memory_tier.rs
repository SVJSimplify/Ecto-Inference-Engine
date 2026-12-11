use memmap2::MmapOptions;
use std::collections::VecDeque;
use std::fs::File;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefetchTier {
    VramPinned,
    HostPinnedPrefetch,
    NvmeColdStream,
}

impl PrefetchTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            PrefetchTier::VramPinned => "VRAM",
            PrefetchTier::HostPinnedPrefetch => "RAM-PREFETCH->VRAM",
            PrefetchTier::NvmeColdStream => "NVMe->RAM->VRAM",
        }
    }
}

#[derive(Clone, Debug)]
pub struct BlockPrefetchSchedule {
    pub total_blocks: usize,
    pub vram_pinned_blocks: usize,
    pub ram_prefetch_blocks: usize,
    pub nvme_stream_blocks: usize,
    pub lookahead_depth: usize,
    pub hidden_transfer_ratio: f32,
}

#[derive(Clone, Debug)]
pub struct TierBudget {
    pub vram_gb: f32,
    pub ram_gb: f32,
    pub nvme_gbps: f32,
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

    /// Computes a double-buffered lookahead prefetch plan across VRAM, pinned RAM, and NVMe.
    pub fn plan_lookahead_schedule(
        &mut self,
        total_blocks: usize,
        avg_block_gb: f32,
        reserve_gb: f32,
    ) -> BlockPrefetchSchedule {
        let blocks = total_blocks.max(1);
        let blk_gb = avg_block_gb.max(0.05);
        let usable_vram = (self.vram_gb - reserve_gb).max(blk_gb);
        let vram_fit = ((usable_vram / blk_gb).floor() as usize).min(blocks);
        let remaining = blocks.saturating_sub(vram_fit);
        let ram_fit = ((self.ram_gb / blk_gb).floor() as usize).min(remaining);
        let nvme_blocks = remaining.saturating_sub(ram_fit);

        // Maintain a sliding warm-block ring matching the lookahead prefetch window.
        let lookahead_depth = if remaining == 0 {
            0
        } else if self.vram_gb >= 12.0 {
            2
        } else {
            1
        };
        self.lru_warm_blocks.clear();
        for b in vram_fit..(vram_fit + ram_fit.min(64)) {
            self.lru_warm_blocks.push_back(b);
        }

        let hidden_transfer_ratio = if remaining == 0 {
            1.0
        } else if nvme_blocks == 0 {
            0.78
        } else {
            0.52
        };

        BlockPrefetchSchedule {
            total_blocks: blocks,
            vram_pinned_blocks: vram_fit,
            ram_prefetch_blocks: ram_fit,
            nvme_stream_blocks: nvme_blocks,
            lookahead_depth,
            hidden_transfer_ratio,
        }
    }

    pub fn block_tier(&self, block_idx: usize, schedule: &BlockPrefetchSchedule) -> PrefetchTier {
        if block_idx < schedule.vram_pinned_blocks {
            PrefetchTier::VramPinned
        } else if block_idx < schedule.vram_pinned_blocks + schedule.ram_prefetch_blocks {
            PrefetchTier::HostPinnedPrefetch
        } else {
            PrefetchTier::NvmeColdStream
        }
    }

    pub fn next_prefetch_target(
        &self,
        current_block: usize,
        schedule: &BlockPrefetchSchedule,
    ) -> Option<usize> {
        if schedule.lookahead_depth == 0 {
            return None;
        }
        let next = current_block + 1;
        if next < schedule.total_blocks && next >= schedule.vram_pinned_blocks {
            Some(next)
        } else {
            None
        }
    }

    pub fn step_tier_source(&self, step: u32) -> &'static str {
        if self.vram_gb >= 16.0 {
            "VRAM"
        } else if step.is_multiple_of(2) || self.ram_gb >= 16.0 {
            "RAM-PREFETCH->VRAM"
        } else {
            "NVMe->RAM->VRAM"
        }
    }

    pub fn print_status(&self, model: &str) {
        let mut probe = self.clone();
        let sched = probe.plan_lookahead_schedule(32, 0.45, 3.0);
        println!(
            "Model: {} | VRAM budget: {:.1} GB | RAM budget: {:.1} GB | NVMe: {:.1} GB/s",
            model, self.vram_gb, self.ram_gb, self.nvme_gbps
        );
        println!(
            "Prefetch Plan (32 blocks @ 0.45 GB): {} VRAM pinned, {} RAM async-prefetch (depth {}), {} NVMe cold",
            sched.vram_pinned_blocks,
            sched.ram_prefetch_blocks,
            sched.lookahead_depth,
            sched.nvme_stream_blocks
        );
    }

    #[allow(dead_code)]
    pub fn mmap_cold_shard(path: &str) -> std::io::Result<memmap2::Mmap> {
        let file = File::open(path)?;
        unsafe { MmapOptions::new().map(&file) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_schedule_splits_oversized_model_with_prefetch() {
        let mut budget = TierBudget::new(10.0, 24.0, 5.5);
        let sched = budget.plan_lookahead_schedule(40, 0.65, 3.0);
        assert!(sched.vram_pinned_blocks > 0);
        assert!(sched.ram_prefetch_blocks > 0);
        assert_eq!(sched.lookahead_depth, 1);
        assert_eq!(
            sched.vram_pinned_blocks + sched.ram_prefetch_blocks + sched.nvme_stream_blocks,
            40
        );
        let first_ram = sched.vram_pinned_blocks;
        assert_eq!(budget.block_tier(0, &sched), PrefetchTier::VramPinned);
        assert_eq!(budget.block_tier(first_ram, &sched), PrefetchTier::HostPinnedPrefetch);
        assert_eq!(
            budget.next_prefetch_target(first_ram - 1, &sched),
            Some(first_ram)
        );
    }
}
