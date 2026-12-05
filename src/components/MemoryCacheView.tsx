import React from 'react';
import {HardDrive, Cpu, Layers, CheckCircle2, AlertTriangle} from 'lucide-react';
import {BenchmarkMetrics, EctoModelSpec, EngineConfig} from '../shared/ectoTypes';

interface MemoryCacheViewProps {
  model: EctoModelSpec;
  config: EngineConfig;
  metrics: BenchmarkMetrics;
}

export const MemoryCacheView: React.FC<MemoryCacheViewProps> = ({
  model,
  config,
  metrics,
}) => {
  const tier = metrics.tierAllocation;

  const vramPct = Math.min(100, Math.round((tier.vramUsedGb / Math.max(0.5, tier.vramCapacityGb)) * 100));
  const ramPct = Math.min(100, Math.round((tier.ramUsedGb / Math.max(0.5, tier.ramCapacityGb)) * 100));

  const frameCount = config.mode === 'video' ? config.frames : 1;
  const frameItems = Array.from({length: frameCount}, (_, idx) => {
    const f = idx + 1;
    // Keyframes every ~5 frames or when threshold is tight
    const reuseStride = config.frameCacheThreshold >= 0.2 ? 2 : config.frameCacheThreshold >= 0.1 ? 3 : 6;
    const isReused = config.mode === 'video' && f > 1 && f % reuseStride !== 1 && config.frameCacheThreshold > 0.02;
    return {frame: f, isReused};
  });

  return (
    <div className="space-y-6">
      {/* Tier Summary Strip */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Three-Tier Memory Placement (Desk · Backpack · Closet)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {model.name} ({model.totalSizeGb} GB total across {tier.totalBlocks} layers/blocks)
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-medium">
            {tier.bottleneck === 'none' ? (
              <span className="inline-flex items-center gap-1.5 text-emerald-700">
                <CheckCircle2 className="w-4 h-4" aria-hidden="true" />
                <span>Fits completely on GPU Desk (VRAM)</span>
              </span>
            ) : tier.bottleneck === 'ram-spill' ? (
              <span className="inline-flex items-center gap-1.5 text-amber-700">
                <Cpu className="w-4 h-4" aria-hidden="true" />
                <span>Warm blocks streaming from Backpack (RAM)</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 text-red-700">
                <AlertTriangle className="w-4 h-4" aria-hidden="true" />
                <span>Cold blocks streaming from SSD Closet (NVMe)</span>
              </span>
            )}
          </div>
        </div>

        <div className="border-t border-slate-100 pt-4 grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* Tier 1: VRAM */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                <Layers className="w-4 h-4 text-blue-700" aria-hidden="true" />
                <span>GPU Desk (VRAM)</span>
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-700">
                {tier.vramUsedGb} / {tier.vramCapacityGb} GB
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-100 overflow-hidden">
              <div className="h-full bg-blue-700 rounded-full" style={{width: `${vramPct}%`}} />
            </div>
            <p className="text-xs text-slate-500">
              {tier.vramBlocks} pinned blocks · Zero disk wait
            </p>
          </div>

          {/* Tier 2: System RAM */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                <Cpu className="w-4 h-4 text-amber-600" aria-hidden="true" />
                <span>Backpack (System RAM)</span>
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-700">
                {tier.ramUsedGb} / {tier.ramCapacityGb} GB
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-100 overflow-hidden">
              <div className="h-full bg-amber-500 rounded-full" style={{width: `${ramPct}%`}} />
            </div>
            <p className="text-xs text-slate-500">
              {tier.ramBlocks} warm blocks · {tier.ramTransferPerStepMs} ms/step PCIe copy
            </p>
          </div>

          {/* Tier 3: NVMe Disk */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                <HardDrive className="w-4 h-4 text-slate-600" aria-hidden="true" />
                <span>Closet (NVMe SSD)</span>
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-700">
                {tier.nvmeStreamGb} GB cold
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-100 overflow-hidden">
              <div
                className="h-full bg-slate-700 rounded-full"
                style={{
                  width: `${Math.min(100, Math.round((tier.nvmeStreamGb / Math.max(1, model.totalSizeGb)) * 100))}%`,
                }}
              />
            </div>
            <p className="text-xs text-slate-500">
              {tier.nvmeBlocks} cold blocks · {tier.nvmeTransferPerStepMs} ms/step async mmap
            </p>
          </div>
        </div>
      </section>

      {/* Dual-GPU Device Split Readout */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Multi-GPU Workload & CUDA Context Topology
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              {config.parallelismMode === 'pipeline'
                ? 'Pipeline Model Parallel shards transformer blocks evenly across cuda:0 and cuda:1 with pre-warmed CUDA contexts.'
                : config.parallelismMode === 'data'
                  ? 'Data Parallel dispatches Conditional CFG on cuda:0 and Unconditional CFG + Split VAE on cuda:1.'
                  : 'Single-GPU Mode constrains all layers and CUDA context initialization to cuda:0.'}
            </p>
          </div>
          <span className="font-mono tabular-nums text-xs text-slate-700">
            {config.initMultipleCudaContexts ? '2 CUDA Contexts Ready' : '1 CUDA Context'}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-900">GPU 0 (cuda:0)</span>
              <span className="font-mono tabular-nums text-blue-700">
                {config.parallelismMode === 'pipeline'
                  ? `${Number((tier.vramUsedGb * 0.52).toFixed(2))} / ${config.vramLimitGb} GB`
                  : `${tier.vramUsedGb} / ${config.vramLimitGb} GB`}
              </span>
            </div>
            <p className="text-xs text-slate-600">
              {config.parallelismMode === 'pipeline'
                ? `Stage 0 (Blocks 00–${String(Math.floor(model.totalBlocks / 2) - 1).padStart(2, '0')}) · Text Embeddings${config.staticKvCache ? ' + Static K/V' : ''}`
                : config.parallelismMode === 'data'
                  ? `Conditional CFG Stream · Denoiser Replica 0${config.ropeCache ? ' · 3D RoPE Cache' : ''}`
                  : `All ${model.totalBlocks} Blocks + VAE Decode${config.fastShardLoad ? ' · Pinned RAM Stream' : ''}`}
            </p>
          </div>

          <div className="rounded-lg border border-slate-200 bg-slate-50 p-3.5 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-900">GPU 1 (cuda:1)</span>
              <span
                className={`font-mono tabular-nums ${
                  config.parallelismMode === 'single' ? 'text-slate-400' : 'text-emerald-700'
                }`}
              >
                {config.parallelismMode === 'pipeline'
                  ? `${Number((tier.vramUsedGb * 0.48).toFixed(2))} / ${config.vramLimitGb} GB`
                  : config.parallelismMode === 'data'
                    ? `${Number(Math.min(config.vramLimitGb, tier.vramUsedGb * 0.85).toFixed(2))} / ${config.vramLimitGb} GB`
                    : `0.00 / ${config.vramLimitGb} GB (Idle)`}
              </span>
            </div>
            <p className="text-xs text-slate-600">
              {config.parallelismMode === 'pipeline'
                ? `Stage 1 (Blocks ${String(Math.floor(model.totalBlocks / 2)).padStart(2, '0')}–${String(model.totalBlocks - 1).padStart(2, '0')})${config.splitVae ? ' + Split 3D VAE Tail' : ''}`
                : config.parallelismMode === 'data'
                  ? `Unconditional CFG Stream${config.splitVae ? ' + Split 3D VAE' : ''}${config.sequenceParallel ? ' + FFN Split' : ''}`
                  : 'Standby — switch Speed Lab Parallelism Mode to Data Parallel or Pipeline Model Parallel.'}
            </p>
          </div>
        </div>
      </section>

      {/* Block Placement Grid */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Layer-by-Layer Tier Allocation Map
            </h3>
            <p className="text-xs text-slate-500">
              VAE and early DiT blocks stay pinned on your GPU Desk while overflow layers stream in order
            </p>
          </div>
          <div className="flex items-center gap-4 text-xs text-slate-600">
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-blue-700 inline-block" />
              <span>VRAM</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-amber-500 inline-block" />
              <span>RAM</span>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-xs bg-slate-600 inline-block" />
              <span>NVMe</span>
            </span>
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 gap-2">
          {tier.blocks.map((block) => {
            const bgClass =
              block.tier === 'vram'
                ? 'bg-blue-50 border-blue-200 text-blue-950'
                : block.tier === 'ram'
                  ? 'bg-amber-50 border-amber-200 text-amber-950'
                  : 'bg-slate-100 border-slate-300 text-slate-800';
            return (
              <div
                key={block.index}
                className={`rounded-lg border px-2.5 py-2 text-xs ${bgClass}`}
                title={`${block.name} (${block.sizeGb} GB) — ${block.tier.toUpperCase()}`}
              >
                <div className="font-medium truncate">{block.name}</div>
                <div className="mt-0.5 flex items-center justify-between font-mono tabular-nums text-[11px] opacity-80">
                  <span>{block.sizeGb}G</span>
                  <span>{block.tier.toUpperCase()}</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Video Frame Cache Map */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Temporal Frame Cache Map (Flipbook Reuse)
            </h3>
            <p className="text-xs text-slate-500">
              {config.mode === 'video'
                ? `Threshold ${config.frameCacheThreshold.toFixed(2)} skips redundant background compute on ${metrics.skippedFrameComputePct}% of frame passes`
                : 'Switch to Video Flipbook mode in Speed Lab to inspect inter-frame reuse across 24–64 frames'}
            </p>
          </div>
          <span className="text-xs font-mono tabular-nums text-slate-700">
            Cache Hit Rate: {metrics.frameCacheHitPct}%
          </span>
        </div>

        <div className="grid grid-cols-6 sm:grid-cols-12 gap-2">
          {frameItems.map((item) => (
            <div
              key={item.frame}
              className={`rounded-md border px-2 py-1.5 text-center font-mono tabular-nums text-xs ${
                item.isReused
                  ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                  : 'bg-slate-50 border-slate-200 text-slate-800'
              }`}
            >
              <div>F{String(item.frame).padStart(2, '0')}</div>
              <div className="text-[10px] opacity-75">
                {item.isReused ? 'REUSE' : 'FULL'}
              </div>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
