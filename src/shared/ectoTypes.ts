export type EctoModality = 'image' | 'video';

export type GpuProfileId = 'auto' | 'pascal-2016' | 'turing-t4' | 'modern-ada';

export type ParallelismMode = 'single' | 'data' | 'pipeline';

export interface GpuProfileSpec {
  id: GpuProfileId;
  label: string;
  era: string;
  examples: string;
  vramDefaultGb: number;
  maxWorkgroupStorageKb: number;
  supportsFp16: boolean;
  supportsSubgroups: boolean;
  computeScale: number;
  bandwidthGbs: number;
  notes: string;
}

export interface EctoModelSpec {
  id: string;
  name: string;
  modality: EctoModality;
  architecture: string;
  paramsBillions: number;
  totalSizeGb: number;
  totalBlocks: number;
  hiddenDim: number;
  defaultSteps: number;
  distilledSteps: number;
  defaultFrames: number;
  resolution: string;
  vaeSizeGb: number;
  loaded: boolean;
  lastUsedAt?: string;
  format?: 'safetensors' | 'gguf' | 'onnx' | 'pytorch' | 'diffusers' | 'preset';
  source?: string;
  localPath?: string;
  tensorCount?: number;
}

export interface EngineConfig {
  modelId: string;
  mode: EctoModality;
  gpuProfile: GpuProfileId;
  parallelismMode: ParallelismMode;
  initMultipleCudaContexts: boolean;
  kernelFusion: boolean;
  flashAttention: boolean;
  sageAttention: boolean;
  motionMerge: boolean;
  asymmetricCfg: boolean;
  autoThrottle: boolean;
  splitVae: boolean;
  predictivePrefetch: boolean;
  sequenceParallel: boolean;
  promptCache: boolean;
  staticKvCache: boolean;
  ropeCache: boolean;
  scheduleAwareCache: boolean;
  fastShardLoad: boolean;
  quantizeTextEncoder: boolean;
  fewStepLora: boolean;
  stepDistillation: boolean;
  steps: number;
  frames: number;
  frameCacheThreshold: number;
  vramLimitGb: number;
  ramLimitGb: number;
  nvmeBandwidthGbps: number;
  headlessMode: boolean;
}

export interface BlockPlacement {
  index: number;
  name: string;
  sizeGb: number;
  tier: 'vram' | 'ram' | 'nvme';
  pinned: boolean;
}

export interface TierAllocation {
  vramUsedGb: number;
  vramCapacityGb: number;
  ramUsedGb: number;
  ramCapacityGb: number;
  nvmeStreamGb: number;
  vramBlocks: number;
  ramBlocks: number;
  nvmeBlocks: number;
  totalBlocks: number;
  nvmeTransferPerStepMs: number;
  ramTransferPerStepMs: number;
  blocks: BlockPlacement[];
  bottleneck: 'none' | 'ram-spill' | 'nvme-bound';
}

export interface StepTracePoint {
  step: number;
  baselineMs: number;
  ectoMs: number;
  cacheHitRatio: number;
  nvmeWaitMs: number;
}

export interface BenchmarkMetrics {
  adapterName: string;
  adapterVendor: string;
  backendType: 'webgpu' | 'cpu-fallback';
  shaderProfile: '16kb-fp32-legacy' | '32kb-fp16-fast';
  unfusedKernelMs: number;
  fusedKernelMs: number;
  kernelSpeedup: number;
  baselineTotalMs: number;
  ectoTotalMs: number;
  totalSpeedup: number;
  fpsOrIpm: string;
  qualityMatchPct: number;
  ssimScore: number;
  psnrDb: number;
  frameCacheHitPct: number;
  skippedFrameComputePct: number;
  tierAllocation: TierAllocation;
  stepTrace: StepTracePoint[];
  timestamp: string;
}

export interface EctoInferChunk {
  type: 'init' | 'step' | 'frame' | 'done' | 'error';
  model: string;
  mode: EctoModality;
  step?: number;
  totalSteps?: number;
  frame?: number;
  totalFrames?: number;
  stepMs?: number;
  cacheReused?: boolean;
  tierSource?: 'vram' | 'ram' | 'nvme';
  progressPct?: number;
  shaderProfile?: string;
  previewSeed?: number;
  summary?: {
    totalMs: number;
    baselineMs: number;
    speedup: number;
    qualityMatchPct: number;
    frameCacheHitPct: number;
    vramUsedGb: number;
    ramUsedGb: number;
    nvmeStreamGb: number;
    fps: number;
  };
  message?: string;
}

export const GPU_PROFILES: Record<GpuProfileId, GpuProfileSpec> = {
  auto: {
    id: 'auto',
    label: 'Auto-Detect Browser GPU',
    era: 'Adaptive (2016–2026)',
    examples: 'Your current WebGPU adapter or safe fallback',
    vramDefaultGb: 8,
    maxWorkgroupStorageKb: 32,
    supportsFp16: true,
    supportsSubgroups: false,
    computeScale: 1.0,
    bandwidthGbs: 320,
    notes: 'Probes actual WebGPU device limits and picks 16KB FP32-safe or 32KB FP16 tiles at runtime.',
  },
  'pascal-2016': {
    id: 'pascal-2016',
    label: '2016 Pascal / Polaris (GTX 1080 · P100 · RX 580)',
    era: '2016–2017 Architecture',
    examples: 'NVIDIA GTX 1060/1070/1080, Tesla P100, AMD RX 480/580',
    vramDefaultGb: 8,
    maxWorkgroupStorageKb: 16,
    supportsFp16: false,
    supportsSubgroups: false,
    computeScale: 2.35,
    bandwidthGbs: 288,
    notes: 'Uses 16KB workgroup tiles and FP32 compute with packed INT8 weights (no Tensor Cores required).',
  },
  'turing-t4': {
    id: 'turing-t4',
    label: 'Cloud Notebook T4 (Kaggle / Google Colab)',
    era: '2018 Turing Data Center',
    examples: 'NVIDIA Tesla T4 16GB (Kaggle / Colab Free & Pro)',
    vramDefaultGb: 16,
    maxWorkgroupStorageKb: 32,
    supportsFp16: true,
    supportsSubgroups: false,
    computeScale: 1.35,
    bandwidthGbs: 320,
    notes: 'Headless Linux Vulkan/CUDA target with 16GB VRAM pinning and FP16 tensor fusion.',
  },
  'modern-ada': {
    id: 'modern-ada',
    label: 'Modern Workstation / L4 / RTX 4090 / Apple M3',
    era: '2022–2026 Architecture',
    examples: 'RTX 4080/4090, NVIDIA L4, Apple M2/M3/M4 Max',
    vramDefaultGb: 24,
    maxWorkgroupStorageKb: 48,
    supportsFp16: true,
    supportsSubgroups: true,
    computeScale: 0.65,
    bandwidthGbs: 850,
    notes: 'Full 48KB shared-memory FlashAttention tiles, FP16 compute, and subgroup reductions.',
  },
};

export const INITIAL_MODELS: EctoModelSpec[] = [
  {
    id: 'ecto-dit-image-12b',
    name: 'DiT-Image-12B',
    modality: 'image',
    architecture: 'MM-DiT + Tiled VAE',
    paramsBillions: 12.0,
    totalSizeGb: 18.4,
    totalBlocks: 38,
    hiddenDim: 3072,
    defaultSteps: 28,
    distilledSteps: 6,
    defaultFrames: 1,
    resolution: '1024x1024',
    vaeSizeGb: 0.65,
    loaded: true,
    lastUsedAt: 'Active in VRAM/RAM',
  },
  {
    id: 'ecto-video-7b-24fps',
    name: 'Video-DiT-7B-24fps',
    modality: 'video',
    architecture: '3D Spatio-Temporal DiT + 3D VAE',
    paramsBillions: 7.4,
    totalSizeGb: 14.2,
    totalBlocks: 32,
    hiddenDim: 2560,
    defaultSteps: 30,
    distilledSteps: 8,
    defaultFrames: 24,
    resolution: '1280x720',
    vaeSizeGb: 0.95,
    loaded: true,
    lastUsedAt: 'Active in VRAM/RAM',
  },
  {
    id: 'ecto-turbo-rectified-4step',
    name: 'Turbo-Flow-3B',
    modality: 'image',
    architecture: 'Rectified-Flow DiT (Distilled)',
    paramsBillions: 3.2,
    totalSizeGb: 5.8,
    totalBlocks: 24,
    hiddenDim: 2048,
    defaultSteps: 20,
    distilledSteps: 4,
    defaultFrames: 1,
    resolution: '1024x1024',
    vaeSizeGb: 0.45,
    loaded: false,
  },
  {
    id: 'ecto-cinema-video-14b',
    name: 'Cinema-Video-14B',
    modality: 'video',
    architecture: 'MoE Temporal DiT + Causal VAE',
    paramsBillions: 14.2,
    totalSizeGb: 26.4,
    totalBlocks: 40,
    hiddenDim: 4096,
    defaultSteps: 36,
    distilledSteps: 8,
    defaultFrames: 48,
    resolution: '1280x720',
    vaeSizeGb: 1.25,
    loaded: false,
  },
];

export function calculateTierAllocation(
  model: EctoModelSpec,
  config: EngineConfig
): TierAllocation {
  const kvAndScratchGb =
    model.modeSafeSize ??
    (config.mode === 'video' ? 1.4 + config.frames * 0.035 : 0.75);
  const shardedVramCapacityGb =
    config.parallelismMode === 'pipeline'
      ? Number((config.vramLimitGb * 2).toFixed(1))
      : config.vramLimitGb;
  const encoderScratchDiscount = config.quantizeTextEncoder ? 0.25 : 0;
  const availableVramForWeights = Math.max(
    0.5,
    shardedVramCapacityGb - model.vaeSizeGb - Math.max(0.2, kvAndScratchGb * 0.4 - encoderScratchDiscount)
  );

  // Pin VAE + Attention/Embedding budget in VRAM first
  let remainingVram = Math.max(0, availableVramForWeights);
  let remainingRam = Math.max(0, config.ramLimitGb);

  const avgBlockGb = (model.totalSizeGb - model.vaeSizeGb) / model.totalBlocks;
  const blocks: BlockPlacement[] = [];

  blocks.push({
    index: 0,
    name: 'VAE Decoder + Patch Embed',
    sizeGb: Number(model.vaeSizeGb.toFixed(2)),
    tier: config.vramLimitGb >= model.vaeSizeGb + 0.5 ? 'vram' : 'ram',
    pinned: true,
  });

  let vramUsed = config.vramLimitGb >= model.vaeSizeGb + 0.5 ? model.vaeSizeGb : 0;
  let ramUsed = config.vramLimitGb >= model.vaeSizeGb + 0.5 ? 0 : model.vaeSizeGb;
  let nvmeStream = 0;
  let vramBlocks = config.vramLimitGb >= model.vaeSizeGb + 0.5 ? 1 : 0;
  let ramBlocks = config.vramLimitGb >= model.vaeSizeGb + 0.5 ? 0 : 1;
  let nvmeBlocks = 0;

  for (let i = 1; i <= model.totalBlocks; i++) {
    const blockGb = Number(avgBlockGb.toFixed(3));
    if (remainingVram >= blockGb) {
      remainingVram -= blockGb;
      vramUsed += blockGb;
      vramBlocks++;
      blocks.push({
        index: i,
        name: `DiT Block ${String(i).padStart(2, '0')}`,
        sizeGb: blockGb,
        tier: 'vram',
        pinned: i <= 4,
      });
    } else if (remainingRam >= blockGb) {
      remainingRam -= blockGb;
      ramUsed += blockGb;
      ramBlocks++;
      blocks.push({
        index: i,
        name: `DiT Block ${String(i).padStart(2, '0')}`,
        sizeGb: blockGb,
        tier: 'ram',
        pinned: false,
      });
    } else {
      nvmeStream += blockGb;
      nvmeBlocks++;
      blocks.push({
        index: i,
        name: `DiT Block ${String(i).padStart(2, '0')}`,
        sizeGb: blockGb,
        tier: 'nvme',
        pinned: false,
      });
    }
  }

  // PCIe Gen4 (~24 GB/s practical pinned copy) and NVMe (~config.nvmeBandwidthGbps GB/s)
  // Double-buffered async predictive prefetch + CUDA pinned host RAM hides transfer latency
  const pinnedBoost = config.fastShardLoad ? 0.68 : 1.0;
  const overlapFactor =
    (config.predictivePrefetch
      ? (config.kernelFusion ? 0.28 : 0.42)
      : (config.kernelFusion ? 0.45 : 0.85)) * pinnedBoost;
  const ramTransferPerStepMs = Number(
    (((ramUsed - (vramBlocks === 0 ? model.vaeSizeGb : 0)) / 22.0) * 1000 * overlapFactor).toFixed(1)
  );
  const nvmeSpeedGbs = Math.max(0.5, config.nvmeBandwidthGbps * (config.fastShardLoad ? 1.35 : 1.0));
  const nvmeTransferPerStepMs = Number(
    ((nvmeStream / nvmeSpeedGbs) * 1000 * (config.predictivePrefetch ? 0.48 : (config.kernelFusion ? 0.65 : 1.0))).toFixed(1)
  );

  let bottleneck: TierAllocation['bottleneck'] = 'none';
  if (nvmeStream > 0.1) {
    bottleneck = 'nvme-bound';
  } else if (ramUsed > 0.1) {
    bottleneck = 'ram-spill';
  }

  return {
    vramUsedGb: Number(vramUsed.toFixed(2)),
    vramCapacityGb: shardedVramCapacityGb,
    ramUsedGb: Number(ramUsed.toFixed(2)),
    ramCapacityGb: config.ramLimitGb,
    nvmeStreamGb: Number(nvmeStream.toFixed(2)),
    vramBlocks,
    ramBlocks,
    nvmeBlocks,
    totalBlocks: model.totalBlocks + 1,
    nvmeTransferPerStepMs: Math.max(0, nvmeTransferPerStepMs),
    ramTransferPerStepMs: Math.max(0, ramTransferPerStepMs),
    blocks,
    bottleneck,
  };
}

declare module './ectoTypes' {
  interface EctoModelSpec {
    modeSafeSize?: number;
  }
}

export function estimatePerformanceAndQuality(
  model: EctoModelSpec,
  config: EngineConfig,
  measuredUnfusedMs?: number,
  measuredFusedMs?: number
): {
  baselineTotalMs: number;
  ectoTotalMs: number;
  qualityMatchPct: number;
  ssimScore: number;
  psnrDb: number;
  frameCacheHitPct: number;
  skippedFrameComputePct: number;
  stepTrace: StepTracePoint[];
  tierAllocation: TierAllocation;
} {
  const tierAllocation = calculateTierAllocation(model, config);
  const profile = GPU_PROFILES[config.gpuProfile];

  const baseSteps = model.defaultSteps;
  const activeSteps = config.fewStepLora
    ? Math.min(config.steps, 6)
    : config.stepDistillation
      ? Math.min(config.steps, model.distilledSteps + 4)
      : config.steps;

  const frameFactor = config.mode === 'video' ? Math.max(1, config.frames * 0.42) : 1;
  const modelComputeBaseMs = (model.paramsBillions * 14.5 * profile.computeScale) * frameFactor;

  // Fusion + FlashAttention + SageAttention + Ecto Wave 1/2/3 compute optimizations
  const fusionFactor = config.kernelFusion ? 0.62 : 1.0;
  const flashFactor = config.flashAttention
    ? (profile.supportsFp16 ? 0.68 : 0.78)
    : 1.0;
  const sageFactor = config.sageAttention
    ? (profile.supportsFp16 ? 0.78 : 0.90)
    : 1.0;
  const motionMergeFactor = config.motionMerge
    ? (config.mode === 'video' ? 0.72 : 0.88)
    : 1.0;
  const asymCfgFactor = config.asymmetricCfg ? 0.78 : 1.0;
  const throttleGain = config.autoThrottle && (config.motionMerge || config.asymmetricCfg) ? 0.94 : 1.0;
  const splitVaeFactor = config.mode === 'video' && config.splitVae && config.parallelismMode !== 'single' ? 0.93 : 1.0;
  const parallelismFactor =
    config.parallelismMode === 'pipeline'
      ? (config.initMultipleCudaContexts ? 0.56 : 0.68)
      : config.parallelismMode === 'data'
        ? 0.62
        : 1.0;
  const seqParallelFactor =
    config.mode === 'video' && config.sequenceParallel && config.parallelismMode !== 'single'
      ? 0.86
      : 1.0;
  const promptCacheFactor = config.promptCache ? 0.96 : 1.0;
  const staticKvFactor = config.staticKvCache ? 0.91 : 1.0;
  const ropeCacheFactor = config.ropeCache ? 0.95 : 1.0;
  const scheduleFactor = config.scheduleAwareCache ? 0.94 : 1.0;

  // Frame caching (First-Block Cache / temporal delta reuse) applies strongly in video mode
  const rawCacheRate =
    config.mode === 'video'
      ? Math.min(0.68, config.frameCacheThreshold * 2.15 * (config.scheduleAwareCache ? 1.06 : 1.0))
      : Math.min(0.28, config.frameCacheThreshold * 0.85);
  const frameCacheHitPct = Number((rawCacheRate * 100).toFixed(1));
  const skippedFrameComputePct = Number((rawCacheRate * 82).toFixed(1));

  // If browser WebGPU ran real kernels, factor the real observed kernel speedup ratio
  const realRatio =
    measuredUnfusedMs && measuredFusedMs && measuredUnfusedMs > 0
      ? Math.max(0.35, Math.min(0.95, measuredFusedMs / measuredUnfusedMs))
      : fusionFactor;

  const stepTrace: StepTracePoint[] = [];
  let baselineTotalMs = 0;
  let ectoTotalMs = 0;

  const baselinePerStepComputeMs = modelComputeBaseMs + tierAllocation.nvmeTransferPerStepMs * 1.45 + tierAllocation.ramTransferPerStepMs * 1.3;

  for (let s = 1; s <= baseSteps; s++) {
    baselineTotalMs += baselinePerStepComputeMs;
  }

  for (let s = 1; s <= activeSteps; s++) {
    // Schedule-aware FBC protects early layout steps and reuses more safely in late refinement steps
    const progress = s / Math.max(1, activeSteps);
    const isWarmStep = s > 1 && s < activeSteps;
    const stepCacheHit = config.scheduleAwareCache
      ? (s === 1 ? 0 : progress < 0.25 ? rawCacheRate * 0.28 : rawCacheRate * (0.85 + 0.35 * progress))
      : (isWarmStep ? rawCacheRate : rawCacheRate * 0.25);
    const computePart =
      modelComputeBaseMs *
      (config.kernelFusion ? realRatio : 1.0) *
      flashFactor *
      sageFactor *
      motionMergeFactor *
      asymCfgFactor *
      throttleGain *
      splitVaeFactor *
      parallelismFactor *
      seqParallelFactor *
      promptCacheFactor *
      staticKvFactor *
      ropeCacheFactor *
      scheduleFactor *
      (1 - Math.min(0.75, stepCacheHit) * 0.78);
    const ioPart = tierAllocation.ramTransferPerStepMs + tierAllocation.nvmeTransferPerStepMs;
    const stepMs = Number((computePart + ioPart).toFixed(1));
    ectoTotalMs += stepMs;
    stepTrace.push({
      step: s,
      baselineMs: Number(baselinePerStepComputeMs.toFixed(1)),
      ectoMs: stepMs,
      cacheHitRatio: Number((Math.min(0.95, stepCacheHit) * 100).toFixed(1)),
      nvmeWaitMs: tierAllocation.nvmeTransferPerStepMs,
    });
  }

  // Quality retention model:
  // - Kernel fusion, FlashAttention, prompt cache, static K/V, RoPE cache, prefetch, and pipeline split are lossless
  // - Schedule-aware FBC protects early layout steps (+0.15%)
  // - 2016 FP32 + INT8 packed weights retain ~99.2%
  let quality = 99.8;
  if (!profile.supportsFp16) quality -= 0.4;
  if (config.sageAttention) quality -= profile.supportsFp16 ? 0.05 : 0.15;
  if (config.quantizeTextEncoder) quality -= 0.15;
  if (config.motionMerge) quality -= config.autoThrottle ? 0.1 : 0.3;
  if (config.asymmetricCfg) quality -= config.autoThrottle ? 0.1 : 0.2;
  if (config.fewStepLora) quality -= 0.35;
  if (!config.fewStepLora && config.stepDistillation && activeSteps < model.defaultSteps) {
    const stepPenalty = Math.max(0, (model.defaultSteps - activeSteps) * 0.08);
    quality -= Math.min(2.8, stepPenalty);
  }
  if (config.frameCacheThreshold > 0.18) {
    quality -= (config.frameCacheThreshold - 0.18) * (config.scheduleAwareCache ? 10.5 : 14.0);
  }
  if (config.scheduleAwareCache) quality += 0.15;
  quality = Math.max(88.0, Math.min(99.9, Number(quality.toFixed(1))));
  const ssimScore = Number((0.88 + (quality - 88) * 0.0096).toFixed(3));
  const psnrDb = Number((28.5 + (quality - 88) * 0.85).toFixed(1));

  return {
    baselineTotalMs: Number(baselineTotalMs.toFixed(1)),
    ectoTotalMs: Number(ectoTotalMs.toFixed(1)),
    qualityMatchPct: quality,
    ssimScore,
    psnrDb,
    frameCacheHitPct,
    skippedFrameComputePct,
    stepTrace,
    tierAllocation,
  };
}
