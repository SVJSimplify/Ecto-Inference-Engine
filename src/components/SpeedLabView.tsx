import React, {useEffect, useRef, useState} from 'react';
import {Play, RotateCcw, Sliders, Cpu, Film, Image as ImageIcon, CheckCircle2, AlertTriangle} from 'lucide-react';
import {
  BenchmarkMetrics,
  EctoModelSpec,
  EngineConfig,
  GPU_PROFILES,
  GpuProfileId,
  ParallelismMode,
} from '../shared/ectoTypes';
import {renderLatentComparisonCanvas} from '../engine/webgpuBench';

interface SpeedLabViewProps {
  models: EctoModelSpec[];
  config: EngineConfig;
  onChangeConfig: (updater: (prev: EngineConfig) => EngineConfig) => void;
  metrics: BenchmarkMetrics;
  isRunning: boolean;
  onRunBenchmark: () => Promise<void>;
}

export const SpeedLabView: React.FC<SpeedLabViewProps> = ({
  models,
  config,
  onChangeConfig,
  metrics,
  isRunning,
  onRunBenchmark,
}) => {
  const baselineCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ectoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const [animProgress, setAnimProgress] = useState(1);
  const [activeFrame, setActiveFrame] = useState(1);
  const [isPlayingVideo, setIsPlayingVideo] = useState(false);

  const selectedModel = models.find((m) => m.id === config.modelId) ?? models[0];
  const gpuSpec = GPU_PROFILES[config.gpuProfile];

  // Animate denoising sweep whenever a benchmark runs
  useEffect(() => {
    if (!isRunning) {
      setAnimProgress(1);
      return;
    }
    let frameId = 0;
    const start = performance.now();
    const duration = 850;
    const tick = (now: number) => {
      const p = Math.min(1, (now - start) / duration);
      setAnimProgress(p);
      if (p < 1) {
        frameId = requestAnimationFrame(tick);
      }
    };
    frameId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frameId);
  }, [isRunning, metrics.timestamp]);

  // Optional smooth video flipbook preview loop
  useEffect(() => {
    if (!isPlayingVideo || config.mode !== 'video') return;
    const timer = window.setInterval(() => {
      setActiveFrame((prev) => (prev >= config.frames ? 1 : prev + 1));
    }, 90);
    return () => window.clearInterval(timer);
  }, [isPlayingVideo, config.mode, config.frames]);

  // Render Baseline vs. Ecto canvases
  useEffect(() => {
    const seed = selectedModel.id.split('').reduce((acc, ch) => acc * 31 + ch.charCodeAt(0), 7);
    if (baselineCanvasRef.current) {
      renderLatentComparisonCanvas(
        baselineCanvasRef.current,
        animProgress,
        seed,
        100,
        config.mode === 'video',
        activeFrame,
        true
      );
    }
    if (ectoCanvasRef.current) {
      renderLatentComparisonCanvas(
        ectoCanvasRef.current,
        Math.min(1, animProgress * 1.15),
        seed,
        metrics.qualityMatchPct,
        config.mode === 'video',
        activeFrame,
        false
      );
    }
  }, [animProgress, activeFrame, selectedModel.id, config.mode, metrics.qualityMatchPct]);

  const handleModelChange = (modelId: string) => {
    const next = models.find((m) => m.id === modelId);
    if (!next) return;
    onChangeConfig((prev) => ({
      ...prev,
      modelId: next.id,
      mode: next.modality,
      steps: prev.stepDistillation ? next.distilledSteps : next.defaultSteps,
      frames: next.defaultFrames,
    }));
    setActiveFrame(1);
  };

  const handleGpuProfileChange = (gpuProfile: GpuProfileId) => {
    const spec = GPU_PROFILES[gpuProfile];
    onChangeConfig((prev) => ({
      ...prev,
      gpuProfile,
      vramLimitGb: gpuProfile === 'auto' ? prev.vramLimitGb : spec.vramDefaultGb,
    }));
  };

  const handleParallelismModeChange = (parallelismMode: ParallelismMode) => {
    onChangeConfig((prev) => ({
      ...prev,
      parallelismMode,
      initMultipleCudaContexts:
        parallelismMode === 'pipeline'
          ? true
          : parallelismMode === 'data'
            ? true
            : false,
      sequenceParallel:
        parallelismMode === 'single' ? false : prev.mode === 'video' ? true : prev.sequenceParallel,
      splitVae: parallelismMode === 'single' ? false : prev.splitVae,
    }));
  };

  const applyPreset = (preset: 't4-max' | 'balanced' | 'fidelity' | 'low-vram') => {
    onChangeConfig((prev) => {
      if (preset === 't4-max') {
        return {
          ...prev,
          gpuProfile: 'turing-t4',
          vramLimitGb: 16,
          parallelismMode: 'pipeline',
          initMultipleCudaContexts: true,
          kernelFusion: true,
          flashAttention: true,
          sageAttention: false,
          motionMerge: true,
          asymmetricCfg: true,
          autoThrottle: true,
          splitVae: prev.mode === 'video',
          predictivePrefetch: true,
          sequenceParallel: prev.mode === 'video',
          promptCache: true,
          staticKvCache: true,
          ropeCache: true,
          scheduleAwareCache: true,
          fastShardLoad: true,
          quantizeTextEncoder: false,
          stepDistillation: true,
          fewStepLora: false,
          steps: selectedModel.distilledSteps,
          frameCacheThreshold: 0.07,
        };
      }
      if (preset === 'fidelity') {
        return {
          ...prev,
          parallelismMode: 'data',
          initMultipleCudaContexts: true,
          kernelFusion: true,
          flashAttention: true,
          sageAttention: false,
          motionMerge: false,
          asymmetricCfg: false,
          autoThrottle: true,
          splitVae: prev.mode === 'video',
          predictivePrefetch: true,
          sequenceParallel: prev.mode === 'video',
          promptCache: true,
          staticKvCache: true,
          ropeCache: true,
          scheduleAwareCache: true,
          fastShardLoad: true,
          quantizeTextEncoder: false,
          stepDistillation: false,
          fewStepLora: false,
          steps: selectedModel.defaultSteps,
          frameCacheThreshold: 0.04,
        };
      }
      if (preset === 'low-vram') {
        return {
          ...prev,
          parallelismMode: 'pipeline',
          initMultipleCudaContexts: true,
          kernelFusion: true,
          flashAttention: true,
          sageAttention: true,
          motionMerge: true,
          asymmetricCfg: true,
          autoThrottle: true,
          splitVae: prev.mode === 'video',
          predictivePrefetch: true,
          sequenceParallel: prev.mode === 'video',
          promptCache: true,
          staticKvCache: true,
          ropeCache: true,
          scheduleAwareCache: true,
          fastShardLoad: true,
          quantizeTextEncoder: true,
          stepDistillation: true,
          fewStepLora: false,
          steps: selectedModel.distilledSteps,
          vramLimitGb: 8,
          frameCacheThreshold: 0.09,
        };
      }
      // balanced
      return {
        ...prev,
        parallelismMode: 'data',
        initMultipleCudaContexts: true,
        kernelFusion: true,
        flashAttention: true,
        sageAttention: true,
        motionMerge: true,
        asymmetricCfg: true,
        autoThrottle: true,
        splitVae: prev.mode === 'video',
        predictivePrefetch: true,
        sequenceParallel: prev.mode === 'video',
        promptCache: true,
        staticKvCache: true,
        ropeCache: true,
        scheduleAwareCache: true,
        fastShardLoad: true,
        quantizeTextEncoder: false,
        stepDistillation: true,
        fewStepLora: false,
        steps: selectedModel.distilledSteps,
        frameCacheThreshold: 0.07,
      };
    });
  };

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
      {/* Left Configuration Column */}
      <section className="xl:col-span-4 bg-white border border-slate-200 rounded-xl p-5 space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Engine Controls</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust GPU target, speed tricks, and memory budget
            </p>
          </div>
          <Sliders className="w-4 h-4 text-slate-400" aria-hidden="true" />
        </div>

        <div className="border-t border-slate-100 pt-4 space-y-4">
          {/* 1-Click Hardware & Speed Presets */}
          <div>
            <span className="block text-xs font-medium text-slate-700 mb-1.5">1-Click Safe Presets</span>
            <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-2 gap-1.5">
              {(
                [
                  {id: 't4-max', label: '2× T4 Max'},
                  {id: 'balanced', label: 'Balanced'},
                  {id: 'fidelity', label: 'Fidelity First'},
                  {id: 'low-vram', label: 'Low-VRAM Fit'},
                ] as const
              ).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p.id)}
                  className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-white hover:border-blue-300 hover:text-blue-700 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600"
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>

          {/* Model Selector */}
          <div>
            <label htmlFor="model-select" className="block text-xs font-medium text-slate-700 mb-1.5">
              Model Architecture
            </label>
            <select
              id="model-select"
              value={config.modelId}
              onChange={(e) => handleModelChange(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.modality === 'video' ? 'Video' : 'Image'} · {m.totalSizeGb} GB)
                </option>
              ))}
            </select>
            <div className="mt-1.5 text-xs text-slate-500 flex items-center gap-1.5 flex-wrap">
              <span>{selectedModel.architecture}</span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">{selectedModel.paramsBillions}B params</span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">{selectedModel.resolution}</span>
            </div>
          </div>

          {/* Modality Segmented Switch */}
          <div>
            <span className="block text-xs font-medium text-slate-700 mb-1.5">Workload Mode</span>
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-lg">
              <button
                type="button"
                onClick={() => onChangeConfig((prev) => ({...prev, mode: 'image', frames: 1}))}
                className={`flex items-center justify-center gap-1.5 py-1.5 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  config.mode === 'image'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <ImageIcon className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Image</span>
              </button>
              <button
                type="button"
                onClick={() =>
                  onChangeConfig((prev) => ({
                    ...prev,
                    mode: 'video',
                    frames: prev.frames < 4 ? 24 : prev.frames,
                  }))
                }
                className={`flex items-center justify-center gap-1.5 py-1.5 px-3 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  config.mode === 'video'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Film className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Video Flipbook</span>
              </button>
            </div>
          </div>

          {/* GPU Target Profile (2016 to Modern + Kaggle/Colab) */}
          <div>
            <label htmlFor="gpu-profile-select" className="block text-xs font-medium text-slate-700 mb-1.5">
              GPU Hardware Target (2016–2026)
            </label>
            <select
              id="gpu-profile-select"
              value={config.gpuProfile}
              onChange={(e) => handleGpuProfileChange(e.target.value as GpuProfileId)}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            >
              {Object.values(GPU_PROFILES).map((g) => (
                <option key={g.id} value={g.id}>
                  {g.label}
                </option>
              ))}
            </select>
            <p className="mt-1.5 text-xs text-slate-500 leading-relaxed">{gpuSpec.notes}</p>
          </div>

          {/* Parallelism Mode Segmented Control */}
          <div>
            <div className="flex items-center justify-between gap-2 mb-1.5">
              <span className="text-xs font-medium text-slate-700">Parallelism Mode</span>
              <span className="text-[11px] font-mono tabular-nums text-emerald-700">
                {config.initMultipleCudaContexts ? '2 CUDA contexts' : '1 CUDA context'}
              </span>
            </div>
            <div
              role="radiogroup"
              aria-label="Parallelism Mode"
              className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg"
            >
              {(
                [
                  {id: 'single', label: 'Single-GPU'},
                  {id: 'data', label: 'Data Parallel'},
                  {id: 'pipeline', label: 'Pipeline Model Parallel'},
                ] as Array<{id: ParallelismMode; label: string}>
              ).map((opt) => {
                const active = config.parallelismMode === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => handleParallelismModeChange(opt.id)}
                    className={`py-1.5 px-2 text-[11px] font-medium rounded-md transition-colors whitespace-nowrap shrink-0 truncate focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
                      active
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                    title={opt.label}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
            <div className="mt-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs space-y-1">
              <div className="flex items-center justify-between font-mono tabular-nums text-[11px] text-slate-700">
                <span>
                  {config.parallelismMode === 'pipeline'
                    ? 'GPU 0: Stage 0 blocks'
                    : config.parallelismMode === 'data'
                      ? 'GPU 0: Cond CFG pass'
                      : 'GPU 0: Full DiT + VAE'}
                </span>
                <span>
                  {config.parallelismMode === 'pipeline'
                    ? 'GPU 1: Stage 1 + Split VAE'
                    : config.parallelismMode === 'data'
                      ? 'GPU 1: Uncond + Split VAE'
                      : 'GPU 1: Idle'}
                </span>
              </div>
              <p className="text-[11px] text-slate-500 leading-snug">
                {config.parallelismMode === 'pipeline'
                  ? 'Pipeline selected: engine config automatically initializes multiple CUDA contexts (cuda:0 + cuda:1) before sharding transformer blocks.'
                  : config.parallelismMode === 'data'
                    ? config.fewStepLora
                      ? 'Note: 4-step distilled LoRA runs single-pass without CFG; switch to Pipeline Model Parallel so GPU 1 stays active.'
                      : 'Runs Conditional & Unconditional CFG guidance passes in parallel across GPU 0 and GPU 1.'
                    : 'Constrains execution to a single CUDA context on GPU 0.'}
              </p>
            </div>
          </div>
        </div>

        {/* Speed Tricks */}
        <div className="border-t border-slate-100 pt-4 space-y-3">
          <h3 className="text-xs font-semibold text-slate-900">Speed Optimizations</h3>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Kernel Fusion (One-Trip Math)</span>
              <span className="block text-xs text-slate-500">
                Fuses MatMul + RMSNorm + GELU inside GPU registers
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.kernelFusion}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, kernelFusion: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">FlashAttention Tiling</span>
              <span className="block text-xs text-slate-500">
                Adapts tile size ({gpuSpec.maxWorkgroupStorageKb}KB) to fit 2016+ GPUs
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.flashAttention}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, flashAttention: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Step Distillation</span>
              <span className="block text-xs text-slate-500">
                Finish drawing in {config.steps} smart jumps instead of {selectedModel.defaultSteps}
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.stepDistillation}
              onChange={(e) => {
                const enabled = e.target.checked;
                onChangeConfig((prev) => ({
                  ...prev,
                  stepDistillation: enabled,
                  steps: enabled ? selectedModel.distilledSteps : selectedModel.defaultSteps,
                }));
              }}
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">SageAttention INT8</span>
              <span className="block text-xs text-slate-500">
                Quantized QK^T attention with SDPA fallback on T4/RTX
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.sageAttention}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, sageAttention: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Motion-Gated FFN Merge</span>
              <span className="block text-xs text-slate-500">
                Skips MLP compute on temporally static 3D tokens
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.motionMerge}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, motionMerge: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Asymmetric Shallow CFG</span>
              <span className="block text-xs text-slate-500">
                Skips alternating middle DiT blocks on uncond pass
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.asymmetricCfg}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, asymmetricCfg: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Closed-Loop Auto-Throttle</span>
              <span className="block text-xs text-slate-500">
                Tightens skipping on fast motion, relaxes on calm scenes
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.autoThrottle}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, autoThrottle: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Async Block Prefetch</span>
              <span className="block text-xs text-slate-500">
                Double-buffers oversized transformer blocks over PCIe streams
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.predictivePrefetch}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, predictivePrefetch: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Global Prompt & Negative Cache</span>
              <span className="block text-xs text-slate-500">
                Normalizes & shares T5/UMT5 embeddings across all projects (~/.ecto/prompt_cache)
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.promptCache}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, promptCache: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Static Cross-Attn Text K/V Cache</span>
              <span className="block text-xs text-slate-500">
                Caches text prompt K/V projections on Step 1 for lossless reuse on Steps 2..N
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.staticKvCache}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, staticKvCache: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Static 3D RoPE Frequency Cache</span>
              <span className="block text-xs text-slate-500">
                Reuses pre-computed (cos, sin) 3D grid frequencies across all denoising steps
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.ropeCache}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, ropeCache: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Cosine Schedule-Aware FBC</span>
              <span className="block text-xs text-slate-500">
                Strict thresholds early for structure, adaptive caching late for detail
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.scheduleAwareCache}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, scheduleAwareCache: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Fast Parallel Shards & Pinned Stream</span>
              <span className="block text-xs text-slate-500">
                Prefetches safetensors in threads, skips cached encoders & pins offloaded blocks
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.fastShardLoad}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, fastShardLoad: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Initialize Multi-CUDA Contexts</span>
              <span className="block text-xs text-slate-500">
                Pre-warms cuda:0 & cuda:1 contexts up front (auto-enabled in Pipeline mode)
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.initMultipleCudaContexts}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, initMultipleCudaContexts: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">INT8 Text Encoder Shrink (Opt-In)</span>
              <span className="block text-xs text-slate-500">
                Compresses 12GB UMT5/T5 encoder to INT8 when host RAM or VRAM is tight
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.quantizeTextEncoder}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, quantizeTextEncoder: e.target.checked}))
              }
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          <label className="flex items-start justify-between gap-3 cursor-pointer">
            <div>
              <span className="block text-sm font-medium text-slate-800">Few-Step Distilled LoRA</span>
              <span className="block text-xs text-slate-500">
                Fuses CausVid/LCM consistency LoRA for 4–6 step generation
              </span>
            </div>
            <input
              type="checkbox"
              checked={config.fewStepLora}
              onChange={(e) => {
                const enabled = e.target.checked;
                onChangeConfig((prev) => ({
                  ...prev,
                  fewStepLora: enabled,
                  steps: enabled ? 4 : (prev.stepDistillation ? selectedModel.distilledSteps : selectedModel.defaultSteps),
                }));
              }}
              className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
            />
          </label>

          {config.mode === 'video' && (
            <>
              <label className="flex items-start justify-between gap-3 cursor-pointer">
                <div>
                  <span className="block text-sm font-medium text-slate-800">2-GPU Sequence-Split FFN</span>
                  <span className="block text-xs text-slate-500">
                    Splits transformer FFN tokens across dual GPUs in single-pass mode
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={config.sequenceParallel}
                  onChange={(e) =>
                    onChangeConfig((prev) => ({...prev, sequenceParallel: e.target.checked}))
                  }
                  className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
              </label>

              <label className="flex items-start justify-between gap-3 cursor-pointer">
                <div>
                  <span className="block text-sm font-medium text-slate-800">2-GPU Spatial 3D VAE Split</span>
                  <span className="block text-xs text-slate-500">
                    Splits latent height across dual GPUs with overlap seam
                  </span>
                </div>
                <input
                  type="checkbox"
                  checked={config.splitVae}
                  onChange={(e) =>
                    onChangeConfig((prev) => ({...prev, splitVae: e.target.checked}))
                  }
                  className="mt-1 h-4 w-4 rounded border-slate-300 text-blue-700 focus:ring-blue-600"
                />
              </label>
            </>
          )}

          {/* Steps Slider */}
          <div className="pt-1">
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="font-medium text-slate-700">Inference Steps</span>
              <span className="font-mono tabular-nums text-slate-900">{config.steps} steps</span>
            </div>
            <input
              type="range"
              min={4}
              max={selectedModel.defaultSteps}
              step={1}
              value={config.steps}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, steps: Number(e.target.value)}))
              }
              className="w-full accent-blue-700"
            />
          </div>

          {/* Video Frames & Frame Cache Threshold */}
          {config.mode === 'video' && (
            <div className="pt-1 space-y-3">
              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-medium text-slate-700">Video Frames</span>
                  <span className="font-mono tabular-nums text-slate-900">{config.frames} frames</span>
                </div>
                <input
                  type="range"
                  min={8}
                  max={64}
                  step={4}
                  value={config.frames}
                  onChange={(e) =>
                    onChangeConfig((prev) => ({...prev, frames: Number(e.target.value)}))
                  }
                  className="w-full accent-blue-700"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-medium text-slate-700">Frame Cache Reuse (Photocopy)</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {config.frameCacheThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.3}
                  step={0.02}
                  value={config.frameCacheThreshold}
                  onChange={(e) =>
                    onChangeConfig((prev) => ({
                      ...prev,
                      frameCacheThreshold: Number(e.target.value),
                    }))
                  }
                  className="w-full accent-blue-700"
                />
              </div>
            </div>
          )}
        </div>

        {/* Memory Tiers */}
        <div className="border-t border-slate-100 pt-4 space-y-3">
          <h3 className="text-xs font-semibold text-slate-900">Memory Tier Budgets (Desk · Bag · Closet)</h3>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="font-medium text-slate-700">GPU Desk (VRAM)</span>
              <span className="font-mono tabular-nums text-slate-900">{config.vramLimitGb} GB</span>
            </div>
            <input
              type="range"
              min={4}
              max={48}
              step={2}
              value={config.vramLimitGb}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, vramLimitGb: Number(e.target.value)}))
              }
              className="w-full accent-blue-700"
            />
          </div>

          <div>
            <div className="flex items-center justify-between text-xs mb-1">
              <span className="font-medium text-slate-700">Backpack (System RAM)</span>
              <span className="font-mono tabular-nums text-slate-900">{config.ramLimitGb} GB</span>
            </div>
            <input
              type="range"
              min={4}
              max={64}
              step={4}
              value={config.ramLimitGb}
              onChange={(e) =>
                onChangeConfig((prev) => ({...prev, ramLimitGb: Number(e.target.value)}))
              }
              className="w-full accent-blue-700"
            />
          </div>
        </div>

        <div className="pt-2 flex items-center gap-2">
          <button
            type="button"
            disabled={isRunning}
            onClick={() => void onRunBenchmark()}
            className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-sm font-medium text-white hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
          >
            <Play className="w-4 h-4" aria-hidden="true" />
            <span>{isRunning ? 'Running GPU Benchmark...' : 'Run Benchmark'}</span>
          </button>
          <button
            type="button"
            onClick={() => applyPreset('balanced')}
            title="Reset speed settings to Safe Mode defaults"
            className="inline-flex items-center justify-center rounded-lg border border-slate-200 bg-white px-3 py-2.5 text-sm text-slate-700 hover:bg-slate-50 transition-colors shrink-0"
          >
            <RotateCcw className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>
      </section>

      {/* Right Focal Comparison & Telemetry Column */}
      <div className="xl:col-span-8 space-y-6">
        {/* Side-by-Side Time vs Quality Canvas */}
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Time vs. Quality Live Comparison
              </h2>
              <p className="text-xs text-slate-500 mt-0.5 flex items-center gap-1.5 flex-wrap">
                <span>{metrics.adapterName}</span>
                <span aria-hidden="true">·</span>
                <span>
                  {metrics.shaderProfile === '16kb-fp32-legacy'
                    ? '16KB FP32 Safe Shader (2016+ Compatible)'
                    : '32KB FP16 Fast Shader'}
                </span>
              </p>
            </div>

            {config.mode === 'video' && (
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono tabular-nums text-slate-600">
                  Frame {String(activeFrame).padStart(2, '0')} / {String(config.frames).padStart(2, '0')}
                </span>
                <button
                  type="button"
                  onClick={() => setIsPlayingVideo((p) => !p)}
                  className="rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
                >
                  {isPlayingVideo ? 'Pause Flipbook' : 'Play Flipbook'}
                </button>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-700">Baseline (Slow, Unfused)</span>
                <span className="font-mono tabular-nums text-slate-500">
                  {metrics.baselineTotalMs} ms · {selectedModel.defaultSteps} steps
                </span>
              </div>
              <canvas
                ref={baselineCanvasRef}
                width={400}
                height={240}
                className="w-full h-48 rounded-lg border border-slate-200 bg-slate-900 object-cover"
              />
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <span className="font-medium text-slate-900">Ecto Engine (Optimized)</span>
                <span className="font-mono tabular-nums text-blue-700 font-medium">
                  {metrics.ectoTotalMs} ms · {metrics.stepTrace.length} steps ({metrics.totalSpeedup}x faster)
                </span>
              </div>
              <canvas
                ref={ectoCanvasRef}
                width={400}
                height={240}
                className="w-full h-48 rounded-lg border border-blue-200 bg-slate-900 object-cover"
              />
            </div>
          </div>

          {/* 4-Metric Tabular Strip */}
          <div className="border-t border-slate-100 pt-4 grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div>
              <span className="block text-xs text-slate-500">Total Speedup</span>
              <span className="mt-1 block text-xl font-semibold font-mono tabular-nums text-slate-900">
                {metrics.totalSpeedup}x
              </span>
              <span className="text-xs font-mono tabular-nums text-emerald-700">
                {metrics.fpsOrIpm}
              </span>
            </div>

            <div>
              <span className="block text-xs text-slate-500">GPU Kernel Probe</span>
              <span className="mt-1 block text-xl font-semibold font-mono tabular-nums text-slate-900">
                {metrics.fusedKernelMs} ms
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                from {metrics.unfusedKernelMs} ms ({metrics.kernelSpeedup}x)
              </span>
            </div>

            <div>
              <span className="block text-xs text-slate-500">Quality Retention</span>
              <span className="mt-1 block text-xl font-semibold font-mono tabular-nums text-slate-900">
                {metrics.qualityMatchPct}%
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                SSIM {metrics.ssimScore} · {metrics.psnrDb} dB
              </span>
            </div>

            <div>
              <span className="block text-xs text-slate-500">Memory Tier State</span>
              <span className="mt-1 flex items-center gap-1.5 text-sm font-semibold text-slate-900">
                {metrics.tierAllocation.bottleneck === 'none' ? (
                  <>
                    <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" aria-hidden="true" />
                    <span>All VRAM</span>
                  </>
                ) : metrics.tierAllocation.bottleneck === 'ram-spill' ? (
                  <>
                    <Cpu className="w-4 h-4 text-amber-600 shrink-0" aria-hidden="true" />
                    <span>VRAM + RAM</span>
                  </>
                ) : (
                  <>
                    <AlertTriangle className="w-4 h-4 text-red-600 shrink-0" aria-hidden="true" />
                    <span>NVMe Stream</span>
                  </>
                )}
              </span>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                Cache {metrics.frameCacheHitPct}% hit
              </span>
            </div>
          </div>
        </section>

        {/* Per-Step Latency Trace */}
        <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Step-by-Step Latency & Cache Trace
              </h3>
              <p className="text-xs text-slate-500">
                Baseline single-step cost ({metrics.stepTrace[0]?.baselineMs ?? 0} ms) vs. Ecto optimized steps
              </p>
            </div>
            <span className="text-xs text-slate-500 font-mono tabular-nums">
              Last run {metrics.timestamp}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2 pr-4 font-medium">Step</th>
                  <th className="py-2 pr-4 font-medium text-right">Baseline (ms)</th>
                  <th className="py-2 pr-4 font-medium text-right">Ecto (ms)</th>
                  <th className="py-2 pr-4 font-medium text-right">Frame Cache</th>
                  <th className="py-2 font-medium w-44">Relative Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {metrics.stepTrace.map((row) => {
                  const pct = Math.min(100, Math.round((row.ectoMs / Math.max(1, row.baselineMs)) * 100));
                  return (
                    <tr key={row.step} className="hover:bg-slate-50">
                      <td className="py-2 pr-4 font-mono tabular-nums text-slate-900 font-medium">
                        Step {String(row.step).padStart(2, '0')}
                      </td>
                      <td className="py-2 pr-4 font-mono tabular-nums text-right text-slate-500">
                        {row.baselineMs}
                      </td>
                      <td className="py-2 pr-4 font-mono tabular-nums text-right text-slate-900 font-medium">
                        {row.ectoMs}
                      </td>
                      <td className="py-2 pr-4 font-mono tabular-nums text-right text-slate-600">
                        {row.cacheHitRatio}%
                      </td>
                      <td className="py-2">
                        <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
                          <div
                            className="h-full bg-blue-700 rounded-full"
                            style={{width: `${pct}%`}}
                          />
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>
    </div>
  );
};
