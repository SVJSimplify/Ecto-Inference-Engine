/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import {useCallback, useEffect, useMemo, useState} from 'react';
import {
  Gauge,
  HardDrive,
  Terminal,
  Package,
  Download,
  Cpu,
  Menu,
  X,
} from 'lucide-react';
import {
  BenchmarkMetrics,
  EctoModelSpec,
  EngineConfig,
  INITIAL_MODELS,
  estimatePerformanceAndQuality,
} from './shared/ectoTypes';
import {
  WebGpuCapability,
  probeWebGpuCapability,
  runLiveEctoBenchmark,
} from './engine/webgpuBench';
import {downloadRustCrateZip} from './engine/rustExporter';
import {SpeedLabView} from './components/SpeedLabView';
import {MemoryCacheView} from './components/MemoryCacheView';
import {CliApiView} from './components/CliApiView';
import {RustExporterView} from './components/RustExporterView';

type ActiveTab = 'speed-lab' | 'memory-cache' | 'cli-api' | 'rust-exporter';

const NAV_ITEMS: Array<{id: ActiveTab; label: string; icon: typeof Gauge}> = [
  {id: 'speed-lab', label: 'Speed Lab', icon: Gauge},
  {id: 'memory-cache', label: 'Memory & Cache', icon: HardDrive},
  {id: 'cli-api', label: 'CLI & API', icon: Terminal},
  {id: 'rust-exporter', label: 'Rust Exporter', icon: Package},
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('speed-lab');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [models, setModels] = useState<EctoModelSpec[]>(INITIAL_MODELS);
  const [config, setConfig] = useState<EngineConfig>({
    modelId: 'ecto-video-7b-24fps',
    mode: 'video',
    gpuProfile: 'auto',
    parallelismMode: 'data',
    initMultipleCudaContexts: true,
    kernelFusion: true,
    flashAttention: true,
    sageAttention: true,
    motionMerge: true,
    asymmetricCfg: true,
    autoThrottle: true,
    splitVae: true,
    predictivePrefetch: true,
    sequenceParallel: true,
    promptCache: true,
    staticKvCache: true,
    ropeCache: true,
    scheduleAwareCache: true,
    fastShardLoad: true,
    quantizeTextEncoder: false,
    fewStepLora: false,
    stepDistillation: true,
    steps: 8,
    frames: 24,
    frameCacheThreshold: 0.07,
    vramLimitGb: 16,
    ramLimitGb: 32,
    nvmeBandwidthGbps: 5.5,
    headlessMode: true,
  });

  const [gpuCap, setGpuCap] = useState<WebGpuCapability>({
    supported: false,
    adapterName: 'Probing GPU...',
    vendor: 'Host Runtime',
    supportsFp16: false,
    maxWorkgroupStorageKb: 16,
    shaderProfile: '16kb-fp32-legacy',
  });
  const [measuredProbe, setMeasuredProbe] = useState<{
    unfusedMs: number;
    fusedMs: number;
    timestamp: string;
  }>({
    unfusedMs: 4.8,
    fusedMs: 1.9,
    timestamp: new Date().toLocaleTimeString(),
  });
  const [isBenchmarking, setIsBenchmarking] = useState(false);
  const [isExporting, setIsExporting] = useState(false);

  const selectedModel = useMemo(
    () => models.find((m) => m.id === config.modelId) ?? models[0],
    [models, config.modelId]
  );

  const handleRunBenchmark = useCallback(async () => {
    setIsBenchmarking(true);
    try {
      const result = await runLiveEctoBenchmark(selectedModel, config);
      setMeasuredProbe({
        unfusedMs: result.unfusedKernelMs,
        fusedMs: result.fusedKernelMs,
        timestamp: result.timestamp,
      });
    } finally {
      setIsBenchmarking(false);
    }
  }, [selectedModel, config]);

  useEffect(() => {
    void probeWebGpuCapability().then((cap) => {
      setGpuCap(cap);
    });

    // Sync registered models from live Ecto server
    fetch('/v1/ecto/models')
      .then((res) => (res.ok ? res.json() : null))
      .then((data: {models?: EctoModelSpec[]} | null) => {
        if (data?.models && data.models.length > 0) {
          setModels(data.models);
        }
      })
      .catch(() => {
        // Keep default local model list if server is unreachable
      });
  }, []);

  // Recompute real-time derived metrics whenever sliders/toggles change, anchored by real kernel probe
  const metrics: BenchmarkMetrics = useMemo(() => {
    const perf = estimatePerformanceAndQuality(
      selectedModel,
      config,
      measuredProbe.unfusedMs,
      measuredProbe.fusedMs
    );
    const totalSpeedup = Number(
      (perf.baselineTotalMs / Math.max(1, perf.ectoTotalMs)).toFixed(2)
    );
    const kernelSpeedup = Number(
      (measuredProbe.unfusedMs / Math.max(0.1, measuredProbe.fusedMs)).toFixed(2)
    );
    const fpsOrIpm =
      config.mode === 'video'
        ? `${((config.frames / Math.max(1, perf.ectoTotalMs)) * 1000).toFixed(1)} FPS`
        : `${(60000 / Math.max(1, perf.ectoTotalMs)).toFixed(1)} img/min`;

    const resolvedShaderProfile =
      config.gpuProfile === 'pascal-2016'
        ? '16kb-fp32-legacy'
        : config.gpuProfile === 'auto'
          ? gpuCap.shaderProfile
          : '32kb-fp16-fast';

    return {
      adapterName:
        config.gpuProfile === 'auto' ? gpuCap.adapterName : config.gpuProfile,
      adapterVendor: gpuCap.vendor,
      backendType: gpuCap.supported ? 'webgpu' : 'cpu-fallback',
      shaderProfile: resolvedShaderProfile,
      unfusedKernelMs: measuredProbe.unfusedMs,
      fusedKernelMs: measuredProbe.fusedMs,
      kernelSpeedup,
      baselineTotalMs: perf.baselineTotalMs,
      ectoTotalMs: perf.ectoTotalMs,
      totalSpeedup,
      fpsOrIpm,
      qualityMatchPct: perf.qualityMatchPct,
      ssimScore: perf.ssimScore,
      psnrDb: perf.psnrDb,
      frameCacheHitPct: perf.frameCacheHitPct,
      skippedFrameComputePct: perf.skippedFrameComputePct,
      tierAllocation: perf.tierAllocation,
      stepTrace: perf.stepTrace,
      timestamp: measuredProbe.timestamp,
    };
  }, [selectedModel, config, measuredProbe, gpuCap]);

  const handleQuickExport = async () => {
    setIsExporting(true);
    try {
      await downloadRustCrateZip({
        crateName: 'ecto',
        serverPort: 7432,
        config,
      });
    } finally {
      setIsExporting(false);
    }
  };

  const activeNavLabel =
    NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Speed Lab';

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex">
      {/* Desktop Sidebar (256px) */}
      <aside className="hidden lg:flex lg:w-64 lg:flex-col lg:fixed lg:inset-y-0 bg-white border-r border-slate-200">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <span className="font-display text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
            Ecto
          </span>
        </div>

        <nav className="flex-1 p-4 space-y-1" aria-label="Primary Workspace">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'bg-slate-900 text-white'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-200 space-y-1.5 text-xs">
          <div className="flex items-center gap-2 font-medium text-slate-800">
            <Cpu className="w-3.5 h-3.5 text-slate-500 shrink-0" aria-hidden="true" />
            <span className="truncate">
              {gpuCap.supported ? 'WebGPU Active' : 'CPU Fallback Active'}
            </span>
          </div>
          <p className="text-slate-500 truncate" title={gpuCap.adapterName}>
            {gpuCap.adapterName}
          </p>
          <p className="font-mono text-[11px] text-slate-500">
            {gpuCap.shaderProfile === '16kb-fp32-legacy'
              ? '16KB FP32 Safe (2016+)'
              : '32KB FP16 Fast'}
          </p>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative z-50 w-64 bg-white h-full border-r border-slate-200 flex flex-col">
            <div className="h-16 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="font-display text-lg font-bold tracking-tight text-slate-900">
                Ecto
              </span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close navigation menu"
                className="p-2 text-slate-500 hover:text-slate-900"
              >
                <X className="w-5 h-5" aria-hidden="true" />
              </button>
            </div>
            <nav className="flex-1 p-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileMenuOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors whitespace-nowrap ${
                      isActive
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-64 flex flex-col min-w-0">
        {/* Top Bar Contract: Breadcrumb on Left, Single Primary Action on Right */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between gap-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="lg:hidden p-2 -ml-2 text-slate-600 hover:text-slate-900"
            >
              <Menu className="w-5 h-5" aria-hidden="true" />
            </button>
            <div className="flex items-center gap-2 text-sm truncate">
              <span className="font-semibold text-slate-900 whitespace-nowrap shrink-0">
                Ecto
              </span>
              <span className="text-slate-400" aria-hidden="true">
                /
              </span>
              <h1 className="font-medium text-slate-600 truncate">
                {activeNavLabel}
              </h1>
            </div>
          </div>

          <button
            type="button"
            disabled={isExporting}
            onClick={() => void handleQuickExport()}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{isExporting ? 'Packaging...' : 'Download Rust Crate'}</span>
          </button>
        </header>

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto">
          {activeTab === 'speed-lab' && (
            <SpeedLabView
              models={models}
              config={config}
              onChangeConfig={setConfig}
              metrics={metrics}
              isRunning={isBenchmarking}
              onRunBenchmark={handleRunBenchmark}
            />
          )}

          {activeTab === 'memory-cache' && (
            <MemoryCacheView
              model={selectedModel}
              config={config}
              metrics={metrics}
            />
          )}

          {activeTab === 'cli-api' && (
            <CliApiView
              config={config}
              models={models}
              onModelsUpdated={setModels}
            />
          )}

          {activeTab === 'rust-exporter' && (
            <RustExporterView config={config} />
          )}
        </main>
      </div>
    </div>
  );
}
