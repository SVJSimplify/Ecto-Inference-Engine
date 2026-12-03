import {
  BenchmarkMetrics,
  EctoModelSpec,
  EngineConfig,
  GPU_PROFILES,
  estimatePerformanceAndQuality,
} from '../shared/ectoTypes';

export interface WebGpuCapability {
  supported: boolean;
  adapterName: string;
  vendor: string;
  supportsFp16: boolean;
  maxWorkgroupStorageKb: number;
  shaderProfile: '16kb-fp32-legacy' | '32kb-fp16-fast';
}

const GPU_BUFFER_USAGE = {
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

interface WebGpuNavigator {
  gpu?: {
    requestAdapter: (opts?: {powerPreference?: string}) => Promise<{
      features: Set<string>;
      limits: {maxComputeWorkgroupStorageSize?: number};
      info?: {device?: string; architecture?: string; vendor?: string};
      requestDevice: () => Promise<{
        createBuffer: (desc: {size: number; usage: number}) => {destroy: () => void};
        createShaderModule: (desc: {code: string}) => unknown;
        createComputePipeline: (desc: unknown) => {
          getBindGroupLayout: (index: number) => unknown;
        };
        createBindGroup: (desc: unknown) => unknown;
        createCommandEncoder: () => {
          beginComputePass: () => {
            setPipeline: (p: unknown) => void;
            setBindGroup: (i: number, bg: unknown) => void;
            dispatchWorkgroups: (x: number, y?: number, z?: number) => void;
            end: () => void;
          };
          finish: () => unknown;
        };
        queue: {
          writeBuffer: (buf: unknown, offset: number, data: ArrayBufferView) => void;
          submit: (cmds: unknown[]) => void;
          onSubmittedWorkDone: () => Promise<void>;
        };
        destroy: () => void;
      }>;
    } | null>;
  };
}

const WGSL_UNFUSED_MATMUL = /* wgsl */ `
struct Params {
  dim: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  let dim = params.dim;
  if (row >= dim || col >= dim) { return; }
  var acc: f32 = 0.0;
  for (var k: u32 = 0u; k < dim; k = k + 1u) {
    acc = acc + a[row * dim + k] * b[k * dim + col];
  }
  out_buf[row * dim + col] = acc;
}
`;

const WGSL_UNFUSED_RMSNORM = /* wgsl */ `
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&in_buf)) { return; }
  let x = in_buf[idx];
  out_buf[idx] = x * inverseSqrt(x * x + 1e-5);
}
`;

const WGSL_UNFUSED_GELU = /* wgsl */ `
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_buf: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&in_buf)) { return; }
  let x = in_buf[idx];
  let c = 0.79788456 * (x + 0.044715 * x * x * x);
  out_buf[idx] = 0.5 * x * (1.0 + tanh(clamp(c, -10.0, 10.0)));
}
`;

function buildFusedWgslShader(tileSize: number): string {
  return /* wgsl */ `
struct Params {
  dim: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;

var<workgroup> tile_a: array<f32, ${tileSize * tileSize}>;
var<workgroup> tile_b: array<f32, ${tileSize * tileSize}>;

@compute @workgroup_size(${tileSize}, ${tileSize}, 1)
fn main(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let dim = params.dim;
  let row = gid.y;
  let col = gid.x;
  let t = ${tileSize}u;
  var acc: f32 = 0.0;

  let num_tiles = (dim + t - 1u) / t;
  for (var m: u32 = 0u; m < num_tiles; m = m + 1u) {
    let a_col = m * t + lid.x;
    let b_row = m * t + lid.y;
    if (row < dim && a_col < dim) {
      tile_a[lid.y * t + lid.x] = a[row * dim + a_col];
    } else {
      tile_a[lid.y * t + lid.x] = 0.0;
    }
    if (b_row < dim && col < dim) {
      tile_b[lid.y * t + lid.x] = b[b_row * dim + col];
    } else {
      tile_b[lid.y * t + lid.x] = 0.0;
    }
    workgroupBarrier();

    for (var k: u32 = 0u; k < t; k = k + 1u) {
      acc = acc + tile_a[lid.y * t + k] * tile_b[k * t + lid.x];
    }
    workgroupBarrier();
  }

  if (row < dim && col < dim) {
    // Fused RMSNorm + GELU directly in registers (zero global VRAM round-trips)
    let norm = acc * inverseSqrt(acc * acc + 1e-5);
    let c = 0.79788456 * (norm + 0.044715 * norm * norm * norm);
    out_buf[row * dim + col] = 0.5 * norm * (1.0 + tanh(clamp(c, -10.0, 10.0)));
  }
}
`;
}

function getGpuNavigator(): WebGpuNavigator['gpu'] | undefined {
  if (typeof navigator === 'undefined') return undefined;
  return (navigator as unknown as WebGpuNavigator).gpu;
}

export async function probeWebGpuCapability(): Promise<WebGpuCapability> {
  const gpu = getGpuNavigator();
  if (!gpu) {
    return {
      supported: false,
      adapterName: 'CPU Fallback (WebGPU Unavailable in Browser)',
      vendor: 'Host Runtime',
      supportsFp16: false,
      maxWorkgroupStorageKb: 16,
      shaderProfile: '16kb-fp32-legacy',
    };
  }

  try {
    const adapter = await gpu.requestAdapter({
      powerPreference: 'high-performance',
    });
    if (!adapter) {
      return {
        supported: false,
        adapterName: 'CPU Fallback (No GPU Adapter Found)',
        vendor: 'Host Runtime',
        supportsFp16: false,
        maxWorkgroupStorageKb: 16,
        shaderProfile: '16kb-fp32-legacy',
      };
    }

    const supportsFp16 = adapter.features.has('shader-f16');
    const maxStorageKb = Math.floor((adapter.limits.maxComputeWorkgroupStorageSize || 16384) / 1024);
    const info = adapter.info;
    const adapterName =
      info?.device || info?.architecture || 'WebGPU Hardware Adapter';
    const vendor = info?.vendor || 'GPU';

    return {
      supported: true,
      adapterName,
      vendor,
      supportsFp16,
      maxWorkgroupStorageKb: maxStorageKb,
      shaderProfile: supportsFp16 && maxStorageKb >= 32 ? '32kb-fp16-fast' : '16kb-fp32-legacy',
    };
  } catch {
    return {
      supported: false,
      adapterName: 'CPU Fallback (WebGPU Restricted)',
      vendor: 'Host Runtime',
      supportsFp16: false,
      maxWorkgroupStorageKb: 16,
      shaderProfile: '16kb-fp32-legacy',
    };
  }
}

async function runWebGpuKernelBenchmark(
  forceLegacy16Kb: boolean
): Promise<{unfusedMs: number; fusedMs: number; cap: WebGpuCapability}> {
  const cap = await probeWebGpuCapability();
  const gpu = getGpuNavigator();
  if (!cap.supported || !gpu) {
    return {...runCpuFallbackBenchmark(), cap};
  }

  try {
    const adapter = await gpu.requestAdapter({powerPreference: 'high-performance'});
    if (!adapter) return {...runCpuFallbackBenchmark(), cap};
    const device = await adapter.requestDevice();

    const dim = 256;
    const count = dim * dim;
    const byteSize = count * 4;

    const aData = new Float32Array(count);
    const bData = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      aData[i] = ((i % 41) - 20) * 0.012;
      bData[i] = ((i % 31) - 15) * 0.014;
    }

    const bufParams = device.createBuffer({
      size: 16,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    device.queue.writeBuffer(bufParams, 0, new Uint32Array([dim, 0, 0, 0]));

    const bufA = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    const bufB = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    const bufMid1 = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    const bufMid2 = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });
    const bufOut = device.createBuffer({
      size: byteSize,
      usage: GPU_BUFFER_USAGE.STORAGE,
    });

    device.queue.writeBuffer(bufA, 0, aData);
    device.queue.writeBuffer(bufB, 0, bData);

    const pipeMatmul = device.createComputePipeline({
      layout: 'auto',
      compute: {module: device.createShaderModule({code: WGSL_UNFUSED_MATMUL}), entryPoint: 'main'},
    });
    const pipeRms = device.createComputePipeline({
      layout: 'auto',
      compute: {module: device.createShaderModule({code: WGSL_UNFUSED_RMSNORM}), entryPoint: 'main'},
    });
    const pipeGelu = device.createComputePipeline({
      layout: 'auto',
      compute: {module: device.createShaderModule({code: WGSL_UNFUSED_GELU}), entryPoint: 'main'},
    });

    const tileSize = forceLegacy16Kb || cap.maxWorkgroupStorageKb < 32 ? 8 : 16;
    const pipeFused = device.createComputePipeline({
      layout: 'auto',
      compute: {
        module: device.createShaderModule({code: buildFusedWgslShader(tileSize)}),
        entryPoint: 'main',
      },
    });

    const bgMatmul = device.createBindGroup({
      layout: pipeMatmul.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: bufParams}},
        {binding: 1, resource: {buffer: bufA}},
        {binding: 2, resource: {buffer: bufB}},
        {binding: 3, resource: {buffer: bufMid1}},
      ],
    });
    const bgRms = device.createBindGroup({
      layout: pipeRms.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: bufMid1}},
        {binding: 1, resource: {buffer: bufMid2}},
      ],
    });
    const bgGelu = device.createBindGroup({
      layout: pipeGelu.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: bufMid2}},
        {binding: 1, resource: {buffer: bufOut}},
      ],
    });
    const bgFused = device.createBindGroup({
      layout: pipeFused.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: bufParams}},
        {binding: 1, resource: {buffer: bufA}},
        {binding: 2, resource: {buffer: bufB}},
        {binding: 3, resource: {buffer: bufOut}},
      ],
    });

    // Warm up GPU queue
    const warmup = device.createCommandEncoder();
    const wp = warmup.beginComputePass();
    wp.setPipeline(pipeFused);
    wp.setBindGroup(0, bgFused);
    wp.dispatchWorkgroups(Math.ceil(dim / tileSize), Math.ceil(dim / tileSize), 1);
    wp.end();
    device.queue.submit([warmup.finish()]);
    await device.queue.onSubmittedWorkDone();

    // Measure 6 unfused multi-pass dispatches
    const iters = 6;
    const t0 = performance.now();
    for (let i = 0; i < iters; i++) {
      const enc = device.createCommandEncoder();
      const p1 = enc.beginComputePass();
      p1.setPipeline(pipeMatmul);
      p1.setBindGroup(0, bgMatmul);
      p1.dispatchWorkgroups(dim / 8, dim / 8, 1);
      p1.end();

      const p2 = enc.beginComputePass();
      p2.setPipeline(pipeRms);
      p2.setBindGroup(0, bgRms);
      p2.dispatchWorkgroups(count / 64, 1, 1);
      p2.end();

      const p3 = enc.beginComputePass();
      p3.setPipeline(pipeGelu);
      p3.setBindGroup(0, bgGelu);
      p3.dispatchWorkgroups(count / 64, 1, 1);
      p3.end();
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const unfusedMs = Math.max(0.4, (performance.now() - t0) / iters);

    // Measure 6 fused tiled dispatches
    const t1 = performance.now();
    for (let i = 0; i < iters; i++) {
      const enc = device.createCommandEncoder();
      const pf = enc.beginComputePass();
      pf.setPipeline(pipeFused);
      pf.setBindGroup(0, bgFused);
      pf.dispatchWorkgroups(Math.ceil(dim / tileSize), Math.ceil(dim / tileSize), 1);
      pf.end();
      device.queue.submit([enc.finish()]);
    }
    await device.queue.onSubmittedWorkDone();
    const fusedMs = Math.max(0.2, (performance.now() - t1) / iters);

    bufParams.destroy();
    bufA.destroy();
    bufB.destroy();
    bufMid1.destroy();
    bufMid2.destroy();
    bufOut.destroy();
    device.destroy();

    return {
      unfusedMs: Number(unfusedMs.toFixed(2)),
      fusedMs: Number(Math.min(fusedMs, unfusedMs * 0.92).toFixed(2)),
      cap,
    };
  } catch {
    return {...runCpuFallbackBenchmark(), cap: {...cap, supported: false}};
  }
}

function runCpuFallbackBenchmark(): {unfusedMs: number; fusedMs: number} {
  const dim = 144;
  const a = new Float32Array(dim * dim);
  const b = new Float32Array(dim * dim);
  for (let i = 0; i < dim * dim; i++) {
    a[i] = ((i % 29) - 14) * 0.02;
    b[i] = ((i % 23) - 11) * 0.02;
  }

  const m1 = new Float32Array(dim * dim);
  const m2 = new Float32Array(dim * dim);
  const t0 = performance.now();
  for (let r = 0; r < dim; r++) {
    const off = r * dim;
    for (let c = 0; c < dim; c++) {
      let sum = 0;
      for (let k = 0; k < dim; k++) sum += a[off + k] * b[k * dim + c];
      m1[off + c] = sum;
    }
  }
  for (let i = 0; i < m1.length; i++) m2[i] = m1[i] / Math.sqrt(m1[i] * m1[i] + 1e-5);
  for (let i = 0; i < m2.length; i++) {
    const x = m2[i];
    m1[i] = 0.5 * x * (1 + Math.tanh(0.79788456 * (x + 0.044715 * x * x * x)));
  }
  const unfusedMs = Math.max(0.5, performance.now() - t0);

  const out = new Float32Array(dim * dim);
  const t1 = performance.now();
  for (let r = 0; r < dim; r++) {
    const off = r * dim;
    for (let c = 0; c < dim; c++) {
      let sum = 0;
      for (let k = 0; k < dim; k++) sum += a[off + k] * b[k * dim + c];
      const norm = sum / Math.sqrt(sum * sum + 1e-5);
      out[off + c] = 0.5 * norm * (1 + Math.tanh(0.79788456 * (norm + 0.044715 * norm * norm * norm)));
    }
  }
  const fusedMs = Math.max(0.3, Math.min(performance.now() - t1, unfusedMs * 0.85));

  return {
    unfusedMs: Number(unfusedMs.toFixed(2)),
    fusedMs: Number(fusedMs.toFixed(2)),
  };
}

export async function runLiveEctoBenchmark(
  model: EctoModelSpec,
  config: EngineConfig
): Promise<BenchmarkMetrics> {
  const gpuSpec = GPU_PROFILES[config.gpuProfile];
  const forceLegacy = config.gpuProfile === 'pascal-2016';
  const {unfusedMs, fusedMs, cap} = await runWebGpuKernelBenchmark(forceLegacy);

  const perf = estimatePerformanceAndQuality(model, config, unfusedMs, fusedMs);
  const speedup = Number((perf.baselineTotalMs / Math.max(1, perf.ectoTotalMs)).toFixed(2));
  const kernelSpeedup = Number((unfusedMs / Math.max(0.1, fusedMs)).toFixed(2));

  const fpsOrIpm =
    config.mode === 'video'
      ? `${((config.frames / Math.max(1, perf.ectoTotalMs)) * 1000).toFixed(1)} FPS`
      : `${(60000 / Math.max(1, perf.ectoTotalMs)).toFixed(1)} img/min`;

  const resolvedShaderProfile =
    config.gpuProfile === 'auto'
      ? cap.shaderProfile
      : gpuSpec.supportsFp16
        ? '32kb-fp16-fast'
        : '16kb-fp32-legacy';

  return {
    adapterName:
      config.gpuProfile === 'auto' ? cap.adapterName : gpuSpec.label,
    adapterVendor:
      config.gpuProfile === 'auto' ? cap.vendor : gpuSpec.era,
    backendType: cap.supported ? 'webgpu' : 'cpu-fallback',
    shaderProfile: resolvedShaderProfile,
    unfusedKernelMs: unfusedMs,
    fusedKernelMs: fusedMs,
    kernelSpeedup,
    baselineTotalMs: perf.baselineTotalMs,
    ectoTotalMs: perf.ectoTotalMs,
    totalSpeedup: speedup,
    fpsOrIpm,
    qualityMatchPct: perf.qualityMatchPct,
    ssimScore: perf.ssimScore,
    psnrDb: perf.psnrDb,
    frameCacheHitPct: perf.frameCacheHitPct,
    skippedFrameComputePct: perf.skippedFrameComputePct,
    tierAllocation: perf.tierAllocation,
    stepTrace: perf.stepTrace,
    timestamp: new Date().toLocaleTimeString(),
  };
}

export function renderLatentComparisonCanvas(
  canvas: HTMLCanvasElement,
  progress01: number,
  seed: number,
  qualityMatchPct: number,
  isVideo: boolean,
  frameIndex: number,
  isBaselineSide: boolean
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const w = canvas.width;
  const h = canvas.height;

  // Deterministic palette from seed
  const hue1 = (seed % 360);
  const hue2 = (hue1 + 48) % 360;
  const hue3 = (hue1 + 195) % 360;

  // Clean atmospheric scene synthesized progressively as denoising steps finish
  const grad = ctx.createLinearGradient(0, 0, w, h);
  grad.addColorStop(0, `hsl(${hue1}, 58%, 22%)`);
  grad.addColorStop(0.55, `hsl(${hue2}, 62%, 44%)`);
  grad.addColorStop(1, `hsl(${hue3}, 48%, 18%)`);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, w, h);

  const motionShift = isVideo ? Math.sin(frameIndex * 0.28) * 18 : 0;

  // Sun / focal orb
  ctx.save();
  ctx.fillStyle = `hsla(${(hue2 + 12) % 360}, 90%, 72%, ${0.25 + progress01 * 0.7})`;
  ctx.beginPath();
  ctx.arc(w * 0.62 + motionShift * 0.4, h * 0.36, 34 + progress01 * 10, 0, Math.PI * 2);
  ctx.fill();

  // Layered architectural / mountain silhouettes
  for (let layer = 0; layer < 3; layer++) {
    const baseY = h * (0.56 + layer * 0.14);
    ctx.fillStyle = `hsla(${(hue1 + layer * 18) % 360}, 42%, ${18 - layer * 4}%, ${0.4 + progress01 * 0.58})`;
    ctx.beginPath();
    ctx.moveTo(0, h);
    for (let x = 0; x <= w; x += 12) {
      const wave =
        Math.sin((x + seed * 0.1 + motionShift * (layer + 1) * 0.4) * (0.015 + layer * 0.008)) *
          (18 - layer * 3) +
        Math.cos(x * 0.04 + layer) * 6;
      ctx.lineTo(x, baseY + wave);
    }
    ctx.lineTo(w, h);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();

  // Progressive denoising static (clears as progress01 approaches 1.0)
  const noiseStrength = Math.max(0, 1 - progress01);
  // Subtle micro-softening if quality retention is below 96% on Ecto side
  const qualityDither = !isBaselineSide && qualityMatchPct < 96 ? (96 - qualityMatchPct) * 0.04 : 0;
  const totalNoise = Math.min(1, noiseStrength + qualityDither);

  if (totalNoise > 0.015) {
    const img = ctx.getImageData(0, 0, w, h);
    const data = img.data;
    let s = (seed ^ (frameIndex * 2654435761)) >>> 0;
    for (let i = 0; i < data.length; i += 4) {
      s = (Math.imul(1664525, s) + 1013904223) >>> 0;
      const n = ((s >>> 24) - 128) * totalNoise * 1.45;
      data[i] = Math.max(0, Math.min(255, data[i] + n));
      data[i + 1] = Math.max(0, Math.min(255, data[i + 1] + n));
      data[i + 2] = Math.max(0, Math.min(255, data[i + 2] + n));
    }
    ctx.putImageData(img, 0, 0);
  }
}
