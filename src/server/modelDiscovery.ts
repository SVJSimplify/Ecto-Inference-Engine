import fs from 'fs';
import os from 'os';
import path from 'path';
import {EctoModelSpec} from '../shared/ectoTypes.ts';

export type DetectedFormat =
  | 'safetensors'
  | 'gguf'
  | 'onnx'
  | 'pytorch'
  | 'diffusers'
  | 'preset';

function sanitizeId(input: string): string {
  return input
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '') || 'custom-model';
}

function inferModality(hint: string): 'image' | 'video' {
  const lower = hint.toLowerCase();
  if (
    lower.includes('video') ||
    lower.includes('wan') ||
    lower.includes('cogvideo') ||
    lower.includes('mochi') ||
    lower.includes('hunyuan') ||
    lower.includes('svd') ||
    lower.includes('ltx')
  ) {
    return 'video';
  }
  return 'image';
}

export function getEctoModelsDir(): string {
  const base = process.env.ECTO_HOME?.trim() || path.join(os.homedir(), '.ecto');
  return path.join(base, 'models');
}

export function inspectLocalModelPath(
  targetPath: string,
  source = 'local-path',
  customName?: string
): EctoModelSpec | null {
  if (!fs.existsSync(targetPath)) return null;
  const stat = fs.statSync(targetPath);

  if (stat.isDirectory()) {
    return inspectDirectoryModel(targetPath, source, customName);
  }

  const ext = path.extname(targetPath).toLowerCase();
  const baseName = customName || path.basename(targetPath);
  const sizeBytes = stat.size;
  const sizeGb = Math.max(0.05, Number((sizeBytes / 1_073_741_824).toFixed(2)));

  const fd = fs.openSync(targetPath, 'r');
  const head = Buffer.alloc(16);
  const bytesRead = fs.readSync(fd, head, 0, 16, 0);

  let format: DetectedFormat | null = null;
  let tensorCount = 0;
  let architecture = '';

  try {
    // 1. GGUF magic ("GGUF") — covers .gguf and Ollama sha256 blobs
    if (bytesRead >= 4 && head.subarray(0, 4).toString('ascii') === 'GGUF') {
      format = 'gguf';
      const version = head.readUInt32LE(4);
      tensorCount = bytesRead >= 16 ? Number(head.readBigUInt64LE(8)) : 0;
      architecture = `GGUF v${version} (${tensorCount} tensors)`;
    }
    // 2. Safetensors (8-byte little-endian header len + JSON '{')
    else if (ext === '.safetensors' || (bytesRead >= 9 && head[8] === 0x7b)) {
      const hdrLen = Number(head.readBigUInt64LE(0));
      if (hdrLen > 2 && hdrLen < 32 * 1024 * 1024 && sizeBytes >= 8 + hdrLen) {
        const hdrBuf = Buffer.alloc(hdrLen);
        fs.readSync(fd, hdrBuf, 0, hdrLen, 8);
        try {
          const parsed = JSON.parse(hdrBuf.toString('utf8')) as Record<string, unknown>;
          const keys = Object.keys(parsed).filter((k) => k !== '__metadata__');
          tensorCount = keys.length;
          format = 'safetensors';
          architecture = `Safetensors (${tensorCount} tensors)`;
        } catch {
          if (ext === '.safetensors') {
            format = 'safetensors';
            architecture = 'Safetensors';
          }
        }
      }
    }
    // 3. ONNX protobuf
    else if (ext === '.onnx') {
      format = 'onnx';
      architecture = 'ONNX Runtime Graph';
    }
    // 4. PyTorch ZIP / Pickle (.pt, .pth, .ckpt, .bin)
    else if (
      (bytesRead >= 4 && head.subarray(0, 4).toString('binary') === 'PK\x03\x04') ||
      (bytesRead >= 2 && head[0] === 0x80) ||
      ['.pt', '.pth', '.ckpt', '.bin'].includes(ext)
    ) {
      format = 'pytorch';
      architecture = 'PyTorch Checkpoint';
    }
  } finally {
    fs.closeSync(fd);
  }

  if (!format) return null;

  const modality = inferModality(`${baseName} ${targetPath}`);
  const estimatedParams = Number(Math.max(0.5, sizeGb * 0.55).toFixed(1));
  const blocks = Math.max(12, Math.min(48, Math.round(estimatedParams * 3)));

  return {
    id: sanitizeId(baseName),
    name: baseName,
    modality,
    architecture,
    paramsBillions: estimatedParams,
    totalSizeGb: sizeGb,
    totalBlocks: blocks,
    hiddenDim: 2560,
    defaultSteps: 24,
    distilledSteps: 6,
    defaultFrames: modality === 'video' ? 24 : 1,
    resolution: modality === 'video' ? '1280x720' : '1024x1024',
    vaeSizeGb: 0.65,
    loaded: true,
    lastUsedAt: new Date().toISOString(),
    format,
    source,
    localPath: targetPath,
    tensorCount,
  };
}

function inspectDirectoryModel(
  dirPath: string,
  source: string,
  customName?: string
): EctoModelSpec | null {
  const label = customName || path.basename(dirPath);
  let architecture = '';
  let format: DetectedFormat | null = null;

  const modelIndexPath = path.join(dirPath, 'model_index.json');
  const configPath = path.join(dirPath, 'config.json');
  if (fs.existsSync(modelIndexPath)) {
    try {
      const idx = JSON.parse(fs.readFileSync(modelIndexPath, 'utf8')) as {_class_name?: string};
      format = 'diffusers';
      architecture = idx._class_name || 'Diffusers Pipeline';
    } catch {
      format = 'diffusers';
    }
  } else if (fs.existsSync(configPath)) {
    try {
      const cfg = JSON.parse(fs.readFileSync(configPath, 'utf8')) as {
        model_type?: string;
        architectures?: string[];
      };
      architecture = cfg.architectures?.[0] || cfg.model_type || '';
    } catch {
      // ignore
    }
  }

  const weightFiles: string[] = [];
  const walk = (dir: string, depth: number) => {
    if (depth === 0) return;
    for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full, depth - 1);
      } else {
        const ext = path.extname(entry.name).toLowerCase();
        if (['.safetensors', '.gguf', '.onnx', '.pt', '.pth', '.ckpt', '.bin'].includes(ext)) {
          weightFiles.push(full);
        }
      }
    }
  };
  walk(dirPath, 3);

  if (weightFiles.length === 0 && !format) return null;

  let totalBytes = 0;
  let totalTensors = 0;
  for (const wf of weightFiles) {
    const inspected = inspectLocalModelPath(wf, source);
    if (inspected) {
      totalBytes += fs.statSync(wf).size;
      totalTensors += inspected.tensorCount ?? 0;
      if (!format && inspected.format) format = inspected.format;
    }
  }

  const sizeGb = Math.max(0.1, Number((totalBytes / 1_073_741_824).toFixed(2)));
  const modality = inferModality(`${label} ${architecture}`);
  const estimatedParams = Number(Math.max(0.5, sizeGb * 0.55).toFixed(1));

  return {
    id: sanitizeId(label),
    name: label,
    modality,
    architecture: architecture || `${format ?? 'diffusers'} (${weightFiles.length} shards)`,
    paramsBillions: estimatedParams,
    totalSizeGb: sizeGb,
    totalBlocks: Math.max(12, Math.min(48, Math.round(estimatedParams * 3))),
    hiddenDim: 2560,
    defaultSteps: 24,
    distilledSteps: 6,
    defaultFrames: modality === 'video' ? 24 : 1,
    resolution: modality === 'video' ? '1280x720' : '1024x1024',
    vaeSizeGb: 0.65,
    loaded: true,
    lastUsedAt: new Date().toISOString(),
    format: format ?? 'diffusers',
    source,
    localPath: dirPath,
    tensorCount: totalTensors,
  };
}

export function scanExternalCaches(extraPaths: string[] = []): EctoModelSpec[] {
  const discovered: EctoModelSpec[] = [];
  const seen = new Set<string>();

  const addUnique = (spec: EctoModelSpec | null) => {
    if (!spec) return;
    const key = spec.localPath || spec.id;
    if (!seen.has(key)) {
      seen.add(key);
      discovered.push(spec);
    }
  };

  // 1. Ecto store (~/.ecto/models)
  const ectoDir = getEctoModelsDir();
  if (fs.existsSync(ectoDir)) {
    for (const entry of fs.readdirSync(ectoDir)) {
      addUnique(inspectLocalModelPath(path.join(ectoDir, entry), 'ecto-store'));
    }
  }

  // 2. Hugging Face cache (~/.cache/huggingface/hub)
  const hfHub = process.env.HF_HOME
    ? path.join(process.env.HF_HOME, 'hub')
    : path.join(os.homedir(), '.cache', 'huggingface', 'hub');
  if (fs.existsSync(hfHub)) {
    for (const entry of fs.readdirSync(hfHub)) {
      if (!entry.startsWith('models--')) continue;
      const friendly = entry.replace(/^models--/, '').replace(/--/g, '/');
      const snapsDir = path.join(hfHub, entry, 'snapshots');
      if (fs.existsSync(snapsDir)) {
        const snaps = fs.readdirSync(snapsDir);
        if (snaps[0]) {
          addUnique(inspectLocalModelPath(path.join(snapsDir, snaps[0]), 'huggingface-cache', friendly));
        }
      }
    }
  }

  // 3. Ollama local store (~/.ollama/models)
  const ollamaDir = process.env.OLLAMA_MODELS || path.join(os.homedir(), '.ollama', 'models');
  const manifestsDir = path.join(ollamaDir, 'manifests');
  const blobsDir = path.join(ollamaDir, 'blobs');
  if (fs.existsSync(manifestsDir) && fs.existsSync(blobsDir)) {
    const walkManifests = (dir: string) => {
      for (const entry of fs.readdirSync(dir, {withFileTypes: true})) {
        const full = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walkManifests(full);
        } else {
          try {
            const manifest = JSON.parse(fs.readFileSync(full, 'utf8')) as {
              layers?: Array<{mediaType?: string; digest?: string}>;
            };
            for (const layer of manifest.layers ?? []) {
              if (layer.mediaType?.includes('model') && layer.digest) {
                const blobPath = path.join(blobsDir, layer.digest.replace(':', '-'));
                const rel = path.relative(manifestsDir, full).replace(/\\/g, '/');
                addUnique(inspectLocalModelPath(blobPath, 'ollama-cache', `ollama:${rel}`));
              }
            }
          } catch {
            // skip invalid manifest
          }
        }
      }
    };
    walkManifests(manifestsDir);
  }

  // 4. Kaggle & custom directories
  for (const root of ['/kaggle/input', '/kaggle/working/models', ...extraPaths]) {
    if (!root || !fs.existsSync(root)) continue;
    for (const entry of fs.readdirSync(root)) {
      addUnique(inspectLocalModelPath(path.join(root, entry), 'local-cache'));
    }
  }

  return discovered;
}

interface HfApiResponse {
  id?: string;
  pipeline_tag?: string;
  siblings?: Array<{rfilename: string; size?: number}>;
}

export async function pullModelFromSource(
  source: string,
  options: {token?: string; downloadWeights?: boolean} = {}
): Promise<EctoModelSpec> {
  const cleaned = source.trim();
  if (!cleaned) {
    throw new Error('Model source cannot be empty.');
  }

  // Direct URL (e.g. .gguf / .safetensors / .onnx, including HF /resolve/ or /blob/ file links)
  const isHttp = cleaned.startsWith('http://') || cleaned.startsWith('https://');
  const isHfDirectFile =
    cleaned.includes('huggingface.co/') &&
    (cleaned.includes('/resolve/') || cleaned.includes('/blob/'));
  if (isHttp && (!cleaned.includes('huggingface.co/') || isHfDirectFile)) {
    const directUrl = isHfDirectFile ? cleaned.replace('/blob/', '/resolve/') : cleaned;
    const fileName = directUrl.split('/').pop()?.split('?')[0] || 'model.gguf';
    const destDir = path.join(getEctoModelsDir(), sanitizeId(fileName));
    fs.mkdirSync(destDir, {recursive: true});
    const destFile = path.join(destDir, fileName);

    const headers: Record<string, string> = {'User-Agent': 'ecto-engine/0.1.0'};
    const token = options.token || process.env.HF_TOKEN;
    if (token) headers.Authorization = `Bearer ${token}`;

    const resp = await fetch(directUrl, {headers});
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} fetching ${directUrl}`);
    }
    const buf = Buffer.from(await resp.arrayBuffer());
    fs.writeFileSync(destFile, buf);
    const inspected = inspectLocalModelPath(destFile, 'ecto-pull-url', fileName);
    if (!inspected) {
      throw new Error(`File '${fileName}' is not a supported model format.`);
    }
    return inspected;
  }

  // Hugging Face Hub repository (`owner/repo`, `hf://owner/repo`, or `https://huggingface.co/owner/repo`)
  const repoId = cleaned
    .replace(/^hf:\/\//, '')
    .replace(/^https?:\/\/huggingface\.co\//, '')
    .replace(/\/tree\/.*$/, '')
    .replace(/^\/+|\/+$/g, '');

  if (!repoId.includes('/')) {
    throw new Error(
      `Expected Hugging Face repo 'owner/repo' or direct weight URL, got '${source}'.`
    );
  }

  const headers: Record<string, string> = {'User-Agent': 'ecto-engine/0.1.0'};
  const token = options.token || process.env.HF_TOKEN;
  if (token) headers.Authorization = `Bearer ${token}`;

  const apiResp = await fetch(`https://huggingface.co/api/models/${repoId}`, {headers});
  if (!apiResp.ok) {
    throw new Error(
      `Hugging Face Hub returned ${apiResp.status} for '${repoId}'. Verify repo ID or pass HF token.`
    );
  }

  const info = (await apiResp.json()) as HfApiResponse;
  const siblings = info.siblings ?? [];
  const weightFiles = siblings.filter((s) =>
    /\.(safetensors|gguf|onnx|pt|pth|ckpt|bin)$/i.test(s.rfilename)
  );
  const configFiles = siblings.filter((s) =>
    /(model_index\.json|config\.json|scheduler_config\.json|tokenizer.*\.json|special_tokens_map\.json|vocab\.json|merges\.txt)$/i.test(
      s.rfilename
    )
  );

  // Detect format priority
  let format: DetectedFormat = 'diffusers';
  if (weightFiles.some((f) => f.rfilename.toLowerCase().endsWith('.safetensors'))) {
    format = 'safetensors';
  } else if (weightFiles.some((f) => f.rfilename.toLowerCase().endsWith('.gguf'))) {
    format = 'gguf';
  } else if (weightFiles.some((f) => f.rfilename.toLowerCase().endsWith('.onnx'))) {
    format = 'onnx';
  } else if (weightFiles.length > 0) {
    format = 'pytorch';
  }

  const totalBytes = weightFiles.reduce((acc, f) => acc + (f.size ?? 0), 0);
  const destDir = path.join(getEctoModelsDir(), sanitizeId(repoId));
  fs.mkdirSync(destDir, {recursive: true});

  // Always fetch small config/tokenizer JSON files so local repo manifests are complete
  for (const cfg of configFiles.slice(0, 12)) {
    const cfgResp = await fetch(
      `https://huggingface.co/${repoId}/resolve/main/${cfg.rfilename}`,
      {headers}
    );
    if (cfgResp.ok) {
      const target = path.join(destDir, cfg.rfilename);
      fs.mkdirSync(path.dirname(target), {recursive: true});
      fs.writeFileSync(target, Buffer.from(await cfgResp.arrayBuffer()));
    }
  }

  // Optionally download weight shards if requested and under safety cap (500 MB in web requests, unlimited in Rust binary)
  if (options.downloadWeights && totalBytes > 0 && totalBytes <= 512 * 1024 * 1024) {
    for (const wf of weightFiles) {
      const wfResp = await fetch(
        `https://huggingface.co/${repoId}/resolve/main/${wf.rfilename}`,
        {headers}
      );
      if (wfResp.ok) {
        const target = path.join(destDir, wf.rfilename);
        fs.mkdirSync(path.dirname(target), {recursive: true});
        fs.writeFileSync(target, Buffer.from(await wfResp.arrayBuffer()));
      }
    }
  }

  const sizeGb =
    totalBytes > 0 ? Math.max(0.1, Number((totalBytes / 1_073_741_824).toFixed(2))) : 6.4;
  const modality = inferModality(`${repoId} ${info.pipeline_tag ?? ''}`);
  const estimatedParams = Number(Math.max(0.8, sizeGb * 0.55).toFixed(1));

  const spec: EctoModelSpec = {
    id: sanitizeId(repoId),
    name: repoId,
    modality,
    architecture: `${format.toUpperCase()} (${weightFiles.length} weight files)`,
    paramsBillions: estimatedParams,
    totalSizeGb: sizeGb,
    totalBlocks: Math.max(12, Math.min(48, Math.round(estimatedParams * 3))),
    hiddenDim: 2560,
    defaultSteps: 24,
    distilledSteps: 6,
    defaultFrames: modality === 'video' ? 24 : 1,
    resolution: modality === 'video' ? '1280x720' : '1024x1024',
    vaeSizeGb: 0.65,
    loaded: true,
    lastUsedAt: new Date().toISOString(),
    format,
    source: 'huggingface-pull',
    localPath: destDir,
    tensorCount: weightFiles.length,
  };

  fs.writeFileSync(path.join(destDir, 'ecto-manifest.json'), JSON.stringify(spec, null, 2));
  return spec;
}
