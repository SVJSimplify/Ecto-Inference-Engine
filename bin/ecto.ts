#!/usr/bin/env tsx
import {startEctoServer} from '../server.ts';

const baseUrl = process.env.ECTO_URL || `http://127.0.0.1:${process.env.PORT || 3000}`;

function getFlag(args: string[], flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx !== -1 && args[idx + 1] && !args[idx + 1].startsWith('--')) {
    return args[idx + 1];
  }
  return undefined;
}

async function main() {
  const args = process.argv.slice(2);
  const cmd = (args[0] || 'help').toLowerCase();

  if (cmd === 'serve') {
    const port = Number(getFlag(args, '--port') || process.env.PORT || 3000);
    await startEctoServer(port);
    return;
  }

  if (cmd === 'help' || cmd === '--help' || cmd === '-h') {
    console.log(`Ecto Inference Engine CLI (v0.1.0)

Usage:
  ecto serve [--port 3000] [--headless]
  ecto pull <hf-repo|url> [--weights]
  ecto scan [--path <dir>]
  ecto import <path> [--name <alias>]
  ecto list
  ecto ps
  ecto load <model> [--vram 8] [--ram 32] [--gpu pascal-2016|turing-t4|modern-ada]
  ecto run <model> [--prompt "..."] [--steps 6] [--frames 24] [--gpu auto|pascal-2016|turing-t4|modern-ada]
  ecto bench [--model ecto-video-7b-24fps] [--gpu pascal-2016] [--compare]`);
    return;
  }

  if (cmd === 'pull') {
    const source = args[1];
    if (!source) {
      console.error('Usage: ecto pull <owner/repo | https://...>');
      process.exitCode = 1;
      return;
    }
    const downloadWeights = args.includes('--weights') || args.includes('--all');
    const token = getFlag(args, '--token') || process.env.HF_TOKEN;
    const res = await fetch(`${baseUrl}/v1/ecto/models/pull`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({source, token, downloadWeights}),
    });
    const data = await res.json();
    console.log(JSON.stringify(data, null, 2));
    return;
  }

  if (cmd === 'scan') {
    const extraPaths: string[] = [];
    for (let i = 1; i < args.length; i++) {
      if (args[i] === '--path' && args[i + 1] && !args[i + 1].startsWith('--')) {
        extraPaths.push(args[i + 1]);
      }
    }
    const res = await fetch(`${baseUrl}/v1/ecto/models/scan`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({paths: extraPaths}),
    });
    const data = (await res.json()) as {discoveredCount: number; discovered: Array<Record<string, unknown>>};
    console.log(`Discovered ${data.discoveredCount} local / HF / Ollama model(s):`);
    console.table(
      data.discovered.map((m) => ({
        id: m.id,
        format: m.format,
        source: m.source,
        sizeGb: m.totalSizeGb,
        path: m.localPath,
      }))
    );
    return;
  }

  if (cmd === 'import') {
    const targetPath = args[1];
    if (!targetPath) {
      console.error('Usage: ecto import <file_or_dir> [--name <alias>]');
      process.exitCode = 1;
      return;
    }
    const name = getFlag(args, '--name');
    const res = await fetch(`${baseUrl}/v1/ecto/models/import`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({path: targetPath, name}),
    });
    const data = await res.json();
    console.log(JSON.stringify(data, null, 2));
    return;
  }

  if (cmd === 'list' || cmd === 'ls') {
    const res = await fetch(`${baseUrl}/v1/ecto/models`);
    const data = (await res.json()) as {models: Array<Record<string, unknown>>};
    console.table(
      data.models.map((m) => ({
        id: m.id,
        modality: m.modality,
        format: m.format ?? 'preset',
        source: m.source ?? 'builtin',
        sizeGb: m.totalSizeGb,
        status: m.loaded ? 'LOADED' : 'DISK',
      }))
    );
    return;
  }

  if (cmd === 'ps') {
    const res = await fetch(`${baseUrl}/v1/ecto/memory`);
    const data = (await res.json()) as {
      loadedModels: Array<{
        id: string;
        totalSizeGb: number;
        tierSummary: {vramUsedGb: number; ramUsedGb: number; nvmeStreamGb: number; bottleneck: string};
      }>;
    };
    console.table(
      data.loadedModels.map((m) => ({
        model: m.id,
        sizeGb: m.totalSizeGb,
        vramGb: m.tierSummary.vramUsedGb,
        ramGb: m.tierSummary.ramUsedGb,
        nvmeStreamGb: m.tierSummary.nvmeStreamGb,
        bottleneck: m.tierSummary.bottleneck,
      }))
    );
    return;
  }

  if (cmd === 'load') {
    const model = args[1] || 'ecto-dit-image-12b';
    const vramLimitGb = getFlag(args, '--vram') ? Number(getFlag(args, '--vram')) : undefined;
    const ramLimitGb = getFlag(args, '--ram') ? Number(getFlag(args, '--ram')) : undefined;
    const gpuProfile = getFlag(args, '--gpu');
    const res = await fetch(`${baseUrl}/v1/ecto/models/load`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({model, vramLimitGb, ramLimitGb, gpuProfile}),
    });
    const data = await res.json();
    console.log(JSON.stringify(data, null, 2));
    return;
  }

  if (cmd === 'bench') {
    const modelId = getFlag(args, '--model') || 'ecto-video-7b-24fps';
    const gpuProfile = getFlag(args, '--gpu') || 'auto';
    const res = await fetch(`${baseUrl}/v1/ecto/benchmark`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({modelId, gpuProfile}),
    });
    const data = await res.json();
    console.log(JSON.stringify(data, null, 2));
    return;
  }

  if (cmd === 'run') {
    const model = args[1] && !args[1].startsWith('--') ? args[1] : 'ecto-video-7b-24fps';
    const prompt = getFlag(args, '--prompt') || 'Cinematic forest drone flight at sunrise';
    const steps = getFlag(args, '--steps') ? Number(getFlag(args, '--steps')) : undefined;
    const frames = getFlag(args, '--frames') ? Number(getFlag(args, '--frames')) : undefined;
    const gpuProfile = getFlag(args, '--gpu') || 'auto';

    const res = await fetch(`${baseUrl}/v1/ecto/infer`, {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model,
        prompt,
        steps,
        frames,
        gpu_profile: gpuProfile,
        stream: true,
      }),
    });

    if (!res.body) {
      throw new Error('No stream body received from Ecto daemon.');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';
      for (const line of lines) {
        if (!line.trim()) continue;
        const chunk = JSON.parse(line);
        if (chunk.type === 'init') {
          console.log(`[ecto] ${chunk.model} (${chunk.mode}) | shader=${chunk.shaderProfile}`);
        } else if (chunk.type === 'step') {
          console.log(
            `  step ${chunk.step}/${chunk.totalSteps} | ${chunk.stepMs} ms | tier=${chunk.tierSource} | cache=${chunk.cacheReused ? 'HIT' : 'COMPUTE'}`
          );
        } else if (chunk.type === 'done' && chunk.summary) {
          console.log(
            `[ecto] Done in ${chunk.summary.totalMs} ms (${chunk.summary.speedup}x vs baseline ${chunk.summary.baselineMs} ms) | Quality=${chunk.summary.qualityMatchPct}% | FPS=${chunk.summary.fps}`
          );
        }
      }
    }
    return;
  }

  console.error(`Unknown command '${cmd}'. Run 'ecto help' for usage.`);
  process.exitCode = 1;
}

main().catch((err) => {
  console.error('Ecto CLI error (is the daemon running via `npm run dev` or `ecto serve`?):', err.message);
  process.exitCode = 1;
});
