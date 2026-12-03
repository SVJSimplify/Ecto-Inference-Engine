import React, {useState} from 'react';
import {Terminal, Send, Copy, Check, Download} from 'lucide-react';
import {EctoInferChunk, EngineConfig} from '../shared/ectoTypes';
import {downloadSingleInstaller} from '../engine/rustExporter';

interface CliApiViewProps {
  config: EngineConfig;
}

type EndpointKey = 'infer' | 'models' | 'memory' | 'benchmark' | 'load';
type SnippetTab = 'cli' | 'curl' | 'colab';

export const CliApiView: React.FC<CliApiViewProps> = ({config}) => {
  // Terminal state
  const [commandInput, setCommandInput] = useState(
    `ecto bench --gpu ${config.gpuProfile}`
  );
  const [terminalLog, setTerminalLog] = useState<string[]>([
    '$ ecto help',
    'Ready. Click any quick command below or type your own `ecto` command.',
  ]);
  const [isRunningCli, setIsRunningCli] = useState(false);

  // HTTP API Playground state
  const [selectedEndpoint, setSelectedEndpoint] = useState<EndpointKey>('infer');
  const [requestBody, setRequestBody] = useState(
    JSON.stringify(
      {
        model: config.modelId,
        mode: config.mode,
        prompt: 'A wooden sailboat crossing calm fjord waters at dawn',
        steps: config.steps,
        frames: config.frames,
        frame_cache_threshold: config.frameCacheThreshold,
        gpu_profile: config.gpuProfile,
        stream: true,
      },
      null,
      2
    )
  );
  const [streamChunks, setStreamChunks] = useState<string[]>([]);
  const [isSendingApi, setIsSendingApi] = useState(false);
  const [snippetTab, setSnippetTab] = useState<SnippetTab>('cli');
  const [copiedSnippet, setCopiedSnippet] = useState(false);

  const runCliCommand = async (cmdToRun?: string) => {
    const cmd = (cmdToRun ?? commandInput).trim();
    if (!cmd) return;
    setCommandInput(cmd);
    setIsRunningCli(true);
    setTerminalLog((prev) => [...prev, `$ ${cmd}`]);
    try {
      const res = await fetch('/v1/ecto/cli', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({command: cmd}),
      });
      const data = (await res.json()) as {lines?: string[]};
      setTerminalLog((prev) => [...prev, ...(data.lines ?? ['No output'])]);
    } catch (err) {
      setTerminalLog((prev) => [
        ...prev,
        `CLI request failed: ${err instanceof Error ? err.message : 'Unknown error'}`,
      ]);
    } finally {
      setIsRunningCli(false);
    }
  };

  const handleEndpointSelect = (ep: EndpointKey) => {
    setSelectedEndpoint(ep);
    if (ep === 'infer') {
      setRequestBody(
        JSON.stringify(
          {
            model: config.modelId,
            mode: config.mode,
            prompt: 'A wooden sailboat crossing calm fjord waters at dawn',
            steps: config.steps,
            frames: config.frames,
            frame_cache_threshold: config.frameCacheThreshold,
            gpu_profile: config.gpuProfile,
            stream: true,
          },
          null,
          2
        )
      );
    } else if (ep === 'benchmark') {
      setRequestBody(
        JSON.stringify(
          {
            modelId: config.modelId,
            gpuProfile: config.gpuProfile,
            kernelFusion: config.kernelFusion,
            flashAttention: config.flashAttention,
            stepDistillation: config.stepDistillation,
          },
          null,
          2
        )
      );
    } else if (ep === 'load') {
      setRequestBody(
        JSON.stringify(
          {
            model: config.modelId,
            vramLimitGb: config.vramLimitGb,
            ramLimitGb: config.ramLimitGb,
            gpuProfile: config.gpuProfile,
          },
          null,
          2
        )
      );
    }
  };

  const sendApiRequest = async () => {
    setIsSendingApi(true);
    setStreamChunks([]);
    try {
      const urlMap: Record<EndpointKey, {url: string; method: 'GET' | 'POST'}> = {
        infer: {url: '/v1/ecto/infer', method: 'POST'},
        models: {url: '/v1/ecto/models', method: 'GET'},
        memory: {url: `/v1/ecto/memory?model=${encodeURIComponent(config.modelId)}`, method: 'GET'},
        benchmark: {url: '/v1/ecto/benchmark', method: 'POST'},
        load: {url: '/v1/ecto/models/load', method: 'POST'},
      };

      const target = urlMap[selectedEndpoint];
      const res = await fetch(target.url, {
        method: target.method,
        headers: target.method === 'POST' ? {'Content-Type': 'application/json'} : undefined,
        body: target.method === 'POST' ? requestBody : undefined,
      });

      const contentType = res.headers.get('content-type') ?? '';
      if (contentType.includes('ndjson') && res.body) {
        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        while (true) {
          const {value, done} = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, {stream: true});
          const lines = buffer.split('\n');
          buffer = lines.pop() ?? '';
          const parsedLines: string[] = [];
          for (const line of lines) {
            if (!line.trim()) continue;
            const parsed = JSON.parse(line) as EctoInferChunk;
            parsedLines.push(JSON.stringify(parsed));
          }
          if (parsedLines.length > 0) {
            setStreamChunks((prev) => [...prev, ...parsedLines]);
          }
        }
      } else {
        const json = await res.json();
        setStreamChunks([JSON.stringify(json, null, 2)]);
      }
    } catch (err) {
      setStreamChunks([
        JSON.stringify({error: err instanceof Error ? err.message : 'Request failed'}, null, 2),
      ]);
    } finally {
      setIsSendingApi(false);
    }
  };

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';

  const snippetContent: Record<SnippetTab, string> = {
    cli: `# Terminal commands (works in this workspace via npm run ecto, or native Rust binary)
npm run ecto -- list
npm run ecto -- ps
npm run ecto -- bench --gpu ${config.gpuProfile}
npm run ecto -- run ${config.modelId} --steps ${config.steps} --frames ${config.frames}`,
    curl: `curl -N ${origin}/v1/ecto/infer \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "${config.modelId}",
    "mode": "${config.mode}",
    "prompt": "Sunlit alpine ridge with drifting mist",
    "steps": ${config.steps},
    "frames": ${config.frames},
    "gpu_profile": "${config.gpuProfile}",
    "stream": true
  }'`,
    colab: `# Option A: One-command install if your Ecto server URL is public:
!curl -fsSL ${origin}/install.sh | bash

# Option B: If using the downloaded single file (install-ecto.sh) uploaded to Kaggle:
!bash /kaggle/working/install-ecto.sh
!~/.local/bin/ecto bench --model ${config.modelId} --gpu auto --compare
!nohup ~/.local/bin/ecto serve --port 7432 --headless > ecto.log 2>&1 &`,
  };

  const copyActiveSnippet = async () => {
    await navigator.clipboard.writeText(snippetContent[snippetTab]);
    setCopiedSnippet(true);
    window.setTimeout(() => setCopiedSnippet(false), 1800);
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Terminal Runner */}
        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Ecto Terminal CLI</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Run real `ecto` commands against the live local daemon
              </p>
            </div>
            <Terminal className="w-4 h-4 text-slate-400" aria-hidden="true" />
          </div>

          <div className="flex flex-wrap gap-1.5">
            {[
              'ecto list',
              'ecto ps',
              `ecto bench --gpu ${config.gpuProfile}`,
              `ecto run ${config.modelId} --steps ${config.steps}`,
              'ecto load ecto-cinema-video-14b --vram 8 --ram 24',
            ].map((cmd) => (
              <button
                key={cmd}
                type="button"
                onClick={() => void runCliCommand(cmd)}
                className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-mono text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap"
              >
                {cmd}
              </button>
            ))}
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void runCliCommand();
            }}
            className="flex gap-2"
          >
            <input
              type="text"
              value={commandInput}
              onChange={(e) => setCommandInput(e.target.value)}
              aria-label="Ecto CLI command"
              className="flex-1 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-mono text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
            />
            <button
              type="submit"
              disabled={isRunningCli}
              className="rounded-lg bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap shrink-0"
            >
              {isRunningCli ? 'Running...' : 'Run Command'}
            </button>
          </form>

          <pre className="h-72 overflow-auto rounded-lg bg-slate-900 p-4 text-xs font-mono text-slate-100 leading-relaxed tabular-nums">
            {terminalLog.join('\n')}
          </pre>
        </section>

        {/* Native Ecto HTTP API Playground */}
        <section className="xl:col-span-6 bg-white border border-slate-200 rounded-xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Native Ecto HTTP API</h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Live streaming NDJSON endpoints served from `/v1/ecto/*`
              </p>
            </div>
            <button
              type="button"
              disabled={isSendingApi}
              onClick={() => void sendApiRequest()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-4 py-2 text-xs font-medium text-white hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap shrink-0"
            >
              <Send className="w-3.5 h-3.5" aria-hidden="true" />
              <span>{isSendingApi ? 'Streaming...' : 'Send Request'}</span>
            </button>
          </div>

          <div className="flex flex-wrap gap-1 p-1 bg-slate-100 rounded-lg">
            {(
              [
                {key: 'infer', label: 'POST /infer'},
                {key: 'models', label: 'GET /models'},
                {key: 'memory', label: 'GET /memory'},
                {key: 'benchmark', label: 'POST /benchmark'},
                {key: 'load', label: 'POST /load'},
              ] as Array<{key: EndpointKey; label: string}>
            ).map((ep) => (
              <button
                key={ep.key}
                type="button"
                onClick={() => handleEndpointSelect(ep.key)}
                className={`px-2.5 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  selectedEndpoint === ep.key
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {ep.label}
              </button>
            ))}
          </div>

          {(selectedEndpoint === 'infer' ||
            selectedEndpoint === 'benchmark' ||
            selectedEndpoint === 'load') && (
            <div>
              <label htmlFor="api-body" className="block text-xs font-medium text-slate-700 mb-1">
                JSON Request Body
              </label>
              <textarea
                id="api-body"
                rows={7}
                value={requestBody}
                onChange={(e) => setRequestBody(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs font-mono text-slate-900 focus:outline-none focus:ring-2 focus:ring-blue-600"
              />
            </div>
          )}

          <div>
            <div className="flex items-center justify-between text-xs text-slate-600 mb-1">
              <span className="font-medium">Live Response / NDJSON Stream</span>
              <span className="font-mono tabular-nums">{streamChunks.length} chunk(s)</span>
            </div>
            <pre className="h-44 overflow-auto rounded-lg bg-slate-900 p-3 text-xs font-mono text-emerald-300 leading-relaxed tabular-nums">
              {streamChunks.length > 0
                ? streamChunks.join('\n')
                : 'Click "Send Request" to stream live response from /v1/ecto/...'}
            </pre>
          </div>
        </section>
      </div>

      {/* External Terminal / cURL / Kaggle & Colab Snippets */}
      <section className="bg-white border border-slate-200 rounded-xl p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Run in Your Terminal, Scripts, or Kaggle / Google Colab
            </h3>
            <p className="text-xs text-slate-500">
              Copy these commands to test Ecto outside the browser or benchmark on Kaggle P100 / Colab T4 GPUs
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                downloadSingleInstaller({crateName: 'ecto', serverPort: 7432, config})
              }
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>Download install-ecto.sh</span>
            </button>
            <button
              type="button"
              onClick={() => void copyActiveSnippet()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedSnippet ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-600" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy Snippet</span>
                </>
              )}
            </button>
          </div>
        </div>

        <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-lg w-fit">
          {(
            [
              {id: 'cli', label: 'Workspace CLI'},
              {id: 'curl', label: 'cURL HTTP Stream'},
              {id: 'colab', label: 'Kaggle / Google Colab Cell'},
            ] as Array<{id: SnippetTab; label: string}>
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setSnippetTab(t.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                snippetTab === t.id
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <pre className="overflow-auto rounded-lg bg-slate-900 p-4 text-xs font-mono text-slate-100 leading-relaxed">
          {snippetContent[snippetTab]}
        </pre>
      </section>
    </div>
  );
};
